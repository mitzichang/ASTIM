"""Run ASTIM on the output of any tracker.

Example (all three stages, paper setting):
    python -m astim.run --tracks results/HybridSORT/data --dets dets/val --feats feats/val \
                        --out results/HybridSORT_ASTIM/data

Inputs (one file per sequence, same base name):
    --tracks  <seq>.txt   MOT format: frame,id,x,y,w,h,...       (tracker output)
    --dets    <seq>.txt   frame,x1,y1,x2,y2,score                 (detections the tracker used)
    --feats   <seq>.npy   ReID features, one row per detection    (zeros allowed for missing)

Stages can be switched off for ablations, e.g. --stages memlink or --stages swap,memlink
(without the adapt stage the swap test uses the original features f).
"""
import argparse
import json
import os
import time

import numpy as np

from . import adapt, swap, memlink
from .common import load_tracks, load_dets, load_feats, list_sequences, g_round


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='ASTIM: label-free identity correction for any tracker')
    # inputs and outputs
    p.add_argument('--tracks', required=True, help='directory of tracker outputs (<seq>.txt, MOT format)')
    p.add_argument('--dets', required=True, help='directory of detections (<seq>.txt: frame,x1,y1,x2,y2,score)')
    p.add_argument('--feats', required=True, help='directory of ReID features (<seq>.npy, one row per detection)')
    p.add_argument('--out', required=True, help='output directory for the corrected tracks (<seq>.txt)')
    p.add_argument('--adapted-dir', default='', help='also save the adapted features g here (<seq>.npy, float16)')
    p.add_argument('--swap-dir', default='', help='also save the tracks after the swap test here')
    # what to run
    p.add_argument('--stages', default='adapt,swap,memlink', help='comma-separated subset of adapt,swap,memlink')
    p.add_argument('--seq', default='', help='only process sequences whose name contains this string')
    p.add_argument('--threads', type=int, default=4, help='torch threads for the adaptation (paper: 4)')
    p.add_argument('--device', default='cpu', help='device for the adaptation, e.g. cpu or cuda:0')
    # hyper-parameters (defaults = paper setting, used for all trackers and datasets)
    p.add_argument('--jump', type=float, default=0.2, help='box-jump threshold of Eq. (2)')
    p.add_argument('--beta', type=float, default=0.15, help='weight of the motion score')
    p.add_argument('--delta', type=float, default=0.1, help='swap threshold')
    p.add_argument('--memlink', type=str, default='{}',
                   help='JSON overrides for MemLink, e.g. \'{"v": 0.05, "thr": 0.45}\'')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    assert set(stages) <= {'adapt', 'swap', 'memlink'}, stages
    assert 'adapt' not in stages or 'swap' in stages, 'the adapted features are only used by the swap test'
    memlink_params = dict(memlink.DEFAULTS, **json.loads(args.memlink))  # defaults, then the user's overrides

    if 'adapt' in stages:
        import torch  # only needed for the adaptation
        torch.set_num_threads(args.threads)
        if args.device != 'cpu':  # warm up the GPU so that its start-up time is not counted
            x = torch.randn(256, 2048, device=args.device)
            (x @ x.T).sum().item()
    for d in (args.out, args.adapted_dir, args.swap_dir):
        if d:
            os.makedirs(d, exist_ok=True)

    seconds = {s: 0.0 for s in stages}  # time spent in each stage (file I/O excluded)
    totals = dict(frames=0, events=0, swaps=0, tracks=0, relinked=0)
    for seq in list_sequences(args.tracks):
        if args.seq and args.seq not in seq:
            continue
        R = load_tracks(f'{args.tracks}/{seq}.txt')
        D = load_dets(f'{args.dets}/{seq}.txt')
        F = load_feats(f'{args.feats}/{seq}.npy')
        assert len(F) == len(D), f'{seq}: {len(F)} feature rows but {len(D)} detections'
        totals['frames'] += len(np.unique(R[:, 0]))
        log = [seq]

        # stage 1: adapt the features (without it, the swap test uses the original features)
        G = F
        if 'adapt' in stages:
            t0 = time.time()
            G, st = adapt.adapt_sequence(R, D, F, jump=args.jump, device=args.device)
            seconds['adapt'] += time.time() - t0
            if args.adapted_dir:
                np.save(f'{args.adapted_dir}/{seq}.npy', G)
            if st['fallback']:
                log.append(f"segments {st['segments']} (fallback)")
            else:
                log.append(f"segments {st['segments']}, loss {st['loss']:.3f}")

        # stage 2: swap test, with the adapted features
        if 'swap' in stages:
            t0 = time.time()
            new_ids, st = swap.swap_sequence(R, D, G.astype(np.float32), jump=args.jump, beta=args.beta,
                                             delta=args.delta)
            R = R.copy()
            R[:, 1] = new_ids
            R = g_round(R)  # same numbers as writing with %g and reading back
            seconds['swap'] += time.time() - t0
            if args.swap_dir:
                np.savetxt(f'{args.swap_dir}/{seq}.txt', R, fmt='%g', delimiter=',')
            totals['events'] += st['events']
            totals['swaps'] += st['swaps']
            log.append(f"events {st['events']}, swaps {st['swaps']}")

        # stage 3: MemLink, with the original features
        if 'memlink' in stages:
            t0 = time.time()
            new_ids, st = memlink.memlink_sequence(R, D, F, **memlink_params)
            seconds['memlink'] += time.time() - t0
            memlink.write_memlink(f'{args.out}/{seq}.txt', R, new_ids)
            totals['tracks'] += st['tracks']
            totals['relinked'] += st['relinked']
            log.append(f"tracks {st['tracks']}, relinked {st['relinked']}")
        else:
            np.savetxt(f'{args.out}/{seq}.txt', R, fmt='%g', delimiter=',')
        print(', '.join(log), flush=True)

    n_frames = max(totals['frames'], 1)
    print(f"ASTIM done: {n_frames} frames | swap events {totals['events']}, swaps {totals['swaps']} | "
          f"tracks {totals['tracks']}, relinked {totals['relinked']}")
    print('time (ms/frame, excluding file I/O): '
          + ', '.join(f'{s} {1000 * t / n_frames:.2f}' for s, t in seconds.items()))


if __name__ == '__main__':
    main()
