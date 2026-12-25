"""Stage 1: per-video feature adaptation (Sec. 3.1 of the paper).

For each video we learn a linear projection W (256 x 2048) from the tracker's own output,
without identity labels, and use g = normalize(W f) as the adapted feature.
"""
import numpy as np
import torch
import torch.nn.functional as nnf

from .common import track_boxes, centers_and_heights, jump_score, occlusion_and_match


DEFAULTS = dict(dim=256, tau=0.1, steps=300, jump=0.2, batch=256, win=30, lr=1e-3, min_obs=4, seed=0)


def find_cooccurring_tracks(frames, track_ids):
    """cooc[a, b] is True if tracks a and b are different and their frame ranges overlap.

    Two tracks that appear at the same time must be two different people,
    so their observations can be used as negatives for each other.
    """
    tids = np.unique(track_ids)
    first = {t: frames[track_ids == t].min() for t in tids}
    last = {t: frames[track_ids == t].max() for t in tids}
    cooc = np.zeros((len(tids), len(tids)), dtype=bool)
    for i, a in enumerate(tids):
        for j, b in enumerate(tids):
            if a != b and first[a] <= last[b] and first[b] <= last[a]:
                cooc[i, j] = True
    return tids, cooc


def build_segments(frames, track_ids, centers, heights, occlusion, det_index, jump, min_obs):
    """Split every track into clean segments, which are used to sample positive pairs.

    A new segment starts at a box jump (J > jump) or after a gap of more than 5 frames.
    We drop the observations near a jump, the occluded ones (IoU >= 0.3), and the ones
    without a matched detection, and keep a segment only if it still has >= min_obs observations.
    Returns the rows of each segment and the index of the track it belongs to.
    """
    tids = np.unique(track_ids)
    seg_rows, seg_track = [], []
    for k_track, t in enumerate(tids):
        rows = np.where(track_ids == t)[0]
        rows = rows[np.argsort(frames[rows])]

        J = jump_score(centers, heights, rows)
        is_jump = J > jump
        is_gap = np.r_[1, np.diff(frames[rows])] > 5
        seg_id = np.cumsum(is_jump | is_gap)  # +1 at every jump or gap

        near_jump = np.zeros(len(rows), dtype=bool)
        for k in np.where(is_jump)[0]:
            near_jump[max(k - 5, 0):k + 5] = True

        for s in np.unique(seg_id):
            keep = (seg_id == s) & ~near_jump & (occlusion[rows] < 0.3) & (det_index[rows] >= 0)
            if keep.sum() >= min_obs:
                seg_rows.append(rows[keep])
                seg_track.append(k_track)
    return seg_rows, seg_track


def sample_pairs(rng, seg_rows, seg_track, frames, det_index, batch, win):
    """Sample one (anchor, positive) pair from each of `batch` random segments.

    The positive is another observation of the same segment at most `win` frames away
    (the anchor itself if there is none). Returns detection indices and track indices.
    """
    seg_ids = rng.integers(0, len(seg_rows), batch)
    anchors, positives, tracks = [], [], []
    for s in seg_ids:
        rows = seg_rows[s]
        i = rng.integers(len(rows))
        seg_frames = frames[rows]
        near = np.where(np.abs(seg_frames - seg_frames[i]) <= win)[0]
        others = near[near != i]
        j = rng.choice(others) if len(others) > 0 else i
        anchors.append(det_index[rows[i]])
        positives.append(det_index[rows[j]])
        tracks.append(seg_track[s])
    return np.asarray(anchors), np.asarray(positives), np.asarray(tracks)


def adapt_sequence(R, D, F, dim=256, tau=0.1, steps=300, jump=0.2, batch=256, win=30, lr=1e-3, min_obs=4, seed=0,
                   device='cpu'):
    """Return the adapted features G (float16, one row per detection) and some statistics.

    R: tracker output (MOT format), D: detections, F: ReID features of D.
    """
    # 1. normalize the ReID features
    F = F.astype(np.float32).copy()
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)

    # 2. boxes of the tracker output, their occlusion, and the detection each box comes from
    frames, track_ids, boxes = track_boxes(R)
    centers, heights = centers_and_heights(boxes)
    occlusion, det_index = occlusion_and_match(frames, boxes, D)

    # 3. which tracks appear at the same time, and the clean segments
    _, cooc = find_cooccurring_tracks(frames, track_ids)
    seg_rows, seg_track = build_segments(frames, track_ids, centers, heights, occlusion, det_index, jump, min_obs)

    # too few segments (or too few clean observations to initialize W) to train:
    # use the first `dim` dimensions of f
    n_clean = sum(len(r) for r in seg_rows)
    if len(seg_rows) < 4 or n_clean < dim:
        G = F[:, :dim].copy().astype(np.float16)
        return G, dict(segments=len(seg_rows), loss=None, fallback=True)

    # 4. initialize W with the top-`dim` right singular vectors of the clean features (no centering)
    X = torch.tensor(F, device=device)
    W = torch.nn.Linear(F.shape[1], dim, bias=False, device=device)
    with torch.no_grad():
        clean = X[det_index[np.concatenate(seg_rows)]]
        _, _, Vt = torch.linalg.svd(clean, full_matrices=False)
        W.weight.copy_(Vt[:dim])

    # 5. train W with InfoNCE
    opt = torch.optim.Adam(W.parameters(), lr=lr)
    cooc = torch.tensor(cooc, device=device)
    diag = torch.eye(batch, dtype=torch.bool, device=device)
    labels = torch.arange(batch, device=device)  # the positive of anchor i is column i
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        a_idx, p_idx, trk = sample_pairs(rng, seg_rows, seg_track, frames, det_index, batch, win)
        za = nnf.normalize(W(X[torch.as_tensor(a_idx, device=device)]), dim=1)
        zp = nnf.normalize(W(X[torch.as_tensor(p_idx, device=device)]), dim=1)
        logits = za @ zp.T / tau

        # negatives: only samples from other tracks that co-occur with the anchor's track.
        # Other segments of the same track may be the same person, so they are masked out.
        trk = torch.as_tensor(trk, device=device)
        valid = cooc[trk][:, trk] | diag
        logits = logits.masked_fill(~valid, -1e9)

        loss = nnf.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 6. project all detections
    with torch.no_grad():
        G = nnf.normalize(W(X), dim=1).cpu().numpy()
    return G.astype(np.float16), dict(segments=len(seg_rows), loss=float(loss.item()), fallback=False)
