# ASTIMTrack: Self-Adaptive Swap Testing and Identity Memory for Multi-Object Tracking

**ASTIM** is a label-free module that corrects identity errors in the output of any multi-object tracker.
It only needs the tracker's output boxes, the detections and their ReID features, and it runs on a CPU.
**ASTIMTrack** applies ASTIM to Hybrid-SORT-ReID.

ASTIM has three stages:

1. **Per-video feature adaptation** (`astim/adapt.py`). Learns a linear projection `g = Wf / ||Wf||` of the
   frozen ReID features for each video, with InfoNCE on segments of the tracker's own tracks (no identity labels).
2. **Pairwise swap test** (`astim/swap.py`). At each crossing of two tracks, compares "identities kept" with
   "identities swapped" using adapted appearance and constant-velocity motion, and swaps the identities back if needed.
3. **MemLink** (`astim/memlink.py`). Relinks new tracks to earlier identities using an identity memory,
   a space-time gate and a soft maximum over the memory.

## Results

Validation sets, ASTIM added to four trackers with the same hyper-parameters (HOTA / AssA / IDF1):

| Tracker | DanceTrack | + ASTIM | SportsMOT | + ASTIM |
|---|---|---|---|---|
| ByteTrack | 46.9 / 31.4 / 51.6 | 49.5 / 34.8 / 57.7 | 64.2 / 53.7 / 73.1 | 69.2 / 62.4 / 83.1 |
| OC-SORT | 52.3 / 35.4 / 51.9 | 55.6 / 40.4 / 58.6 | 70.4 / 57.9 / 71.6 | 76.8 / 68.9 / 82.0 |
| DiffMOT | 58.9 / 44.1 / 59.8 | 63.0 / 50.7 / 67.2 | 77.5 / 68.9 / 79.4 | 84.5 / 81.9 / 91.5 |
| Hybrid-SORT | 63.0 / 50.1 / 64.7 | 64.5 / 52.9 / 69.2 | 77.0 / 68.3 / 79.3 | 82.2 / 77.9 / 88.6 |

Test sets, ASTIMTrack (HOTA / IDF1 / AssA): DanceTrack 66.1 / 70.8 / 53.7, SportsMOT 83.1 / 88.8 / 77.9
(SportsMOT detector trained on train+val).

## Installation

```bash
pip install -r requirements.txt
```

ASTIM only needs NumPy, SciPy and PyTorch (a CPU is enough), and was tested with Python 3.12.

Quick check without any dataset (synthetic tracks with identity swaps and fragments):

```bash
bash tests/run_demo.sh
```

It ends with `ASTIM done: 720 frames | swap events 70, swaps 13 | tracks 47, relinked 13`.

## Using ASTIM on your tracker

```bash
python -m astim.run --tracks TRACKS_DIR --dets DETS_DIR --feats FEATS_DIR --out OUT_DIR
```

One file per sequence, with the same base name in every folder:

| Folder | File | Content |
|---|---|---|
| `--tracks` | `<seq>.txt` | tracker output in MOT format: `frame,id,x,y,w,h,...` |
| `--dets` | `<seq>.txt` | detections used by the tracker: `frame,x1,y1,x2,y2,score` |
| `--feats` | `<seq>.npy` | ReID features, one row per detection row (`N x 2048`); zero rows are allowed |
| `--out` | `<seq>.txt` | corrected tracks in MOT format (boxes unchanged, identities corrected) |

Track boxes are matched to detections by IoU >= 0.5 to look up their features.
In the paper, the detections and ReID features released by [DiffMOT](https://github.com/Kroery/DiffMOT) are used.

Useful options:

* `--stages adapt,swap,memlink` (default). For ablations, e.g. `--stages memlink` or `--stages swap,memlink`
  (without `adapt` the swap test uses the original features).
* `--adapted-dir DIR` saves the adapted features `g`; `--swap-dir DIR` saves the tracks after the swap test.
* `--threads 4` torch threads for the adaptation (paper setting). ASTIM is deterministic for a fixed number of threads.

Hyper-parameters (paper setting, used for all trackers and datasets):

| Stage | Parameter | Value | Option |
|---|---|---|---|
| Adaptation | output dimension, temperature, steps, batch | 256, 0.1, 300, 256 segments | `astim/adapt.py` |
| Adaptation / swap test | box-jump threshold `J_t` | 0.2 | `--jump` |
| Swap test | motion weight `beta`, threshold `delta` | 0.15, 0.1 | `--beta`, `--delta` |
| Swap test | window, features per side | 30 frames, 10 | `astim/swap.py` |
| MemLink | threshold, max gap, wait | 0.45, 240 frames, 5 frames | `--memlink '{"thr":0.45}'` |
| MemLink | gate `v * gap + d0`, memory stride, `tau_m` | 0.05, 0.5, 5 frames, 0.05 | `--memlink '{"v":0.05}'` |

## Repository structure

```
astim/
  adapt.py     per-video feature adaptation
  swap.py      pairwise swap test
  memlink.py   identity-memory relinking
  common.py    file I/O, boxes, IoU, box-to-detection matching
  run.py       command line, runs the three stages on every sequence
tests/         synthetic demo
```

## Acknowledgements

The paper's experiments use code, detections and models released by DiffMOT, Hybrid-SORT, OC-SORT,
ByteTrack, Deep-OC-SORT, FastReID and TrackEval.

## License

MIT (see `LICENSE`).
