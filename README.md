# ASTIMTrack: Self-Adaptive Swap Testing and Identity Memory for Multi-Object Tracking

**ASTIM** is a label-free module that corrects identity errors in the output of any multi-object tracker.
It only needs the tracker's output boxes, the detections and their ReID features, and it runs on a CPU.
**ASTIMTrack** applies ASTIM to Hybrid-SORT-ReID.

ASTIM has three stages:

1. **Per-video feature adaptation.** Learns a linear projection `g = Wf / ||Wf||` of the frozen ReID
   features for each video, with InfoNCE on segments of the tracker's own tracks (no identity labels).
2. **Pairwise swap test.** At each crossing of two tracks, compares "identities kept" with "identities swapped"
   using adapted appearance and constant-velocity motion, and swaps the identities back if needed.
3. **MemLink.** Relinks new tracks to earlier identities using an identity memory, a space-time gate
   and a soft maximum over the memory.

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

ASTIM itself only needs NumPy, SciPy and PyTorch (CPU is enough). Reproducing the paper also needs the
official code of the baseline trackers and TrackEval (see [Reproducing the paper](#reproducing-the-paper)).

Quick check without any dataset (synthetic tracks with identity swaps and fragments):

```bash
bash tests/run_demo.sh
```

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

Useful options:

* `--stages adapt,swap,memlink` (default). For ablations, e.g. `--stages memlink` or `--stages swap,memlink`
  (without `adapt` the swap test uses the original features).
* `--adapted-dir DIR` saves the adapted features `g`; `--swap-dir DIR` saves the tracks after the swap test.
* `--threads 4` torch threads for the adaptation (paper setting).

Hyper-parameters (paper setting, used for all trackers and datasets):

| Stage | Parameter | Value | Option |
|---|---|---|---|
| Adaptation | output dimension, temperature, steps, batch | 256, 0.1, 300, 256 segments | `astim/adapt.py` |
| Adaptation / swap test | box-jump threshold `J_t` | 0.2 | `--jump` |
| Swap test | motion weight `beta`, threshold `delta` | 0.15, 0.1 | `--beta`, `--delta` |
| Swap test | window, features per side | 30 frames, 10 | `astim/swap.py` |
| MemLink | threshold, max gap, wait | 0.45, 240 frames, 5 frames | `--memlink '{"thr":0.45}'` |
| MemLink | gate `v * gap + d0`, memory stride, `tau_m` | 0.05, 0.5, 5 frames, 0.05 | `--memlink '{"v":0.05}'` |

## Reproducing the paper

1. Get the datasets ([DanceTrack](https://github.com/DanceTrack/DanceTrack),
   [SportsMOT](https://github.com/MCG-NJU/SportsMOT)) and the third-party code:
   [DiffMOT](https://github.com/Kroery/DiffMOT) (also provides the YOLOX-X detections, ReID embeddings and motion models we use),
   [Hybrid-SORT](https://github.com/ymzis69/HybridSORT),
   [OC-SORT](https://github.com/noahcao/OC_SORT),
   [ByteTrack](https://github.com/ifzhang/ByteTrack),
   [Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT) (FastReID code and SBS-50 weights),
   [TrackEval](https://github.com/JonathonLuiten/TrackEval).
2. `cp configs/paths.example.sh configs/paths.sh` and fill in the paths.
3. Run the scripts in order:

| Script | What it does | Paper |
|---|---|---|
| `scripts/00_prepare_data.sh` | detections and ReID features | Sec. 4.1 |
| `scripts/01_trackers.sh` | baseline trackers on val, Hybrid-SORT-ReID on test | Table 1 baselines |
| `scripts/02_table1_plugin.sh` | ASTIM on 4 trackers x 2 datasets, evaluation | Table 1 |
| `scripts/03_test_submissions.sh` | ASTIMTrack zips for the test servers | Tables 2, 3 |
| `scripts/04_table4_ablation.sh` | ablation with Hybrid-SORT on DanceTrack val | Table 4 |
| `scripts/05_fig2_features.sh` | separation of `f` and `g` with ground-truth pairs | Fig. 2 |
| `scripts/06_runtime.sh` | runtime (pin to idle cores with `CORES=...`) | Sec. 4.4 |

Notes:

* On DanceTrack, Hybrid-SORT uses detections from its released YOLOX weights and its own ReID model for
  tracking; ASTIM uses SBS-50 features of those detections (the same ReID model as for the other trackers).
* ASTIM is deterministic for a fixed number of torch threads (`--threads`, default 4).
* The ground truth is only used for evaluation and for the analysis in Fig. 2.

## Repository structure

```
astim/            ASTIM (adapt.py, swap.py, memlink.py, run.py)
tools/data/      DiffMOT release conversion, Hybrid-SORT YOLOX detections, ReID feature extraction
tools/trackers/  wrappers that run the official ByteTrack, OC-SORT, DiffMOT and Hybrid-SORT code
tools/eval/      TrackEval wrapper (HOTA, CLEAR, Identity)
tools/analysis/  feature separation analysis and plot (Fig. 2)
scripts/         one script per table / figure
tests/           synthetic demo
```

## Acknowledgements

We use code, detections and models released by DiffMOT, Hybrid-SORT, OC-SORT, ByteTrack, Deep-OC-SORT,
FastReID and TrackEval. Please follow their licenses.

## License

MIT (see `LICENSE`).
