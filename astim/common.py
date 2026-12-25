"""Helpers shared by the three stages: reading files, boxes, IoU, and matching boxes to detections.

Every stage reads the same three inputs for each sequence:
  tracks : tracker output in MOT format   frame,id,x,y,w,h,...       (one .txt per sequence)
  dets   : detections                     frame,x1,y1,x2,y2,score    (one .txt per sequence)
  feats  : ReID features, one row per detection row, same order     (one .npy per sequence)
"""
import os
import numpy as np


# ---------------------------------------------------------------- files

def list_sequences(track_dir):
    return sorted(f[:-4] for f in os.listdir(track_dir) if f.endswith('.txt'))


def load_tracks(path):
    return np.loadtxt(path, delimiter=',', ndmin=2)


def load_dets(path):
    return np.loadtxt(path, delimiter=',', ndmin=2)


def load_feats(path):
    return np.load(path).astype(np.float32)


def g_round(R):
    """Round every value as np.savetxt(fmt='%g') does.

    The stages are chained in memory. Rounding here makes the result exactly the same
    as writing the tracks to a text file after each stage and reading them back.
    """
    return np.vectorize(lambda v: float('%g' % v))(R)


# ---------------------------------------------------------------- boxes

def track_boxes(R):
    """Frame, track id and box (x1, y1, x2, y2) of every row of a MOT-format array."""
    frames = R[:, 0].astype(int)
    track_ids = R[:, 1].astype(int)
    boxes = R[:, 2:6].copy()
    boxes[:, 2:] += boxes[:, :2]  # (x, y, w, h) -> (x1, y1, x2, y2)
    return frames, track_ids, boxes


def centers_and_heights(boxes):
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 1)  # at least 1 pixel, so we can divide by it
    return centers, heights


def jump_score(centers, heights, rows):
    """J_t in Eq. (2) for one track. `rows` must be sorted by frame. J of the first row is 0."""
    prev, curr = rows[:-1], rows[1:]
    move = np.linalg.norm(centers[curr] - centers[prev], axis=1) / heights[prev]  # center shift / box height
    scale = np.abs(np.log(heights[curr] / heights[prev]))                       # change of box size
    return np.r_[0, move + scale]


def iou(a, b):
    """IoU between every box in a (N, 4) and every box in b (M, 4), as an N x M matrix."""
    inter_w = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    inter_h = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = inter_w * inter_h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def occlusion_and_match(frames, boxes, D):
    """For every track box, return
      occlusion : its largest IoU with another box in the same frame
      det_index : the detection it comes from (best IoU, if >= 0.5), or -1
    """
    occlusion = np.zeros(len(frames))
    det_index = -np.ones(len(frames), int)
    for f in np.unique(frames):
        rows = np.where(frames == f)[0]
        if len(rows) > 1:
            overlap = iou(boxes[rows], boxes[rows])
            np.fill_diagonal(overlap, 0)  # ignore the IoU of a box with itself
            occlusion[rows] = overlap.max(1)
        dets = np.where(D[:, 0] == f)[0]
        if len(dets):
            overlap = iou(boxes[rows], D[dets, 1:5])
            best = overlap.argmax(1)
            ok = overlap[np.arange(len(rows)), best] >= 0.5
            det_index[rows[ok]] = dets[best[ok]]
    return occlusion, det_index


def match_detections(frames, boxes, D):
    """Same detection matching as occlusion_and_match, without computing the occlusion."""
    dets_of_frame = {}
    for i, f in enumerate(D[:, 0].astype(int)):
        dets_of_frame.setdefault(f, []).append(i)
    det_index = -np.ones(len(frames), int)
    for f in np.unique(frames):
        if not dets_of_frame.get(f):
            continue
        rows = np.where(frames == f)[0]
        dets = np.array(dets_of_frame[f])
        overlap = iou(boxes[rows], D[dets, 1:5])
        best = overlap.argmax(1)
        ok = overlap[np.arange(len(rows)), best] >= 0.5
        det_index[rows[ok]] = dets[best[ok]]
    return det_index
