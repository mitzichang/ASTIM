"""Stage 3: MemLink, identity-memory relinking (Sec. 3.3 of the paper).

When a person reappears after an occlusion, the tracker often starts a new track X.
MemLink scans the video once and tries to link X back to an earlier identity A:
  - X is described by x, the normalized mean of its first k features (within hw frames),
    computed `wait` frames after X starts;
  - A is a candidate if it ended at most `age` frames before X started and passes the
    space-time gate of Eq. (9):  ||c_X - c_A|| / h_A <= v * gap + d0;
  - the score is a soft maximum over the memory M_A (all tracks already linked to A,
    one feature every `stride` frames), Eq. (10):  s = tau * log(mean_m exp(m . x / tau));
  - new tracks and candidates are matched by the Hungarian algorithm, and X is relinked
    to A if s(X, A) >= thr.
MemLink uses the ORIGINAL ReID features f, not the adapted features g.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import track_boxes, match_detections


DEFAULTS = dict(thr=0.45, age=240, wait=5, k=5, hw=30, v=0.05, d0=0.5, stride=5, tau=0.05)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-6)


def soft_max_score(memory, x, tau):
    """s(X, A) of Eq. (10): tau * log(mean exp(m . x / tau)), computed in a numerically stable way."""
    sims = memory @ x
    top = sims.max() / tau
    return float(tau * (top + np.log(np.exp(sims / tau - top).mean())))


def memlink_sequence(R, D, F, thr=0.45, age=240, wait=5, k=5, hw=30, v=0.05, d0=0.5, stride=5, tau=0.05):
    """Return the relinked identity of every row of R (same order as R) and some statistics."""
    # unit-length features; rows without a feature stay zero
    F = F.astype(np.float32)
    norm = np.linalg.norm(F, axis=1, keepdims=True)
    F = np.where(norm > 1e-6, F / np.maximum(norm, 1e-6), 0)

    frames, track_ids, boxes = track_boxes(R)
    det_index = match_detections(frames, boxes, D)

    # rows of every track, sorted by frame, and the first / last frame and box of each track
    track_rows = {}
    for i in np.argsort(frames, kind='stable'):
        track_rows.setdefault(track_ids[i], []).append(i)
    first = {t: frames[r[0]] for t, r in track_rows.items()}
    last = {t: frames[r[-1]] for t, r in track_rows.items()}
    first_box = {t: boxes[r[0]] for t, r in track_rows.items()}
    last_box = {t: boxes[r[-1]] for t, r in track_rows.items()}

    def with_feature(rows):
        return [r for r in rows if det_index[r] >= 0 and F[det_index[r]].any()]

    order = sorted(track_rows, key=lambda t: first[t])  # tracks in the order they start
    # the (up to) k first observations with a feature, within hw frames of the start of each track
    head_rows = {t: with_feature([r for r in rows if frames[r] - first[t] < hw])[:k] for t, rows in track_rows.items()}

    def describe(X, t):
        """x of the new track X, using its head observations up to frame t."""
        rows = [r for r in head_rows[X] if frames[r] <= t]
        return unit(np.mean([F[det_index[r]] for r in rows], 0)) if rows else None

    # identities: every track starts as its own identity; root[t] is the identity track t belongs to,
    # and linked[root] lists all tracks of that identity
    root = {t: t for t in order}
    linked = {t: [t] for t in order}

    def memory(A, t):
        """M_A: features of all tracks linked to A before frame t, one every `stride` frames."""
        rows = sorted((r for seg in linked[root[A]] for r in with_feature(track_rows[seg]) if frames[r] < t),
                      key=lambda r: frames[r])[::stride]
        return np.stack([F[det_index[r]] for r in rows]) if rows else None

    def score(A, X, x, M):
        """s(X, A), or None if A is not a candidate for X."""
        gap = first[X] - last[A]
        if x is None or not (1 <= gap <= age) or M is None:
            return None
        if v > 0:  # space-time gate, Eq. (9)
            c_a = (last_box[A][:2] + last_box[A][2:]) / 2
            c_x = (first_box[X][:2] + first_box[X][2:]) / 2
            h_a = max(last_box[A][3] - last_box[A][1], 1)
            if np.linalg.norm(c_x - c_a) / h_a > v * gap + d0:
                return None
        return soft_max_score(M, x, tau)

    # scan the video: a new track X is decided `wait` frames after it starts
    decide_at = {X: first[X] + wait for X in order}
    pending = set(order)  # new tracks that are not decided yet
    taken = set()         # identities that already have a successor
    predecessor = {}
    for t in sorted(set(decide_at.values())):
        due = [X for X in order if decide_at[X] == t]
        new_tracks = [X for X in order if X in pending and first[X] <= t]
        candidates = [A for A in order if A not in taken and last[A] < t]
        if not new_tracks or not candidates:
            pending -= set(due)
            continue

        # scores of all (candidate, new track) pairs; 0 if below the threshold
        memories = {A: memory(A, t) for A in candidates if last[A] >= t - wait - age}
        S = np.zeros((len(candidates), len(new_tracks)))
        for j, X in enumerate(new_tracks):
            x = describe(X, t)
            for i, A in enumerate(candidates):
                s = score(A, X, x, memories.get(A))
                if s is not None and s >= thr:
                    S[i, j] = s

        # one-to-one matching; only the tracks that are due now are relinked
        for i, j in zip(*linear_sum_assignment(-S)):
            X, A = new_tracks[j], candidates[i]
            if S[i, j] >= thr and X in due:
                predecessor[X] = A
                taken.add(A)
                root[X] = root[A]
                linked[root[A]].append(X)
        pending -= set(due)

    # every track takes the identity of the first track of its chain
    label = {}
    for X in order:
        label[X] = label[predecessor[X]] if X in predecessor else X
    new_ids = np.array([label[i] for i in track_ids])
    return new_ids, dict(tracks=len(track_rows), relinked=len(predecessor))


def write_memlink(path, R, new_ids):
    """Write the relinked tracks in MOT format, sorted by frame."""
    frames = R[:, 0].astype(int)
    with open(path, 'w') as fw:
        for i in np.argsort(frames, kind='stable'):
            r = R[i]
            fw.write(f'{frames[i]},{new_ids[i]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},1,-1,-1,-1\n')
