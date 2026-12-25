"""Stage 2: pairwise swap test (Sec. 3.2 of the paper).

When two people cross, the tracker may exchange their identities. We look for such crossings
(candidate events) and, for each one, test two hypotheses for the pair of tracks (i, j):
  H0: keep the identities          H1: swap the identities after the event
We swap if
  S_app + beta * S_mot > delta,
  S_app = (p_i.q_j + p_j.q_i) - (p_i.q_i + p_j.q_j)      appearance (Eq. 5)
  S_mot = (e_ii + e_jj) - (e_ij + e_ji)                  motion (Eq. 6, 7)
where p / q are the mean features of a track just before / after the event, and e_kl is the
error of predicting the first box of track l after the event from the motion of track k before it.
"""
import bisect
import numpy as np

from .common import iou, track_boxes, centers_and_heights, jump_score, occlusion_and_match


DEFAULTS = dict(jump=0.2, beta=0.15, delta=0.1, min_obs=10, min_occ=0.1, ctx=60, win=30, nf=10)


def find_events(rows, rows_in_frame, frames, track_ids, boxes, J, occlusion, jump, min_occ, min_obs, ctx):
    """Candidate events, as {(track a, track b): [frames]}.

    An event is a frame f where the box of track t
      - jumps (J > jump),
      - overlaps another box at f or at its previous observation (occlusion >= min_occ), and
      - another track p has a box at f or f-1 that overlaps the previous box of t (IoU > 0.1).
    Both tracks need >= min_obs observations within ctx frames before and after f.
    Events of the same pair within 5 frames are merged into one.
    """
    events = {}
    for t, r in rows.items():
        for k in range(min_obs, len(r) - min_obs + 1):
            x, x_prev = r[k], r[k - 1]
            f = frames[x]
            if J[x] <= jump or max(occlusion[x], occlusion[x_prev]) < min_occ:
                continue

            # tracks whose box (at f or f-1) overlaps the previous box of t
            nearby = np.concatenate([rows_in_frame.get(f, []), rows_in_frame.get(f - 1, [])]).astype(int)
            overlap = iou(boxes[[x_prev]], boxes[nearby])[0]
            for p in set(track_ids[nearby[overlap > 0.1]]) - {t}:
                fp = frames[rows[p]]
                n_before = ((fp < f) & (fp >= f - ctx)).sum()
                n_after = ((fp >= f) & (fp <= f + ctx)).sum()
                if n_before < min_obs or n_after < min_obs:
                    continue
                pair_frames = events.setdefault((min(t, p), max(t, p)), [])
                if not any(abs(f - g) <= 5 for g in pair_frames):
                    pair_frames.append(f)
    return events


def relabel_after_swaps(track_ids, frames, rows, accepted):
    """Apply the accepted swaps and return the new identity of every row.

    Each swap at frame f cuts both tracks into a piece before f and a piece from f on.
    We link the pieces: normally piece k of a track continues with piece k + 1 of the same track,
    but at a swap the piece before f continues with the piece after f of the *other* track.
    Following these links from the first piece of each track gives the corrected identities.
    """
    cuts = {t: [] for t in rows}  # swap frames of each track, sorted
    for f, a, b in accepted:
        cuts[a].append(f)
        cuts[b].append(f)
    for t in cuts:
        cuts[t].sort()

    # piece (t, k) is the k-th piece of track t; next_piece links it to the piece that follows
    next_piece = {(t, k): (t, k + 1) for t in rows for k in range(len(cuts[t]))}
    for f, a, b in accepted:
        ka, kb = cuts[a].index(f), cuts[b].index(f)
        next_piece[(a, ka)] = (b, kb + 1)
        next_piece[(b, kb)] = (a, ka + 1)

    label = {}
    for t in rows:
        piece = (t, 0)
        while piece is not None and piece not in label:
            label[piece] = t
            piece = next_piece.get(piece)

    new_ids = track_ids.copy()
    for t, r in rows.items():
        for x in r:
            k = bisect.bisect_right(cuts[t], frames[x])  # rows at the swap frame belong to the next piece
            new_ids[x] = label[(t, k)]
    return new_ids


def swap_sequence(R, D, F, jump=0.2, beta=0.15, delta=0.1, min_obs=10, min_occ=0.1, ctx=60, win=30, nf=10):
    """Return the corrected identity of every row of R and some statistics.

    R: tracker output (MOT format), D: detections, F: features of D (adapted g, or original f).
    """
    F = F.astype(np.float32).copy()
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)
    frames, track_ids, boxes = track_boxes(R)
    centers, heights = centers_and_heights(boxes)
    occlusion, det_index = occlusion_and_match(frames, boxes, D)
    rows_in_frame = {f: np.where(frames == f)[0] for f in np.unique(frames)}
    rows = {t: (lambda r: r[np.argsort(frames[r])])(np.where(track_ids == t)[0]) for t in np.unique(track_ids)}

    J = np.zeros(len(R))
    for t, r in rows.items():
        J[r] = jump_score(centers, heights, r)

    events = find_events(rows, rows_in_frame, frames, track_ids, boxes, J, occlusion, jump, min_occ, min_obs, ctx)

    def mean_feature(t, f, before):
        """p (before=True) or q (before=False) of track t at event f: the normalized mean feature of
        the nf observations nearest to f within win frames, preferring unoccluded ones (IoU < 0.3)."""
        r = rows[t]
        if before:
            near = r[(frames[r] < f) & (frames[r] >= f - win)]
        else:
            near = r[(frames[r] >= f) & (frames[r] < f + win)]
        with_feat = [x for x in near if det_index[x] >= 0 and F[det_index[x]].any()]
        chosen = [x for x in with_feat if occlusion[x] < 0.3] or with_feat
        chosen = chosen[-nf:] if before else chosen[:nf]
        if not chosen:
            return None
        v = F[det_index[chosen]].mean(0)
        return v / max(np.linalg.norm(v), 1e-6)

    def prediction_error(ta, tb, f):
        """e_ab: predict the first box of track tb after f from the last 5 boxes of track ta before f
        (constant velocity), and return the center error divided by the height of ta's last box."""
        ra, rb = rows[ta], rows[tb]
        before = ra[frames[ra] < f][-5:]
        after = rb[frames[rb] >= f][:1]
        if len(before) < 2 or len(after) == 0:
            return None
        last, first_after = before[-1], after[0]
        velocity = (centers[last] - centers[before[0]]) / max(frames[last] - frames[before[0]], 1)
        predicted = centers[last] + velocity * (frames[first_after] - frames[last])
        return float(np.linalg.norm(predicted - centers[first_after]) / heights[last])

    # test every event
    swaps, n_tested = [], 0
    for (a, b), event_frames in events.items():
        for f in event_frames:
            pa, pb = mean_feature(a, f, True), mean_feature(b, f, True)
            qa, qb = mean_feature(a, f, False), mean_feature(b, f, False)
            e = [prediction_error(a, a, f), prediction_error(b, b, f),
                 prediction_error(a, b, f), prediction_error(b, a, f)]
            if any(v is None for v in (pa, pb, qa, qb)) or None in e:
                continue
            n_tested += 1
            s_app = (pa @ qb + pb @ qa) - (pa @ qa + pb @ qb)
            s_mot = (e[0] + e[1]) - (e[2] + e[3])
            score = float(s_app + beta * s_mot)  # Lambda of Eq. (8)
            if score > delta:
                swaps.append((f, a, b, score))

    # resolve conflicts: a track is swapped at most once per frame, largest score first
    used, accepted = set(), []
    for f, a, b, score in sorted(swaps, key=lambda s: -s[3]):
        if (a, f) in used or (b, f) in used:
            continue
        used |= {(a, f), (b, f)}
        accepted.append((f, a, b))

    new_ids = relabel_after_swaps(track_ids, frames, rows, accepted)
    stats = dict(events=n_tested, swaps=len(accepted), matched=int((det_index >= 0).sum()), boxes=len(R))
    return new_ids, stats
