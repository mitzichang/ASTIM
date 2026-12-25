# Synthetic sequences with crossings, identity swaps and fragments (no dataset needed).
# Usage: python tests/make_synthetic.py /tmp/astim_demo  ->  tracks/, dets/, feats/
import os, sys, numpy as np
root = sys.argv[1]; rng = np.random.default_rng(1)
for d in ['tracks', 'dets', 'feats']: os.makedirs(f'{root}/{d}', exist_ok=True)
for s in range(3):
    seq = f'syn{s:02d}'; T = 240; P = 9
    pos = rng.uniform([100, 250], [1100, 450], (P, 2)); vel = rng.normal(0, 3, (P, 2)); hgt = rng.uniform(140, 200, P)
    grp = rng.normal(0, 1, (3, 2048)); mu = np.array([grp[p % 3] * 1.0 + rng.normal(0, 0.8, 2048) for p in range(P)])
    traj = np.zeros((T, P, 2))
    for t in range(T):
        vel += rng.normal(0, 0.6, (P, 2)); vel = np.clip(vel, -6, 6); pos += vel
        for k in range(2):
            lo, hi = (60, 1220) if k == 0 else (200, 520)
            m = (pos[:, k] < lo) | (pos[:, k] > hi); vel[m, k] *= -1; pos[:, k] = np.clip(pos[:, k], lo, hi)
        traj[t] = pos
    # visibility: each person has one occlusion gap
    vis = np.ones((T, P), bool)
    for p in range(P):
        if rng.random() < 0.7: a = rng.integers(30, T - 60); vis[a:a + rng.integers(10, 50), p] = False
    D, Fe, R = [], [], []
    gid_to_tid = {p: p + 1 for p in range(P)}; nxt = P + 1; was_vis = vis[0].copy()
    for t in range(T):
        f = t + 1; boxes = {}
        for p in range(P):
            if not vis[t, p]: continue
            h = hgt[p] * (1 + 0.03 * np.sin(t / 7 + p)); w = 0.4 * h
            cx, cy = traj[t, p] + rng.normal(0, 1.5, 2)
            b = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]); boxes[p] = b
            sc = 0.9 if rng.random() > 0.08 else 0.5
            D.append([f, *np.round(b, 4), sc]); Fe.append((mu[p] + rng.normal(0, 1.6, 2048)) if sc > 0.6 else np.zeros(2048))
        # fragmentation: reappearing person gets a new id
        for p in range(P):
            if vis[t, p] and not was_vis[p]: gid_to_tid[p] = nxt; nxt += 1
        was_vis = vis[t].copy()
        # identity swaps between overlapping people
        ps = list(boxes)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                a, b = boxes[ps[i]], boxes[ps[j]]
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
                iou = I / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I)
                if iou > 0.25 and rng.random() < 0.15:
                    gid_to_tid[ps[i]], gid_to_tid[ps[j]] = gid_to_tid[ps[j]], gid_to_tid[ps[i]]
        for p, b in boxes.items():
            R.append([f, gid_to_tid[p], round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2), 1, -1, -1, -1])
    np.savetxt(f'{root}/dets/{seq}.txt', np.array(D), fmt='%d,%.4f,%.4f,%.4f,%.4f,%.6f')
    np.save(f'{root}/feats/{seq}.npy', np.array(Fe, np.float16))
    with open(f'{root}/tracks/{seq}.txt', 'w') as fw:
        for r in R: fw.write(f'{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},1,-1,-1,-1\n')
    print(seq, 'dets', len(D), 'rows', len(R), 'ids', nxt - 1)
