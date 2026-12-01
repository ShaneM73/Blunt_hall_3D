"""b03: piecewise check of the LiDAR storey against the blueprint section.
The LiDAR wall plan is cut into W x W m windows (stride W/2); each window is matched on its own to the whole blueprint
section (rotation 0-360 deg in 1 deg steps + FFT translation on a 10 cm grid, GPU), then refined by trimmed rigid ICP.
If every window fits well but with different transforms, the LiDAR map is locally right and globally bent.
Usage: BH_FLOOR=2 BH_BP_WIN=30 python b03_local_fit.py
Out: compare/f<k>/blueprint_local.json, work/blueprint/west_T.json (consensus transform of the good windows)"""
import os, sys, json, time
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log
FI = int(os.environ.get('BH_FLOOR', 2)); WIN = float(os.environ.get('BH_BP_WIN', 30)); RES = 0.10
D = W('compare', f'f{FI}')
s = np.load(os.path.join(D, 'blueprint_section.npz')); j = json.load(open(os.path.join(D, 'blueprint_align.json')))
S = (s['segs'] - np.array(j['t'])) @ np.array(j['R'])                      # back to the blueprint's own frame
def sample(segs, step):
    n = np.maximum(1, (np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) / step).astype(int))
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n]); i = np.repeat(np.arange(len(segs)), n + 1)
    return segs[i, 0] + t[:, None] * (segs[i, 1] - segs[i, 0])
BP = sample(S, 0.05); BPd = sample(S, 0.01); tbp = cKDTree(BPd)
R = np.load(os.path.join(D, 'walls_ref.npz'))['xyz'][:, :2]
Q = R[np.unique(np.floor(R / 0.05).astype(np.int64), axis=0, return_index=True)[1]]
dev = 'cuda'
lo = BP.min(0) - WIN; hi = BP.max(0) + WIN; NX, NY = ((hi - lo) / RES).astype(int) + 1
img = torch.zeros((NY, NX), device=dev); q = ((BP - lo) / RES).astype(int); img[q[:, 1], q[:, 0]] = 1
img = torch.nn.functional.max_pool2d(img[None, None], 3, 1, 1)[0, 0]           # 1-cell tolerance
FB = torch.fft.rfft2(img)
def icp(P, Rm, t, iters=40):
    for it in range(iters):
        X = P @ Rm.T + t; d, k = tbp.query(X, distance_upper_bound=1.0 if it < 15 else 0.3)
        ok = np.isfinite(d)
        if ok.sum() < 20: break
        thr = np.percentile(d[ok], 80); ok &= d <= thr; A, B = P[ok], BPd[k[ok]]
        ma, mb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb)); Rn = Vt.T @ U.T
        if np.linalg.det(Rn) < 0: Vt[-1] *= -1; Rn = Vt.T @ U.T
        Rm, t = Rn, mb - ma @ Rn.T
    d, _ = tbp.query(P @ Rm.T + t); return Rm, t, d
res = []; qlo, qhi = Q.min(0), Q.max(0)
for cx in np.arange(qlo[0], qhi[0] + 1e-6, WIN / 2):
    for cy in np.arange(qlo[1], qhi[1] + 1e-6, WIN / 2):
        sel = (np.abs(Q[:, 0] - cx) < WIN / 2) & (np.abs(Q[:, 1] - cy) < WIN / 2)
        if sel.sum() < 2000: continue
        P = Q[sel]; c = P.mean(0); best = (-1,)
        for deg in range(360):
            th = np.radians(deg); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            X = (P - c) @ Rm.T; k = np.floor((X + WIN) / RES).astype(int)
            win = torch.zeros((NY, NX), device=dev); win[k[:, 1], k[:, 0]] = 1
            C = torch.fft.irfft2(FB * torch.conj(torch.fft.rfft2(win)), s=(NY, NX))
            v, i = C.flatten().max(0); v = float(v)
            if v > best[0]: best = (v, deg, int(i))
        v, deg, i = best; iy, ix = divmod(i, NX)
        th = np.radians(deg); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t = lo + np.array([ix, iy]) * RES - (-WIN) - c @ Rm.T            # x_bp = R (p - c) + shift  ->  R p + t
        Rm, t, d = icp(P, Rm, t)
        r = dict(center=[float(cx), float(cy)], n=int(sel.sum()), rot_deg=float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))),
                 R=Rm.tolist(), t=t.tolist(), within_10cm=float((d < 0.10).mean()), within_25cm=float((d < 0.25).mean()),
                 median_cm=float(np.median(d) * 100), center_bp=(np.array([cx, cy]) @ Rm.T + t).tolist())
        log(f"win ({cx:6.1f},{cy:6.1f}) n={r['n']:6d} rot {r['rot_deg']:7.1f} -> bp ({r['center_bp'][0]:6.1f},{r['center_bp'][1]:6.1f})  <10cm {r['within_10cm']:.2f} <25cm {r['within_25cm']:.2f} med {r['median_cm']:.0f} cm")
        res.append(r)
json.dump(dict(win=WIN, windows=res), open(os.path.join(D, 'blueprint_local.json'), 'w'), indent=1)
# consensus of the windows that fit well (>= 60 % within 10 cm): the start for b04
good = [w for w in res if w['within_10cm'] > 0.6]
if good:
    Rc = np.mean([w['R'] for w in good], 0); U, _, Vt = np.linalg.svd(Rc); Rc = U @ Vt; tc = np.mean([w['t'] for w in good], 0)
    from common import REPO
    os.makedirs(os.path.join(REPO, 'work', 'blueprint'), exist_ok=True)
    json.dump(dict(R=Rc.tolist(), t=tc.tolist(), windows=len(good)), open(os.path.join(REPO, 'work', 'blueprint', 'west_T.json'), 'w'))
    log(f'{len(good)} windows agree: rot {np.degrees(np.arctan2(Rc[1, 0], Rc[0, 0])):.2f} deg, t {tc.round(2)}')
