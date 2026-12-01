"""b02: put the blueprint (Revit 'existing' model, b01 meshes) into the LiDAR building frame of one storey.

Usage: BH_FLOOR=2 BH_BP_Z=7.32 python b02_align.py <blueprint_mesh.npz>
- section: wall-type layers cut by horizontal planes 0.4 / 1.0 / 1.6 m above the blueprint floor -> 2D segments
- search: rotation 0-360 deg (0.5 deg) x translation (FFT correlation of the LiDAR wall raster with the
  blurred blueprint section raster, 10 cm), best peak -> trimmed point-to-segment ICP (rigid 2D, optional scale)
- z: blueprint floor level -> LiDAR floor_z (walls_ref.npz)
Out: compare/f<k>/blueprint_align.json (R, t, s, z shift, residuals), blueprint_section.npz (segments, building frame)
"""
import os, sys, json, time
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log

FI = int(os.environ.get('BH_FLOOR', 2)); BZ = float(os.environ.get('BH_BP_Z', 7.32))
WALL_LAYERS = os.environ.get('BH_BP_LAYERS', 'A-WALL,I-WALL,A-GLAZ-CURT,A-GLAZ-CWMG,S-COLS').split(',')
D = W('compare', f'f{FI}'); bp = np.load(sys.argv[1])
ref = np.load(os.path.join(D, 'walls_ref.npz')); fz = float(ref['floor_z']); R = ref['xyz']

def section(V, F, h):
    """segments where the triangles cross the plane z = h"""
    T = V[F]; z = T[:, :, 2] - h
    s = np.sign(z); s[s == 0] = 1e-9
    cross = ~((s > 0).all(1) | (s < 0).all(1)); T, z = T[cross], z[cross]
    segs = []
    for (a, b) in ((0, 1), (1, 2), (2, 0)):
        za, zb = z[:, a], z[:, b]; m = (za * zb) < 0
        t = np.where(m, za / np.where(m, za - zb, 1), np.nan)
        segs.append(T[:, a, :2] + t[:, None] * (T[:, b, :2] - T[:, a, :2]))
    P = np.stack(segs, 1)                                          # (n,3 edges,2) nan where no crossing
    ok = ~np.isnan(P[..., 0]); out = []
    for i in np.nonzero(ok.sum(1) >= 2)[0]:
        q = P[i][ok[i]]; out.append(q[:2])
    return np.array(out).reshape(-1, 2, 2)

S, L = [], []
for li, lay in enumerate(WALL_LAYERS):
    if lay + '__v' not in bp.files: continue
    V, F = bp[lay + '__v'].astype(np.float64), bp[lay + '__f']
    for h in (0.4, 1.0, 1.6):
        s = section(V, F, BZ + h); S.append(s); L += [li] * len(s)
S = np.concatenate(S); L = np.array(L); log('blueprint section segments', len(S))

def sample(segs, step=0.05):
    n = np.maximum(1, (np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) / step).astype(int))
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n]); i = np.repeat(np.arange(len(segs)), n + 1)
    return segs[i, 0] + t[:, None] * (segs[i, 1] - segs[i, 0])
BPpts = sample(S)
Q = R[:, :2][np.unique(np.floor(R[:, :2] / 0.05).astype(np.int64), axis=0, return_index=True)[1]]   # LiDAR walls, 5 cm plan grid
log('LiDAR wall plan points', len(Q))

# ---- coarse search
RES = 0.10
def raster(p, lo, shape):
    q = np.floor((p - lo) / RES).astype(int); k = (q >= 0).all(1) & (q[:, 0] < shape[1]) & (q[:, 1] < shape[0])
    img = np.zeros(shape, np.float32); np.add.at(img, (q[k, 1], q[k, 0]), 1); return img
qc = Q.mean(0); Qc = Q - qc; ext = np.abs(BPpts - BPpts.mean(0)).max() + np.abs(Qc).max() + 5
N = int(2 * ext / RES); N += N % 2; lo = np.array([-ext, -ext])
A = (raster(Qc, lo, (N, N)) > 0).astype(np.float32); FA = np.fft.rfft2(A)
bc = BPpts.mean(0); best = (-1,)
t0 = time.time()
for deg in np.arange(0, 360, 0.5):
    th = np.radians(deg); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    B = raster((BPpts - bc) @ Rm.T, lo, (N, N)) > 0
    B = ndimage.binary_dilation(B, iterations=1).astype(np.float32)
    C = np.fft.irfft2(FA * np.conj(np.fft.rfft2(B)), s=(N, N))
    k = np.unravel_index(np.argmax(C), C.shape)
    if C[k] > best[0]: best = (C[k], deg, k)
sc, deg, (ky, kx) = best
sy = ky if ky < N // 2 else ky - N; sx = kx if kx < N // 2 else kx - N
th = np.radians(deg); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
t = qc - np.array([sx, sy]) * RES - bc @ Rm.T
log(f'coarse: {deg:.1f} deg, shift {t.round(2)}, score {sc:.0f} ({time.time() - t0:.0f} s)')

# ---- ICP: LiDAR wall points -> blueprint section points (dense 1 cm), rigid (+ scale check)
BPd = sample(S, 0.01)
def icp(Rm, t, s, scale, iters=60):
    for it in range(iters):
        X = s * BPd @ Rm.T + t; tree = cKDTree(X)
        d, j = tree.query(Q, distance_upper_bound=1.0 if it < 20 else 0.3)
        k = np.isfinite(d); thr = np.percentile(d[k], 80); k &= d <= thr
        P, Y = BPd[j[k]], Q[k]                                       # model point (bp frame) -> target
        mp, my = P.mean(0), Y.mean(0); H = (P - mp).T @ (Y - my); U, Sg, Vt = np.linalg.svd(H)
        Rn = Vt.T @ U.T
        if np.linalg.det(Rn) < 0: Vt[-1] *= -1; Rn = Vt.T @ U.T
        if scale: s = Sg.sum() / ((P - mp) ** 2).sum()
        Rm, t = Rn, my - s * mp @ Rn.T
    X = s * BPd @ Rm.T + t; d, _ = cKDTree(X).query(Q)
    return Rm, t, s, d
Rm, t, s, d = icp(Rm, t, 1.0, False)
Rs, ts, ss, ds = icp(Rm, t, 1.0, True, 30)
ang = np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))
res = dict(floor=FI, bp_floor_z=BZ, lidar_floor_z=fz, z_shift=fz - BZ, rot_deg=float(ang), R=Rm.tolist(), t=t.tolist(), scale=1.0,
           free_scale=float(ss), free_scale_rot_deg=float(np.degrees(np.arctan2(Rs[1, 0], Rs[0, 0]))),
           lidar_wall_points=int(len(Q)),
           dist_median_cm=float(np.median(d) * 100), within_5cm=float((d < 0.05).mean()), within_10cm=float((d < 0.10).mean()),
           within_25cm=float((d < 0.25).mean()), free_scale_median_cm=float(np.median(ds) * 100), layers=WALL_LAYERS)
log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ('R',)}))
json.dump(res, open(os.path.join(D, 'blueprint_align.json'), 'w'), indent=1)
Sb = S @ Rm.T + t
np.savez_compressed(os.path.join(D, 'blueprint_section.npz'), segs=Sb.astype(np.float32), layer=L, layers=np.array(WALL_LAYERS), lidar_d=d.astype(np.float32), lidar_xy=Q.astype(np.float32))
