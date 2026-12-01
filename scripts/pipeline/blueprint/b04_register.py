"""b04: final blueprint <-> LiDAR registration and the blueprint 3D model in the LiDAR building frame.

Start: the rigid transform shared by the well-fitting b03 windows (work/blueprint/west_T.json: blueprint = R * lidar + t).
Refine: trimmed rigid ICP of all LiDAR wall points of the storey that lie within 0.5 m of a blueprint wall (the 2024
addition and other parts the 'existing' Revit model does not contain are left out by that gate); report the residuals
and a free-scale fit. z: the blueprint level of the storey goes to the LiDAR floor.
Out: work/blueprint/register.json, work/blueprint/revit_building.npz (all layers, building frame, metres),
     compare/f<k>/blueprint_walls.npz (wall layers crossing the storey; scored like every other method)
Usage: BH_FLOOR=2 BH_BP_Z=7.32 python b04_register.py"""
import os, sys, json
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log, REPO
FI = int(os.environ.get('BH_FLOOR', 2)); BZ = float(os.environ.get('BH_BP_Z', 7.32))
BPD = os.path.join(REPO, 'work', 'blueprint'); D = W('compare', f'f{FI}')
T0 = json.load(open(os.path.join(BPD, 'west_T.json'))); R0, t0 = np.array(T0['R']), np.array(T0['t'])
s = np.load(os.path.join(D, 'blueprint_section.npz')); j = json.load(open(os.path.join(D, 'blueprint_align.json')))
S = (s['segs'] - np.array(j['t'])) @ np.array(j['R'])                       # blueprint frame
def sample(segs, step):
    n = np.maximum(1, (np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) / step).astype(int))
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n]); i = np.repeat(np.arange(len(segs)), n + 1)
    return segs[i, 0] + t[:, None] * (segs[i, 1] - segs[i, 0])
BPd = sample(S, 0.01); tree = cKDTree(BPd)
ref = np.load(os.path.join(D, 'walls_ref.npz')); fz = float(ref['floor_z']); Q = ref['xyz'][:, :2]
Q = Q[np.unique(np.floor(Q / 0.03).astype(np.int64), axis=0, return_index=True)[1]]
def fit(A, B, scale=False):
    ma, mb = A.mean(0), B.mean(0); U, Sg, Vt = np.linalg.svd((A - ma).T @ (B - mb)); Rn = Vt.T @ U.T
    if np.linalg.det(Rn) < 0: Vt[-1] *= -1; Rn = Vt.T @ U.T
    c = Sg.sum() / ((A - ma) ** 2).sum() if scale else 1.0
    return Rn, c, mb - c * ma @ Rn.T
Rm, c, t = R0, 1.0, t0
for it in range(30):
    d, k = tree.query(c * Q @ Rm.T + t, distance_upper_bound=0.5 if it < 10 else 0.25)
    ok = np.isfinite(d); ok &= d <= np.percentile(d[ok], 90); Rm, c, t = fit(Q[ok], BPd[k[ok]])
d, _ = tree.query(Q @ Rm.T + t); gate = d < 0.5
Rs, cs, ts = fit(Q[gate], BPd[tree.query(Q[gate] @ Rm.T + t)[1]], True)
for it in range(10):
    ds, ks = tree.query(cs * Q[gate] @ Rs.T + ts); ok = ds <= np.percentile(ds, 90); Rs, cs, ts = fit(Q[gate][ok], BPd[ks[ok]], True)
ang = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])))
res = dict(floor=FI, R=Rm.tolist(), t=t.tolist(), rot_deg=ang, z_bp_level=BZ, z_lidar_floor=fz, z_shift=fz - BZ,
           gated_points=int(gate.sum()), all_points=int(len(Q)), gated_share=float(gate.mean()),
           gated_median_cm=float(np.median(d[gate]) * 100), gated_within_5cm=float((d[gate] < 0.05).mean()),
           gated_within_10cm=float((d[gate] < 0.10).mean()), free_scale=float(cs),
           free_scale_ppm=float((cs - 1) * 1e6), note='blueprint_xy = R @ lidar_building_xy + t ; blueprint_z = lidar_z - z_shift')
log(json.dumps({k: v for k, v in res.items() if k not in ('R',)}))
json.dump(res, open(os.path.join(BPD, 'register.json'), 'w'), indent=1)
# ---- whole blueprint into the LiDAR building frame
bp = np.load(os.path.join(BPD, 'existing_mesh.npz')); out = {}
for k in bp.files:
    if not k.endswith('__v'): continue
    V = bp[k].astype(np.float64); xy = (V[:, :2] - t) @ Rm                   # inverse of blueprint = R lidar + t
    out[k] = np.c_[xy, V[:, 2] + (fz - BZ)].astype(np.float32); out[k[:-3] + '__f'] = bp[k[:-3] + '__f']
np.savez_compressed(os.path.join(BPD, 'revit_building.npz'), **out)
# ---- the storey's walls as a 'method' for c03 and the blueprint scoring
VV, FF, n = [], [], 0
for lay in ('A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG'):           # walls only (no columns)
    V, F = out[lay + '__v'], out[lay + '__f']; z = V[F][:, :, 2]
    keep = (z.max(1) > fz + 0.3) & (z.min(1) < fz + 2.0)
    VV.append(V); FF.append(F[keep] + n); n += len(V)
np.savez_compressed(os.path.join(D, 'blueprint_walls.npz'), V=np.concatenate(VV), F=np.concatenate(FF), seconds=np.nan)
log('wrote revit_building.npz and', os.path.join(D, 'blueprint_walls.npz'))
