"""b10: the combined blueprint = the as-renovated model (b08: Phase I addition + renovated east end) plus the existing model
everywhere the new one has no geometry (plan cells of 1 m with a new wall/floor/glazing triangle, grown by 1 m).
Both come from one Revit project; each keeps its own fit to the scan (b04 / b08).
Then the b06 3D check against the combined model and its 3rd-floor walls for the b05 scoring.
Out: work/blueprint/revit_combined_building.npz, check3d_combined.json, lidar_dev3d_combined.npz, combined_walls_f2.npz"""
import os, sys, json
import numpy as np, open3d as o3d
from scipy.ndimage import binary_dilation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log, REPO
BPD = os.path.join(REPO, 'work', 'blueprint')
ex, nw = np.load(os.path.join(BPD, 'revit_building.npz')), np.load(os.path.join(BPD, 'revit_new_building.npz'))
FOOT = ['A-WALL', 'I-WALL', 'A-FLOR', 'A-GLAZ-CURT', 'A-ROOF']
C = 1.0; pts = np.concatenate([nw[l + '__v'][nw[l + '__f']].mean(1)[:, :2] for l in FOOT if l + '__v' in nw.files])
lo = np.floor(np.concatenate([pts, ex['A-WALL__v'][:, :2]]).min(0)) - 2; ij = np.floor((pts - lo) / C).astype(int)
G = np.zeros(ij.max(0) + 3, bool); G[ij[:, 0], ij[:, 1]] = True; G = binary_dilation(G, iterations=1)
def in_new(xy):
    k = np.floor((xy - lo) / C).astype(int); ok = (k >= 0).all(1) & (k[:, 0] < G.shape[0]) & (k[:, 1] < G.shape[1])
    r = np.zeros(len(xy), bool); r[ok] = G[k[ok, 0], k[ok, 1]]; return r
out, kept = {}, {}
for l in sorted({k[:-3] for k in ex.files} | {k[:-3] for k in nw.files}):
    V, F, n = [], [], 0
    if l + '__v' in ex.files:
        v, f = ex[l + '__v'], ex[l + '__f']; keep = ~in_new(v[f].mean(1)[:, :2]); kept[l] = float(keep.mean())
        if keep.any(): V.append(v); F.append(f[keep]); n = len(v)
    if l + '__v' in nw.files: V.append(nw[l + '__v']); F.append(nw[l + '__f'] + n)
    out[l + '__v'] = np.concatenate(V).astype(np.float32); out[l + '__f'] = np.concatenate(F).astype(np.int32)
log('share of existing triangles kept', {k: round(v, 2) for k, v in kept.items()})
np.savez_compressed(os.path.join(BPD, 'revit_combined_building.npz'), **out)
LAY = ['A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG', 'A-FLOR', 'A-FLOR-OTLN', 'A-CLNG', 'A-ROOF', 'S-STRS', 'A-FLOR-HRAL',
       'A-DOOR', 'A-DOOR-FRAM', 'A-DOOR-GLAZ', 'S-COLS', 'S-BEAM', 'S-FNDN', 'A-GENM']
sc = o3d.t.geometry.RaycastingScene()
for l in LAY:
    if l + '__v' in out: sc.add_triangles(o3d.core.Tensor(out[l + '__v'], o3d.core.float32), o3d.core.Tensor(out[l + '__f'].astype(np.uint32), o3d.core.uint32))
B = np.load(os.path.join(BPD, 'lidar_dev3d.npz'))['xyz'].astype(np.float32); dist = sc.compute_distance(o3d.core.Tensor(B)).numpy()
fl = json.load(open(W('mesh', 'structure.json')))['floors']; Z0 = json.load(open(W('guide', 'blocks.json')))['frame']['z0']
names = ['1st floor', '2nd floor (stair landings)', '3rd floor', '4th floor (stair landings)']; res = dict(storeys=[])
def stats(dd): ib = dd < 0.5; return dict(points=int(len(dd)), in_blueprint_share=round(float(ib.mean()), 3), median_cm=round(float(np.median(dd[ib]) * 100), 1),
                                          within_5cm=round(float((dd[ib] < 0.05).mean()), 3), within_10cm=round(float((dd[ib] < 0.10).mean()), 3))
for i, f in enumerate(fl):
    s = (B[:, 2] > f['zmin'] - Z0 - 0.25) & (B[:, 2] < f['zmax'] - Z0); r = dict(name=names[i], **stats(dist[s])); res['storeys'].append(r); log(r)
res['all'] = stats(dist); log(res['all']); json.dump(res, open(os.path.join(BPD, 'check3d_combined.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(BPD, 'lidar_dev3d_combined.npz'), xyz=B, dist=dist.astype(np.float16))
# 3rd-floor walls (as b04) for b05: BH_BP_WALLS=work/blueprint/combined_walls_f2.npz
fz = 7.30; VV, FF, n = [], [], 0
for lay in ('A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG'):
    V, F = out[lay + '__v'], out[lay + '__f']; z = V[F][:, :, 2]; keep = (z.max(1) > fz + 0.3) & (z.min(1) < fz + 2.0)
    VV.append(V); FF.append(F[keep] + n); n += len(V)
np.savez_compressed(os.path.join(BPD, 'combined_walls_f2.npz'), V=np.concatenate(VV), F=np.concatenate(FF), seconds=np.nan)
