"""b05: score every wall model (and the LiDAR itself) against the BLUEPRINT walls instead of the LiDAR.

Plan rasters at 2.5 cm in the building frame, storey band 0.3-2.0 m above the floor.
- blueprint: Revit wall layers cut at 0.4/1.0/1.6 m (b04 blueprint_walls.npz) -> wall solid footprint (faces closed by 0.3 m)
- region: cells within 3 m of the LiDAR walk on this storey AND within 1.5 m (BH_BP_REACH) of a blueprint wall (leaves out the 2024 addition
  and the parts the 'existing' Revit model does not contain); a method is only judged where both the scan went and the
  blueprint has walls
- completeness: share of the blueprint wall centre line in the region within TOL + half the blueprint wall thickness of the
  method's wall footprint (a method that finds either face of the wall counts)
- precision: share of the method's wall centre line in the region within TOL of the blueprint wall footprint
Methods: compare/f<k>/*_walls.npz (LiDAR-based) and compare/f<k>-video/*_walls.npz (video-based, prefix 'video:'),
plus 'lidar-points' (the clean LiDAR wall points themselves, the upper bound for anything built from them).
Out: compare/f<k>/scores_blueprint.json, renders/blueprint_f<k>_score.png, compare/f<k>/blueprint_plan.npz"""
import os, sys, json, glob
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log
FI = int(os.environ.get('BH_FLOOR', 2)); TOL = float(os.environ.get('BH_CMP_TOL', 0.10)); RES = 0.025
D = W('compare', f'f{FI}'); DV = W('compare', f'f{FI}-video')
ref = np.load(os.path.join(D, 'walls_ref.npz')); fz = float(ref['floor_z']); L = ref['xyz']
bw = np.load(os.environ.get('BH_BP_WALLS') or os.path.join(D, 'blueprint_walls.npz'))   # BH_BP_WALLS: another blueprint (e.g. the combined model, b10)
lo = L[:, :2].min(0) - 5; hi = L[:, :2].max(0) + 5; NX, NY = ((hi - lo) / RES).astype(int) + 1
def px(p): return np.round((np.asarray(p)[..., :2] - lo) / RES).astype(np.int32)
def section(V, F, h):
    T = V[F]; z = T[:, :, 2] - h; s = np.where(z >= 0, 1, -1)
    cross = ~((s > 0).all(1) | (s < 0).all(1)); T, z = T[cross], z[cross]; segs = []
    for (a, b) in ((0, 1), (1, 2), (2, 0)):
        za, zb = z[:, a], z[:, b]; m = (za * zb) < 0
        tt = np.where(m, za / np.where(m, za - zb, 1), np.nan); segs.append(T[:, a, :2] + tt[:, None] * (T[:, b, :2] - T[:, a, :2]))
    P = np.stack(segs, 1); ok = ~np.isnan(P[..., 0]); return [P[i][ok[i]][:2] for i in np.nonzero(ok.sum(1) >= 2)[0]]
def model_mask(V, F, cut=False):
    m = np.zeros((NY, NX), np.uint8)
    if cut:                                                    # solids: cut them like a plan drawing
        for h in (0.4, 1.0, 1.6):
            for sgm in section(V, F, fz + h): cv2.line(m, tuple(px(sgm[0])), tuple(px(sgm[1])), 1, 1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        return m.astype(bool)
    for t in F:                                                # same footprint rule as c03
        T = V[t]; nrm = np.cross(T[1] - T[0], T[2] - T[0]); n = np.linalg.norm(nrm)
        if n < 1e-9: continue
        if abs(nrm[2]) / n > 0.7: cv2.fillPoly(m, [px(T)], 1)
        else: cv2.polylines(m, [px(T)], True, 1, 1)
    return m.astype(bool)
BP = model_mask(bw['V'], bw['F'], cut=True)
bsk = skeletonize(BP); bhalf = ndimage.distance_transform_edt(BP) * RES; d2bp = ndimage.distance_transform_edt(~BP) * RES
# region
traj = np.load(W('decoded', 'traj_refined.npy'))[:, 1:4]
G = json.load(open(W('guide', 'blocks.json')))['frame']; A, ORG, Z0 = G['angle'], np.array(G['origin']), G['z0']
Rm = np.array([[np.cos(-A), -np.sin(-A)], [np.sin(-A), np.cos(-A)]])
tb = np.c_[traj[:, :2] @ Rm.T - ORG, traj[:, 2] - Z0]; tb = tb[(tb[:, 2] > fz + 0.3) & (tb[:, 2] < fz + 2.5)]
WALK = os.environ.get('BH_BP_WALK', '')                     # optional: another walk (npz 'path', e.g. the video's camera path)
if WALK: tb = np.load(WALK)['path']
walk = np.zeros((NY, NX), bool); q = px(tb); walk[q[:, 1].clip(0, NY - 1), q[:, 0].clip(0, NX - 1)] = True
REACH = float(os.environ.get('BH_BP_REACH', 1.5))
region = (ndimage.distance_transform_edt(~walk) * RES <= 3.0) & (d2bp <= REACH)
log(f'region {region.sum() * RES * RES:.0f} m2; blueprint wall centre line in region {(bsk & region).sum() * RES:.0f} m')
methods = {}
for f in sorted(glob.glob(os.path.join(D, '*_walls.npz'))):
    n = os.path.basename(f)[:-10]
    if n != 'blueprint': methods[n] = f
for f in sorted(glob.glob(os.path.join(DV, '*_walls.npz'))): methods['video:' + os.path.basename(f)[:-10]] = f
SEL = [x for x in os.environ.get('BH_BP_METHODS', '').split(',') if x]
if SEL: methods = {k: v for k, v in methods.items() if k in SEL}
scores = {}; masks = {}
Lw = L[(L[:, 2] > fz + 0.3) & (L[:, 2] < fz + 2.0)]
lm = np.zeros((NY, NX), bool); q = px(Lw); lm[q[:, 1].clip(0, NY - 1), q[:, 0].clip(0, NX - 1)] = True
for name, mk in [('lidar-points', lm)] + [(k, None) for k in methods]:
    if mk is None: m = np.load(methods[name]); mk = model_mask(m['V'], m['F'])
    d2m = ndimage.distance_transform_edt(~mk) * RES
    hit = bsk & region & (d2m <= TOL + bhalf); comp = hit.sum() / max(1, (bsk & region).sum())
    if name == 'lidar-points':
        msk = mk & region; prec = float((d2bp[msk] <= TOL).mean()); mlen = None
    else:
        sk = skeletonize(mk) & region; prec = float((d2bp[sk] <= TOL).mean()) if sk.any() else 0.0; mlen = round(float(sk.sum()) * RES, 1)
    fs = 2 * comp * prec / max(1e-9, comp + prec)
    scores[name] = dict(completeness=round(float(comp), 3), precision=round(prec, 3), f_score=round(float(fs), 3), wall_length_in_region_m=mlen)
    masks[name] = (mk, hit); log(name, scores[name])
res = dict(tol_m=TOL, reach_m=REACH, region_m2=round(float(region.sum() * RES * RES), 1), blueprint_wall_m=round(float((bsk & region).sum() * RES), 1), scores=scores)
TAG = os.environ.get('BH_BP_TAG', '') + ('' if TOL == 0.10 else f'_tol{int(TOL * 100)}')
res['walk'] = WALK or 'lidar'
json.dump(res, open(os.path.join(D, f'scores_blueprint{TAG}.json'), 'w'), indent=1)
if WALK: sys.exit()
np.savez_compressed(os.path.join(D, 'blueprint_plan.npz'), bp=BP, region=region, lo=lo, res=RES)
PLOT = [x for x in os.environ.get('BH_CMP_PLOT', 'lidar-points,ours,cloud2bim,scenescript-t8-20k,video:ours-pts').split(',') if x in masks]
fig, axs = plt.subplots(len(PLOT), 1, figsize=(26, 9 * len(PLOT)), squeeze=False)
ext = [lo[0], lo[0] + NX * RES, lo[1], lo[1] + NY * RES]
for ax, n in zip(axs[:, 0], PLOT):
    mk, hit = masks[n]; img = np.ones((NY, NX, 3))
    img[region] = [0.93, 0.95, 1.0]; img[BP] = [0.55, 0.6, 0.75]; img[bsk & region & ~hit] = [0.85, 0.1, 0.1]; img[bsk & region & hit] = [0.1, 0.55, 0.25]
    img[mk & ~BP] = [0.1, 0.1, 0.1]
    ax.imshow(np.rot90(img, 1), extent=[ext[2], ext[3], -ext[1], -ext[0]]); s = scores[n]
    ax.set_title(f"{n}: blueprint completeness {s['completeness']:.0%} · precision {s['precision']:.0%} · F {s['f_score']:.2f}", fontsize=16)
fig.savefig(W('renders', f'blueprint_f{FI}_score.png'), dpi=45, bbox_inches='tight')
