"""b08: the as-renovated Revit model (MSU Temple Hall-new.dwg, Phase 2 construction documents) in the LiDAR building frame.

Start from the b04 transform of the 'existing' model (both exports come from one Revit project, so they share its
coordinates); check that by the distance of every clean LiDAR point (b06's 3 cm grid) to the new model's surfaces, and
refine with a point-to-plane ICP on the points within 0.3 m (reported, applied only if it moves the model > 1 cm or 0.01 deg).
Then the b06 3D check per storey against the new model.
Out: work/blueprint/revit_new_building.npz, register_new.json, check3d_new.json, lidar_dev3d_new.npz
Usage: python b08_new_model.py [work/blueprint/new/new_mesh.npz]"""
import os, sys, json
import numpy as np, open3d as o3d
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log, REPO
BPD = os.path.join(REPO, 'work', 'blueprint')
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BPD, 'new', 'new_mesh.npz')
reg = json.load(open(os.path.join(BPD, 'register.json'))); Rm, t, zs = np.array(reg['R']), np.array(reg['t']), reg['z_shift']
nm = np.load(src)
LAY = ['A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG', 'A-FLOR', 'A-FLOR-OTLN', 'A-CLNG', 'A-ROOF', 'S-STRS', 'A-FLOR-HRAL',
       'A-DOOR', 'A-DOOR-FRAM', 'A-DOOR-GLAZ', 'S-COLS', 'S-BEAM', 'S-FNDN', 'A-GENM']
def to_building(T4):
    out = {}
    for k in nm.files:
        if not k.endswith('__v'): continue
        V = nm[k].astype(np.float64); xy = (V[:, :2] - t) @ Rm; P = np.c_[xy, V[:, 2] + zs]
        out[k] = (P @ T4[:3, :3].T + T4[:3, 3]).astype(np.float32); out[k[:-3] + '__f'] = nm[k[:-3] + '__f']
    return out
def scene_of(rb):
    sc = o3d.t.geometry.RaycastingScene(); n = 0
    for l in LAY:
        if l + '__v' in rb: sc.add_triangles(o3d.core.Tensor(rb[l + '__v'], o3d.core.float32), o3d.core.Tensor(rb[l + '__f'].astype(np.uint32), o3d.core.uint32)); n += len(rb[l + '__f'])
    return sc, n
d6 = np.load(os.path.join(BPD, 'lidar_dev3d.npz')); B = d6['xyz'].astype(np.float32)
I4 = np.eye(4); rb = to_building(I4); sc, ntri = scene_of(rb)
dist = sc.compute_distance(o3d.core.Tensor(B)).numpy(); inb = dist < 0.5
log('new model layers', sorted({k[:-3] for k in nm.files}), 'arch tris', ntri)
log(f'b04 transform as is: in blueprint {inb.mean():.3f}, median {np.median(dist[inb]) * 100:.1f} cm, <5 cm {(dist[inb] < .05).mean():.3f}')
# ---- refine: point-to-plane ICP, LiDAR points within 0.3 m -> mesh samples
mesh = o3d.geometry.TriangleMesh()
VV, FF, n = [], [], 0
for l in LAY:
    if l + '__v' in rb: VV.append(rb[l + '__v']); FF.append(rb[l + '__f'] + n); n += len(rb[l + '__v'])
mesh.vertices = o3d.utility.Vector3dVector(np.concatenate(VV).astype(np.float64)); mesh.triangles = o3d.utility.Vector3iVector(np.concatenate(FF))
tgt = mesh.sample_points_uniformly(3_000_000); tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30))
sel = np.where(dist < 0.3)[0]; sel = sel[np.random.default_rng(0).random(len(sel)) < min(1, 1.5e6 / max(len(sel), 1))]
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B[sel].astype(np.float64)))
icp = o3d.pipelines.registration.registration_icp(pc, tgt, 0.15, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                  o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
# ICP moves the LiDAR onto the model; the model -> LiDAR correction is its inverse
Tl = icp.transformation; Tm = np.linalg.inv(Tl)
dang = float(np.degrees(np.arctan2(Tm[1, 0], Tm[0, 0]))); dtr = Tm[:3, 3].round(4).tolist()
log('ICP model correction: rot', round(dang, 4), 'deg, t', dtr, 'fitness', round(icp.fitness, 3), 'rmse', round(icp.inlier_rmse * 100, 2), 'cm')
applied = bool(np.linalg.norm(Tm[:3, 3]) > 0.01 or abs(dang) > 0.01)
if applied:
    rb = to_building(Tm); sc, _ = scene_of(rb); dist = sc.compute_distance(o3d.core.Tensor(B)).numpy(); inb = dist < 0.5
    log(f'after ICP: in blueprint {inb.mean():.3f}, median {np.median(dist[inb]) * 100:.1f} cm')
np.savez_compressed(os.path.join(BPD, 'revit_new_building.npz'), **rb)
json.dump(dict(base='register.json (existing model, 3rd-floor walls)', icp_rot_deg=dang, icp_t=dtr, icp_fitness=icp.fitness,
               icp_rmse_cm=icp.inlier_rmse * 100, icp_applied=applied, T_model=Tm.tolist(),
               gated_median_cm=reg['gated_median_cm']), open(os.path.join(BPD, 'register_new.json'), 'w'), indent=1)
# ---- per-storey 3D check (as b06)
fl = json.load(open(W('mesh', 'structure.json')))['floors']; Z0 = json.load(open(W('guide', 'blocks.json')))['frame']['z0']; rv = rb['A-FLOR__v']
names = ['1st floor', '2nd floor (stair landings)', '3rd floor', '4th floor (stair landings)']; out = dict(storeys=[])
for i, f in enumerate(fl):
    s = (B[:, 2] > f['zmin'] - Z0 - 0.25) & (B[:, 2] < f['zmax'] - Z0); dd = dist[s]; ib = dd < 0.5
    fz = f['z'] - Z0; zl = rv[np.abs(rv[:, 2] - fz) < 0.4, 2]
    u, c = np.unique(np.round(zl, 2), return_counts=True); lev = float(u[np.argmax(c)]) if len(zl) else None
    r = dict(name=names[i], lidar_floor_z=round(fz, 3), revit_level_z=lev, level_diff_cm=None if lev is None else round((fz - lev) * 100, 1),
             points=int(s.sum()), in_blueprint_share=round(float(ib.mean()), 3), median_cm=round(float(np.median(dd[ib]) * 100), 1),
             within_5cm=round(float((dd[ib] < 0.05).mean()), 3), within_10cm=round(float((dd[ib] < 0.10).mean()), 3))
    out['storeys'].append(r); log(r)
out['all'] = dict(points=int(len(B)), in_blueprint_share=round(float(inb.mean()), 3), median_cm=round(float(np.median(dist[inb]) * 100), 1),
                  within_5cm=round(float((dist[inb] < 0.05).mean()), 3), within_10cm=round(float((dist[inb] < 0.10).mean()), 3))
log(out['all']); json.dump(out, open(os.path.join(BPD, 'check3d_new.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(BPD, 'lidar_dev3d_new.npz'), xyz=B, dist=dist.astype(np.float16))
