"""b06: 3D check of the whole clean LiDAR cloud against the blueprint surfaces (all storeys).
Every clean LiDAR point (3 cm grid, building frame) gets its distance to the nearest Revit surface of the architectural
and structural layers (walls, glazing, floors, ceilings, roof, stairs, rails, doors, columns, beams; no light fixtures
or furniture). A point counts as 'in the blueprint' when that distance is < 0.5 m (the addition and the renovated atrium
are not in the 'existing' model). Per storey: share in the blueprint, median distance and shares within 5 / 10 cm of those,
and the LiDAR floor height against the Revit level.
Out: work/blueprint/check3d.json, work/blueprint/lidar_dev3d.npz (xyz, dist; for the web page)"""
import os, sys, json
import numpy as np, open3d as o3d
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log, REPO, removed_mask
BPD = os.path.join(REPO, 'work', 'blueprint'); rb = np.load(os.path.join(BPD, 'revit_building.npz'))
LAY = ['A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG', 'A-FLOR', 'A-FLOR-OTLN', 'A-CLNG', 'A-ROOF', 'S-STRS', 'A-FLOR-HRAL',
       'A-DOOR', 'A-DOOR-FRAM', 'A-DOOR-GLAZ', 'S-COLS', 'S-BEAM', 'S-FNDN', 'A-GENM']
scene = o3d.t.geometry.RaycastingScene()
for l in LAY:
    if l + '__v' in rb.files:
        scene.add_triangles(o3d.core.Tensor(rb[l + '__v'], o3d.core.float32), o3d.core.Tensor(rb[l + '__f'].astype(np.uint32), o3d.core.uint32))
G = json.load(open(W('guide', 'blocks.json')))['frame']; A, ORG, Z0 = G['angle'], np.array(G['origin']), G['z0']
Rm = np.array([[np.cos(-A), -np.sin(-A)], [np.sin(-A), np.cos(-A)]])
d = np.load(W('color', 'hq_colored.npz')); k = d['has'] & ~removed_mask(); P = d['xyz'][k].astype(np.float64)
P = P[np.unique(np.floor(P / 0.03).astype(np.int64), axis=0, return_index=True)[1]]
B = np.c_[P[:, :2] @ Rm.T - ORG, P[:, 2] - Z0].astype(np.float32)
dist = scene.compute_distance(o3d.core.Tensor(B)).numpy(); log('points', len(B))
fl = json.load(open(W('mesh', 'structure.json')))['floors']; rv = rb['A-FLOR__v']
out = dict(storeys=[])
names = ['1st floor', '2nd floor (stair landings)', '3rd floor', '4th floor (stair landings)']
for i, f in enumerate(fl):
    s = (B[:, 2] > f['zmin'] - Z0 - 0.25) & (B[:, 2] < f['zmax'] - Z0); dd = dist[s]; inb = dd < 0.5
    fz = f['z'] - Z0; zl = rv[np.abs(rv[:, 2] - fz) < 0.4, 2]
    u, c = np.unique(np.round(zl, 2), return_counts=True); lev = float(u[np.argmax(c)]) if len(zl) else None   # most common slab-top height
    r = dict(name=names[i] if i < len(names) else f'floor {i}', lidar_floor_z=round(fz, 3), revit_level_z=lev, level_diff_cm=None if lev is None else round((fz - lev) * 100, 1),
             points=int(s.sum()), in_blueprint_share=round(float(inb.mean()), 3), median_cm=round(float(np.median(dd[inb]) * 100), 1),
             within_5cm=round(float((dd[inb] < 0.05).mean()), 3), within_10cm=round(float((dd[inb] < 0.10).mean()), 3))
    out['storeys'].append(r); log(r)
inb = dist < 0.5
out['all'] = dict(points=int(len(B)), in_blueprint_share=round(float(inb.mean()), 3), median_cm=round(float(np.median(dist[inb]) * 100), 1),
                  within_5cm=round(float((dist[inb] < 0.05).mean()), 3), within_10cm=round(float((dist[inb] < 0.10).mean()), 3))
log(out['all']); json.dump(out, open(os.path.join(BPD, 'check3d.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(BPD, 'lidar_dev3d.npz'), xyz=B, dist=dist.astype(np.float16))
