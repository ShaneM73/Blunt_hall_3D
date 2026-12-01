"""b07: the blueprint 3D model as glTF (GLB), in the LiDAR building frame (metres, glTF Y-up: x, z, -y), one node per
element group with its own material, so it overlays the LiDAR models / opens in Blender, three.js, Unity.
Out: work/blueprint/blunt_hall_blueprint.glb (architecture + structure), blunt_hall_blueprint_full.glb (+ fixtures),
     work/blueprint/viewer/model.bin + lidar.bin + meta.json (for the local viewer page)"""
import os, sys, json
import numpy as np, trimesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import REPO, log
BPD = os.path.join(REPO, 'work', 'blueprint'); rb = np.load(os.path.join(BPD, 'revit_building.npz'))
GROUPS = [  # name, layers, rgba
    ('Walls', ['A-WALL', 'I-WALL', 'A-GENM'], (225, 221, 210, 255)),
    ('Curtain wall glass', ['A-GLAZ-CURT', 'A-DOOR-GLAZ'], (150, 195, 225, 110)),
    ('Mullions', ['A-GLAZ-CWMG'], (90, 95, 105, 255)),
    ('Floors', ['A-FLOR', 'A-FLOR-OTLN'], (185, 175, 160, 255)),
    ('Ceilings', ['A-CLNG'], (240, 240, 236, 255)),
    ('Roof', ['A-ROOF'], (120, 120, 125, 255)),
    ('Doors', ['A-DOOR', 'A-DOOR-FRAM'], (150, 110, 75, 255)),
    ('Stairs', ['S-STRS'], (170, 160, 150, 255)),
    ('Railings', ['A-FLOR-HRAL'], (70, 70, 75, 255)),
    ('Columns', ['S-COLS'], (200, 120, 110, 255)),
    ('Beams', ['S-BEAM'], (200, 150, 110, 255)),
    ('Foundations', ['S-FNDN'], (160, 150, 140, 255)),
    ('Site', ['C-TOPO', '0'], (140, 170, 120, 255)),
]
FIXT = [('Light fixtures', ['E-LITE-EQPM'], (250, 230, 150, 255)), ('Plumbing fixtures', ['P-SANR-FIXT'], (245, 245, 250, 255)),
        ('Casework', ['Q-CASE', 'Q-SPCQ', 'M-EQPM'], (160, 140, 120, 255))]
def group_mesh(layers):
    V, F, n = [], [], 0
    for l in layers:
        if l + '__v' not in rb.files: continue
        V.append(rb[l + '__v']); F.append(rb[l + '__f'] + n); n += len(rb[l + '__v'])
    if not V: return None
    V = np.concatenate(V).astype(np.float64); return trimesh.Trimesh(np.c_[V[:, 0], V[:, 2], -V[:, 1]], np.concatenate(F), process=True)
def export(groups, path):
    sc = trimesh.Scene(); meta = {}
    for name, layers, rgba in groups:
        m = group_mesh(layers)
        if m is None: continue
        m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=name, baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True,
            alphaMode='BLEND' if rgba[3] < 255 else 'OPAQUE'))
        sc.add_geometry(m, node_name=name, geom_name=name); meta[name] = len(m.faces)
    sc.export(path); log(path, f'{os.path.getsize(path) / 1e6:.1f} MB', meta); return meta
meta = export(GROUPS, os.path.join(BPD, 'blunt_hall_blueprint.glb'))
export(GROUPS + FIXT, os.path.join(BPD, 'blunt_hall_blueprint_full.glb'))
# ---- local viewer data: LiDAR points (every 4th of the 3 cm grid) with their distance to the blueprint
VD = os.path.join(BPD, 'viewer'); os.makedirs(VD, exist_ok=True)
d = np.load(os.path.join(BPD, 'lidar_dev3d.npz')); P, dist = d['xyz'], d['dist'].astype(np.float32)
rng = np.random.default_rng(0); k = rng.random(len(P)) < 0.3; P, dist = P[k], dist[k]
o = np.floor(P.min(0)); q = np.round((P - o) * 100).astype(np.int32); assert q.max() < 65535
np.concatenate([q.astype(np.uint16).ravel().view(np.uint8), np.minimum(dist * 100, 255).astype(np.uint8)]).tofile(os.path.join(VD, 'lidar.bin'))
json.dump(dict(origin=o.tolist(), n=int(len(P)), groups=meta), open(os.path.join(VD, 'meta.json'), 'w'))
log('viewer lidar points', len(P))
