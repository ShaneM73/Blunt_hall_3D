"""b09: web data for the 'Blueprint model' tab of the scan viewer (data/blueprint/).
  <id>.glb       the Revit model (walls, glazing, floors, doors, stairs, structure; <id>_detail.glb: furniture, casework, generic models) (existing / as renovated) in the guide's building frame, glTF Y-up, one node per element group
  dev_<id>_f<k>.bin  LiDAR points of storey k on an 8 cm grid with their distance to that model
                 (u32 n | f32 origin[3] | u16 xyz[n*3] cm from origin | u8 dist cm, 255 = far)
  blueprint.json models, groups, registration and 3D-check numbers
Published on the web app for demonstration (shell + LiDAR distances); the drawings and the *_detail.glb files stay local (git-ignored).
Usage: python b09_web.py"""
import os, sys, json
import numpy as np, trimesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import W, log, REPO
BPD = os.path.join(REPO, 'work', 'blueprint'); OUT = os.path.join(REPO, 'data', 'blueprint'); os.makedirs(OUT, exist_ok=True)
GROUPS = [  # name, layers, rgba
    ('Walls', ['A-WALL', 'I-WALL'], (228, 224, 214, 255)),
    ('Generic models', ['A-GENM', 'A-COLS'], (215, 210, 200, 255)),
    ('Curtain wall glass', ['A-GLAZ-CURT'], (150, 195, 225, 90)),
    ('Mullions', ['A-GLAZ-CWMG'], (90, 95, 105, 255)),
    ('Floors', ['A-FLOR', 'A-FLOR-OTLN'], (176, 166, 150, 255)),
    ('Ceilings', ['A-CLNG'], (240, 240, 236, 255)),
    ('Roof', ['A-ROOF'], (120, 120, 125, 255)),
    ('Doors', ['A-DOOR', 'A-DOOR-FRAM', 'A-DOOR-GLAZ'], (150, 110, 75, 255)),
    ('Stairs', ['S-STRS'], (170, 160, 150, 255)),
    ('Railings', ['A-FLOR-HRAL'], (70, 70, 75, 255)),
    ('Columns', ['S-COLS'], (200, 120, 110, 255)),
    ('Beams', ['S-BEAM'], (200, 150, 110, 255)),
    ('Foundations', ['S-FNDN'], (160, 150, 140, 255)),
    ('Casework & plumbing', ['Q-CASE', 'Q-SPCQ', 'P-SANR-FIXT'], (205, 195, 180, 255)),
    ('Furniture', ['I-FURN-PNLS'], (120, 135, 160, 255)),
    ('Site', ['C-TOPO', '0'], (140, 170, 120, 255)),
]
DETAIL = {'Generic models', 'Casework & plumbing', 'Furniture'}   # big (2 M triangles in the new model): a second GLB, loaded on request
MODELS = [
    dict(id='combined', src='revit_combined_building.npz', reg='register_new.json', chk='check3d_combined.json', dev='lidar_dev3d_combined.npz',
         title='Combined: the building today',
         note='The new-work model (Phase I addition and renovated east end) with the existing model for the rest of the building. Together they hold 91 % of the LiDAR points.'),
    dict(id='new', src='revit_new_building.npz', reg='register_new.json', chk='check3d_new.json', dev='lidar_dev3d_new.npz',
         title='New work only (-new.dwg)',
         note='"MSU Temple Hall-new.dwg": the Revit model of the new work, the 2024 Phase I addition and the renovated east end. It does not model the rest of the building.'),
    dict(id='existing', src='revit_building.npz', reg='register.json', chk='check3d.json', dev='lidar_dev3d.npz',
         title='Before renovation (existing)',
         note='"MSU Temple Hall-existing.dwg": the existing-conditions Revit model. It has neither the 2024 Phase I addition nor the renovated atrium.'),
]
def group_mesh(rb, layers):
    V, F, n = [], [], 0
    for l in layers:
        if l + '__v' not in rb.files: continue
        V.append(rb[l + '__v']); F.append(rb[l + '__f'] + n); n += len(rb[l + '__v'])
    if not V: return None
    V = np.concatenate(V).astype(np.float64)
    m = trimesh.Trimesh(np.c_[V[:, 0], V[:, 2], -V[:, 1]], np.concatenate(F), process=True)
    m.update_faces(m.nondegenerate_faces(height=1e-4)); m.remove_unreferenced_vertices(); return m
fl = json.load(open(W('mesh', 'structure.json')))['floors']; Z0 = json.load(open(W('guide', 'blocks.json')))['frame']['z0']
info = dict(note='The architect\'s Revit model of Blunt Hall (BNIM), exported as 3D DWG, converted with LibreDWG and placed on the '
                 '4 Nov 2026 scan with one rigid transform fitted to the 3rd-floor LiDAR walls (the new-work model then refined by 0.14 deg / 1.5 cm); '
                 'the storey levels agree within 3 cm.',
            models=[])
for M in MODELS:
    if not os.path.exists(os.path.join(BPD, M['src'])): log('skip', M['id']); continue
    rb = np.load(os.path.join(BPD, M['src'])); files = {}
    for part, sel in (('', lambda n: n not in DETAIL), ('_detail', lambda n: n in DETAIL)):
        sc = trimesh.Scene(); groups = {}
        for name, layers, rgba in GROUPS:
            if not sel(name): continue
            m = group_mesh(rb, layers)
            if m is None or len(m.faces) == 0: continue
            m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                name=name, baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True,
                alphaMode='BLEND' if rgba[3] < 255 else 'OPAQUE'))
            sc.add_geometry(m, node_name=name, geom_name=name); groups[name] = int(len(m.faces))
        if not groups: continue
        path = os.path.join(OUT, M['id'] + part + '.glb'); sc.export(path); mb = round(os.path.getsize(path) / 1e6, 1); log(path, mb, 'MB', groups)
        files[part or 'core'] = dict(file=M['id'] + part + '.glb', mb=mb, groups=groups)
    # LiDAR points per storey, 8 cm grid, with their distance to this model
    d = np.load(os.path.join(BPD, M['dev'])); P, dist = d['xyz'].astype(np.float64), d['dist'].astype(np.float32)
    k = np.unique(np.floor(P / 0.08).astype(np.int64), axis=0, return_index=True)[1]; P, dist = P[k], dist[k]
    dev = {}
    for i, f in enumerate(fl):
        s = (P[:, 2] > f['zmin'] - Z0 - 0.25) & (P[:, 2] < f['zmax'] - Z0); Q = P[s]
        o = np.floor(Q.min(0)); q = np.round((Q - o) * 100); assert q.max() < 65535
        fn = f'dev_{M["id"]}_f{i}.bin'
        with open(os.path.join(OUT, fn), 'wb') as fh:
            fh.write(np.uint32(len(Q)).tobytes()); fh.write(o.astype(np.float32).tobytes()); fh.write(q.astype(np.uint16).tobytes())
            fh.write(np.minimum(np.round(dist[s] * 100), 255).astype(np.uint8).tobytes())
        dev[i] = dict(file=fn, n=int(len(Q))); log(fn, len(Q))
    reg = json.load(open(os.path.join(BPD, M['reg']))); chk = json.load(open(os.path.join(BPD, M['chk'])))
    info['models'].append(dict(id=M['id'], title=M['title'], note=M['note'], file=files['core']['file'], mb=files['core']['mb'], groups=files['core']['groups'], detail=files.get('_detail'),
                               deviation=dev, register=dict(gated_median_cm=reg.get('gated_median_cm')), check3d=chk))
json.dump(info, open(os.path.join(OUT, 'blueprint.json'), 'w'), indent=1); log('wrote', OUT)
