"""b01: DXF (from the Revit/DWG export) -> triangle meshes per layer, in metres.

Usage: python b01_dxf_mesh.py in.dxf out.npz
Every POLYLINE polyface mesh in model space (and inside block INSERTs, with the
insert transform applied) is triangulated. Block contents inherit the INSERT's
layer when they sit on layer 0.  Units: $INSUNITS 1 = inches -> metres.
"""
import sys, collections, numpy as np, ezdxf
from ezdxf.render import MeshBuilder
from ezdxf.disassemble import recursive_decompose

src, out = sys.argv[1], sys.argv[2]
doc = ezdxf.readfile(src)
scale = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}[doc.header.get('$INSUNITS', 1)]
V = collections.defaultdict(list); F = collections.defaultdict(list); N = collections.Counter()

def add(layer, mb):
    v = np.asarray(mb.vertices, float)
    if len(v) == 0: return
    tris = []
    for f in mb.faces:
        for i in range(1, len(f) - 1): tris.append((f[0], f[i], f[i + 1]))
    if not tris: return
    off = sum(len(x) for x in V[layer])
    V[layer].append(v * scale); F[layer].append(np.asarray(tris, np.int64) + off); N[layer] += 1

BAD = collections.Counter()
def polyface(e):
    # own parser: tolerate face records whose indices point past the vertex list
    pts, faces = [], []
    for v in e.vertices:
        fl = v.dxf.flags
        if fl & 128 and not (fl & 64):
            idx = [v.dxf.get(f'vtx{i}', 0) or 0 for i in range(4)]
            idx = [abs(i - 65536 if i > 32767 else i) for i in idx]  # libredwg: negative (hidden-edge) index as uint16
            idx = [i - 1 for i in idx if i]
            faces.append(idx)
        else:
            pts.append(tuple(v.dxf.location))
    mb = MeshBuilder(); mb.vertices = [ezdxf.math.Vec3(p) for p in pts]
    for f in faces:
        if all(0 <= i < len(pts) for i in f) and len(f) >= 3: mb.faces.append(f)
        else: BAD['face'] += 1
    return mb

def walk(entities, layer_override=None):
    for e in entities:
        layer = e.dxf.layer
        if layer_override and layer in ('0', ''): layer = layer_override
        t = e.dxftype()
        if t == 'INSERT':
            try: walk(e.virtual_entities(), layer)
            except Exception as ex: print('insert fail', ex)
        elif t == 'POLYLINE' and e.is_poly_face_mesh:
            add(layer, polyface(e))
        elif t == 'POLYLINE' and e.is_polygon_mesh:
            add(layer, MeshBuilder.from_polyface(e))
        elif t in ('MESH',):
            add(layer, MeshBuilder.from_mesh(e))
        elif t == '3DFACE':
            mb = MeshBuilder(); pts = [e.dxf.vtx0, e.dxf.vtx1, e.dxf.vtx2, e.dxf.vtx3]
            mb.add_face(pts if pts[2] != pts[3] else pts[:3]); add(layer, mb)

walk(doc.modelspace())
res = {}
for L in V:
    res[f'{L}__v'] = np.concatenate(V[L]).astype(np.float32)
    res[f'{L}__f'] = np.concatenate(F[L]).astype(np.int32)
    print(f'{L:16s} objs {N[L]:6d} verts {len(res[L+"__v"]):8d} tris {len(res[L+"__f"]):8d}')
np.savez_compressed(out, **res)
print('bad faces skipped', BAD)
allv = np.concatenate([res[k] for k in res if k.endswith('__v')])
print('bbox m', allv.min(0).round(2), allv.max(0).round(2))
