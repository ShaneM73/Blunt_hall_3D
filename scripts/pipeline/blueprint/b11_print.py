"""b11: a stackable 3D-print model of Blunt Hall from the combined blueprint (b10): one piece per storey + a roof cap.

Each piece = its floor plate (the Revit floor slab, plus the lower roofs that sit between it and the floor below) and the
walls of that storey: plan cuts of the wall, curtain-wall and column layers at 0.5 m and 1.2 m above the floor (doorways
stay open, windows do not), extruded to the storey height. Walls thinner than MIN_WALL mm at print scale are thickened
to MIN_WALL (two nozzle widths). The perimeter walls of each storey carry a tongue that drops into a matching groove
under the next plate, so the pieces locate when stacked. The roof cap carries the penthouses / roof structures.
Out: work/blueprint/print/1-<scale>/blunt_hall_floor{1..4}.stl, blunt_hall_roof.stl, preview png, print.json
Usage: BH_PRINT_SCALE=600 [BH_PRINT_WEB=1] python b11_print.py   (scale denominator; 600 -> about 245 x 110 mm; BH_PRINT_WEB: copy to data/blueprint/print)"""
import os, sys, json
import numpy as np, cv2, trimesh, manifold3d as mf
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import log, REPO
BPD = os.path.join(REPO, 'work', 'blueprint'); rb = np.load(os.path.join(BPD, 'revit_combined_building.npz'))
DEN = float(os.environ.get('BH_PRINT_SCALE', 600)); MM = 1000.0 / DEN          # mm per metre at print scale
OUT = os.path.join(BPD, 'print', f'1-{int(DEN)}'); os.makedirs(OUT, exist_ok=True)
LEVELS = [0.0, 3.65, 7.30, 10.95]; ROOF = 14.60                                  # Revit slab tops (m); levels agree with the LiDAR
MIN_WALL, T_BASE, T_FIRST, TONGUE, CLEAR = 0.8, 1.6, 2.0, 0.7, 0.15            # mm
PX = 0.05                                                                        # raster cell (m)
WALLS = ['A-WALL', 'I-WALL', 'A-GLAZ-CURT', 'A-GLAZ-CWMG', 'S-COLS', 'A-COLS']
allv = np.concatenate([rb[l + '__v'] for l in ['A-WALL', 'A-FLOR', 'A-ROOF']])
lo = allv[:, :2].min(0) - 2; hi = allv[:, :2].max(0) + 2; W, H = np.ceil((hi - lo) / PX).astype(int)
to_px = lambda xy: ((xy - lo) / PX)
def disk(r): r = max(1, int(round(r))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def fill_tris(mask, layer, sel):
    v, f = rb[layer + '__v'], rb[layer + '__f']; T = v[f]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1)
    k = (np.abs(n[:, 2]) > 0.9 * a) & (a > 1e-9) & sel(T[:, :, 2].mean(1))
    P = np.round(to_px(T[k][:, :, :2]) * 16).astype(np.int32)                   # 4 bits sub-pixel
    for t in P: cv2.fillConvexPoly(mask, t, 1, lineType=cv2.LINE_8, shift=4)   # one by one: fillPoly would cancel overlaps (even-odd)
    return mask
def slice_walls(z):
    m = np.zeros((H, W), np.uint8)
    for l in WALLS:
        if l + '__v' not in rb.files: continue
        tm = trimesh.Trimesh(rb[l + '__v'], rb[l + '__f'], process=False)
        seg = trimesh.intersections.mesh_plane(tm, [0, 0, 1], [0, 0, z])
        if len(seg): cv2.polylines(m, list(np.round(to_px(seg[:, :, :2]) * 16).astype(np.int32)), False, 1, lineType=cv2.LINE_8, shift=4)
    return m
def fill_small_holes(m, max_m2):
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    small = np.where(st[:, cv2.CC_STAT_AREA] * PX * PX < max_m2)[0]; small = small[small > 0]
    out = m.copy(); out[np.isin(lab, small)] = 1; return out
def drop_specks(m, min_m2):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.where(st[:, cv2.CC_STAT_AREA] * PX * PX >= min_m2)[0]; keep = keep[keep > 0]
    return np.isin(lab, keep).astype(np.uint8)
def walls_mask(level):
    m = slice_walls(level + 0.5) | slice_walls(level + 1.2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(0.3 / PX))                     # wall outlines -> solid walls (up to ~0.6 m thick)
    m = fill_small_holes(m, 0.6)
    r = MIN_WALL / 2 / MM / PX                                                    # thicken thin walls to MIN_WALL at print scale
    m = m | cv2.dilate(skeletonize(m > 0).astype(np.uint8), disk(r))
    return drop_specks(m, 0.5)
def plate_mask(lo_z, hi_z, roof_lo=None, roof_hi=None, walls=None):
    m = np.zeros((H, W), np.uint8); fill_tris(m, 'A-FLOR', lambda z: (z > lo_z) & (z < hi_z))
    if roof_lo is not None: fill_tris(m, 'A-ROOF', lambda z: (z > roof_lo) & (z < roof_hi))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(2))
    if walls is not None: m |= walls
    m = fill_small_holes(m, 3.0); return drop_specks(m, 15.0)
def to_cs(m):
    """raster mask -> manifold CrossSection in print mm (even-odd rings from the contour tree)"""
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for c in cs:
        c = cv2.approxPolyDP(c, 0.8, True)[:, 0, :].astype(np.float64)
        if len(c) < 3: continue
        xy = (c + 0.5) * PX + lo; rings.append(xy * MM)
    return mf.CrossSection(rings, mf.FillRule.EvenOdd) if rings else mf.CrossSection()
def slab(cs, z0, z1): return cs.extrude(z1 - z0).translate([0, 0, z0]) if not cs.is_empty() else mf.Manifold()
S = 3.65 * MM                                                                    # storey height (mm)
walls = [walls_mask(L) for L in LEVELS]; log('walls rasterised', [int(w.sum()) for w in walls])
from scipy.ndimage import binary_fill_holes
plates = [binary_fill_holes(cv2.morphologyEx(plate_mask(-0.5, 0.4, walls=walls[0]), cv2.MORPH_CLOSE, disk(0.5 / PX))).astype(np.uint8)]   # ground piece: the whole footprint
for i in (1, 2, 3):
    plates.append(plate_mask(LEVELS[i] - 0.5, LEVELS[i] + 0.4, LEVELS[i - 1] + 2.0, LEVELS[i] + 1.5, walls=walls[i]))
roof = plate_mask(ROOF - 0.5, ROOF + 0.4, ROOF - 1.0, ROOF + 1.6, walls=None)
roof = roof | (walls[3] & cv2.dilate(roof, disk(1.0 / PX)))                      # cap covers the 4th-floor walls under it
pent = np.zeros((H, W), np.uint8); hpx = np.zeros((H, W), np.float32)            # penthouses: roof faces above the main roof
v, f = rb['A-ROOF__v'], rb['A-ROOF__f']; T = v[f]; zt = T[:, :, 2].mean(1)
for zl in np.unique(np.round(zt[zt > ROOF + 1.9], 1)):            # main roofs sit at 14.6-15.8 m (the addition's is higher)
    m = np.zeros((H, W), np.uint8); fill_tris(m, 'A-ROOF', lambda z, zl=zl: np.abs(z - zl) < 0.05); hpx[m > 0] = np.maximum(hpx[m > 0], zl - ROOF)
pent = drop_specks(cv2.morphologyEx((hpx > 0).astype(np.uint8), cv2.MORPH_OPEN, disk(2)), 2.0)
def band(m, mm):                                                                 # the part of mask m within mm of its outline
    return m & ~cv2.erode(m, disk(mm / MM / PX))
pieces, info = [], dict(scale=f'1:{int(DEN)}', storey_mm=round(S, 2), min_wall_mm=MIN_WALL, tongue_mm=TONGUE, clearance_mm=CLEAR, pieces=[])
covers = plates[1:] + [roof]
STEP = 0.17                                                                      # riser (m): stair tread heights are binned to this
def stairs_height(level):
    """height (m above the floor) of the stair treads / landings rising from this storey: the top of the S-STRS horizontal
    faces between level and the next level, per plan cell (highest wins)"""
    hm = np.zeros((H, W), np.float32); v, f = rb['S-STRS__v'], rb['S-STRS__f']; T = v[f]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); z = T[:, :, 2].mean(1) - level
    k = (np.abs(n[:, 2]) > 0.9 * a) & (a > 1e-9) & (z > 0.05) & (z < 3.65 - 0.05)
    for i in np.argsort(z[k]):
        cv2.fillConvexPoly(hm, np.round(to_px(T[k][i][:, :2]) * 16).astype(np.int32), float(z[k][i]), lineType=cv2.LINE_8, shift=4)
    return np.round(hm / STEP) * STEP
def stairs_solid(level, t_base, plate):
    hm = stairs_height(level); out = mf.Manifold(); prev = 0.0
    hole = ((hm > 0) & (plate == 0)).astype(np.uint8)                              # flights over the opening of the flight below:
    if hole.sum(): out = slab(to_cs(hole), 0, t_base + 0.01)                      # grounded, so the piece prints without supports
    for h in np.unique(hm[hm > 0]):                                               # stacked layers: each step is solid down to the plate
        m = (hm >= h - 1e-4).astype(np.uint8)
        if m.sum() * PX * PX < 0.05: prev = h; continue
        z0, z1 = t_base + prev * MM - 0.01, min(t_base + h * MM, S); prev = h
        if z1 > z0 + 0.05: out = out + slab(to_cs(m), z0, z1)
    return out, hm
for i in range(4):
    t = T_FIRST if i == 0 else T_BASE
    plate, wl = to_cs(plates[i]), to_cs(walls[i])
    body = slab(plate, 0, t) + slab(wl, t - 0.01, S)                              # overlap so the union is one solid
    st, hm = stairs_solid(LEVELS[i], t, plates[i]); body = body + st; info.setdefault('stairs_m2', []).append(round(float((hm > 0).sum() * PX * PX), 1))
    # tongue: perimeter walls of this storey under the next plate
    tg = walls[i] & band(covers[i], 2.5) & cv2.erode(covers[i], disk(1))
    tg_cs = to_cs(tg).offset(-CLEAR / 2, mf.JoinType.Miter)
    body = body + slab(tg_cs, S - 0.01, S + TONGUE)
    if i > 0:                                                                     # groove under this plate for the storey below's tongue
        g = walls[i - 1] & band(plates[i], 2.5) & cv2.erode(plates[i], disk(1))
        body = body - slab(to_cs(g).offset(CLEAR, mf.JoinType.Miter), -1, TONGUE + 0.1)
    pieces.append((f'blunt_hall_floor{i + 1}', body))
# roof cap: plate + penthouses, groove for the 4th floor's tongue
rc = slab(to_cs(roof), 0, T_BASE)
for zl in np.unique(np.round(hpx[hpx > 0], 1)):
    m = (pent > 0) & (np.abs(hpx - zl) < 0.051)
    if m.sum() * PX * PX > 2: rc = rc + slab(to_cs(m.astype(np.uint8)), T_BASE - 0.01, T_BASE + zl * MM)
g = walls[3] & band(roof, 2.5) & cv2.erode(roof, disk(1)); rc = rc - slab(to_cs(g).offset(CLEAR, mf.JoinType.Miter), -1, TONGUE + 0.1)
pieces.append(('blunt_hall_roof', rc))
def clean(man, min_mm3=50.0):                                                      # drop slivers left by the cuts
    parts = sorted(man.decompose(), key=lambda p: -p.volume())[:1]               # the main solid only: loose or floating bits would fall out / need supports
    out = mf.Manifold()
    for p_ in parts: out = out + p_
    return out, len(parts)
for name, man in pieces:
    man, nb = clean(man); log(name, 'bodies', nb)
    m = man.to_mesh(); tm = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=False)
    tm.apply_translation([-lo[0] * MM, -lo[1] * MM, 0]); p = os.path.join(OUT, name + '.stl'); tm.export(p)
    e = tm.extents; r = dict(name=name, file=os.path.basename(p), size_mm=[round(float(x), 1) for x in e], volume_cm3=round(tm.volume / 1000, 1),
                             watertight=bool(tm.is_watertight), triangles=int(len(tm.faces)), bodies=nb)
    info['pieces'].append(r); log(r)
info.update(origin_m=lo.tolist(), mm_per_m=MM, levels_m=LEVELS, roof_m=ROOF)     # STL mm -> building frame m: x / mm_per_m + origin
json.dump(info, open(os.path.join(OUT, 'print.json'), 'w'), indent=1)
if os.environ.get('BH_PRINT_WEB'):                  # web app, Blueprint tab: 1:600 pieces shown in the viewer; every scale as a zip to download
    import shutil, zipfile; WEB = os.path.join(REPO, 'data', 'blueprint', 'print'); os.makedirs(WEB, exist_ok=True)
    if int(DEN) == 600:
        for r in info['pieces']: shutil.copy(os.path.join(OUT, r['file']), WEB)
        json.dump(info, open(os.path.join(WEB, 'print.json'), 'w'), indent=1)
    zname = f'blunt_hall_print_1-{int(DEN)}.zip'; guide = os.path.join(BPD, 'print', 'README.md')
    with zipfile.ZipFile(os.path.join(WEB, zname), 'w', zipfile.ZIP_DEFLATED) as z:
        for r in info['pieces']: z.write(os.path.join(OUT, r['file']), r['file'])
        if os.path.exists(guide): z.write(guide, 'README.md')
    dj = os.path.join(WEB, 'downloads.json'); dl = json.load(open(dj)) if os.path.exists(dj) else {}
    dl[f'1:{int(DEN)}'] = dict(zip=zname, mb=round(os.path.getsize(os.path.join(WEB, zname)) / 1e6, 1), pieces=info['pieces'],
                               bed=f"{max(r['size_mm'][0] for r in info['pieces']):.0f} x {max(r['size_mm'][1] for r in info['pieces']):.0f} mm")
    json.dump(dict(sorted(dl.items())), open(dj, 'w'), indent=1); log('web copy', WEB, zname)
# preview: the four plates and their walls (plan), and the stacking order
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 5, figsize=(20, 9))
for i, a in enumerate(ax):
    img = np.full((H, W, 3), 255, np.uint8)
    if i < 4: img[plates[i] > 0] = (205, 198, 185); img[walls[i] > 0] = (60, 60, 70); a.set_title(f'Floor {i + 1}')
    else: img[roof > 0] = (205, 198, 185); img[pent > 0] = (60, 60, 70); a.set_title('Roof cap')
    a.imshow(img[::-1].transpose(1, 0, 2)[::-1] if False else img, origin='lower'); a.axis('off')
fig.suptitle(f'Blunt Hall print pieces, 1:{int(DEN)} (plate grey, walls dark)'); fig.savefig(os.path.join(OUT, 'preview_plan.png'), dpi=80, bbox_inches='tight')
log('wrote', OUT)
