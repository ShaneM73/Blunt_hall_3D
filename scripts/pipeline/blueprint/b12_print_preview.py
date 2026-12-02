"""b12: render the print pieces (b11) as an exploded stack and as the assembled model (matplotlib, no GPU).
Usage: python b12_print_preview.py work/blueprint/print/1-600"""
import os, sys, numpy as np, trimesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
D = sys.argv[1]; names = ['floor1', 'floor2', 'floor3', 'floor4', 'roof']
cols = ['#c9b79c', '#b7c4a5', '#a5b8c9', '#c9a5b3', '#8f8f96']
M = [trimesh.load(os.path.join(D, f'blunt_hall_{n}.stl')) for n in names]
def draw(ax, gap, title, elev=28, azim=-60):
    z = 0
    for m, c in zip(M, cols):
        v = m.vertices.copy(); v[:, 2] += z; T = v[m.faces]
        n = m.face_normals; shade = 0.55 + 0.45 * np.clip(n @ np.array([0.3, -0.5, 0.8]) / 1.0, 0, 1)
        rgb = np.array(matplotlib.colors.to_rgb(c)); fc = np.clip(rgb[None] * shade[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(T, facecolors=fc, edgecolors='none', linewidths=0))
        z += 6.08 + gap
    b = np.array([m.bounds for m in M]); lo, hi = b[:, 0].min(0), b[:, 1].max(0); hi[2] = z
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(0, z)
    ax.set_box_aspect((hi - lo) * [1, 1, 1 if gap == 0 else 1]); ax.view_init(elev, azim); ax.axis('off'); ax.set_title(title)
fig = plt.figure(figsize=(18, 9))
draw(fig.add_subplot(121, projection='3d'), 0, 'Assembled'); draw(fig.add_subplot(122, projection='3d'), 25, 'Exploded: floors 1-4 + roof cap')
fig.savefig(os.path.join(D, 'preview_3d.png'), dpi=90, bbox_inches='tight')
# close-up of floor 3 (walls, tongue on top) and the underside of floor 4 (groove)
fig = plt.figure(figsize=(18, 8))
for k, (i, elev, t) in enumerate([(2, 35, 'Floor 3: walls, tongue on the perimeter'), (3, -35, 'Floor 4 from below: groove for the tongue')]):
    ax = fig.add_subplot(1, 2, k + 1, projection='3d'); m = M[i]; c = m.bounds.mean(0); r = 22
    s = np.all(np.abs(m.triangles_center[:, :2] - [c[0], m.bounds[1, 1] - r]) < r, axis=1); T = m.triangles[s]
    n = m.face_normals[s]; shade = 0.5 + 0.5 * np.abs(n @ np.array([0.3, -0.5, 0.8]))
    ax.add_collection3d(Poly3DCollection(T, facecolors=np.clip(np.array(matplotlib.colors.to_rgb(cols[i]))[None] * shade[:, None], 0, 1), edgecolors='none'))
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo); ax.view_init(elev, -60); ax.axis('off'); ax.set_title(t)
fig.savefig(os.path.join(D, 'preview_detail.png'), dpi=90, bbox_inches='tight'); print('ok')
