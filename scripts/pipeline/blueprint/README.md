# Blueprint (Revit) vs LiDAR — `scripts/pipeline/blueprint/`

Input: `data/TempleHall_3D_Laura/MSU Temple Hall-existing.dwg` (AutoCAD 2018 3D export of the Revit "existing" model;
git-ignored, not published; the web app shows the derived 3D shell for demonstration). `MSU Temple Hall-new.dwg` (the new work: Phase I addition + renovated east end) needs LibreDWG 0.15 (built in `~/.local/libredwg15`; 0.11 and 0.13.3 fail on its section map). Its DXF is 622 MB and b01 takes 2 h 20 min on it.

Envs: `~/.conda/envs/bp` (LibreDWG 0.11 `dwg2dxf`, ezdxf, pymupdf) for b01; `~/venvs/blunt3d` (via `env.sh`) for b02-b07.

```bash
dwg2dxf -y -o work/blueprint/existing.dxf "data/TempleHall_3D_Laura/MSU Temple Hall-existing.dwg"
~/.conda/envs/bp/bin/python b01_dxf_mesh.py work/blueprint/existing.dxf work/blueprint/existing_mesh.npz
DATASET=2026-11-04-142939 . scripts/pipeline/env.sh
BH_FLOOR=2 BH_BP_Z=7.32 python b02_align.py work/blueprint/existing_mesh.npz   # section + (global) first try
BH_FLOOR=2 python b03_local_fit.py      # 30 m windows; the consensus of the good ones -> west_T.json
BH_FLOOR=2 python b04_register.py       # gated ICP, free-scale check, Revit model -> building frame
BH_FLOOR=2 python b05_score_vs_blueprint.py                              # all models vs blueprint (LiDAR walk)
BH_BP_WALK=$BH_WORK/compare/f2-video/region.npz BH_BP_TAG=_videowalk BH_FLOOR=2 python b05_score_vs_blueprint.py
python b06_3d_check.py                  # whole cloud vs Revit surfaces, per storey, floor levels
python b07_export.py                    # GLB + local viewer data (work/blueprint/viewer)
~/.local/libredwg15/bin/dwg2dxf -y -o work/blueprint/new/new.dxf "data/TempleHall_3D_Laura/MSU Temple Hall-new.dwg"
~/.conda/envs/bp/bin/python b01_dxf_mesh.py work/blueprint/new/new.dxf work/blueprint/new/new_mesh.npz
python b08_new_model.py                 # new model: b04 transform + ICP check/refine, 3D check
python b10_combined.py                  # new model + existing elsewhere; 3D check; 3rd-floor walls
BH_BP_WALLS=$PWD/work/blueprint/combined_walls_f2.npz BH_BP_TAG=_combined BH_FLOOR=2 python b05_score_vs_blueprint.py
python b09_web.py                       # data/blueprint/ for the web app's "Blueprint model" tab (demo; *_detail.glb local only)
BH_PRINT_SCALE=600 BH_PRINT_WEB=1 python b11_print.py  # 3D print (+ copy to data/blueprint/print for the web tab): 4 stackable storey pieces + roof cap (STL) -> work/blueprint/print/1-600
python b12_print_preview.py work/blueprint/print/1-600   # matplotlib preview; work/blueprint/print/index.html = three.js viewer
```

| Stage | What it does |
|---|---|
| `b01` | Polyface meshes (one per face in this export; LibreDWG writes hidden-edge indices as uint16, fixed) incl. block inserts -> triangles per layer, inches -> m |
| `b02` | Plan section of wall layers at 0.4/1.0/1.6 m; global rotation x FFT-translation search + ICP (fails here: the scan contains the 2024 addition, which the model does not) |
| `b03` | Window-wise matching (GPU FFT); windows that fit agree on one rigid transform |
| `b04` | Final rigid fit on LiDAR walls within 0.5 m of the blueprint; writes `revit_building.npz` and `compare/f2/blueprint_walls.npz` |
| `b05` | Blueprint-referenced completeness / precision / F for every wall model, in the walked part of the floor that the blueprint covers |
| `b06` | 3D distance of every clean LiDAR point to the Revit surfaces; storey levels |
| `b08` | The new-work model in the building frame (same Revit coordinates; ICP refinement -0.14 deg, 1.5 cm), 3D check |
| `b10` | Combined model (new work + existing elsewhere): 91 % of LiDAR points within 0.5 m, median 2.3 cm |
| `b09` | Web data: `<id>.glb` (shell), `<id>_detail.glb` (furniture, casework, generic models), deviation points per storey, `blueprint.json` |
| `b11` | 3D print: per storey a floor plate + walls (plan cuts at 0.5 / 1.2 m, thickened to 0.8 mm), perimeter tongue -> groove under the next plate (0.15 mm clearance); roof cap with penthouses; watertight STLs (manifold3d) |
| `b07` | `blunt_hall_blueprint.glb` (13 element groups, 164 k triangles) and `_full.glb` (+ fixtures) in the building frame (Y-up) |
