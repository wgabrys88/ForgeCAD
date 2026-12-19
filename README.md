# ForgeCAD

CUDA multi-physics for Meshroom `.obj` scans and multi-part `.obj` assemblies. The live viewport is Blender 5.3. The solver is Warp 1.20.1 on `cuda:0`. There is no CPU fallback.

This README reports only runs made on a GTX 1060 6GB (`sm_61`) with CUDA 12.9. Backyard thermocouple and anemometer checks, and NIST FDS comparisons, have not been done.

## Launch

From the repository root, with the scan files beside the engine:

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 40 --water 0,0,0.14,1.15,1.00,0.14 --wind-speed 0 --orbit 0 --panel --start --stop-at 8
```

`--water x,y,z,hx,hy,hz` is a box center plus half-extents, in metres. `--wind-speed 0` is zero wind. `--cell` is the fine nested cell size in millimetres. `--no-refine` runs a single grid. `--material Steel` sets the imported body material. `--dynamic Cube` marks a named body dynamic. `--fea` solves voxel thermoelasticity. `--temperature` sets the initial solid temperature in Celsius. `--shot path.png` writes the live viewport at the end of `--stop-at`.

Keep one Blender process at a time. Do not upgrade Warp past 1.20.1.

## What the engine does

- Seats an imported `.obj` in metres, Y-up Meshroom scans rotated to Z-up, origin on the ground plane.
- Builds a coarse D3Q19 lattice and, unless `--no-refine` is set, a nested fine patch at half the coarse cell.
- Advects air, optional Low-Mach buoyancy, VOF water, two-way fluid-solid force on dynamic bodies, solid conduction, wet-surface quench, and voxel FEA.
- Skips allocation and launch for a system that is off.
- Re-voxelizes a body when its transform changes, then continues the live solve.

Water boxes get invisible Soil walls one cell outside the box, from the ground to the top of the grid. Those walls keep the pool in the nest. They are not drawn.

The free surface is a Warp 1.20.1 Surface Nets mesh of `0.5 - phi`, padded by half a cell. Submerged solid cells next to the waterline are filled for the mesh only, and cells below the ground plane are left dry. The mesh is a closed water volume with outward normals.

## Metric import

`texturedMesh-cropped.obj` seated as:

```text
Metric bounds m lo [-0.92085004 -0.75600004  0.002     ] hi [0.92085004 0.75600004 0.51901996] span [1.8417001 1.5120001 0.51702  ]
```

`MESH-CUBE.obj` seated as a 2 m cube:

```text
Metric bounds m lo [-1.         -1.          0.00199997] hi [1.        1.        2.0019999] span [2.        2.        1.9999999]
```

## Coupled scan water

Command: the launch line above.

| Quantity | Measured |
| --- | --- |
| Coarse grid | `(60, 56, 26)` at 80 mm |
| Fine nest | `(72, 64, 20)` at 40 mm |
| Fine seed | 0.718450 m3 |
| Water after 8 frames | 0.718458 m3 |
| `|u|max` | 0.043 m/s |
| `wet_zmax` | 0.28 m |
| `phi_max` | 1.099 |
| Elapsed | 10.102 s wide, 10.159 s zoom |

The pool stays inside the nest. The scan texture stays readable. The Surface Nets mesh meets the rubble without the old height-field ground-bleed holes. Elapsed on the confirming wide run was 10.132 s.

![Scan water, wide](docs/scan-water-wide.png)

![Scan water, zoom](docs/scan-water-zoom.png)

Zoom used the same flags plus `--view-distance-scale 0.42`.

## Quench

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 40 --temperature 180 --water 0,0,0.14,1.15,1.00,0.14 --wind-speed 0 --orbit 0 --panel --start --stop-at 16
```

After 16 frames the scan surface was mean 177.49 C, min 148.7 C, max 180.0 C. Solid enthalpy fell from 467084169 J to 465724515 J. Steam is visible on the wide shot. Water volume rose from 0.720914 m3 to 0.721768 m3. `phi_max` stayed 1.096. Elapsed 92.700 s wide, 92.862 s zoom.

Wet-face cooling uses nucleate boiling below the Leidenfrost point and a film coefficient plus radiation above it, capped at the critical heat flux in `world.json`. That is a model, not a thermocouple trace.

![Scan quench, wide](docs/scan-quench-wide.png)

![Scan quench, zoom](docs/scan-quench-zoom.png)

## Steel pool

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- MESH-CUBE.obj --cell 40 --material Steel --water 0,0,0.90,1.70,1.70,0.90 --wind-speed 0 --orbit 0 --panel --start --stop-at 16
```

Steel is static unless `--dynamic` is set. After 16 frames the cube stayed seated, water was 12.545289 m3 against a fine seed of 12.545280 m3, `|u|max` 0.062 m/s, `wet_zmax` 1.72 m, elapsed 131.998 s.

![Steel cube in a still pool](docs/steel-pool-rest.png)

## Floor contact

A steel cube dropped from z = 1.4520 m reached z = 1.0029 m by frame 13 and stayed there through frame 24. Restitution is 0.05, and a resting contact with `|vn| <= g/FPS` does not bounce. Elapsed 5.593 s. Pose at the end: `-0.0000 -0.0000 1.0029`.

![Steel cube seated after a drop](docs/steel-drop-seat.png)

## FEA

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- MESH-CUBE.obj --cell 40 --material Steel --temperature 400 --fea --wind-speed 0 --orbit 0 --panel --start --stop-at 12
```

The 400 C steel cube stayed at mean 400.00 C. Voxel von Mises peaked at 6.806e8 Pa. Surface colour used p5 7.375e4 Pa to p95 2.150e8 Pa. The overlay is blue at the free top and red toward the constrained base. Elapsed 7.984 s.

![Steel cube FEA at 400 C](docs/fea-steel-400.png)

On `texturedMesh-cropped.obj` at 400 C for 12 frames, von Mises peaked at 2.709e7 Pa. Surface colour used p5 3.832e5 Pa to p95 4.137e6 Pa. The photo texture stays visible under a weaker overlay. The scan stress field is mild and mostly blue. Elapsed 8.348 s.

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 40 --temperature 400 --fea --wind-speed 0 --orbit 0 --view-distance-scale 0.42 --panel --start --stop-at 12
```

![Scan FEA zoom at 400 C](docs/scan-fea-zoom.png)

## Wind and bounce-back

Partial bounce-back uses the local solid fraction, so an angled face or a round pipe is not a stair-step of fully solid cells.

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 20 --wind-speed 2.4 --wind-streamlines --orbit 0 --panel --start --stop-at 12
```

At 20 mm the nest was `(136, 92, 34)`. Inlet wind was 2.4 m/s. `|u|max` reached 3.782 m/s. Streamlines pass over and around the rubble. Voxel size is still coarse against thin scan edges. Elapsed 6.706 s wide, 6.727 s zoom.

![Scan wind, wide](docs/scan-wind-wide.png)

![Scan wind, zoom](docs/scan-wind-zoom.png)

The zoom shot used `--view-distance-scale 0.42`.

## Live move

Dragging a body marks it dirty, re-voxelizes, and continues the solve. A scripted steel-cube move in 0.04 m steps from x = 0 to x = 0.28 m re-voxelized in 1476–1544 ms per step. After 16 frames water was 12.545345 m3, `|u|max` 1.743 m/s, `wet_zmax` 2.28 m, `phi_max` 1.181. The Surface Nets splash around the cube stayed a continuous rim. The shot uses the default Blender layout. Interactive mouse-drag was not re-timed in this write-up.

![Steel cube after a scripted drag](docs/drag-steel-splash.png)

## GTX 1060 6GB occupancy

Peak device memory was sampled with `nvidia-smi` during 2-frame allocations. Nested `--cell 10` on this scan was coarsened by the planner to 15 mm. Nested water at `--cell 12` was coarsened to 17 mm.

| Case | Grid | Peak MiB | Result |
| --- | --- | --- | --- |
| Scan water, nested 40 mm | fine `(72, 64, 20)` | 1685 | finished |
| Scan wind, nested 20 mm | fine `(136, 92, 34)` | 1775 | finished |
| Scan wind, nested 15 mm | fine `(180, 124, 44)` | 1885 | finished |
| Scan wind, nested 12 mm | fine `(204, 144, 52)` | 2013 | finished |
| Scan water, nested 15 mm | fine `(184, 160, 44)` | 3246 | finished |
| Scan wind, unnested 10 mm | `(266, 232, 94)` | 2939 | finished |
| Scan wind, unnested 8 mm | `(332, 290, 117)` | 5165 | finished |
| Scan wind, unnested 7 mm | `(378, 332, 134)` | 5872 | finished |
| Scan wind, unnested 6 mm | allocation 425847552 bytes | 5759 | CUDA out of memory |

The smallest unnested cell that finished on this scan is 7 mm. Nested water on this card is comfortable at 15 mm and is planner-limited below that.

## Validation boundary

Verified on this machine, with the commands and numbers above:

- Metric seating of the cropped Meshroom scan and the 2 m cube
- Nested CUDA air and water on the scan, with water volume holding on the cold 8-frame run
- Quench cooling of a 180 C scan, with steam in the wide view
- Steel pool rest, floor contact after a drop, and readable FEA on the cube
- Streamline deflection around the scan at 20 mm
- Occupancy through unnested 7 mm, and OOM at unnested 6 mm

Still open:

- Backyard thermocouple and anemometer checks
- NIST FDS comparison
- Settled wood-cube float at Archimedes draft
- Water `phi_max` remaining above 1, and the small quench volume rise
- Two-way water pressure from the lattice density; buoyancy on dynamic bodies is Archimedes

`--wind-speed 0` was used on every water, quench, FEA, and drop run in this README.
