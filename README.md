# ForgeCAD

JSON-first physics sandbox for DIY builds (the example is a brick coke forge). JSON files are
the only source of truth; Blender 5.3.1 is the viewer and the live game-engine front end;
OpenFOAM ESI v2606 (in WSL2) is the heat and air solver.

## Setup (Windows 11, once)

```text
setx FORGECAD_BLENDER "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
setx FORGECAD_WSL_DISTRO "Ubuntu-22.04"
wsl -d Ubuntu-22.04
sudo apt-get update && sudo apt-get install -y curl ca-certificates
curl -s https://dl.openfoam.com/add-debian-repo.sh | sudo bash
sudo apt-get install -y openfoam2606-default
```

One interpreter: the core runs inside Blender or with Blender's bundled Python 3.13
(`C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe`). The core is
standard library only and never imports bpy.

## Live co-simulation (the main way to use it)

```text
& $env:FORGECAD_BLENDER --python scripts/forgecad_live.py -- examples/forge_v2.json --start
```

To open Blender as a normal window at a fixed place instead of maximised, add `--window-geometry <x> <y> <width> <height>` (pixels, x and y from the bottom-left corner of the screen), for example:

```powershell
& $env:FORGECAD_BLENDER --window-geometry 553 0 1371 1031 --python scripts/forgecad_live.py -- examples/forge_v2.json --start
```

The viewport opens at the camera set by `LIVE_VIEW` in `forgecad/config.py` (target x y z in metres, rotation quaternion w x y z, distance in metres), the same for any furnace. Override it per launch by adding `--view x y z qw qx qy qz dist` after the JSON path, for example:

```powershell
& $env:FORGECAD_BLENDER --window-geometry 553 0 1371 1031 --python scripts/forgecad_live.py -- examples/forge_v2.json --start --view 0.3827 0.1598 0.1842 0.60512 0.30997 0.33432 0.65267 0.9163
```

Launch options after the JSON path: `--tracers N` sets the air marker cap (default `LIVE_TRACERS` = 300; the release rate scales with it), and `--resume [folder]` continues from a snapshot (default: the newest `out/<build>/snapshot_*`). Stop or Esc writes `out/<build>/snapshot_YYYYMMDD_HHMM/` (never overwritten): the last tick's `<build>.json`, `result/T.*` and `result/U.gas`, and `lumps.json` (every lump's location and rotation, `sim_s`, `ticks`). Resume rebuilds the snapshot's cells from its own JSON, so its temperatures map onto the geometry of the JSON on the command line (you can move parts between runs); sim time, tick count and the air field carry on, and the lumps go back to their saved places (or are poured again when the snapshot has no `lumps.json`).

```powershell
& $env:FORGECAD_BLENDER --window-geometry 553 0 1371 1031 --python scripts/forgecad_live.py -- examples/forge_v2.json --start --resume out/forge_v2/snapshot_20261212_0032 --tracers 300
```

To read the camera you have now: save the file in Blender (Ctrl+S), then run `blender -b your.blend --python-expr "import bpy; r=[a for a in bpy.context.window_manager.windows[0].screen.areas if a.type=='VIEW_3D'][0].spaces.active.region_3d; print(*r.view_location, *r.view_rotation, r.view_distance)"` and paste the eight numbers after `--view` or into `LIVE_VIEW`.

In Blender the sidebar (N) opens on Item: the ForgeCAD live panel has Start and Stop (--start presses Start for you; Esc or Stop ends it) and Save to JSON, which writes every part's current Blender location and rotation back into the build JSON (coke lumps are not saved). What happens:

- Bullet rigid bodies run live: 150 coke lumps pour into the firebox and settle. Bricks, the
  tuyere and the blower are kinematic, so you can grab and move them (G) while it runs and
  the lumps react.
- From 2.5 s on, a worker thread runs one simulator tick after another without freezing the
  UI. Each tick sends every entry pose (location and rotation, anchored parts too) and every lump position to
  `forgecad/simulate/live.py`, which re-voxelises the scene into the coarse grid (the coke
  bed zone becomes the bounding box of the lumps inside the firebox), maps the previous
  temperatures onto the new cells, and makes one WSL call: blockMesh, topoSet, createPatch,
  splitMeshRegions, then `chtMultiRegionSimpleFoam` (quasi-steady air, 120 iterations), then
  `chtMultiRegionFoam` with `frozenFlow` for 60 simulated seconds of solid heat-up.
- Results come back: lumps, bricks and the tuyere are coloured by temperature (dark grey,
  red, orange, yellow, white over 20-1300 C). Air markers are engine particles
  (`Air` in live.py): released on the blower tube's inlet face at `LIVE_TRACER_PER_L` per litre
  of blown air, moved every timer step by `LIVE_TRACER_DT` simulated seconds through the latest
  air field, coloured by air temperature (blue cold to red hot), dropped when they leave the air
  or pass `LIVE_TRACER_AGE_S`, at most `LIVE_TRACERS` live. And the label and sidebar show simulated time, tick time,
  blower state, fire power and the hottest lump.
- Every tick writes `out/<build>/live/<build>.json` (moved positions, `state` temperatures,
  `live` info) and the case in `out/<build>/live/case`; OpenFOAM runs in
  `~/forgecad_cases/<build>_live`.
- The inlet is where a tube bore crosses a face of the air domain from its outer (blower) end.
  The air enters along the tube axis, so a tilted tube blows at its angle, at the speed that
  gives exactly the blower flow (in forge_v2 the tuyere runs 5 degrees down through the open front end). Moving the tuyere so it no longer crosses the domain edge removes the inlet: the blower
  shows NO INLET, the fire (which is tied to the air flow) stops, and the parts cool.

Measured on an i5-1145G7 (4 cores, serial OpenFOAM): about 8-12 s per tick at 16,900 cells (forge_v2, 2026-12-12).

## Other commands

```text
python -m forgecad check examples/forge_v2.json     # bounds, mass, contacts, overlaps
python -m forgecad draw examples/forge_v2.json      # ISO 128-2 A3 sheet (SVG)
python -m forgecad simulate stability examples/forge_v2.json
python -m forgecad simulate thermal examples/forge_v2.json --cell-mm 20 --iterations 1000
& $env:FORGECAD_BLENDER --python scripts/show_build.py -- out/forge_v2/thermal/forge_v2.json --color-by temperature_c
```

## Model

- A build has title, note, groups, boxes, an optional top-level `part`, `ambient`, and
  `domain_mm`. Each entry: name, group, x, y, z (minimum corner, mm), dx, dy, dz, optional
  rotation (unit quaternion [w, x, y, z] about the box centre), `part`, `props` (inputs),
  `state` (results only).
- Shapes: box, box_with_hole (`props.hole`), tube (`outer_diameter_mm`, `wall_mm`,
  `props.axis`), granular_bed. Materials: `parts/materials.json` (SI; firebrick, steel,
  coke, air...). Props: `anchored`, `blower {flow_m3h, temperature_c, outlet_face}`.
- Fire: Q = air mass flow x 2.85 MJ/kg (complete burn to CO2), spread over the coke bed;
  coke use = Q / 28.2 MJ/kg. The bed is a DarcyForchheimer porous zone (Ergun: d = 150 (1-e)^2
  / (e^3 dp^2), f = 3.5 (1-e) / (e^3 dp)).
- Meshing rules: gaps of 3 mm or less are treated as mortar; round sections are equal-area
  squares; a hole holding a part is merged into the holder; regions are per material (gas,
  firebrick_dense, steel_s235).
- One place for every swappable choice: `forgecad/config.py` (programs from the environment,
  live mesh size, tick length, iterations, timer, lump and tracer counts, and the linear
  solvers in `LINEAR`, which is where CPU solvers get swapped for OGL/Ginkgo on a CUDA GPU).

## What it can and cannot predict (honest)

- Rigid bodies: real Bullet physics (stacking, tipping, pouring). Lumps are convex hulls of
  jittered icospheres; bricks are boxes.
- Air: real OpenFOAM flow (kOmegaSST, buoyancy) but quasi-steady per tick and on a coarse
  40 mm grid (3.2 mm planes where the tube wall is). Tracers are advected with the cell
  velocity (nearest cell, RK2), 5 ms of simulated time per UI step.
- Heat: transient conduction in bricks and steel over real simulated time, with the air held
  frozen during each 60 s step. No radiation, constant material properties and no chemistry,
  so the gas in the bed reaches unphysical peaks (thousands of C) and brick temperatures are
  rough. The coke bed has no solid heat capacity (it is porous gas).
- The CFD voxelises every entry by its pose: a cell belongs to a part when its centre lies inside
  the part's rotated box, so a tilted thin tube wall is only partly resolved on the 40 mm grid.

## Status and next steps

- Done and seen running on the target PC: check/draw, stability, steady thermal, live loop.
- Next: radiation (viewFactor or fvDOM), temperature-dependent properties, an energy
  balance, coke solid heat capacity, parallel runs (mpirun hung in WSL on 2026-12-11; check
  OpenMPI settings), the GPU solver swap in `config.LINEAR`.
