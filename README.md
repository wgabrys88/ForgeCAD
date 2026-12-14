# ForgeCAD

ForgeCAD is a generic, shape-agnostic physics engine for physical builds made of real materials. You describe a build in JSON (what each part is made of, where it sits and how it moves), choose which physics to switch on, and watch the result live in Blender. The same engine runs a wall of bricks in the wind, a lump falling through air, or a furnace with a blower, a pipe, a porous fuel bed and a fire. Nothing in the engine knows what a brick, a blower or a forge is; behaviour comes only from data.

## Principles

- **Generic and shape-agnostic.** The engine never contains names or numbers of a particular build. A new part or a new build is added by editing JSON only, never engine code.
- **JSON is the single source of truth.** Builds, parts and materials all live in JSON. Materials use SI units, and every value carries a cited source and its assumptions.
- **Everything is cells with material properties.** The world is one grid. Each cell takes the material of the entry that owns it: solid, porous (with voidage and particle size) or gas. Flow, heat and chemistry read those properties from the cell.
- **Physics is switchable per run.** Wind, blower, heat, fire and gravity are independent switches. Fire refuses to start without heat. Whatever is switched on is coupled both ways where nature couples it.
- **One shared clock.** All physics advance on the same simulated time. One Blender frame is `1/24` s of simulated time, and Blender waits for the solver. Running slower than real time is fine.
- **Blender is only the viewer and runner.** It builds meshes from JSON, steps rigid bodies for moving entries, shows the fields, and drives the GPU solver. It holds no model data of its own.
- **No text in the 3D viewport.** Live numbers appear only in the ForgeCAD Live sidebar panel (3D View, Item tab).
- **One file.** `forgecad.py` holds the config, the JSON loader, the Warp kernels, and the Blender runner.

## Architecture

Coupling: flow carries heat and oxygen; temperature changes gas properties and drag; burning depends on solid temperature and oxygen and releases heat into the solid, which the gas then receives by exchange. Buoyancy is the gravity switch. Moving solids change the occupied cells and push the air. Every energy and mass balance is reported in the run log.

The viewer draws the scan with its own textures, the JSON parts with materials from the JSON, and the warm or fast gas as cubes. Live shading is EEVEE. Paths in the scan entry may use `%USERPROFILE%`. A decimated copy is cached under `%LOCALAPPDATA%/ForgeCAD/scan-cache`. A stored transform is applied; the fit is not recomputed.

The solver runs on the GPU through NVIDIA Warp (CUDA). Pascal (compute capability 6.x) needs the CUDA 12 wheel, not the PyPI CUDA 13 wheel. The wheel checked on 14 Dec 2026 is Warp 1.20.1 (`py3-none`, so it matches Blender 5.3's Python 3.13):

```powershell
python -m pip install --target .warp https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1+cu12-py3-none-win_amd64.whl
```

Sources: https://github.com/NVIDIA/warp/releases/tag/v1.20.1 and https://nvidia.github.io/warp/stable/user_guide/installation.html. PyPI wheels are CUDA 13.4 and need compute capability 7.5, so on a GTX 1060 they fall back to the CPU. Refuse a run until Warp reports `cuda:0`.

## Run

Close Blender before each launch, run one simulation at a time, and start from the repository root:

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- <build.json> [options]
```

| Option | Effect |
|---|---|
| `--wind` | Ambient wind. A build with `wind.keyframes` (`t`, `speed`, `direction`) uses that schedule on the simulated clock. Otherwise the wind comes from the configuration. |
| `--gravity` | Gravity: rigid bodies for `dynamic` entries and buoyancy when heat is on. |
| `--blower` | Inject the flow specified by each connected source. |
| `--heat` | Temperatures, conduction and advection. |
| `--fire` | Combustion in hot reactive porous cells. Heat goes into the solid. Requires `--heat`. |
| `--cell MM` | Grid spacing in millimetres. |
| `--start` | Start immediately. |
| `--stop-at N` | Save results and exit at frame N. |
| `--shot PATH` | Save a screenshot of the window before exit. |
| `--shot-at FRAME PATH` | Save a screenshot at that frame. Repeat the option for several frames. |
| `--view x y z qw qx qy qz distance` | Override the initial camera (metres, quaternion w x y z). |

With no physics switch the build starts in still air and only the clock runs. Results go to `out/` (git-ignored).

Quick checks:

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- examples/forge_v2.json --wind --gravity --start --cell 40 --stop-at 24 --shot out/shots/q_wind.png
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- examples/forge_full.json --blower --heat --fire --gravity --start --cell 20 --stop-at 24 --shot out/shots/q_fire.png
```

The demo is the same forge with the scanned ground as a height map, the whole coke bed starting at 1000 °C, and a 10 m/s wind that holds from the open end until 3 s, turns toward +Y by 5 s, and holds to 10 s. Cell size 40 mm finishes that run on a 6 GB Pascal card.

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- examples/forge_demo.json --wind --heat --fire --gravity --start --cell 40 --shot-at 24 out/shots/demo_1s.png --shot-at 120 out/shots/demo_5s.png --stop-at 240 --shot out/shots/demo_10s.png
```

## Repository layout

```
examples/    build JSON
parts/       part JSON and materials.json
forgecad.py  engine, kernels, and Blender runner
AGENTS.md    standing rules for a later session
README.md    this file
out/         run output (not tracked)
.warp/       the CUDA 12 Warp wheel (not tracked)
```

The full yard is the scanned ground, the masonry the scan holds up, and a porous crown the wind can pass through. Rebuild those parts from the stored scan fit, then run every switch except the blower:

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- examples/forge_demo.json --yard
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py -- examples/forge_yard.json --wind --heat --fire --gravity --start --cell 40 --shot-at 24 out/shots/yard_1s.png --shot-at 120 out/shots/yard_5s.png --stop-at 240 --shot out/shots/yard_10s.png
```

On this 6 GB Pascal card that cell is about 1.8 million cells and about 9 s a frame. The crown uses canopy drag (`cd` 0.15, leaf area 1 m²/m³; Shaw and Schumann 1992, https://elib.dlr.de/31629/1/bl-47-1992.pdf).

The `.gitignore` is a whitelist. A new file is tracked only if it matches a line starting with `!`.
