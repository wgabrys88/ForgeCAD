# ForgeCAD

ForgeCAD is a generic, shape-agnostic physics engine for physical builds made of real materials. You describe a build in JSON (what each part is made of, where it sits and how it moves), choose which physics to switch on, and watch the result live in Blender. The same engine runs a wall of bricks in the wind, a lump falling through air, or a furnace with a blower, a pipe, a porous fuel bed and a fire. Nothing in the engine knows what a brick, a blower or a forge is; behaviour comes only from data.

## Principles

- **Generic and shape-agnostic.** The engine never contains names or numbers of a particular build. A new part or a new build is added by editing JSON only, never engine code.
- **JSON is the single source of truth.** Builds, parts and materials all live in JSON. Materials use SI units, and every value carries a cited source and its assumptions.
- **Everything is cells with material properties.** The world is one grid. Each cell takes the material of the entry that owns it: solid, porous (with voidage and particle size) or gas. Flow, heat and chemistry read those properties from the cell.
- **Physics is switchable per run.** Wind, blower, heat, fire and gravity are independent switches. Switches that depend on one another say so and refuse to start without their prerequisite. Whatever is switched on is coupled both ways where nature couples it.
- **One shared clock.** All physics advance on the same simulated time. One Blender frame is a fixed slice of simulated time, and Blender waits for the solver. Running slower than real time is fine; running short tests (a few simulated seconds) is the normal way to work.
- **Blender is only the viewer and runner.** It builds meshes from JSON, steps rigid bodies for moving entries, shows the fields, and drives the GPU solver frame by frame. It holds no model data of its own.
- **No text in the 3D viewport.** Live numbers appear only in the ForgeCAD Live sidebar panel (3D View, Item tab).
- **Small, direct code.** Compact object-oriented Python in very few files, no defensive code for cases that never happen, no test suites, a single README. Swappable numbers live in the config module or in JSON.

## Architecture

| Part | Role |
|---|---|
| JSON builds | Entries with a part reference, position, rotation (unit quaternion, wxyz), optional `dynamic` flag, measurement `regions`, and optional `include` of another build with overrides by entry name. Millimetres for geometry. |
| JSON parts | Reusable shapes and their material references: boxes, tubes, holes, granular beds, sources such as blowers. |
| Materials | Thermal, flow and chemical properties in SI units with sources. |
| Model | Loads and merges JSON, resolves poses, voxelises entries into cells. |
| Flow engine | GPU lattice Boltzmann solver for air (D3Q19, regularized collision, Smagorinsky turbulence, sponge boundaries, moving walls, porous drag, sources). |
| Thermal engine | Gas and solid temperature, conduction, gas-solid exchange, oxygen transport and combustion on the same grid and time step as the flow. |
| Config | The one place for swappable numbers and defaults. |
| Measured scan | Optional `scan` object on a build: mesh and camera paths, the part whose sizes set the scale, and a stored transform. The mesh is a reference skin. It is not voxelised. |
| Blender runner | Command-line options, rigid bodies, the 3D field, the Live sidebar panel, saving and exit codes. |

Coupling: flow carries heat and oxygen; temperature changes gas properties and drag; burning depends on solid temperature and oxygen and releases heat into the solid, which the gas then receives by exchange. Buoyancy is the gravity switch. Moving solids change the occupied cells and push the air. Every energy and mass balance is reported in the run log.

The viewer draws the scan with its own textures, the JSON parts with materials from the JSON, and the warm or fast gas as cubes. Live shading is EEVEE. A Cycles still, when requested, uses the GPU; on Pascal, CUDA is the faster of CUDA and OptiX, and denoising stays on the CPU. Paths in the scan entry may use `%USERPROFILE%`. A decimated copy is cached under `%LOCALAPPDATA%/ForgeCAD/scan-cache`. `--align` fits the transform again; otherwise a stored scale is applied.

## GPU route

The solver runs on the GPU through NVIDIA Warp (CUDA). Use the Warp wheel whose CUDA version your GPU supports; older cards such as Pascal (compute capability 6.x) need a CUDA 12 build, not the newest default. The CUDA 12 wheel checked on 14 Dec 2026 is Warp 1.20.1 (Python 3.11+, `py3-none`, so it matches Blender 5.3's Python 3.13): `pip install --target .warp https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1+cu12-py3-none-win_amd64.whl`. CUDA 12 covers compute capability 5.2 and up, which includes Pascal 6.1. Linux and Windows PyPI wheels since Warp 1.18.0 (5 Oct 2026) are CUDA 13.4 and need compute capability 7.5 for CUDA acceleration, so on Pascal they run on the CPU only. Sources: https://nvidia.github.io/warp/stable/user_guide/installation.html and https://nvidia.github.io/warp/stable/user_guide/compatibility.html. Blender's bundled Python imports Warp from that `.warp` folder, and a local `.venv` can hold the same wheel for scripts outside Blender. Both folders are git-ignored.

## Run

Close Blender before each launch, run one simulation at a time, and start from the repository root:

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python scripts/forgecad_live.py -- <build.json> [options]
```

| Option | Effect |
|---|---|
| `--wind` | Ambient wind. A build with `wind.keyframes` (`t`, `speed`, `direction`) uses that schedule on the simulated clock. Otherwise the wind comes from the configuration. |
| `--gravity` | Gravity: rigid bodies for `dynamic` entries and every other gravity effect. |
| `--blower` | Inject the flow specified by each connected source. |
| `--heat` | Temperatures, conduction and advection. |
| `--fire` | Combustion in hot reactive porous cells. Heat goes into the solid. Requires `--heat`. |
| `--cell MM` | Grid spacing; smaller cells are finer and slower. |
| `--start` | Start immediately. |
| `--stop-at N` | Save results and exit at frame N. Any runtime error ends Blender with a non-zero exit code. |
| `--shot PATH` | Save a screenshot of the window before exit. |
| `--shot-at FRAME PATH` | Save a screenshot at that frame. Repeat the option for several frames. |
| `--still PATH` | Also save a Cycles GPU still. |
| `--gpu CUDA\|OPTIX` | Device for that still. Default `CUDA`. |
| `--view x y z qw qx qy qz distance` | Override the initial camera (metres, quaternion w x y z). |
| `--align` | Fit the scan transform again instead of applying the stored one. |
| `--write-back` | Also save results into the launched build on stop. |

With no physics switch the build starts in still air and only the clock runs. Results of a run go to `out/` (git-ignored): the saved fields, the per-frame log and screenshots. In the sidebar panel, **Save results** stores measured state, and **Save edited poses** writes moved positions back to the build while stopped.

Quick checks, from the repository root, one at a time:

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python scripts/forgecad_live.py -- examples/forge_v2.json --wind --gravity --start --cell 40 --stop-at 24 --shot out/shots/q_wind.png
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python scripts/forgecad_live.py -- examples/forge_full.json --blower --heat --fire --gravity --start --cell 20 --stop-at 24 --shot out/shots/q_fire.png
```

The demo is the same forge with the scanned ground as a height map, the whole coke bed starting at 1000 °C, and a 10 m/s wind that holds from the open end until 3 s, turns toward +Y by 5 s, and holds to 10 s. Cell size 40 mm is the one that finishes that run on a 6 GB Pascal card; 20 mm is about 5.2 million cells and about 47 s a frame. Wind alone keeps the bed burning, so the command does not turn the blower on.

```powershell
& "<path-to>\blender.exe" --window-geometry 553 0 1371 1031 --python-exit-code 1 --python scripts/forgecad_live.py -- examples/forge_demo.json --wind --heat --fire --gravity --start --cell 40 --shot-at 24 out/shots/demo_1s.png --shot-at 72 out/shots/demo_3s.png --shot-at 120 out/shots/demo_5s.png --stop-at 240 --shot out/shots/demo_10s.png
```

## Repository layout

```
examples/   build JSON files
parts/      part JSON files and materials.json
forgecad/   engine package
scripts/    Blender entry point
README.md   this file
.gitignore  whitelist: everything is untracked unless listed here
out/        run output (not tracked)
```

The `.gitignore` is a whitelist. A new file is tracked only if it matches a line starting with `!`; to track a new kind of file, add its pattern there.
