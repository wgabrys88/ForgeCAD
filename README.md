# ForgeCAD

Real-time GPU-accelerated 3D computational fluid dynamics (CFD) and coupled thermal/combustion engine running live inside **Blender 5.3** on **NVIDIA Warp**.

![ForgeCAD GPU CFD Showcase](docs/showcase.gif)

*Auto-playing 3-scene showcase reel: photogrammetry forge scan wind (24+ live FPS), brick forge combustion with a forced-air tuyere jet (2-level 1:2 nested thermal + combustion), and house courtyard airflow. Render the full 1280×720 24 fps H.264 MP4 locally with `python showcase.py --reel`.*

---

## Verified Phase 2 Benchmarks

Measured on **NVIDIA GeForce GTX 1060 6GB** (`sm_61`, Blender 5.3.1, NVIDIA Warp 1.20.1, CUDA 12.9) using `python verify.py` (full 5-scene regression suite with both `--wind-smoke` and `--wind-streamlines` enabled):

| Scenario | Mesh | Grid (Coarse → Fine, 1:2 Nested) | Total Cells | GPU FPS | Sim FPS | Live FPS | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `scan-normal` | `texturedMesh-cropped.obj` | 50 mm → 25 mm | 461,028 | **29.26** | **24.14** | **24.14** | `AirLookGPU` 11.8 ms, async VDB 0.06 ms |
| `scan-wide` | `texturedMesh-cropped.obj` | 50 mm → 25 mm | 461,028 | **29.26** | **24.19** | **24.18** | Wide framing (`--view-distance-scale 2.8`) |
| `forge` | `forge-cuda.obj` | 100 mm → 50 mm | 502,856 | **4.29** | **3.76** | **3.76** | Nested coupled thermal + combustion, 2.4× longer wake |
| `house` | `house.obj` | 70 mm → 35 mm | 1,790,502 | **8.57** | **7.39** | **7.39** | Cell-budgeted fine box (5.8× faster than `093b367`) |
| `cube` | `MESH-CUBE.obj` | 50 mm → 25 mm | 1,577,646 | **9.33** | **8.33** | **8.33** | Studio airflow benchmark |

> **High-resolution stress test:** `forge-cuda.obj --cell 25` (nested 50 mm → 25 mm coupled thermal + combustion, 2,290,672 total cells, 172 fine substeps/frame) also runs finite and clean within 6 GB VRAM (0.48 live FPS).

---

## Key Capabilities

- **GPU D3Q19 MRT-LBM + Smagorinsky LES:** Multi-relaxation-time lattice Boltzmann fluid solver (`smagorinsky = 0.14`, `lattice_speed = 0.085`) in NVIDIA Warp using a `float16` deviation SoA layout and CUDA graph capture.
- **2-Level `1:2` Nested Grid Refinement:** Automatic coarse/fine nesting (`plan_nested_grids`) for **both** isothermal airflow and coupled thermal + combustion, with coarse-to-fine ghost prolongation, 2× fine substeps, fine-to-coarse restriction, and scenario-agnostic fine-cell budgeting for large meshes.
- **Coupled Thermal, Radiation & Combustion:** Solid/gas heat conduction, P1 radiative transfer, temperature-dependent material curves (`Soil`, `Firebrick`, `Charcoal`, `Steel`), solid fuel devolatilization, gas-phase oxidation, blackbody incandescence (`> 380 °C`), and light-absorbing charcoal soot.
- **Scenario-Agnostic Forced-Air Jet / Inlet Primitive:** Inject directed airflow, thermal plumes, and oxygen into any mesh via CLI (`--jet x,y,z,dx,dy,dz,radius_m,speed_ms[,temp_c]`), `world.json`, or the live Blender N-panel. Injects C¹ radial momentum, enthalpy, and O₂ on both coarse and fine GPU grids (zero overhead when inactive), renders a metallic nozzle gizmo (`JetNozzles`), and seeds jet streamlines and smoke in both calm and windy scenes.
- **GPU Visualization & Async OpenVDB Pipeline:**
  - Fused `AirLookGPU` kernel composites coarse + fine thermal fire emission, charcoal soot, and wind smoke directly on GPU.
  - Background writer thread in `AirVolume` streams `.vdb` frames asynchronously with deterministic flush on shutdown/capture.
  - Batched `StreamlinesGPU` traces 5-stop Turbo velocity streamlines with C¹ horizon-to-horizon analytic far-field extensions and builds 5-sided tube meshes on GPU with in-place Blender mesh reuse.

---

## Architecture

| File | Lines | Responsibility |
| --- | ---: | --- |
| `nvidia.py` | 3,078 | GPU D3Q19 MRT-LBM solver, coupled thermal/combustion/P1 radiation, 2-level `1:2` nested grid coupling, forced-air jet injection, `TracerGPU`, `AirLookGPU`, `StreamlinesGPU` |
| `viz.py` | 1,295 | Procedural PBR & blackbody incandescence shaders, `AirVolume` (async OpenVDB writer), `JetNozzles`, `WindStreamlines`, `WindSmokeTracer`, `EnvironmentHeat`, `View` & camera orbit |
| `domain.py` | 951 | `Config`, `Material`, `Jet`, `Scene`, `world.json` loader, `Grid` & `plan_nested_grids`, `Occupancy` voxelization, `Tables`, `Profiler` |
| `engine.py` | 830 | `Application` lifecycle, rigid-body `Dynamics`, CLI `arguments()`, TCP server (`--serve`), deterministic frame recording (`--record-dir`), Blender N-panel (`Sidebar` & operators) |
| `showcase.py` | 311 | Standalone single-scene & 3-scene `--reel` cinematic MP4 recorder (FFmpeg H.264 with Blender VSE fallback) |
| `verify.py` | 270 | One-command 5-scene regression & FPS floor benchmark runner |
| `forgecad.py` | 56 | Blender entrypoint & `--send` TCP client |
| `world.json` | 47 | Default environment, material property curves, and visualization presets |

---

## Quick Start

### 1. Run any `.obj` mesh interactively in Blender
```powershell
& "C:Program FilesBlender FoundationBlender 5.3lender.exe" --python forgecad.py -- path	omesh.obj --start --wind-smoke --wind-streamlines --panel
```

### 2. Add a forced-air jet / tuyere inlet
```powershell
& "C:Program FilesBlender FoundationBlender 5.3lender.exe" --python forgecad.py -- forge-cuda.obj --cell 50 --start --wind-smoke --wind-streamlines --jet -1.65,0.0,0.95,1,0,0.05,0.09,8.0 --panel
```
`--jet` format: `X,Y,Z,DX,DY,DZ,RADIUS_M,SPEED_MS[,TEMP_C]` (repeatable for multiple jets; omit `TEMP_C` to inject ambient air).

### 3. Run the 5-scene regression & benchmark suite
```powershell
python verify.py
# Faster smoke pass or single scenario:
python verify.py --quick
python verify.py --only scan-normal,forge
```

### 4. Record a 1280×720 24 fps H.264 showcase MP4
```powershell
# Full 3-scene showcase reel (texturedMesh-cropped.obj, forge-cuda.obj + tuyere jet, house.obj):
python showcase.py --reel --out _view/forgecad_showcase.mp4

# Single-scene recording (extra flags after -- pass through to forgecad.py):
python showcase.py house.obj --frames 120 --orbit 12 --out _view/house.mp4 -- --cell 25
```

---

## CLI Reference (`forgecad.py -- ...`)

| Flag | Description |
| --- | --- |
| `target` | Path to input `.obj` mesh (multi-body meshes can encode material & initial temperature in object names) |
| `--cell MM` | Fine cell size in mm (default `20.0`, must be `(0, 400)`) |
| `--material NAME` / `--temperature C` | Override default material or initial temperature for plain meshes |
| `--start` / `--panel` | Start simulation immediately / open the ForgeCAD N-panel sidebar |
| `--calm` | Zero ambient wind |
| `--wind-speed MS` / `--wind-angle DEG` | Override wind speed (m/s) and direction (degrees) |
| `--wind-streamlines` / `--wind-smoke` | Enable GPU velocity streamlines and volumetric wind smoke |
| `--wind-smoke-color R,G,B|#RRGGBB` / `--wind-smoke-opacity 0..1` | Style volumetric wind smoke |
| `--jet X,Y,Z,DX,DY,DZ,R,SPEED[,TEMP_C]` | Add a forced-air jet / inlet (repeatable) |
| `--no-refine` | Disable 2-level `1:2` nested grid refinement (force single uniform grid) |
| `--view-azimuth DEG` / `--view-elevation DEG` / `--view-distance-scale K` | Override initial camera framing |
| `--orbit DEG_PER_SEC` | Continuous camera orbit speed (degrees/second) |
| `--shot PATH` / `--shot-at FRAME PATH` | Save a rendered PNG at finish or at specific simulation frames |
| `--record-dir DIR` / `--record-every N` / `--record-warmup N` | Deterministic PNG sequence recording (`--record-width`, `--record-height`) |
| `--stop-at FRAME` / `--wall SECONDS` / `--profile PATH` | Stop conditions and JSON stage-timing profile export |
| `--serve [PORT]` / `--send [--port PORT] ...` | Keep Blender resident on TCP port (default `47420`) and dispatch scenes via `python forgecad.py --send ...` |

### Live Blender N-Panel (`View3D → Sidebar → ForgeCAD`)
- **Playback:** Start / Pause / Resume.
- **Wind Visualization:** Toggle Streamlines, toggle Smoke, live smoke color & opacity sliders, and wind direction rotation buttons.
- **Camera:** Toggle live orbit.
- **Forced-Air Jet:** Enable/disable jet live, adjust XYZ position, direction vector, nozzle radius (m), speed (m/s), and ambient vs. custom temperature (°C).

### `world.json`
Defines default `world` settings (`ambient_c`, `default_material`, `ground`, `sun`, `sky_light`, `wind`, `orbit_deg_s`, optional `jets`), `materials` with temperature-dependent `cp` / `conductivity` curves and combustion parameters, and `visuals` (brick/tile/ground/grain shaders, Planck blackbody glow stops, 5-stop Turbo streamline palette, and OpenVDB volume settings). A per-mesh `world.json` beside an `.obj` deep-merges over the repository default.

---

## Cornerstone Renders

| Forced-Air Tuyere Jet + Combustion | Forge Combustion in Wind |
| :---: | :---: |
| ![Forge Tuyere Jet](docs/forge-tuyere-jet.png) | ![Forge Combustion Wind](docs/forge-combustion-wind.png) |

| Photogrammetry Scan — Normal Wind | Photogrammetry Scan — Wide Far-Field |
| :---: | :---: |
| ![Scan Normal Wind](docs/scan-normal-wind.png) | ![Scan Wide Wind](docs/scan-wide-wind.png) |

| House Courtyard Airflow | Studio Cube Airflow |
| :---: | :---: |
| ![House Airflow](docs/house-airflow.png) | ![Cube Studio Airflow](docs/cube-studio-airflow.png) |

---

## Requirements & Hardware Tested

- **OS:** Windows 10/11 (64-bit)
- **Blender:** Blender 5.3.1 (bundled Python 3.13)
- **GPU & CUDA:** NVIDIA GeForce GTX 1060 6GB (`sm_61`), CUDA Toolkit 12.9, Driver 13.0
- **Compute Backend:** `warp-lang` (`NVIDIA Warp 1.20.1`) installed into Blender's Python environment
- **Host Python:** Python 3.11+ for `verify.py` and `showcase.py`
- **Video Encoding:** `ffmpeg` on `PATH` for fast H.264 MP4 encoding in `showcase.py` (falls back to Blender's built-in VSE encoder automatically if `ffmpeg` is absent)
