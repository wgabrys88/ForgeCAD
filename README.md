# ForgeCAD

**Real-time GPU multiphysics airflow, thermal, and combustion simulation inside Blender — powered by NVIDIA Warp CUDA.**

ForgeCAD takes any triangle mesh (`.obj` — CAD export, architectural model, or outdoor photogrammetry 3D scan), voxelizes it directly on the GPU, solves 3D sparse Lattice Boltzmann fluid dynamics (D3Q19 LBM) coupled with conduction, thermal radiation, devolatilization, and gas-phase combustion, and renders the live results inside Blender 5.3 EEVEE with native OpenVDB volumes and GPU-integrated velocity streamlines.

Everything in ForgeCAD is **100% scenario-agnostic**: a single unified physics, domain, and visual pipeline handles plain geometry, multi-material combustion scenes, and million-triangle photogrammetry scans without scene-specific code or hardcoded presets.

---

## Visual Showcase

All five renders below were produced directly by ForgeCAD on the reference machine (NVIDIA GeForce GTX 1060 6GB, Blender 5.3.1, NVIDIA Warp 1.20.1) at commit `ead2619`.

### 1. Coupled Combustion, Fire, Soot & Wind (`forge-cuda.obj`)
![Coupled combustion and wind on forge-cuda.obj](docs/forge-combustion-wind.png)
*50 mm extended thermal domain (`100×72×86`, 619,200 cells): blackbody incandescent fire strictly above 380 °C, dark charcoal light-absorbing combustion soot (`spent`), automatic wind-mist suppression inside combustion plumes (`exp(-3.8 * comb_d)`), 5-stop Turbo velocity streamlines, universal box-free volume fade, and a clean 1 m metric studio floor.*

### 2. Outdoor Photogrammetry Scan — 25 mm Nested Airflow (`texturedMesh-cropped.obj`)
![25 mm nested airflow on texturedMesh-cropped.obj](docs/scan-normal-wind.png)
*Real outdoor brick-forge photogrammetry scan (`112 MB` textured `.obj`) solved with 2-level `1:2` nested local refinement (`121×68×33` @ 50 mm coarse + `94×72×28` @ 25 mm fine = 461,028 cells): smooth 25 mm GPU OpenVDB wind smoke from a continuous feathered sheet emitter, Turbo velocity streamlines, and automatic interior cavity seeding.*

### 3. Wide Zoom — Extended Wake & Zero-Cost Horizon-to-Horizon Flow (`texturedMesh-cropped.obj`)
![2.8x wide view showing extended wake and zero-cost far-field continuation](docs/scan-wide-wind.png)
*2.8× zoomed-out view of the same scan: asymmetric wind-aligned wake extension (`~4.8× L` downwind) resolves downstream turbulence, while C¹-smooth analytic far-field continuation extends streamlines horizon-to-horizon (`≥ 24 m`) with pure-analytic far-lateral ambient lines at zero extra solver cost. The OpenVDB volume fades smoothly to zero before any domain wall, eliminating visible bounding-box edges.*

### 4. Scenario-Agnostic Architectural Airflow (`house.obj`)
![25 mm nested airflow around house.obj](docs/house-airflow.png)
*Multi-body architectural model (`121×90×89` @ 50 mm coarse + `200×152×170` @ 25 mm fine = 6,137,210 nested cells): identical solver, emitter, and streamline pipeline with zero scene-specific configuration.*

### 5. Zero-Config Plain Mesh & Studio Floor (`MESH-CUBE.obj`)
![Plain untagged cube airflow on studio floor](docs/cube-studio-airflow.png)
*Untagged plain `.obj` loaded with default material and ambient wind: confirms clean flow separation, consistent Turbo streamline coloring, and the radially feathered dark-slate 1 m studio floor.*

---

## Architecture & Physics Pipeline

ForgeCAD separates GPU physics from Blender presentation cleanly across four tracked source/config files (**4,635 lines** total):

| Layer | File | Lines | Responsibility |
| :--- | :--- | ---: | :--- |
| **Entry & Client** | `forgecad.py` | 56 | Blender startup, UI/operator registration, `--send` TCP client for warm server mode |
| **App, Scene & Visuals** | `engine.py` | 2,563 | CLI, `world.json` loader, OBJ classification, domain & nested-grid planner, Blender EEVEE scene/N-panel/orbit camera, `AirVolume` (OpenVDB), `WindStreamlines`, `WindSmokeTracer`, `Profiler`, TCP server |
| **CUDA Physics & Viz Kernels** | `nvidia.py` | 1,969 | NVIDIA Warp GPU voxelizer, sparse D3Q19 LBM, 2-level nested coupling, coupled thermal/radiation/combustion kernels, CUDA graph capture, `TracerGPU`, `StreamlinesGPU`, GPU trilinear upsampling |
| **World & Material Config** | `world.json` | 47 | Ambient defaults, 4 physical materials (`Soil`, `Firebrick`, `Charcoal`, `Steel`), shader/OpenVDB/streamline visual parameters |

### 1. GPU Mesh Voxelization & Automatic Physics Gating
- **GPU BVH Voxelizer (`nvidia.py:sample_mesh`, `sample_mesh_ids`):** Converts arbitrary triangle meshes into volumetric solid/porous occupancy directly on CUDA without external voxel libraries.
- **Automatic Physics Gating (`engine.py:scene_physics_flags`):** Inspects all body temperatures and material properties at startup:
  - **Isothermal flow:** When all bodies match ambient temperature and no self-igniting fuel is present, thermal conduction, radiation, devolatilization, and combustion kernels are skipped completely (`0` launches/frame) and `paces()` sizes substeps from wind speed rather than buoyancy free-fall.
  - **Coupled thermal & combustion:** When temperature contrast or combustible material above ignition temperature is present, the full coupled solver activates automatically (`temperatures`, `radiate`, `devolatilize`, `exchange`, plus buoyancy-coupled `flow`).

### 2. Sparse D3Q19 LBM & 2-Level Nested Local Refinement
- **FP16-Deviation SoA Storage (`nvidia.py:flow_interior`, `flow_boundary`):** Stores lattice populations as half-precision deviations `g_q = f_q - w_q` in Structure-of-Arrays layout, halving global memory traffic while preserving equilibrium precision.
- **Split Interior / Boundary Kernels & CUDA Graphs:** Active fluid cells are partitioned into pure interior cells and boundary/solid-adjacent cells so the interior kernel runs branch-free. Full multi-substep frame bursts are captured into a CUDA graph (`Solver`), cutting host launch overhead dramatically (e.g., `67.02 ms` ungraphed → `34.12 ms` graphed on the scan benchmark).
- **Smagorinsky LES Turbulence:** Sub-grid eddy viscosity (`smagorinsky = 0.14`) stabilizes high-Reynolds wakes at practical voxel sizes.
- **Scenario-Agnostic `1:2` Nested Refinement (`engine.py:plan_nested_grids`, `nvidia.py:coarse_to_fine`, `fine_to_coarse`):** For isothermal runs (unless `--no-refine` is passed), ForgeCAD automatically places a fine grid (`cell_mm`, e.g., `25 mm`) tightly around the subject and near-wake inside a `2×` coarser outer grid (`50 mm`), running 2 fine substeps per coarse substep with conservative restriction/prolongation whenever the nested work ratio beats a uniform fine grid.

### 3. Extended Wake Domain & Zero-Cost Analytic Far-Field
- **Asymmetric Wake Domain (`engine.py:domain_margins`):** Computes characteristic wake length `L = clip(max(span_z, 0.45 * min(span_x, span_y)), 400 mm, 2200 mm)` and extends margins downwind (`~4.8× L`, min `1800 mm`), upwind (`~1.3× L`), laterally (`~1.35× L`), and upward (`2.0× L` thermal / `1.5× L` isothermal), subject to a single cell-budget binary search so VRAM stays bounded for any mesh scale. Underground soil depth is dynamically capped (`min(full_depth, max(300 mm, 4*dx))` thermal, `2*dx` isothermal) so soil never wastes air-domain cells.
- **Quantitative Wake Decay Logging (`engine.py:report_wake_decay`):** Automatically logs p90 velocity-perturbation decay across near, mid, and exit wake stations on each slice.
- **C¹ Analytic Far-Field Streamlines (`engine.py:WindStreamlines`):** Streamlines are integrated on the GPU with RK2 (`StreamlinesGPU`) across both coarse and fine nested grids, seeded from an upwind rake (`19×5`) plus interior cavity seeds (`90` target) traced forward and backward. Any streamline entering or exiting an open boundary is extended upstream and downstream (`≥ 24 m` horizon-to-horizon) via closed-form exponential relaxation toward steady background wind `u_∞`, paired with pure-analytic far-lateral ambient lines — zero extra solver work.

### 4. Unified Box-Free Volumetric & Visual Pipeline
Modeled on pro CFD/combustion visualization conventions (FDS/Smokeview, Houdini Pyro, ParaView/Ansys EnSight) so every physical layer is unmistakable at a glance:
- **Universal Box-Free Fade (`engine.py:_volume_fade_envelope`):** Every volumetric field (`density` and `glow` for fire, soot, vapor, fuel, and wind smoke) is multiplied by a cached 3D smoothstep envelope (`10%` lateral margin, `14%` top margin, plus `10%` bottom margin when ground is disabled) so no rectangular volume box can appear on any physics layer.
- **25 mm GPU OpenVDB Wind Smoke (`nvidia.py:TracerGPU`, `engine.py:WindSmokeTracer`):** Advects virtual dye entirely on the GPU at `air_voxel_mm = 25 mm` using a continuous C¹ feathered sheet emitter (`_tracer_build_emitter`), MacCormack advection (`_tracer_maccormack`), 3D air-masked smoothing (`_tracer_smooth_3d`), and solid-bleed padding (`into_solids_gpu`).
- **Physically Distinct Combustion Layers (`engine.py:air_look`):**
  - **Incandescent fire:** Blackbody emission strictly above `380 °C` over ambient (`heat_stops: 380 → 1380 °C`), plus gas-phase flame reaction glow.
  - **Combustion soot:** Dark charcoal light-absorbing smoke driven by oxygen depletion (`spent`, zero emission).
  - **Combustion priority:** Wind mist automatically attenuates by `exp(-3.8 * comb_d)` wherever real fire, soot, vapor, or fuel exists so diagnostic wind smoke never obscures real combustion plumes.
- **5-Stop Turbo Velocity Streamlines (`world.json:stream_stops`, `stream_rgb`):** Maps `|u| / |u_∞|` (`0.05 → 1.35`) across deep blue → cyan → green → amber → orange.
- **Studio Floor & Decoupled Camera (`engine.py:View`):** Clean dark-slate studio floor with subtle 1 m metric grid lines and radial alpha fade, paired with a 30 Hz decoupled camera orbit timer (`--orbit`).

---

## Verified Performance & Optimization Progression

### Reference Hardware & Software Stack (Verified Live)
- **GPU:** NVIDIA GeForce GTX 1060 6GB (`6144 MiB`, `sm_61`, Driver `581.57`, CUDA Driver `13.0` / Toolkit `12.9`)
- **CPU / RAM:** Intel Core i7-4790S @ 3.20 GHz, 31.9 GB RAM
- **Runtime:** Blender `5.3.1` (bundled Python `3.13.13`, NumPy `2.3.4`), NVIDIA Warp `1.20.1`

### Metric Definitions
All numbers below come directly from `--profile` JSON dumps (`_view/unify_*_prof.json`) at `24 FPS` simulation rate:
- **GPU FPS:** `1000 / graphed_frame_ms` — pure CUDA-graphed solver speed per simulated frame.
- **Sim FPS:** `1000 / (solver_burst_gpu / frames_per_slice)` — solver wall speed per simulated frame including host dispatch/sync.
- **Live FPS:** `1000 / (solve_slice_total / frames_per_slice)` — full interactive EEVEE loop per simulated frame (GPU solver + GPU tracer + `air_look` + OpenVDB write/reload + GPU streamlines + Blender mesh rebuild).

### Current Verified Benchmarks (`ead2619`, `--wind-smoke --wind-streamlines`)

| Scenario | Grid & Mode | Cells | Substeps / Frame | GPU FPS (`ms`) | Sim FPS (`ms`) | Live FPS (`ms`) | Burst MLUPS | Flow BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`texturedMesh-cropped.obj`** | 25 mm nested (`121×68×33` @ 50 mm + `94×72×28` @ 25 mm) | 461,028 | 32 coarse / 64 fine | **29.31** (`34.12`) | **20.46** (`48.89`) | **13.84** (`72.28`) | 177.73 | 58.07 GB/s |
| **`forge-cuda.obj`** | 50 mm uniform thermal + combustion (`100×72×86`) | 619,200 | 87 | **3.72** (`268.67`) | **3.69** (`270.88`) | **2.81** (`356.36`) | 198.87 | 62.86 GB/s |
| **`house.obj`** | 25 mm nested (`121×90×89` @ 50 mm + `200×152×170` @ 25 mm) | 6,137,210 | 32 coarse / 64 fine | **1.78** (`563.15`) | **1.74** (`575.56`) | **1.27** (`787.31`) | 53.89 | 68.84 GB/s |

### Optimization & Visual Unification History (`f361b66` → `ead2619`)

| Commit | Milestone | Key Engineering Change |
| :--- | :--- | :--- |
| `736d5a2` / `f843189` | Opt-in Profiler | Added `--profile PATH` full-pipeline and per-kernel GPU timing JSON |
| `964282c` | Tier 1A | `foreach_set` streamline meshes, cached cavity mask, dirty-checked kelvin, fast `air_look` |
| `4c25307` | Tier 1B+1C | Scenario-agnostic thermal gating, fluid-height `paces()`, dynamic isothermal ground depth |
| `653d70a` | Tier 2 | Sparse D3Q19 LBM with FP16-deviation SoA, split interior/boundary kernels, GPU RK2 streamlines |
| `f0b6142` | Tier 3 | Scenario-agnostic 2-level `1:2` nested local LBM refinement |
| `b50b4d5` | Tier 4 | Code cleanup, 30 Hz decoupled camera orbit, feathered showcase backdrop |
| `8994c86` | Smooth 25 mm OpenVDB | Replaced discrete nozzle comb with continuous GPU sheet emitter + live color/opacity controls (`223,776` cells tight box → `38.80 GPU / 36.07 sim / 29.85 live FPS`) |
| `dba862d` | Extended Wake Domain | Asymmetric `~4.8× L` downwind wake (`461,028` cells, 5.1× volume) + zero-cost C¹ analytic far-field streamlines (`29.36 GPU / 24.00 sim / 14.72 live FPS`) |
| `8b8d944` / `ead2619` | Unified Box-Free Visuals | Universal `_volume_fade_envelope`, blackbody fire `>380 °C`, dark charcoal soot, 1 m studio floor, Turbo streamlines; removed legacy `stir`/radiation air-glow (`air_look_cpu` **-35%**: `145.94 → 95.06 ms`, `vdb_build_write_disk` **-36%**: `92.04 → 58.87 ms`) |

---

## Quick Start & Commands

### Prerequisites
1. **Blender 5.3+** with an NVIDIA CUDA-capable GPU.
2. **NVIDIA Warp** installed into Blender's bundled Python:
   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe" -m pip install warp-lang
   ```

### Common Launch Commands
Replace `$BLENDER` with your Blender executable (e.g., `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`).

```powershell
# 1. Interactive photogrammetry scan with 25 mm nested airflow, smooth wind smoke & streamlines
& $BLENDER --python forgecad.py -- texturedMesh-cropped.obj --cell 25 --wind-streamlines --wind-smoke --panel --start

# 2. Coupled thermal + combustion + wind on a tagged multi-body forge scene
& $BLENDER --python forgecad.py -- forge-cuda.obj --cell 50 --wind-streamlines --wind-smoke --panel --start

# 3. Wide 2.8x zoomed-out verification screenshot + performance profile JSON
& $BLENDER --python forgecad.py -- texturedMesh-cropped.obj --cell 25 --wind-streamlines --wind-smoke --view-distance-scale 2.8 --orbit 0 --stop-at 65 --shot _view\scan_wide.png --profile _view\scan_prof.json --start

# 4. Custom wind smoke color and opacity on any plain OBJ
& $BLENDER --python forgecad.py -- MESH-CUBE.obj --cell 25 --wind-streamlines --wind-smoke --wind-smoke-color "#38C8B8" --wind-smoke-opacity 0.25 --start
```

### Warm Server Mode (`--serve` / `--send`)
Keep Blender and compiled Warp kernels resident in memory across rapid iterations:

```powershell
# Terminal 1: start warm server on 127.0.0.1:47420
& $BLENDER --python forgecad.py -- --serve

# Terminal 2: send a simulation job (prints JSON reply; exit 0 on ok)
python forgecad.py --send forge-cuda.obj --cell 50 --wind-streamlines --wind-smoke --stop-at 60 --shot _view\out.png --start

# Shut down cleanly
python forgecad.py --send quit
```

---

## Complete CLI Reference

Verified directly against `engine.py:arguments()` and `forgecad.py:_send_client()`. Pass all ForgeCAD flags after Blender's `--` separator.

| Flag | Type / Format | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | positional `.obj` | required (unless `--serve`) | Path to input `.obj` mesh (relative to repo root or absolute) |
| `--cell` | `FLOAT` (mm) | `20.0` | Target finest voxel size in mm (`0 < cell < 400`) |
| `--material` | `NAME` | `world.json` (`Firebrick`) | Default material name for untagged plain OBJs |
| `--temperature` | `FLOAT` (°C) | `world.json` (`14.0`) | Override initial body temperature in °C |
| `--calm` | flag | off | Disable ambient wind (`0 m/s`) |
| `--wind-speed` | `FLOAT` (m/s) | `2.4` | Ambient wind speed (`>= 0`) |
| `--wind-angle` | `FLOAT` (deg) | `0.0` | Ambient wind azimuth in degrees |
| `--wind-streamlines` | flag | off | Enable GPU RK2 streamlines + C¹ analytic far-field continuation |
| `--wind-smoke` | flag | off | Enable 25 mm GPU MacCormack OpenVDB wind smoke volume |
| `--wind-smoke-color` | `R,G,B` or `#RRGGBB` | `[0.58, 0.78, 0.96]` | Wind smoke RGB tint (`0..1` floats or hex) |
| `--wind-smoke-opacity` | `FLOAT` (`0..1`) | `0.22` | Wind smoke opacity factor |
| `--no-refine` | flag | off | Disable 2-level nested refinement; force uniform grid at `--cell` |
| `--start` | flag | off | Start simulation immediately on launch |
| `--panel` | flag | off | Open the ForgeCAD N-panel sidebar on launch |
| `--view-azimuth` | `FLOAT` (deg) | auto | Override initial camera azimuth |
| `--view-elevation` | `FLOAT` (deg) | auto | Override initial camera elevation |
| `--view-distance-scale` | `FLOAT` (`> 0`) | `1.0` | Multiply automatic bounding-box camera distance (e.g. `2.8` for wide view) |
| `--orbit` | `DEG_PER_SEC` | `6.0` | Decoupled 30 Hz camera orbit speed (`0` disables) |
| `--shot` | `PATH` | none | Save viewport screenshot when the run finishes |
| `--shot-at` | `FRAME PATH` | none (repeatable) | Save viewport screenshot at specific simulation frame |
| `--stop-at` | `INT` | none | Stop simulation after reaching frame `N` |
| `--wall` | `SECONDS` | none | Stop simulation after wall-clock seconds |
| `--serve` | `[PORT]` | `47420` when passed | Run persistent TCP job server on `127.0.0.1:PORT` |
| `--profile` | `PATH` | none | Write full pipeline & per-kernel GPU timing JSON |
| `--send` | client mode | port `47420` | Send job args or `quit` to a running `--serve` instance (`forgecad.py --send [--port PORT] ...`) |

---

## Live Blender N-Panel Controls

Open the **ForgeCAD** tab in Blender's 3D Viewport sidebar (`N`, or launch with `--panel`):
- **Playback:** `Start` / `Pause` / `Resume`, live `Frame` counter, and `Solved X.XX s` simulation clock.
- **Wind Visualization:**
  - `Streamlines` and `Smoke Tracer` toggles.
  - Live **Color** picker and **Opacity** slider — updates the OpenVDB volume immediately without re-simulating.
  - Wind speed/angle readout with `-45`, `180`, and `+45` direction buttons.
- **Camera:** `Orbit On` / `Orbit Off` toggle for the 30 Hz decoupled camera orbit.

---

## Scene Configuration (`world.json`) & OBJ Conventions

### `world.json` & Per-Mesh Sidecars
`engine.py:load_world()` loads `world.json` from the repo root and deep-merges an optional `<mesh_stem>.world.json` sidecar next to the input `.obj`. Top-level sections:
- `world`: `ambient_c`, `default_material`, `ground` (`enabled`, `material`, `margin_m`, `depth_m`), `sun`, `sky_light`, `wind` (`speed`, `angle`), `orbit_deg_s`.
- `materials`: Physical property curves (`density`, `cp`, `conductivity`, `emissivity`, `roughness`, `color`, `finish`, plus optional porous/combustion fields `void`, `particle_mm`, `heating_value`, `ignition_c`, `hot_c`, `rate`). Built-in materials: `Soil`, `Firebrick`, `Charcoal`, `Steel`.
- `visuals`: Brick/tile/grain shader settings, `ground` studio floor (`base`, `grid`, `cell_m`, `line_m`), Planck incandescence & `heat_stops`/`heat_colors`, Turbo `stream_stops`/`stream_rgb`, and OpenVDB/tracer parameters (`air_voxel_mm`, `air_pad`, `air_reach`, `air_floor`, `air_files`, `air_cache_mb`, `wind_smoke_color`, `wind_smoke_opacity`, `tracer_floor`).

### OBJ Object-Name Tagging vs. Plain / Photogrammetry OBJs
- **Tagged multi-body OBJs** (e.g., `forge-cuda.obj`, `house.obj`): Object headers (`o ...`) use the format:
  ```text
  o Material@TempC@name
  o Material@TempC@name@fixedto
  ```
  Example: `o Firebrick@14@walls` and `o Charcoal@900@bed@walls`. Each body gets its own material properties, initial temperature, and optional rigid attachment.
- **Plain & photogrammetry OBJs** (e.g., `texturedMesh-cropped.obj`, `MESH-CUBE.obj`): Any `.obj` without `@` object tags loads automatically with `default_material` (or `--material`) at ambient temperature (or `--temperature`). If its `.mtl` declares `map_Kd`, `photo_mapped()` preserves the scan's UV textures directly.

---

## Repository Map & Guide for AI Coding Agents

### Gitignored Local Assets (By Design)
`.gitignore` uses an explicit whitelist (`*` followed by `!/...`):
- **Tracked:** `.gitignore`, `README.md`, `engine.py`, `nvidia.py`, `forgecad.py`, `world.json`, `docs/*.png`.
- **Intentionally untracked:** all `.obj`, `.mtl`, `.exr`, `.vdb` files, and `_view/` scratch renders/profiles. Never commit large meshes, textures, OpenVDB caches, or `_view/` dumps.

### Non-Negotiable Engineering Invariants
1. **100% scenario-agnostic:** Never branch on filenames, mesh names, or specific scenes. Every physics rule, domain margin, nesting decision, and visual mapping must generalize to any arbitrary `.obj`.
2. **Uniform visual rules:** Any change to volumetric fading, color ramps, or lighting must apply uniformly across all physics fields (wind, fire, soot, vapor, fuel) — never leave legacy or duplicate visualization paths behind.
3. **Never rewrite git history:** Always create new commits on the active branch; never amend, squash, or force-push existing commits.
4. **Always verify visually and quantitatively:** Run Blender with `--shot` / `--shot-at` and `--profile` across multiple scenarios (isothermal scan, coupled combustion, architectural/plain mesh), inspect the rendered PNGs directly, and confirm **zero** lingering `blender.exe` processes remain when finished.
