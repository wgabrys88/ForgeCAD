# ForgeCAD

**Real-time, GPU-accelerated multi-physics simulation and live CAD airflow/thermal studio inside Blender 5.3 — powered by NVIDIA Warp.**

Drop in **any** 3D CAD part or photogrammetry scan (`.step`, `.stp`, `.iges`, `.igs`, `.stl`, `.obj`, `.glb`, `.gltf`, `.fbx`, `.ply`, `.3mf`), hit **Start**, and watch live 3D airflow, turbulence, buoyancy, heat transfer, combustion, forced-air jets, porous drag, passive species plumes, 2D heatmap cut-planes, and engineering probes react in real time — even as you move or rotate CAD geometry mid-run (`~37 ms` live GPU re-voxelization).

---

### Phase 2 Flagship Reel — Photogrammetry Wind, Forced-Air Tuyere Jet & Courtyard Airflow
![ForgeCAD Phase 2 Flagship Showcase](docs/showcase.gif)
*Auto-playing inline reel (`docs/showcase.gif`, 8.34 MB): outdoor photogrammetry scan wind flow, brick forge + forced-air tuyere jet, and house courtyard wake. Render the full `1280×720 @ 24 fps` H.264 MP4 locally with `python showcase.py --reel --out _view/forgecad_showcase.mp4`.*

### Phase 3 Universal CAD & Multi-Physics Reel — Live Hot Re-Voxelization, 2D Cut-Plane & Composable Primitives
![ForgeCAD Phase 3 Universal CAD Showcase](docs/showcase-phase3.gif)
*Auto-playing inline reel (`docs/showcase-phase3.gif`, 8.29 MB): (1) 2 mm thin-wall CAD baffle moved + rotated `+45°` live mid-run (`~37 ms` GPU re-voxelization, warm fields preserved), (2) draggable 2D Turbo velocity cut-plane + 3D probe pins, and (3) non-combustion `HeatSource` + suction `PressureOutlet` + `PorousZone` drag + emerald `SpeciesSource` plume. Render the full `1280×720 @ 24 fps` H.264 MP4 locally with `python showcase.py --phase3-reel --out _view/forgecad_phase3_showcase.mp4`.*

---

## Core Philosophy

1. **100% Scenario-Agnostic Engine:** Nothing in `nvidia.py`, `domain.py`, or `viz.py` knows what a "forge", "car", "house", "baffle", or specific mesh filename is. Every simulation is pure data: 3D geometry, physical materials (`world.json`), boundary conditions, and composable physics primitives.
2. **Live Physics Overlay on Blender (Not a From-Scratch CAD Kernel):** Blender already gives you modeling, booleans, modifiers, and viewport navigation. ForgeCAD attaches a live CUDA/Warp multi-physics solver directly to your Blender scene so you can edit geometry and see the fluid/thermal response immediately.
3. **Interactive Engineering Intuition First:** Offline solvers like OpenFOAM and Ansys are great for 12-hour batch runs. ForgeCAD is built for **live, photoreal, physically honest 3D intuition in seconds** — even on a 10-year-old 6 GB GPU (GTX 1060 6GB `sm_61`).
4. **Compact, Readable, Self-Contained:** The entire engine is ~9,300 lines of clean Python across 8 modules with zero heavy GUI frameworks, zero cloud lock-in, and a 9-scenario automated GPU verification suite (`verify.py`).

---

## Quickstart (Setup & First Run)

### Requirements
- **Blender 5.3** (uses Blender's bundled Python 3.13 — do **not** create an external virtualenv)
- **NVIDIA GPU** with CUDA 12.x (verified on GTX 1060 6GB `sm_61` through modern RTX; automatic VRAM cell-budgeting + `--device cpu` fallback included)
- **FFmpeg** on `PATH` (for `showcase.py` MP4 reels, GIFs, and `--compare` side-by-side composites)

### 2-Command Dependency Install (into local `.warp/`)
```powershell
# 1. Install NVIDIA Warp 1.20.1+cu12 (do NOT upgrade to 1.21 nightly if on Pascal/sm_61)
& "C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe" -m pip install --target .warp "warp-lang==1.20.1"

# 2. Install cascadio (zero-dependency OpenCASCADE wheel for native .step/.stp/.iges/.igs import)
& "C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe" -m pip install --no-deps --target .warp cascadio
```

### Zero-CLI Interactive Workflow (Inside Blender)
Launch any CAD file or mesh straight into the live Blender viewport:
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --python forgecad.py -- path\to\your_part.step --auto-ground --min-wall-cells 1 --wind-streamlines --start
```
Once the viewport opens, open the **ForgeCAD** tab in the right-hand **N-panel** (press `N`):
- **Play / Pause / Resume** live simulation at any time.
- **Edit CAD Live:** Grab (`G`), rotate (`R`), or scale (`S`) any mesh in the viewport — ForgeCAD automatically detects transform/topology changes and runs dirty-AABB GPU re-voxelization (`~37 ms`) while keeping velocity, pressure, temperature, gas, and species fields warm (or click **Re-Voxelize Now**).
- **One-Click Physics Primitives & Gizmos:** Click **`+Jet`**, **`+Heat`**, **`+Outlet`**, **`+Porous`**, **`+Species`**, or **`+Probe`** to spawn interactive 3D gizmos at the 3D cursor; move/rotate them directly in the viewport and the solver updates live.
- **Engineering Tools:** Toggle **Streamlines** / **Smoke Tracer** (with live color & opacity), rotate wind (`-45° / 180° / +45°`), toggle **2D Cut-Plane** (drag `ForgeCAD_SlicePlane` through any cross-section), click **Ground & Align**, or click **Export VTK** for ParaView.

---

## CLI Recipes (Copy-Pasteable)

### 1. Universal CAD Import (STEP / IGES / STL / glTF / FBX / PLY / 3MF) + Thin-Wall Capture
```powershell
# Native AP214/AP203 STEP or IGES part (OpenCASCADE via cascadio, auto-units, auto-ground)
blender --python forgecad.py -- part.step --auto-ground --min-wall-cells 1 --cell 30 --wind-streamlines --start

# 2 mm sheet-metal STL in millimeters, aligned to wind, guaranteed watertight on a 25 mm grid
blender --python forgecad.py -- duct.stl --units mm --auto-ground --align-wind --min-wall-cells 1 --cell 25 --wind-smoke --wind-streamlines --start
```

### 2. Composable Physics Primitives (No Scene Hardcoding)
```powershell
# HeatSource (W or fixed T) + Suction PressureOutlet (Pa) + PorousZone (Darcy/Forchheimer) + SpeciesSource plume
blender --python forgecad.py -- baffle.stl --units mm --auto-ground --min-wall-cells 1 --cell 30 --wind-smoke --wind-streamlines --start ^
  --heat-source=0.35,0.0,0.25,0.15,0.15,0.15,28000 ^
  --outlet=0.85,0.0,0.35,1,0,0,0.22,-120 ^
  --porous=-0.45,0.0,0.25,0.15,0.35,0.25,35.0,10.0 ^
  --species=0.25,0.0,0.25,0.14,7.0,0.0005

# Forced-air jet nozzle (position, direction, radius_m, speed_ms[, temp_c])
blender --python forgecad.py -- forge-cuda.obj --cell 50 --wind-smoke --wind-streamlines --start ^
  --jet=-1.65,0.0,0.95,1,0,0.05,0.09,8.0
```

### 3. Multi-Material Conjugate Heat Transfer & Moving Solid Bodies
`world.json` ships with 10 engineering materials: **Soil, Firebrick, Charcoal, Steel, Aluminum, Copper, Concrete, Wood, Insulation, Glass** (harmonic-mean solid-to-solid conduction + radiation + combustion where fuel capacity > 0).
```powershell
# Assign materials per body and prescribe per-substep linear/angular motion
blender --python forgecad.py -- assembly.glb --cell 30 --start ^
  --body-material BodyA:Aluminum --body-material BodyB:Insulation ^
  --move-body BodyA:0.05,0,0,0,0,1.5
```

### 4. Quantitative 3D Probes, Draggable 2D Cut-Plane, CSV/VTK Export & Design A/B Compare
```powershell
# Live 2D Turbo velocity/temp/pressure/species slice + 3D probes + CSV log + ParaView VTK export
blender --background --python forgecad.py -- baffle.stl --units mm --auto-ground --min-wall-cells 1 --cell 25 --start --stop-at 24 ^
  --wind-streamlines --slice=z=0.20,speed ^
  --probe=-0.35,0,0.20,Upstream --probe=0.25,0,0.20,Wake ^
  --probe-csv _view/probes.csv --export-vtk _view/snapshot.vtk --shot _view/probes.png

# Side-by-side Design A vs Design B composite with crisp header banners & metrics
python showcase.py --compare _view/design_a.png _view/design_b.png --out _view/compare.png ^
  --label-a "Design A: Baseline" --metrics-a "Drag 4.2 N" ^
  --label-b "Design B: +45 deg Live" --metrics-b "37.5 ms Re-Vox | Wake Diff 0.56 m/s"
```

### 5. Hardware Scaling & CPU Fallback
```powershell
# Automatic CUDA VRAM/arch budgeting (default) or explicit CPU fallback on non-NVIDIA machines
blender --python forgecad.py -- part.stl --device auto --start
blender --python forgecad.py -- part.stl --device cpu --cell 40 --start
```

---

## Visual Gallery

### Phase 3 Engineering Renders
| Live CAD Hot Re-Voxelization (Design A vs Design B) | 2D Cut-Plane Heatmap & 3D Engineering Probes |
| :---: | :---: |
| ![Design A vs Design B Live Re-Vox](docs/phase3-design-compare.png) | ![2D Cut-Plane and 3D Probes](docs/phase3-cutplane-probes.png) |

### Cornerstone Physics & Photogrammetry Renders
| Forced-Air Tuyere Jet + Brick Forge | Photogrammetry Scan — Normal Wind |
| :---: | :---: |
| ![Forge Tuyere Jet](docs/forge-tuyere-jet.png) | ![Scan Normal Wind](docs/scan-normal-wind.png) |
| **Photogrammetry Scan — Wide Wind View** | **Brick Forge Combustion + Buoyancy** |
| ![Scan Wide Wind](docs/scan-wide-wind.png) | ![Forge Combustion Wind](docs/forge-combustion-wind.png) |
| **House Courtyard Airflow** | **Studio Cube Benchmark** |
| ![House Airflow](docs/house-airflow.png) | ![Cube Studio Airflow](docs/cube-studio-airflow.png) |

---

## Architecture & Module Map

| File | Lines | Responsibility |
| :--- | ---: | :--- |
| `nvidia.py` | 3,571 | NVIDIA Warp GPU D3Q19 LBM + Smagorinsky LES + thermal/buoyancy + multi-material conjugate conduction + combustion + 1:2 nested grid refinement + `Jet` / `HeatSource` / `PressureOutlet` / `PorousZone` / `SpeciesSource` kernels + dirty-AABB hot re-voxelization + GPU `AirLookGPU`, `TracerGPU`, `StreamlinesGPU`, `Probes`, and `Slice2D` |
| `viz.py` | 1,567 | Blender 5.3 scene, procedural/textured materials, OpenVDB `AirVolume` & `WindSmokeTracer`, `WindStreamlines`, 3D viewport gizmos (`JetNozzles`, primitives, probes), draggable `ForgeCAD_SlicePlane`, camera framing & orbit |
| `domain.py` | 1,549 | Data models (`Config`, `Material`, `Scene`, `Jet`, `HeatSource`, `PressureOutlet`, `PorousZone`, `SpeciesSource`, `Probe`, `SliceSpec`, `BodyMotion`), `world.json` loader, universal CAD import (OBJ/STL/glTF/FBX/PLY/3MF + native STEP/IGES via `cascadio`/OpenCASCADE), auto-units, thin-wall thickening, nested cell-budgeted grid, CSV/VTK exporters |
| `engine.py` | 1,197 | CLI argument parser, simulation lifecycle & timer loop, async OpenVDB writer thread, live CAD dirty tracking & gizmo sync, Blender N-panel UI operators, deterministic headless recording hook, TCP reload server |
| `showcase.py` | 484 | Single-scenario, `--reel` (Phase 2), and `--phase3-reel` (Phase 3) H.264 MP4 recorder + `--compare` side-by-side banner compositor |
| `verify.py` | 461 | Automated 9-scenario GPU regression, FPS floor, numerical finiteness, STEP import, live re-vox, and probe/VTK verification harness |
| `world.json` | 424 | Data-only world defaults and 10-material engineering property library |
| `forgecad.py` | 56 | Thin Blender launcher shim & TCP `--send` client |

---

## Verified Benchmarks (`python verify.py` — 9/9 PASS)

Measured on **NVIDIA GeForce GTX 1060 6GB** (`sm_61`, CUDA 12.9, Warp `1.20.1`, Blender `5.3.1`, Intel i7-4790S):

| Scenario | GPU FPS | Sim FPS | Live FPS | `air_look` | `vdb_wr` | `stream` | Wake | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `scan-normal` (25 mm nested) | **29.65** | 29.57 | **24.11** | 11.5 ms | 0.1 ms | 100.6 ms | 56.3% | **PASS** |
| `scan-wide` (25 mm nested) | **29.66** | 29.57 | **24.03** | 11.4 ms | 0.1 ms | 103.6 ms | 56.3% | **PASS** |
| `forge` (100/50 mm thermal) | **4.42** | 4.42 | **3.76** | 29.8 ms | 0.0 ms | 65.1 ms | 24.4% | **PASS** |
| `house` (70/35 mm nested) | **9.07** | 9.06 | **7.68** | 4.1 ms | 0.0 ms | 96.3 ms | 25.2% | **PASS** |
| `cube` (25 mm nested) | **9.37** | 9.34 | **8.29** | 3.8 ms | 0.0 ms | 56.7 ms | 21.9% | **PASS** |

| Phase 3 Verification Scenario | Wall Time | Verified Behavior | Status |
| :--- | ---: | :--- | :---: |
| `phase3-cad-primitives` | 10.16 s | 2 mm thin-wall STL + `HeatSource` + `PressureOutlet` + `PorousZone` + `SpeciesSource` | **PASS** |
| `phase3-hot-revox` | 3.74 s | Live mid-run move + `45°` rotate: **37.83 ms** re-vox, `wake_diff = 0.5072 m/s`, 100% finite | **PASS** |
| `phase3-probes-slice` | 7.11 s | Live 3D probes + CSV log + **2.31 MB** ParaView VTK + 2D Turbo cut-plane | **PASS** |
| `phase3-step-import` | 6.95 s | Native ISO-10303-21 AP214 `.step` B-Rep tessellated via OpenCASCADE (`cascadio`) | **PASS** |

*Lingering `blender.exe` processes after full suite: **0**.*

---

## Way Forward (For Users, Engineers & Contributors)

ForgeCAD Phase 3 delivers the complete interactive CAD + multi-physics foundation. Here is the clean, high-leverage roadmap for taking it further — written from scratch so anyone can pick up a self-contained milestone and ship it:

### High-Impact Next Milestones
1. **One-Click Blender Extension Packaging (`blender_manifest.toml`):** Package ForgeCAD as an installable Blender 5.x Extension with a built-in dependency check button so non-technical users can install it from Blender's Preferences without touching a terminal.
2. **Parametric Design Sweeps & Automated Optimization Loop:** Add a lightweight headless sweep runner (`sweep.py`) that varies a CAD transform or primitive parameter (baffle angle, nozzle speed, heatsink fin spacing), logs drag/lift/peak-T/mass-flow from the existing probe engine to CSV, and outputs an automated Design Matrix + best-design comparison sheet.
3. **Interactive Real-Time Probe HUD & Live Sparklines:** Draw live floating viewport readouts (`T`, `|u|`, `ΔP`, Drag/Lift `N`, Mass Flow `kg/s`) directly in Blender's 3D viewport overlay (`blf` / `gpu` module) next to each probe pin, plus a rolling convergence sparkline in the N-panel.
4. **Adaptive Multi-Level Refinement & Modern GPU Acceleration:** Support 2+ nested refinement levels around thin CAD features and add FP16/BF16 storage paths for modern RTX/Ada/Blackwell GPUs (2x–4x larger cell budgets at 60+ FPS) while preserving the FP32/FP64-guarded Pascal fallback.
5. **Surface Heat-Transfer & Pressure Mapping on CAD Meshes:** Project wall shear stress, surface pressure `Cp`, and wall temperature directly onto the Blender CAD mesh vertex colors so engineers can spot hotspots and separation zones directly on the part surface.
6. **Community Material & Primitive Library (Pure Data):** Expand `world.json` into modular JSON packs (metals, polymers, ceramics, electronics, HVAC filters, fan P-Q curves) that users can drop into a `materials/` folder without editing Python.
7. **Headless Web / Remote Viewport Streaming:** Pair the existing TCP reload server (`--serve`) with a thin WebRTC/MJPEG stream so a beefy workstation GPU can serve interactive ForgeCAD sessions to a laptop or tablet.

### What NOT to Build (Guardrails That Protect ForgeCAD)
- **Do NOT build a CAD kernel from scratch.** Stay a live physics overlay on Blender (and import STEP/IGES/STL/glTF from FreeCAD, Fusion, SolidWorks, Onshape, or Blender itself).
- **Do NOT add scene-specific code paths.** Never branch on a mesh name or add "forge mode" / "car mode" / "HVAC mode" in `nvidia.py` or `domain.py`. Every new capability must be a general physical primitive or pure data.
- **Do NOT chase 12-hour aerospace RANS/DNS at the cost of interactivity.** Protect live interactive FPS and `< 50 ms` hot re-voxelization as hard non-negotiable invariants.
- **Do NOT add heavy GUI frameworks, cloud dependencies, or bloated test harnesses.** Keep the codebase compact, readable in full in one sitting, and gated by real end-to-end GPU runs in `verify.py`.

---

## Zero-Memory AI Agent Handover & Operating Prompt (Pure ASCII)

Copy and paste the entire block below into **any** AI coding agent (Cursor, Codex, Claude, Grok, etc.) with zero prior memory of this project:

```text
================================================================================
FORGECAD -- ZERO-MEMORY AI AGENT HANDOVER & OPERATING MANUAL (PHASE 3 COMPLETE)
================================================================================
Repo:       https://github.com/wgabrys88/ForgeCAD
Branch:     phase3-universal-cad (Phase 3 complete; main stays at 697da68 until
            the owner explicitly asks to merge and cut the Phase 3 milestone tag)
Date:       2026-12-18
Format:     Strict 7-bit pure ASCII (safe to paste into any zero-memory AI agent)

--------------------------------------------------------------------------------
1. WHAT FORGECAD IS (CORE IDENTITY & HARD INVARIANT)
--------------------------------------------------------------------------------
ForgeCAD is a generic, real-time, GPU-accelerated multi-physics simulation and
live CAD engineering studio built on NVIDIA Warp (CUDA) and Blender 5.3.
It simulates airflow, turbulence, buoyancy, multi-material conjugate heat
transfer, combustion, forced-air jets, non-combustion heat sources/sinks,
pressure/suction outlets, porous drag zones, passive scalar species plumes,
moving solid bodies, 2D cut-plane heatmaps, and quantitative 3D probes around
ANY 3D CAD model or photogrammetry scan -- live in an interactive Blender
viewport with ~37 ms dirty-AABB hot re-voxelization when you edit geometry.

HARD ARCHITECTURAL INVARIANT:
ForgeCAD is 100% SCENARIO-AGNOSTIC. Nothing in nvidia.py, domain.py, or viz.py
may know what a "forge", "brick", "house", "car", "tuyere", "coke", or specific
mesh filename is. Every scene is pure data: 3D geometry, materials (world.json),
boundary conditions, and generic physics primitives. If a proposed fix checks a
filename or hardcodes scene coordinates, REJECT IT and build the general
physical or geometric primitive instead.

--------------------------------------------------------------------------------
2. VERIFIED PHASE 3 CODEBASE (READ EVERY TRACKED FILE IN FULL BEFORE EDITING)
--------------------------------------------------------------------------------
  nvidia.py    (3,571 lines) -- Warp GPU D3Q19 LBM + Smagorinsky LES + thermal
                                + multi-material conjugate heat + combustion +
                                1:2 nested refinement + Jet/HeatSource/Outlet/
                                PorousZone/SpeciesSource + dirty-AABB hot
                                re-voxelization + GPU AirLook/Tracer/Streamlines
                                + Probes & Slice2D
  viz.py       (1,567 lines) -- Blender 5.3 scene, materials, OpenVDB AirVolume
                                & WindSmokeTracer, WindStreamlines, interactive
                                3D primitive/probe gizmos, ForgeCAD_SlicePlane
  domain.py    (1,549 lines) -- Config, Material, Scene, all physics primitives,
                                world.json loader, universal CAD import
                                (OBJ/STL/glTF/FBX/PLY/3MF + native STEP/IGES
                                via cascadio/OpenCASCADE), auto-units, thin-wall
                                thickening, nested cell-budgeted grid, CSV/VTK
  engine.py    (1,197 lines) -- CLI parser, sim loop, async VDB writer thread,
                                live CAD dirty tracking & gizmo sync, N-panel
                                UI operators, deterministic recording, TCP API
  showcase.py    (484 lines) -- Single-scenario, --reel (Phase 2), --phase3-reel
                                (Phase 3) H.264 MP4 recorder + --compare banner
                                side-by-side compositor
  verify.py      (461 lines) -- 9-scenario automated GPU regression & FPS suite
  world.json     (424 lines) -- World defaults + 10-material engineering library
  forgecad.py     (56 lines) -- Thin Blender launcher shim & TCP --send client
  .gitignore      (15 lines) -- ALLOWLIST ("*" then explicit "!/file" entries)

Hardware & stack verified on Windows desktop (PE-DMLW):
  GPU:      NVIDIA GeForce GTX 1060 6GB (sm_61 Pascal, 6 GiB VRAM)
  CUDA:     Toolkit 12.9, Driver 13.0
  Warp:     1.20.1+cu12 in local .warp/ (NEVER upgrade to 1.21 nightly on sm_61)
  STEP/IGES: cascadio 0.1.1 (zero-dep OpenCASCADE abi3 wheel) in local .warp/
  Blender:  5.3.1 (bundled Python 3.13.13; never use an external virtualenv)
  FFmpeg:   On PATH (used by showcase.py --reel / --phase3-reel / --compare)

Verified 9/9 verify.py benchmark on GTX 1060 6GB (ALL PASS, 0 lingering procs):
  scan-normal  (25mm nested):    29.65 GPU / 29.57 Sim / 24.11 Live FPS -- PASS
  scan-wide    (25mm nested):    29.66 GPU / 29.57 Sim / 24.03 Live FPS -- PASS
  forge        (100/50mm therm):  4.42 GPU /  4.42 Sim /  3.76 Live FPS -- PASS
  house        (70/35mm nested):  9.07 GPU /  9.06 Sim /  7.68 Live FPS -- PASS
  cube         (25mm nested):     9.37 GPU /  9.34 Sim /  8.29 Live FPS -- PASS
  phase3-cad-primitives (10.16s): 2mm thin-wall STL + 4 primitives      -- PASS
  phase3-hot-revox       (3.74s): 37.83 ms live re-vox, wake 0.5072 m/s -- PASS
  phase3-probes-slice    (7.11s): CSV + 2.31 MB VTK + 2D Turbo slice    -- PASS
  phase3-step-import     (6.95s): AP214 STEP via OpenCASCADE (cascadio) -- PASS

--------------------------------------------------------------------------------
3. HARD SAFETY & GIT RULES (NEVER VIOLATE)
--------------------------------------------------------------------------------
- NEVER rewrite git history: always create NEW atomic commits and push them.
  Never amend, rebase, squash-rewrite, or force-push.
- .gitignore is an ALLOWLIST. Explicitly allowlist any new tracked file. Never
  commit _view/, .warp/, .obj, .mtl, .exr, .vdb, .mp4, .step, .stl, .vtk, .csv.
- Protected local scan files: NEVER delete, modify, or commit texturedMesh.obj,
  texturedMesh-cropped.obj, texturedMesh.mtl, texture_1001.exr, texture_1002.exr.
- Process hygiene: run ONE blender.exe at a time on Windows and confirm 0
  lingering blender.exe processes before finishing.
- Keep main and all existing milestone tags untouched unless the user explicitly
  asks to fast-forward main or cut a new tag.

--------------------------------------------------------------------------------
4. OPERATING DISCIPLINE (HOW TO WORK TO MATCH THESE RESULTS)
--------------------------------------------------------------------------------
A. READ EVERYTHING FIRST, NEVER GUESS
   Read ALL tracked source files in full (~9,300 lines total) before editing.
   Check git status, git log, and tags first. Understand every invariant.

B. DE-RISK IN ATOMIC STAGES: DESIGN -> IMPLEMENT -> VERIFY -> VISUALIZE -> COMMIT
   Never mix unrelated refactors, performance rewrites, and new physics in one
   giant edit. Run verify.py BEFORE and AFTER each stage. Commit and push every
   clean verified stage as its own atomic commit.

C. PROFILE BEFORE OPTIMIZING (MEASURE, NEVER ASSUME)
   Instrument every stage in ms (solver_burst_gpu, air_look, vdb_wr, streamlines,
   revox, render). Optimize the real measured bottleneck, never a guess.

D. TREAT HARDWARE & NUMERICAL LIMITS AS FIRST-CLASS CONSTRAINTS
   Test on the real target GPU (6 GB VRAM, sm_61). Guard against NaN/Inf, FP32
   drift, Mach blowup, and OOM via automatic VRAM cell budgets and finite checks.

E. VISUAL INSPECTION IS MANDATORY (EYES ON PIXELS)
   "Exit code 0" and "PASS" are NOT enough. Render real frames and inspect them
   with your own eyes for clipped plumes, unreadable text banners, detached
   streamlines, wrong scales/orientations, or visual artifacts. Fix defects now.

F. SOLVE PROBLEMS -- NEVER REPORT THEM AS EXCUSES
   If a wheel is missing, a Windows font path fails, a GIF exceeds 10 MB, or a
   grid blows up, treat it as work to solve immediately, not a caveat to hand
   back to the user. Stop and ask only for irreversible/product-direction calls.

G. COMMUNICATION DISCIPLINE WITH THE OWNER
   Put the MOST IMPORTANT facts (problems, blockers, key verdict) at the VERY
   TOP of every message -- never buried at the end. Start yes/no replies with
   YES or NO. Give exact commit hashes, exact FPS, exact byte sizes, and exact
   verification status. Never say "done" until verified on disk, GPU, and git.

--------------------------------------------------------------------------------
5. FIRST 5 COMMANDS FOR A BRAND-NEW AGENT STARTING ON FORGECAD
--------------------------------------------------------------------------------
1. git status && git log -n 10 --oneline && git tag -l
2. Read ALL tracked files in full (domain.py, nvidia.py, viz.py, engine.py,
   verify.py, showcase.py, forgecad.py, world.json, .gitignore, README.md).
3. Run baseline verification: python verify.py --quick
4. Inspect rendered images in _view/verify/ and docs/ with your own eyes.
5. Propose a crisp, staged, 100% scenario-agnostic plan with measurable exit
   criteria per stage -- then execute Stage 1.
================================================================================
END OF HANDOVER
================================================================================
```
