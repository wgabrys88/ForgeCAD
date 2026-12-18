# ForgeCAD

Real-time GPU-accelerated multi-physics simulation and live photoreal 3D CAD overlay built on **NVIDIA Warp (CUDA)** and **Blender 5.3**.

![ForgeCAD Showcase](docs/showcase.gif)

Simulate airflow, turbulence, buoyancy, conjugate heat transfer, combustion, forced-air jets, passive scalar plumes, and moving solid bodies around **any 3D mesh, CAD export, or photogrammetry scan** — live in an interactive Blender viewport where you can edit geometry, drag physics gizmos, inspect 2D heatmaps, and export engineering data without restarting the solver.

---

## Core Architecture (100% Scenario-Agnostic)

Nothing in the solver, domain, or visualization code hardcodes any specific scene, object, or filename. Every scenario is pure data: 3D geometry, materials, boundary conditions, and composable physics primitives.

- **GPU D3Q19 LBM + 1:2 Nested Grid Refinement (`nvidia.py`):** Half-precision (`fp16`) populations, Smagorinsky LES turbulence, CUDA-graph-captured bursts, fused GPU `AirLookGPU` volume packing, GPU `TracerGPU` advection, and GPU `StreamlinesGPU` tube generation.
- **Hardware Auto-Scaling:** Automatically detects CUDA VRAM and compute capability (`sm_XX`) to size nested fine-box cell budgets (preserving proven `1.6M` isothermal / `1.8M` thermal budgets on 6 GB GPUs, scaling up on 8–24 GB GPUs, and falling back gracefully to `--device cpu` when no CUDA GPU is present).
- **Universal CAD & Mesh Import (`domain.py`):** Supports `.obj`, `.stl`, `.glb`/`.gltf`, `.fbx`, `.ply`, and `.3mf` natively (plus `.step`/`.stp`/`.iges`/`.igs` when `gmsh` or `cadquery` is installed), with `--units auto|m|mm|cm|in`, `--auto-ground`, `--align-wind`, and `--min-wall-cells 0..3` thin-wall voxelization so 2 mm sheet-metal parts never leak.
- **Composable Physics Primitives:**
  - **Forced-Air `Jet`** (`--jet x,y,z,dx,dy,dz,r,speed[,temp_c]`)
  - **`HeatSource` / Sink / Constant-T Wall** (`--heat-source x,y,z,rx,ry,rz,watts[,target_c]`) — activates thermal + buoyancy on any scene with zero combustion required
  - **`PressureOutlet` / Axial `FanZone`** (`--outlet x,y,z,dx,dy,dz,r,dp_pa`) — positive `dp_pa` boosts flow; negative `dp_pa` creates suction/exhaust hoods
  - **`PorousZone`** (`--porous x,y,z,rx,ry,rz,darcy,forchheimer`) — unconditionally stable semi-implicit Darcy-Forchheimer drag for filters, screens, and baffles
  - **`SpeciesSource`** (`--species x,y,z,r,rate[,diffusivity]`) — GPU-advected passive scalar plume with live OpenVDB volumetric rendering
- **Multi-Material Conjugate Heat & Moving Bodies:** Built-in 10-material engineering library (`Soil`, `Firebrick`, `Charcoal`, `Steel`, `Aluminum`, `Copper`, `Concrete`, `Wood`, `Insulation`, `Glass`) with stability-clamped harmonic-mean solid-to-solid conduction, Stefan-Boltzmann surface radiation, `--body-material name:Mat`, and `--move-body name:vx,vy,vz[,wx,wy,wz]` moving-wall bounce-back with neighbor-averaged fresh-fluid refill.
- **Live CAD Hot Re-Voxelization:** Move, rotate, scale, or boolean-edit any solid mesh inside Blender while the solver runs — dirty-AABB GPU re-voxelization updates the fluid/solid mask in **~35 ms** while preserving warm flow and thermal fields.
- **Quantitative Engineering Probes, 2D Cut-Planes & Export:**
  - 3D Probes (`--probe x,y,z[,name]`) reporting live Temperature (C), Velocity (m/s), Gauge Pressure (Pa), Species concentration, solid Drag & Lift (N), cut-plane Mass Flow (kg/s), and Heat Flux (W)
  - Live draggable 2D Turbo heatmap slice (`--slice axis=pos[,field]` for `speed|temp|pressure|species`)
  - CSV time-series logging (`--probe-csv`), ParaView ASCII VTK structured-grid export (`--export-vtk`), and side-by-side Design A vs Design B comparison (`showcase.compare_designs`)
- **Zero-Friction 3D Gizmos & N-Panel:** One-click `+Jet`, `+Heat`, `+Outlet`, `+Porous`, `+Species`, `+Probe`, `2D Cut-Plane`, `Ground & Align`, `Re-Voxelize Now`, and `Export VTK` controls in the Blender N-panel, with live viewport gizmo transform syncing.

---

## Quick Start

```powershell
# Interactive session with N-panel gizmos & live CAD hot re-voxelization
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --python forgecad.py -- MESH-CUBE.obj --cell 25 --wind-streamlines --wind-smoke --panel

# Thin-wall CAD STL in mm + 2D velocity cut-plane + 3D probes + CSV & VTK export
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python forgecad.py -- part.stl --units mm --auto-ground --min-wall-cells 1 --cell 25 --wind-streamlines --slice z=0.20,speed --probe -0.35,0,0.20,Upstream --probe 0.25,0,0.20,Wake --probe-csv probes.csv --export-vtk snapshot.vtk --start --stop-at 40 --shot out.png

# Full automated GPU regression suite (all 5 Phase 2 baselines + 3 Phase 3 checks)
python verify.py
```

---

## Verified Benchmarks (GTX 1060 6GB `sm_61`, Blender 5.3.1, Warp 1.20.1+cu12)

| Scenario | GPU FPS | Sim FPS | Live FPS | Verification | Status |
| :--- | ---: | ---: | ---: | :--- | :---: |
| `scan-normal` (`25 mm` nested) | **29.67** | **29.57** | **24.12** | Wake decay 56.3%, finite | **PASS** |
| `scan-wide` (`25 mm` nested, 2.8x) | **29.66** | **29.57** | **24.14** | Wake decay 56.3%, finite | **PASS** |
| `forge` (`100/50 mm` nested thermal) | **4.41** | **4.42** | **3.80** | Combustion + radiation, finite | **PASS** |
| `house` (`70/35 mm` budget-nested) | **9.07** | **9.06** | **7.71** | Wake decay 25.2%, finite | **PASS** |
| `cube` (`25 mm` nested) | **9.39** | **9.33** | **8.30** | Wake decay 21.9%, finite | **PASS** |
| `phase3-cad-primitives` | — | — | `10.08 s` wall | 2 mm thin-wall STL + Heat/Outlet/Porous/Species | **PASS** |
| `phase3-hot-revox` | — | — | `3.70 s` wall | **35.6 ms** live re-vox, wake RMS diff `0.51 m/s` | **PASS** |
| `phase3-probes-slice` | — | — | `7.20 s` wall | Live 2D slice + CSV + 2.31 MB ParaView VTK | **PASS** |

---

## Phase 3 & Cornerstone Renders

| Live 2D Cut-Plane Heatmap + 3D Probes (2 mm Thin-Wall STL) | Live CAD Edit: Design A vs Design B (37.5 ms Hot Re-Vox) |
| :---: | :---: |
| ![Phase 3 Cut-Plane and Probes](docs/phase3-cutplane-probes.png) | ![Phase 3 Design Comparison](docs/phase3-design-compare.png) |

| Forced-Air Tuyere Jet + Combustion | Forge Combustion in Wind |
| :---: | :---: |
| ![Forge Tuyere Jet](docs/forge-tuyere-jet.png) | ![Forge Combustion Wind](docs/forge-combustion-wind.png) |

| Photogrammetry Scan — Normal Wind | House Courtyard Airflow |
| :---: | :---: |
| ![Scan Normal Wind](docs/scan-normal-wind.png) | ![House Airflow](docs/house-airflow.png) |

---

## Tracked Files

- `nvidia.py` — Warp GPU D3Q19 LBM, nested 1:2 refinement, conjugate heat/radiation/combustion, 5 composable primitives, GPU `AirLookGPU`, `TracerGPU`, `StreamlinesGPU`, hardware auto-scaling & CPU fallback
- `domain.py` — Universal CAD/mesh import, auto-units, thin-wall voxelization, dirty-AABB occupancy, material tables, 3D probe evaluation, ParaView VTK export
- `viz.py` — Blender 5.3 scene, procedural/textured shaders, async OpenVDB `AirVolume`, `WindStreamlines`, `SlicePlane`, `ProbePins`, `JetNozzles`, `PrimitiveIndicators`
- `engine.py` — CLI entry, simulation loop, live CAD dirty tracking, viewport gizmo sync, N-panel UI & operators, deterministic recording hook
- `verify.py` — 8-scenario automated GPU regression & FPS benchmark suite
- `showcase.py` — Single-scenario & multi-segment `--reel` MP4 maker + `compare_designs` side-by-side compositor
- `forgecad.py` — Thin Blender launcher & TCP `--send` shim
- `world.json` — Scenario-agnostic default world, 10-material engineering library, and shader/volume config
