# ForgeCAD

![ForgeCAD 25 mm real-world wind streamlines over a photogrammetry forge scan](docs/opt-25mm-streamlines.png)

*25 mm CUDA D3Q19 LBM + Smagorinsky LES wind streamlines integrated directly over a real outdoor brick forge reconstructed from smartphone video via FFmpeg and Meshroom 2025.1.0.*

| GPU MacCormack Smoke Tracer (25 mm) | Multi-Body Charcoal Combustion & Radiation | Untagged Plain OBJ Wind + Smoke |
| :---: | :---: | :---: |
| ![25 mm OpenVDB smoke tracer over real forge scan](docs/opt-25mm-smoke.png) | ![Multi-body forge combustion and incandescence](docs/opt-forge-cuda.png) | ![Untagged plain house OBJ wind and smoke](docs/opt-house.png) |
| `texturedMesh-cropped.obj` (`--cell 25 --wind-smoke`) | `forge-cuda.obj` (`o Material@celsius@name`) | `house.obj` (plain untagged OBJ) |

---

## What ForgeCAD Is — and What It Is Not

> [!IMPORTANT]
> **Proven real-world usefulness:** You can walk around a real physical structure outdoors with a smartphone camera, reconstruct it into a textured `.obj` mesh via FFmpeg + Meshroom, crop it in Blender, and run live 3D CUDA airflow and cavity-penetration simulations directly on that real-world scan.

### What ForgeCAD Is
- A compact (**2,521 lines of Python** across `engine.py`, `nvidia.py`, and `forgecad.py`, plus `world.json`) **NVIDIA CUDA / Warp 3D real-time multiphysics engine** hosted inside **Blender 5.3.1**.
- Simulates **3D wind and turbulent airflow** (D3Q19 Lattice Boltzmann + Smagorinsky LES + Boussinesq buoyancy + Ergun porous drag), **heat conduction**, **6-direction Stefan–Boltzmann radiation**, **Ranz–Marshall gas–solid heat exchange**, **solid/gas combustion and soot**, and **OpenVDB smoke + RK2 streamline visualization** directly on arbitrary `.obj` geometry.
- Built to work identically on **real photogrammetry scans**, **plain untagged `.obj` shapes**, and **multi-body tagged `.obj` scenes** (`o Material@celsius@name[@fixedto]`).

### What ForgeCAD Is Not
- **Not a Blender Mantaflow or Cycles fluid wrapper:** Blender performs **zero** fluid, heat, radiation, or combustion physics. All physics runs in custom NVIDIA Warp CUDA kernels in `nvidia.py`.
- **Not a CAD modeler:** It imports `.obj` geometry; it does not author parametric CAD solids.
- **Not a certified engineering, FEA, or structural solver:** Outputs are not yet calibrated against physical sensors and do not model structural stress.
- **Not a cross-vendor GPU engine:** Requires **NVIDIA CUDA** (`warp-lang` on `cuda:0`). There is no Vulkan, Intel iGPU, or AMD GPU backend.
- **Not a repository of 3D mesh assets:** No `.obj`, `.mtl`, `.exr`, or `.vdb` files are tracked in Git.

---

## Known Unknowns & Unproven Areas

> [!WARNING]
> Treat these as **proven unknowns** — things we explicitly know are unverified, uncalibrated, or unbuilt. Do not assume they work without testing or building them first.

1. **Monocular scan metric scale is uncalibrated:** `engine.py` treats `1 Blender unit = 1 m` (`MM = 0.001`) with no scan-scale override. Monocular photogrammetry produces arbitrary scale unless you scale the mesh against a known physical dimension (for example, a 230 mm firebrick) in Blender before exporting.
2. **One-way rigid-body coupling only:** Blender's `Dynamics` rigid bodies can fall and move, and `engine.py` relocates them onto the voxel grid (`relocate_bodies`, moving-wall bounce-back `f_rev + 6w e·wall`), **but** fluid aerodynamic forces (drag, lift, pressure) do **not** push or topple Blender rigid bodies back.
3. **Untested multi-force and coupled scenarios:** Wind has been visually verified on the real forge scan (`texturedMesh-cropped.obj`) and `house.obj`, and charcoal combustion/radiation on `forge-cuda.obj`. Other force combinations and phenomena — such as active combustion + wind together on a real photogrammetry scan, structural stress, rain/liquid water, or acoustic waves — are untested or unimplemented and may require solver changes if added.
4. **No physical sensor calibration yet:** Simulated velocities and temperatures have not yet been quantitatively validated against physical anemometer or thermocouple measurements.
5. **Minimum `--cell` / VRAM ceiling on CUDA is unmeasured:** The exact finest `--cell` mm achievable on a 6 GB GPU under the current CUDA/Warp solver has not been systematically benchmarked.
6. **Live interactive object dragging during a running simulation:** Not built or verified. See [Can Objects Move During a Simulation?](#can-objects-move-during-a-simulation) for the exact boundary between what is wired vs. not built.

---

## How the System Is Actually Wired (ForgeCAD CUDA Engine vs. Blender)

```mermaid
flowchart LR
    subgraph Input["Scene & Config Inputs"]
        OBJ["OBJ / MTL / EXR"]
        WJSON["world.json + sidecar .json"]
    end

    subgraph BlenderImport["Blender 5.3.1 (Host & I/O)"]
        IMP["bpy.ops.wm.obj_import<br/>(Y-up for photo, Z-up for plain)"]
        DYN["Dynamics Rigid Bodies<br/>(passive ground, convex hulls)"]
    end

    subgraph GPU["ForgeCAD CUDA / Warp Engine (nvidia.py on cuda:0)"]
        VOX["GPU Voxelizer<br/>sample_mesh / sample_mesh_ids"]
        GRAPH["CUDA Graph Solver.burst()<br/>flow → temperatures → radiate<br/>→ devolatilize → exchange"]
        TRACER["TracerGPU<br/>MacCormack Smoke Advection"]
    end

    subgraph HostPy["Host Python / NumPy (engine.py)"]
        REL["relocate_bodies &<br/>Occupancy.update"]
        VIZ["air_look, _interior_cavity_mask,<br/>WindStreamlines._integrate (RK2),<br/>WindSmokeTracer emitter"]
    end

    subgraph BlenderDisplay["Blender 5.3.1 EEVEE Display"]
        VDB["AirVolume OpenVDB<br/>(density, color, glow)"]
        MESH["Streamline 5-sided Tubes &<br/>Incandescence Shaders"]
        UI["Modal Timer, Sidebar Panel,<br/>Screenshots & TCP Server"]
    end

    OBJ --> IMP
    WJSON --> IMP
    IMP --> DYN
    IMP --> VOX
    DYN --> REL
    REL --> GRAPH
    VOX --> GRAPH
    GRAPH --> TRACER
    GRAPH --> VIZ
    TRACER --> VIZ
    VIZ --> VDB
    VIZ --> MESH
    VDB --> UI
    MESH --> UI
```

### Exact Responsibility Boundary

| Layer | File & Line References | What It Actually Does |
| :--- | :--- | :--- |
| **ForgeCAD GPU Physics Engine (`cuda:0`)** | `nvidia.py:162-251` (`flow`), `259-263` (`temperatures`), `269-301` (`radiate`), `307-324` (`devolatilize`), `326-419` (`exchange`), `500-529` (`Solver._record`), `546-568` (`Solver.burst`) | All fluid, thermal, radiative, and chemical physics: D3Q19 LBM + Smagorinsky LES + Boussinesq buoyancy + Ergun porous drag + wind/bounce-back boundaries, enthalpy→temperature lookup, 6-direction Stefan–Boltzmann radiation, volatile fuel release, harmonic-mean conduction, Ranz–Marshall gas–solid heat exchange, solid/gas combustion and soot, recorded into CUDA graphs. |
| **ForgeCAD GPU Geometry & Smoke** | `nvidia.py:92-133` (`_sample_cell`, `sample_mesh`, `sample_mesh_ids`), `670-698` (`TracerGPU`) | Unified GPU voxelization of meshes onto the simulation grid and GPU MacCormack smoke tracer advection. |
| **Host Python / NumPy Glue** | `engine.py:405-467` (`nearest_occupied`, `relocate_bodies`), `488-536` (`Occupancy`), `905-941` (`air_look`), `1049-1075` (`_interior_cavity_mask`), `1089-1188` (`WindStreamlines`), `1190-1247` (`WindSmokeTracer`) | Rigid-body voxel relocation (conserving energy and fuel), smoke/thermal field shaping, interior cavity masking, RK2 streamline integration, and smoke emitter setup. |
| **Blender 5.3.1 (Viewport, I/O, Rigid Bodies)** | `engine.py:587-609` (`import_named_meshes`), `616-649` (`Dynamics`), `756-807` (`coursed_surface`, `surface_material`, `add_glow`), `836-853` (`lighting`), `943-998` (`_air_material`, `AirVolume`), `1316-1333` (`frame_subject`), `1390-1402` (`screenshot`), `1630-1681` (`timer`, operators, `Sidebar`) | OBJ/MTL/EXR import, Bullet rigid-body stepping (`Dynamics`), EEVEE shaders (AgX Punchy, sky texture, incandescence), camera framing, OpenVDB volume display (`AirVolume`), streamline tube meshes, modal timer loop (`timer → tick → solve_slice → solver.burst + view.present`), sidebar UI (`N` key or `--panel`), and PNG screenshots. |

---

## Repository Layout & Verified Runtime Stack

### Tracked Files
| File | Size / Lines | Role |
| :--- | :--- | :--- |
| `engine.py` | 1,768 lines | Scene loading, `world.json`/sidecar config, OBJ classification, `Grid`, `Tables`, `Occupancy`, `Dynamics`, shaders, `AirVolume`, `WindStreamlines`, `WindSmokeTracer`, `View`, `Application`, TCP server, UI panel, CLI parser. |
| `nvidia.py` | 698 lines | NVIDIA Warp CUDA structs, GPU voxelizer, D3Q19 LBM + thermal/radiation/combustion kernels, CUDA graph `Solver`, and `TracerGPU`. |
| `forgecad.py` | 55 lines | Entrypoint invoked by Blender (`--python forgecad.py -- ...`) and standalone `--send` TCP client for warm reloads. |
| `world.json` | 46 lines | Default environment (ambient, ground, sun, sky, wind), built-in materials (`Soil`, `Firebrick`, `Charcoal`, `Steel`), and visualization presets. |
| `.gitignore` | 9 lines | Strict whitelist: ignores `*` except tracked source, config, `README.md`, and `docs/*.png`. |
| `README.md` | This file | Human and AI-agent reference manual. |
| `docs/*.png` | 4 renders | Verified hero screenshots for documentation. |

### Verified Reference Runtime Stack
- **Host App:** Blender `5.3.1` (bundled Python `3.13.13`, NumPy `2.3.4`, built-in `openvdb` module — no external OpenVDB package required).
- **GPU Compute:** `warp-lang 1.20.1+cu12` installed in Blender's addons modules, running on `cuda:0`.
- **Verified Hardware / Driver:** NVIDIA GeForce GTX 1060 6GB (`6144 MiB`), NVIDIA driver `581.57`, CUDA `12.6` (`nvcc V12.6.85`).
- **Window Docking (Windows):** `dock_window()` (`engine.py:1683-1709`) uses `ctypes` to dock Blender to the right 3/4 of the work area (`WORK_AREA_SHARE = 4`, `engine.py:36`).

---

## Running ForgeCAD — Cold Launch, Warm Server & Complete CLI Reference

> [!TIP]
> Flags **before** `--python forgecad.py --` are **Blender CLI flags** (not ForgeCAD source flags). Use `--factory-startup -noaudio --disable-autoexec --python-exit-code 1` for clean, fast, deterministic launches.

### Complete ForgeCAD CLI Reference (`engine.py:1730-1768`, `forgecad.py:8-25`)

| Argument | Default | Validation / Behavior |
| :--- | :--- | :--- |
| `target` (positional) | `None` | Path to an existing `.obj` file (required unless `--serve` is passed). |
| `--cell FLOAT` | `20.0` | Voxel cell size in mm. Must satisfy `0 < cell < 400` and be finite. |
| `--material NAME` | `None` | Override default material for plain/photo OBJs (must exist in `world.json` or sidecar). |
| `--temperature FLOAT` | `None` | Initial solid temperature in °C for plain/photo OBJs (must be finite). |
| `--calm` | `False` | Disables wind (sets wind speed to 0). |
| `--start` | `False` | Immediately starts the simulation on launch. |
| `--wind-streamlines` | `False` | Enables RK2 wind streamline tubes. |
| `--wind-smoke` | `False` | Enables GPU MacCormack OpenVDB wind smoke tracer. |
| `--panel` | `False` | Opens the ForgeCAD sidebar panel on launch (otherwise toggle with Blender's `N` key). |
| `--wind-angle FLOAT` | `None` | Wind direction in degrees (`0° = +X`, must be finite). |
| `--wind-speed FLOAT` | `None` | Wind speed in m/s (must be `>= 0` and finite). |
| `--view-azimuth FLOAT` | `-36.0` | Camera azimuth angle in degrees. |
| `--view-elevation FLOAT` | `64.0` | Camera elevation angle in degrees. |
| `--shot PATH` | `None` | Save final viewport screenshot PNG to `PATH` when the run finishes. |
| `--shot-at FRAME PATH` | `[]` | Repeatable. Save a viewport screenshot PNG at exact simulation `FRAME` to `PATH`. |
| `--stop-at FRAME` | `None` | Stop the simulation upon reaching `FRAME`. |
| `--wall SECONDS` | `None` | Wall-clock time limit in seconds (must be `> 0` and finite). |
| `--serve [PORT]` | `None` (`47420` if flag given) | Start local TCP server on `127.0.0.1:PORT` for warm reloads without restarting Blender. |
| `--send [--port PORT] <args...>` | Port `47420` | Standalone client mode in `forgecad.py` (run with plain `python`, not Blender) to dispatch jobs or `quit` to a running `--serve` instance (300 s socket timeout). |

### Verified Regression Launch Commands

```powershell
# 1. Real photogrammetry forge scan — 25 mm wind streamlines
blender --factory-startup -noaudio --disable-autoexec --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 25 --start --wind-streamlines --wall 35 --shot _view/streamlines.png

# 2. Real photogrammetry forge scan — 25 mm GPU MacCormack smoke tracer
blender --factory-startup -noaudio --disable-autoexec --python-exit-code 1 --python forgecad.py -- texturedMesh-cropped.obj --cell 25 --start --wind-smoke --wall 35 --shot _view/smoke.png

# 3. Multi-body combustion + radiation + incandescence scene
blender --factory-startup -noaudio --disable-autoexec --python-exit-code 1 --python forgecad.py -- forge-cuda.obj --start --wall 30 --shot _view/forge-cuda.png

# 4. Untagged plain OBJ wind + smoke
blender --factory-startup -noaudio --disable-autoexec --python-exit-code 1 --python forgecad.py -- house.obj --start --wind-smoke --wall 30 --shot _view/house.png
```

### Warm Server Mode (`--serve` / `--send`)
Keep Blender + CUDA Warp warm across iterations so you do not pay Blender startup and JIT cost on every run:

```powershell
# Terminal 1: start warm server (keeps Blender open on 127.0.0.1:47420)
blender --factory-startup -noaudio --disable-autoexec --python-exit-code 1 --python forgecad.py -- --serve

# Terminal 2: send a simulation job (prints JSON reply and exits 0 if ok, 1 if error)
python forgecad.py --send texturedMesh-cropped.obj --cell 25 --start --wind-streamlines --wall 25 --shot _view/warm.png

# Shut down cleanly when done
python forgecad.py --send quit
```

Server JSON reply shapes (`engine.py:1485-1520`):
- Reload without `--start`: `{"ok": true, "reload_s": ...}`
- Completed simulation run: `{"ok": true, "frames": ..., "wall_s": ..., ...}`
- Error: `{"ok": false, "error": "..."}`

---

## No Meshes in Git & Procedural OBJ Generation (Avoiding Single-Scene Tunnel Vision)

> [!CAUTION]
> **Never commit `.obj`, `.mtl`, `.exr`, or `.vdb` files to this repository.** GitHub enforces a 100 MB file limit (for example, the real forge scans are 146 MB raw and 112 MB cropped), and `.gitignore` enforces a strict whitelist so large binary assets stay local.

### Why Procedural Test Scenes Matter
Developing and debugging against only **one** mesh (such as a single forge or a single house) causes **tunnel vision**: solver, voxelizer, cavity-masking, bounding-box, or multi-material boundary bugs often stay hidden until geometry varies in aspect ratio, roof angle, cavity openings, obstacle spacing, and material tags. Because ForgeCAD accepts any standard `.obj`, you can programmatically generate deterministic or randomized 3D test worlds (boxes, triangular wedges/prisms, U-shaped cavities, multi-obstacle yards, or tagged combustion assemblies) in milliseconds.

### Zero-Dependency Python Procedural OBJ Generator
Save or run this script directly to generate varied local test scenes in `_scratch/` or `%TEMP%`:

```python
# generate_test_obj.py — zero-dependency procedural OBJ generator for ForgeCAD
import argparse, random
from pathlib import Path

def add_box(verts, faces, cx, cy, z0, sx, sy, sz):
    hx, hy = sx / 2.0, sy / 2.0
    i = len(verts) + 1
    verts.extend([
        (cx - hx, cy - hy, z0),      (cx + hx, cy - hy, z0),
        (cx + hx, cy + hy, z0),      (cx - hx, cy + hy, z0),
        (cx - hx, cy - hy, z0 + sz), (cx + hx, cy - hy, z0 + sz),
        (cx + hx, cy + hy, z0 + sz), (cx - hx, cy + hy, z0 + sz),
    ])
    faces.extend([
        (i, i+3, i+2, i+1), (i+4, i+5, i+6, i+7),
        (i, i+1, i+5, i+4), (i+1, i+2, i+6, i+5),
        (i+2, i+3, i+7, i+6), (i+3, i, i+4, i+7),
    ])

def add_prism(verts, faces, cx, cy, z0, sx, sy, sz):
    """Triangular wedge / roof prism aligned along Y."""
    hx, hy = sx / 2.0, sy / 2.0
    i = len(verts) + 1
    verts.extend([
        (cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0), (cx, cy - hy, z0 + sz),
        (cx - hx, cy + hy, z0), (cx + hx, cy + hy, z0), (cx, cy + hy, z0 + sz),
    ])
    faces.extend([
        (i, i+2, i+1), (i+3, i+4, i+5),
        (i, i+1, i+4, i+3), (i+1, i+2, i+5, i+4), (i+2, i, i+3, i+5),
    ])

def write_obj(path: Path, objects: list[tuple[str, list, list]]):
    lines = ["# Procedural ForgeCAD test scene (1 unit = 1 m, Z-up)"]
    v_offset = 0
    for name, verts, faces in objects:
        lines.append(f"o {name}")
        for x, y, z in verts:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        for f in faces:
            lines.append("f " + " ".join(str(idx + v_offset) for idx in f))
        v_offset += len(verts)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def build_scene(mode: str, seed: int):
    rng = random.Random(seed)
    objs = []
    if mode == "random-yard":
        # Plain untagged yard: mix of rectangular blocks and triangular prisms
        for k in range(rng.randint(3, 6)):
            v, f = [], []
            cx, cy = rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)
            sx, sy, sz = rng.uniform(0.25, 0.7), rng.uniform(0.25, 0.7), rng.uniform(0.3, 1.0)
            (add_box if k % 2 == 0 else add_prism)(v, f, cx, cy, 0.0, sx, sy, sz)
            objs.append((f"prop_{k}", v, f))
    elif mode == "tagged-hearth":
        # Multi-body tagged scene using o Material@celsius@name[@fixedto]
        v1, f1 = [], []
        add_box(v1, f1, 0.0, -0.22, 0.0, 0.60, 0.12, 0.35)
        add_box(v1, f1, 0.0,  0.22, 0.0, 0.60, 0.12, 0.35)
        add_box(v1, f1, -0.24, 0.0, 0.0, 0.12, 0.32, 0.35)
        objs.append(("Firebrick@40@hearth", v1, f1))
        v2, f2 = [], []
        add_box(v2, f2, 0.04, 0.0, 0.02, 0.28, 0.24, 0.12)
        objs.append(("Charcoal@900@ember@hearth", v2, f2))
    return objs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=("random-yard", "tagged-hearth"), default="random-yard")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    write_obj(a.out, build_scene(a.mode, a.seed))
```

### One-Liner (Quick Rectangular Block OBJ)
```powershell
python -c "from pathlib import Path; Path('box.obj').write_text('o box\nv -0.4 -0.3 0\nv 0.4 -0.3 0\nv 0.4 0.3 0\nv -0.4 0.3 0\nv -0.4 -0.3 0.6\nv 0.4 -0.3 0.6\nv 0.4 0.3 0.6\nv -0.4 0.3 0.6\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n')"
```

---

## Scene Configuration (`world.json`), Sidecars, OBJ Classification & Moving Objects

### 5-Level Configuration Precedence
1. **`world.json`** — Repo-wide defaults (`world`, `materials`, `visuals`, optional `up_axis`).
2. **Sidecar JSON** (`engine.py:139-153`) — Checked as `<file>.obj.json` first, then `<stem>.json`; deep-merged over `world.json` (supports sidecar-only `material` and `temperature` keys).
3. **OBJ object tags** (`engine.py:178-193`) — `o Material@celsius@name[@fixedto]` per object in multi-body OBJs.
4. **CLI flags** (`engine.py:1730-1768`) — `--cell`, `--material`, `--temperature`, `--calm`, `--wind-angle`, `--wind-speed`, `--wind-streamlines`, `--wind-smoke`, etc.
5. **Live Blender Sidebar Panel** (`engine.py:1634-1681`) — Interactive `Playback`, `ToggleWindViz`, and `SetWindDirection` (`-45°`, `180°`, `+45°`).

### `Material` Dataclass Fields (`engine.py:79-96`)
| Field | Required / Default | Meaning |
| :--- | :--- | :--- |
| `name`, `density`, `cp`, `conductivity`, `color`, `roughness` | Required | Material ID, solid density (kg/m³), `[[°C, J/(kg·K)], ...]`, `[[°C, W/(m·K)], ...]`, RGB `[0..1]`, PBR roughness. |
| `metallic`, `emissivity`, `grain_mm`, `finish` | `0.0`, `0.9`, `4.0`, `"grain"` | Visual/radiative surface parameters (`finish`: `"coursed"`, `"soil"`, `"grain"`, `"metal"`). |
| `void`, `particle_mm` | `0.0`, `0.0` | Porosity fraction (`0..1`) and particle diameter (mm) for Ergun porous drag & Ranz–Marshall heat transfer. |
| `heating_value`, `ignition_c`, `hot_c`, `rate`, `soot_yield` | `0.0` each | Combustible fuel properties (J/kg, °C, °C, 1/s devolatilization/reaction rate, soot yield). |

### Automatic OBJ Classification & Placement
- **Classification** (`body_tokens` `engine.py:206-217`, `plain_kind` `219-221`, `photo_mapped` `195-204`):
  - **`bodies`**: Any `o` line containing `@`. Each tagged object becomes an independent rigid/thermal body.
  - **`photo`**: No `o` lines **or** its `mtllib` `.mtl` contains `map_Kd `. Imported **Y-up** (`forward_axis="NEGATIVE_Z", up_axis="Y"`).
  - **`plain`**: Standard untagged `.obj` without `map_Kd `. Imported **Z-up** (`forward_axis="Y", up_axis="Z"`).
- **Placement** (`engine.py:33, 1527-1539`): Imported subjects are centered in XY and seated at `z = SEAT_CLEARANCE_MM` (`2 mm`) above the ground plane, with `MESH_MARGIN_MM = (400, 400, 400)` mm simulation padding around the subject.

### Can Objects Move During a Simulation?
- **Wired in code today:**
  - Blender's Bullet rigid-body world (`Dynamics`, `engine.py:616-649`) steps active convex-hull bodies against a passive ground (`24` substeps/frame, `40` solver iterations, friction `0.75`, restitution `0.0`, optional `FIXED` constraints via `@fixedto`).
  - On each frame, `Occupancy.update` (`engine.py:497-536`) and `relocate_bodies` (`engine.py:438-467`) move occupied cells on the voxel grid while conserving solid thermal energy and fuel.
  - Moving solid cells apply moving-wall LBM bounce-back `f_rev + 6w (e·u_wall)` (`nvidia.py:205-206`) so moving bodies stir the air.
- **Not wired / not verified:**
  - **No two-way fluid→rigid-body coupling:** Wind/pressure does not push, lift, or topple Blender rigid bodies.
  - **No interactive live dragging:** Dragging an object by hand in the viewport while a simulation is running is not built or tested.

---

## Implemented Physics Laws & Numerical Details

```mermaid
sequenceDiagram
    participant App as Application.solve_slice (engine.py:1568)
    participant Dyn as Dynamics / Occupancy (engine.py)
    participant GPU as Solver.burst CUDA Graph (nvidia.py:546)
    participant Viz as View.present (engine.py:1360)

    App->>Dyn: advance rigid bodies & relocate_bodies (conserve energy/fuel)
    App->>GPU: Solver.burst(poses, frame, wall_end)
    loop Adaptive substeps (paces, lattice_speed=0.085)
        GPU->>GPU: flow (D3Q19 LBM + Smagorinsky + Boussinesq + Ergun)
        GPU->>GPU: temperatures (8192-entry enthalpy lookup)
        GPU->>GPU: radiate (6-dir Stefan–Boltzmann)
        GPU->>GPU: devolatilize (volatile release when rate > 0)
        GPU->>GPU: exchange (conduction + upwind + Ranz–Marshall + combustion + soot)
    end
    GPU-->>App: snapshot readout + require_physical(NaN/Inf check)
    App->>Viz: TracerGPU (if smoke) → AirVolume VDB / WindStreamlines / Glow
```

| Subsystem | Implementation & Exact References |
| :--- | :--- |
| **Fluid Dynamics** | D3Q19 Lattice Boltzmann (`engine.py:47-55`, `nvidia.py:135-138, 162-251`) with adaptive substepping `paces()` (`engine.py:538-542`, `lattice_speed = 0.085`), Sutherland air viscosity (`nvidia.py:158-160`), Smagorinsky LES (`Cs = 0.14`, `nvidia.py:220-221`), Boussinesq thermal buoyancy (`nvidia.py:222`), and Ergun porous drag (`nvidia.py:224-232`). |
| **Flow Boundaries** | Solid & moving-wall bounce-back `f_rev + 6w e·wall` (`nvidia.py:205-206`), wind inflow/outflow (`nvidia.py:186-203`), cosine-interpolated wind schedule `wind_at` (`engine.py:325-335`, `0° = +X`). |
| **Thermal & Radiation** | 8,192-entry enthalpy lookup tables `Tables` (`engine.py:337-360`, `ambient_c..5000 °C`), gas conductivity (`engine.py:350`), harmonic-mean solid/gas conduction (`nvidia.py:303-305, 350-366`), upwind gas advection (`357-360`), implicit Ranz–Marshall gas–solid exchange (`373-385`), 6-direction Stefan–Boltzmann radiation (`radiate`, `nvidia.py:269-301`, `σ = 5.670374419e-8`), and Planck incandescence shading (`engine.py:675-684`). |
| **Combustion & Soot** | `devolatilize` (`nvidia.py:307-324`, active when `rate > 0`, e.g., Charcoal `rate = 1.5`), solid-fuel & gas-flame oxidation + soot production/oxidation (`nvidia.py:387-410`, `heat_per_oxygen = 12,298,000` J/kg). |
| **Unified GPU Voxelizer** | `_sample_cell` (`nvidia.py:92-121`), `sample_mesh` (`123-127`), `sample_mesh_ids` (`129-133`): 27 sub-points near surfaces, upward ray test for terrain, signed inside test for closed meshes. |
| **Visualization** | **Streamlines** (`WindStreamlines`, `engine.py:1089-1188`): RK2 integration from a 15×5 upwind rake + 90 subject-scaled `_interior_cavity_mask` (`1049-1075`) seeds rendered as 5-sided tubes. **Smoke** (`TracerGPU`, `nvidia.py:670-698`): GPU MacCormack advection `clamp(φ̂ + 0.45(src − φ_back), 0, 1)·0.997` with 20 cavity seeds. **OpenVDB Volume** (`AirVolume`, `engine.py:953-998`): writes `density`, `color`, `glow` grids, retains last 2 `.vdb` files, and cleans up on `atexit`, reload, and quit. |

---

## Real-World Capture → Photogrammetry → ForgeCAD Pipeline

```mermaid
flowchart LR
    A["Outdoor Smartphone<br/>Capture (Photos or Video)"] --> B["FFmpeg fps=2<br/>JPG Frame Extraction"]
    B --> C["Meshroom 2025.1.0<br/>11-Node SfM / MVS / Texturing"]
    C --> D["Headless Blender Crop<br/>bisect_plane + Island Filter"]
    D --> E["ForgeCAD photo Auto-Import<br/>(Y-up + EXR Textures → CUDA)"]
```

### How Structure from Motion (SfM) Works
Meshroom's photogrammetry pipeline is **pure multi-view geometry — no AI/neural hallucination**: it extracts local image features (`dspsift`), matches them across overlapping views, triangulates 3D points from two-view geometry, localizes cameras via PnP + RANSAC, and refines all camera poses and 3D points simultaneously via bundle adjustment.

### Outdoor Capture Rules
- **Lighting:** Shoot in diffuse/overcast light (no harsh moving shadows, no flash). Avoid mirror-like, glossy, or transparent surfaces.
- **Camera & Motion:** Lock focal length (no zooming), move to a distinct physical position for every shot, keep the subject filling most of the frame, and maintain **≥ 60% side overlap** and **≥ 80% frontal overlap** across full loops at multiple heights.
- **Photos vs. Video:** Still photographs provide higher resolution and less compression. If capturing walkaround video, use the highest resolution, a fast shutter (**≥ 1/1000 s** to prevent motion blur), slow smooth walking, manual exposure/focus, and disable digital image stabilization. Place a known-size physical reference (e.g., a ruler or known 230 mm brick) in the scene if you need calibrated metric scale.

### Step 1 — Frame Extraction with FFmpeg (Why Not Meshroom `KeyframeSelection`?)
Extract sharp frames with FFmpeg before opening Meshroom:

```powershell
ffmpeg -i <video>.mp4 -vf fps=2 -q:v 2 "frames\<stem>_%04d.jpg"
```

> [!NOTE]
> **Real-world lesson:** Meshroom `2025.1.0`'s `KeyframeSelection` node crashed with `0xC0000005` on Android walkaround video lacking sensor-size/focal-length metadata (and Meshroom's manual notes that `KeyframeSelection` outputs must be re-imported into `CameraInit` anyway). FFmpeg `fps=2` extracted 142 clean `2336×1080` JPG frames in seconds.

### Step 2 — Meshroom `2025.1.0` 11-Node Graph
`CameraInit → FeatureExtraction (dspsift, forceCpuExtraction=true) → ImageMatching → FeatureMatching → StructureFromMotion → PrepareDenseScene → DepthMap (downscale=2) → DepthMapFilter → Meshing → MeshFiltering → Texturing (textureSide=8192, downscale=2, useUDIM=true, EXR)`

*(Newer Meshroom develop builds split `StructureFromMotion` into `TracksBuilding → RelativePoseEstimating → SfMBootStrapping → SfMExpanding → SfMTransform → SfMColorizing` and refer to the 11-node graph above as "Photogrammetry Legacy".)*

#### Verified Real Forge Scan Numbers
- **Source:** 2 Android `2336×1080` 30 fps walkaround videos → **142 JPG frames**.
- **SfM Result:** **142 / 142 views localized**, **247,979 3D points**, **0.814 px** mean reprojection residual.
- **Meshroom Outputs:** `texturedMesh.obj` (`146,059,175` B, `1,620,063` triangles), `texturedMesh.mtl` (`390` B), `texture_1001.exr` (`57,773,888` B), `texture_1002.exr` (`5,382,197` B).

### Step 3 — Headless Blender Cropping & Scale Calibration
Crop surrounding ground clutter before simulating so the voxel grid concentrates resolution on the subject:
1. Import in Blender with `forward_axis="NEGATIVE_Z", up_axis="Y"`.
2. *(Optional but recommended for metric accuracy)* Scale the mesh against a known physical dimension (e.g., a 230 mm firebrick).
3. Apply 4 vertical `bmesh.ops.bisect_plane` cuts around the subject and delete disconnected mesh islands with `< 500` faces.
4. Export with `forward_axis="NEGATIVE_Z", up_axis="Y", export_materials=True, export_uv=True, export_normals=True`, preserving `mtllib texturedMesh.mtl`.
- **Verified Cropped Output:** `texturedMesh-cropped.obj` (`112,207,647` B, `898,392` faces). ForgeCAD auto-detects it as `photo` via `map_Kd ` in `texturedMesh.mtl`.

---

## AI-Agent Operations & Extension Guide

> [!CAUTION]
> **Rule #1 — Run the Real System. Never Write Fake Harnesses or Mocks.**
> Always validate code changes by running real **Blender + `forgecad.py`** on real `.obj` scenes (or procedurally generated `.obj` scenes from the generator above). Never substitute mock solvers, stubbed `bpy` harnesses, or unit-test-only checks for an actual visual simulation run.

### 1. Live Visual Verification & Timed Screenshots
- Pass repeatable `--shot-at FRAME PATH` and final `--shot PATH` flags with `--start --wall <seconds>` to capture deterministic PNGs during every test run.
- For long or interactive sessions, pair the launch with a timed screenshot script so you can observe progression frame by frame.
- **Vision requirement:** Exit code `0` does **not** prove a simulation looks physically right. If you are a text-only AI agent without native image vision, you **must** delegate inspection of the captured PNGs to a vision-capable subagent or tool before declaring success.

### 2. CPU, RAM, GPU VRAM & Hang Monitoring + Safe Blender Termination
ForgeCAD logs CPU name, thread count, `"Backend warp CUDA device cuda:0"`, and per-slice lines (`Air volume ...`, `Wind streamlines: ...`, `Wind smoke tracer (GPU): ...`, and per-body heat reports), **not** RAM or VRAM usage — and has no built-in hang watchdog (`require_physical` at `engine.py:469-476` only raises on non-finite NaN/Inf state).

Run this PowerShell monitor alongside Blender to track CPU, RAM, VRAM, and log growth, and safely terminate `blender.exe` if it stalls:

```powershell
# monitor_forgecad.ps1 — launch Blender, log CPU/RAM/VRAM, kill on hang
param(
    [string]$BlenderExe = "blender",
    [string[]]$ForgeArgs = @("texturedMesh-cropped.obj", "--cell", "25", "--start", "--wind-streamlines", "--wall", "35", "--shot", "_view/run.png"),
    [string]$LogFile = "_view/run.log",
    [int]$PollSec = 5,
    [int]$StallTimeoutSec = 90
)

$allArgs = @("--factory-startup", "-noaudio", "--disable-autoexec", "--python-exit-code", "1", "--python", "forgecad.py", "--") + $ForgeArgs
$proc = Start-Process -FilePath $BlenderExe -ArgumentList $allArgs -RedirectStandardOutput $LogFile -RedirectStandardError "$LogFile.err" -PassThru
$lastSize = -1; $lastChange = Get-Date

while (-not $proc.HasExited) {
    Start-Sleep -Seconds $PollSec
    $proc.Refresh()
    $p = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    $cpu = if ($p) { [math]::Round($p.CPU, 1) } else { 0 }
    $ramMB = if ($p) { [math]::Round($p.WorkingSet64 / 1MB, 0) } else { 0 }
    $gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null).Trim()
    $size = if (Test-Path $LogFile) { (Get-Item $LogFile).Length } else { 0 }
    if ($size -ne $lastSize) { $lastSize = $size; $lastChange = Get-Date }
    $stalledFor = [math]::Round(((Get-Date) - $lastChange).TotalSeconds, 0)
    Write-Output "$(Get-Date -Format 'HH:mm:ss') | CPU=${cpu}s RAM=${ramMB}MB GPU(util%,usedMB,totMB)=[$gpu] log=${size}B stall=${stalledFor}s"
    if ($stalledFor -ge $StallTimeoutSec) {
        Write-Warning "Blender stalled for ${stalledFor}s — terminating PID $($proc.Id)"
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        break
    }
}

# Verify zero blender.exe processes remain
$left = @(Get-Process -Name blender -ErrorAction SilentlyContinue).Count
Write-Output "ExitCode=$($proc.ExitCode) | Remaining blender.exe processes=$left"
```

### 3. Extending ForgeCAD — Adding a New Material
Add a JSON entry to `materials` in `world.json` (global) or a scene sidecar `<file>.obj.json` (local):

```json
{
  "name": "CastIron",
  "density": 7200.0,
  "cp": [[20.0, 460.0], [600.0, 580.0]],
  "conductivity": [[20.0, 52.0], [600.0, 38.0]],
  "color": [0.22, 0.21, 0.20],
  "roughness": 0.62,
  "metallic": 0.9,
  "emissivity": 0.82,
  "finish": "metal"
}
```

Assign it via OBJ tag `o CastIron@20@anvil` or CLI flag `--material CastIron`.

### 4. Extending ForgeCAD — Adding a New Physical Phenomenon (Walkthrough: Self-Heating Uranium, `W/m³`)

> [!NOTE]
> **Extension walkthrough only:** Volumetric internal heat generation (`W/m³`) is **not** currently implemented in ForgeCAD. Follow these exact 6 steps to add it cleanly.

1. **Add the material property (`engine.py:79-96`):** Add `internal_heat_w_m3: float = 0.` (and optional depletion/decay fields) to the `Material` dataclass.
2. **Parse it from JSON (`engine.py:155-176`):** Read `float(item.get("internal_heat_w_m3", 0.))` inside `build_materials()`.
3. **Define the material in `world.json` or sidecar:** Add a `"Uranium"` entry with `density`, `cp`, `conductivity`, `color`, `roughness`, `emissivity`, and `"internal_heat_w_m3": <value>`.
4. **Expose it on the GPU (`nvidia.py:34-41` & `585-594`):** Add `internal_heat: wp.array(dtype=float)` to the `Substance` `@wp.struct` and populate it from `tables.rows` inside `bind_tables()`.
5. **Inject the volumetric source in `exchange` (`nvidia.py:326-419`):** For solid cells (`p < 1.0`), look up `q = db.internal_heat[m]` and add `q * dt` (scaled by solid fraction `1.0 - p`, and optional depletion factor) to `solid_heat` before writing back to `s.solid[i]`.
6. **Verify on the real system:** Generate a small tagged OBJ (`o Uranium@20@core` inside a `Firebrick` enclosure), run `blender ... --python forgecad.py -- test_uranium.obj --start --wall 30 --shot _view/uranium.png`, check the per-body heat report in stdout for temperature rise, and visually inspect `_view/uranium.png` for Planck incandescence and thermal plume buoyancy.

### 5. Hard Rules for Any Agent Working in This Repo
- **Git hygiene:** Always create **new commits on `main`** and push. Never amend, rebase, force-push, or modify/delete any existing Git tags.
- **Respect `.gitignore`:** Never commit `_view/`, `.obj`, `.mtl`, `.exr`, `.vdb`, or user-profile paths.
- **Process hygiene:** Confirm `0` `blender.exe` processes before starting and after finishing every run.
- **Visual regression check:** Before claiming a physics or rendering change is done, run the 4 regression scenes (or a procedural OBJ suite + the real scan) and visually inspect the resulting PNGs.
