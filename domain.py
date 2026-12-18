import copy
import json
import math
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion

ROOT = Path(__file__).resolve().parent

ACTIVE_PROFILER = None

class Profiler:
    def __init__(self, out_path: Path):
        self.out_path = Path(out_path)
        self.t_app_start = time.perf_counter()
        self.last_slice_end = None
        self.startup: dict[str, float] = {}
        self.stages: dict[str, list[float]] = {}
        self.meta: dict[str, object] = {}
        self.frames_per_slice: list[int] = []
        self.vdb_bytes: list[int] = []

    def add_startup(self, name: str, dt: float) -> None:
        self.startup[name] = self.startup.get(name, 0.0) + dt

    def add_stage(self, name: str, dt: float) -> None:
        self.stages.setdefault(name, []).append(dt)

    def summarize(self, wall_elapsed_s: float) -> dict:
        stage_stats = {}
        for name, vals in self.stages.items():
            arr = np.asarray(vals, dtype=np.float64)
            tot = float(arr.sum())
            stage_stats[name] = {
                "count": int(arr.size),
                "total_s": round(tot, 4),
                "mean_ms": round(float(arr.mean() * 1000.0), 3) if arr.size else 0.0,
                "p50_ms": round(float(np.percentile(arr, 50) * 1000.0), 3) if arr.size else 0.0,
                "p95_ms": round(float(np.percentile(arr, 95) * 1000.0), 3) if arr.size else 0.0,
                "pct_wall": round(100.0 * tot / max(wall_elapsed_s, 1e-9), 2),
            }
        return {
            "wall_elapsed_s": round(wall_elapsed_s, 4),
            "startup_s": {k: round(v, 4) for k, v in self.startup.items()},
            "stages": stage_stats,
            "frames_per_slice": {
                "count": len(self.frames_per_slice),
                "total": int(sum(self.frames_per_slice)),
                "mean": round(float(np.mean(self.frames_per_slice)), 2) if self.frames_per_slice else 0.0,
                "min": int(min(self.frames_per_slice)) if self.frames_per_slice else 0,
                "max": int(max(self.frames_per_slice)) if self.frames_per_slice else 0,
            },
            "vdb_io": {
                "files_written": len(self.vdb_bytes),
                "total_mb": round(sum(self.vdb_bytes) / (1024.0 * 1024.0), 2),
                "mean_mb": round((sum(self.vdb_bytes) / len(self.vdb_bytes)) / (1024.0 * 1024.0), 3) if self.vdb_bytes else 0.0,
            },
            "meta": self.meta,
        }

    def save(self, wall_elapsed_s: float) -> None:
        report = self.summarize(wall_elapsed_s)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Profile written to {self.out_path}", flush=True)
        print("=== PROFILE SUMMARY ===", flush=True)
        for k, v in report["startup_s"].items():
            print(f"  startup.{k}: {v:.3f} s", flush=True)
        for k, st in sorted(report["stages"].items(), key=lambda kv: kv[1]["total_s"], reverse=True):
            print(f"  stage.{k:28s}: {st['total_s']:7.3f} s ({st['pct_wall']:5.1f}%) | n={st['count']:3d} | mean={st['mean_ms']:7.2f} ms | p50={st['p50_ms']:7.2f} ms | p95={st['p95_ms']:7.2f} ms", flush=True)

    def record_run(self, app, solver, elapsed: float) -> None:
        nx, ny, nz = (int(v) for v in app.grid.shape)
        por, own, n_tot = solver.geo.p, solver.geo.owner, int(app.grid.count)
        n_solid = int(np.count_nonzero(por == 0.0))
        n_porous = int(np.count_nonzero((por > 0.0) & (por < 1.0)))
        n_air = int(np.count_nonzero(por == 1.0))
        n_ground = int(np.count_nonzero((own < 0) & (por < 1.0)))
        n_subj = int(np.count_nonzero(own >= 0))
        far_air = 0
        if app.view.subject_box is not None:
            lo_s, hi_s = np.asarray(app.view.subject_box[0], float) / MM - 100.0, np.asarray(app.view.subject_box[1], float) / MM + 100.0
            cx = app.grid.low[0] + (np.arange(nx) + 0.5) * app.grid.step
            cy = app.grid.low[1] + (np.arange(ny) + 0.5) * app.grid.step
            cz = app.grid.low[2] + (np.arange(nz) + 0.5) * app.grid.step
            in_near = ((cz[:, None, None] >= lo_s[2]) & (cz[:, None, None] <= hi_s[2]) &
                       (cy[None, :, None] >= lo_s[1]) & (cy[None, :, None] <= hi_s[1]) &
                       (cx[None, None, :] >= lo_s[0]) & (cx[None, None, :] <= hi_s[0])).ravel()
            far_air = int(np.count_nonzero((por == 1.0) & (~in_near)))
        total_substeps = int(app.frame) * int(solver.steps)
        burst_s = sum(self.stages.get("solver_burst_gpu", []))
        self.meta.update({
            "grid_shape": [nx, ny, nz], "total_cells": n_tot, "cell_mm": float(app.grid.step),
            "dx_m": float(solver.d.dx), "dt_s": float(solver.d.dt), "steps_per_frame": int(solver.steps),
            "fps": int(app.config.fps), "total_frames": int(app.frame), "total_substeps": total_substeps,
            "sim_seconds": round(float(app.frame) / float(app.config.fps), 3),
            "sim_s_per_wall_s": round((float(app.frame) / float(app.config.fps)) / max(elapsed, 1e-9), 4),
            "mlups_wall": round((n_tot * total_substeps) / max(elapsed, 1e-9) / 1e6, 2),
            "mlups_burst": round((n_tot * total_substeps) / max(burst_s, 1e-9) / 1e6, 2),
            "mlups_active_fluid_burst": round(((n_air + n_porous) * total_substeps) / max(burst_s, 1e-9) / 1e6, 2),
            "cell_breakdown": {
                "solid_cells": n_solid, "solid_pct": round(100.0 * n_solid / n_tot, 2),
                "porous_partial_cells": n_porous, "porous_pct": round(100.0 * n_porous / n_tot, 2),
                "air_cells": n_air, "air_pct": round(100.0 * n_air / n_tot, 2),
                "ground_cells": n_ground, "ground_pct": round(100.0 * n_ground / n_tot, 2),
                "subject_cells": n_subj, "subject_pct": round(100.0 * n_subj / n_tot, 2),
                "far_field_air_gt100mm_cells": far_air, "far_field_air_pct": round(100.0 * far_air / n_tot, 2),
            },
            "published_bytes_per_slice": int(solver.published.numpy().nbytes),
            "nested_refinement": None if solver.fine_grid is None else {
                "coarse_shape": [int(v) for v in solver.grid.shape], "coarse_cells": int(solver.grid.count),
                "coarse_cell_mm": float(solver.grid.step), "fine_shape": [int(v) for v in solver.fine_grid.shape],
                "fine_cells": int(solver.fine_grid.count), "fine_cell_mm": float(solver.fine_grid.step),
                "fine_offset": list(solver.fine_offset), "fine_steps_per_frame": int(solver.fine_steps),
                "n_fine_interior": int(solver.n_fine_interior), "n_fine_boundary": int(solver.n_fine_boundary),
                "n_fine_ghost": int(solver.n_fine_ghost), "n_restrict_coarse": int(solver.n_restrict_coarse),
                "total_nested_cells": int(solver.grid.count + solver.fine_grid.count),
            },
            "kernel_calibration": solver.profile_kernels(),
        })
        self.save(elapsed)



type XYZ = tuple[float, float, float]
type Rotation = tuple[float, float, float, float]
type Curve = tuple[tuple[float, float], ...]
type Arrays = dict[str, np.ndarray]

IDENTITY = (1., 0., 0., 0.)
K0, MM, HALF = 273.15, 0.001, 0.5
SUBSTEPS_PER_BATCH, Q, FACE_LINKS, EDGE_LINKS = 24, 19, 6, 12
TABLE_COUNT, TABLE_TOP_C = 8192, 5000.
LATTICE_REST, LATTICE_FACE, LATTICE_EDGE = 1. / 3., 1. / 18., 1. / 36.
GAS_ENTHALPY, GAS_OXYGEN, GAS_FUEL, GAS_VAPOR = 0, 1, 2, 3
MESH_MARGIN_MM, SEAT_CLEARANCE_MM = (400., 400., 400.), 2.
COURSED, GRAIN, SOIL, METAL = "coursed", "grain", "soil", "metal"


def _lattice_directions() -> tuple[tuple[int, int, int], ...]:
    dirs = [(0, 0, 0)]
    for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
              (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)):
        dirs.extend((v, tuple(-c for c in v)))
    return tuple(dirs)

LATTICE_DIRECTIONS = _lattice_directions()
LATTICE_WEIGHTS = (LATTICE_REST, *([LATTICE_FACE] * FACE_LINKS), *([LATTICE_EDGE] * EDGE_LINKS))

@dataclass(frozen=True, slots=True)
class Config:
    cell_mm: float = 20.
    fps: int = 24
    gravity: float = 9.81
    lattice_speed: float = 0.085
    smagorinsky: float = 0.14
    ambient_c: float = 14.
    air_density: float = 1.2041183
    oxygen: float = 0.2314
    heat_per_oxygen: float = 12_298_000.
    diffusivity: float = 2.e-5
    air_cp: Curve = ((14., 1006.37), (226.85, 1029.87), (526.85, 1098.69),
                     (726.85, 1140.95), (1026.85, 1187.83), (1326.85, 1219.11))
    oxidation_rate: float = 240.
    gas_ignition_c: float = 376.85
    gas_hot_c: float = 826.85
    gas_soot_yield: float = .012
    soot_oxidation: float = 6.
    end_frame: int = 1_000_000
    min_wall_cells: int = 1
    device: str = "auto"

@dataclass(frozen=True, slots=True)
class Material:
    name: str
    density: float
    cp: Curve
    conductivity: Curve
    color: XYZ
    roughness: float
    metallic: float = 0.
    emissivity: float = 0.9
    grain_mm: float = 4.
    void: float = 0.
    particle_mm: float = 0.
    heating_value: float = 0.
    ignition_c: float = 0.
    hot_c: float = 0.
    rate: float = 0.
    soot_yield: float = 0.
    finish: str = GRAIN

@dataclass(frozen=True, slots=True)
class Environment:
    material: str
    terrain: bool = True
    initial_c: float = 14.

@dataclass(frozen=True, slots=True)
class Item:
    name: str
    material: str
    position: XYZ
    initial_c: float = 14.
    fixed_to: str = ""
    file: str = ""
    photo: bool = False
    rotation: Rotation = IDENTITY

MAX_JETS = 8

@dataclass(frozen=True, slots=True)
class Jet:
    position: XYZ
    direction: XYZ
    radius_m: float
    speed_ms: float
    temperature_c: float | None = None
    enabled: bool = True

def make_jet(position: XYZ, direction: XYZ, radius_m: float, speed_ms: float,
             temperature_c: float | None = None, enabled: bool = True) -> Jet:
    pos = tuple(float(v) for v in position)
    if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
        raise ValueError(f"Invalid jet position: {position!r}")
    dx, dy, dz = (float(v) for v in direction)
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise ValueError(f"Invalid jet direction: {direction!r}")
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    jdir = (dx / mag, dy / mag, dz / mag) if mag > 1e-8 else (1.0, 0.0, 0.0)
    rad = float(radius_m)
    spd = float(speed_ms)
    if not math.isfinite(rad) or rad <= 0.0:
        raise ValueError(f"Jet radius_m must be positive and finite, got {radius_m!r}")
    if not math.isfinite(spd) or spd < 0.0:
        raise ValueError(f"Jet speed_ms must be non-negative and finite, got {speed_ms!r}")
    temp = None if temperature_c is None else float(temperature_c)
    if temp is not None and not math.isfinite(temp):
        raise ValueError(f"Jet temperature_c must be finite, got {temperature_c!r}")
    return Jet(pos, jdir, rad, spd, temp, bool(enabled))

def parse_jet_cli(spec: str) -> Jet:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) not in (8, 9):
        raise ValueError("Jet spec must be x,y,z,dx,dy,dz,radius_m,speed_ms[,temp_c]")
    vals = [float(x) for x in parts[:8]]
    temp = None
    if len(parts) == 9 and parts[8] and parts[8].lower() not in ("none", "ambient"):
        temp = float(parts[8])
    return make_jet((vals[0], vals[1], vals[2]), (vals[3], vals[4], vals[5]), vals[6], vals[7], temp, True)

def parse_jets_cfg(raw: list[dict] | None) -> tuple[Jet, ...]:
    if not raw:
        return ()
    out = []
    for row in raw[:MAX_JETS]:
        out.append(make_jet(
            tuple(row["position"]),
            tuple(row["direction"]),
            float(row["radius_m"]),
            float(row["speed_ms"]),
            None if row.get("temperature_c") is None else float(row["temperature_c"]),
            bool(row.get("enabled", True)),
        ))
    return tuple(out)

MAX_PRIMITIVES = 8

@dataclass(frozen=True, slots=True)
class HeatSource:
    position: XYZ
    half_size: XYZ
    watts: float
    target_c: float | None = None
    enabled: bool = True

@dataclass(frozen=True, slots=True)
class PressureOutlet:
    position: XYZ
    direction: XYZ
    radius_m: float
    dp_pa: float
    enabled: bool = True

@dataclass(frozen=True, slots=True)
class PorousZone:
    position: XYZ
    half_size: XYZ
    darcy: float
    forchheimer: float
    enabled: bool = True

@dataclass(frozen=True, slots=True)
class SpeciesSource:
    position: XYZ
    radius_m: float
    rate: float
    diffusivity: float = 1.0e-4
    enabled: bool = True

@dataclass(frozen=True, slots=True)
class Probe:
    position: XYZ
    name: str = "Probe"

@dataclass(frozen=True, slots=True)
class SliceSpec:
    axis: str = "z"
    position_m: float = 0.25
    field: str = "speed"
    enabled: bool = True

def parse_probe_cli(spec: str) -> Probe:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError("Probe spec must be x,y,z[,name]")
    pos = (float(parts[0]), float(parts[1]), float(parts[2]))
    if not all(math.isfinite(v) for v in pos):
        raise ValueError("Probe coordinates must be finite")
    name = parts[3] if len(parts) == 4 and parts[3] else "Probe"
    return Probe(pos, name)

def parse_probes_cfg(raw: list[dict] | None) -> tuple[Probe, ...]:
    if not raw: return ()
    return tuple(Probe(tuple(float(v) for v in r["position"]), str(r.get("name", f"Probe_{k}"))) for k, r in enumerate(raw))

def parse_slice_cli(spec: str) -> SliceSpec:
    # format: axis=pos[,field] e.g. z=0.25,speed or y=0.0,temp
    parts = [s.strip() for s in spec.split(",")]
    if not parts or "=" not in parts[0]:
        raise ValueError("Slice spec must be axis=pos[,field] (e.g. z=0.25,speed)")
    ax, val = parts[0].split("=", 1)
    ax = ax.strip().lower()
    if ax not in ("x", "y", "z"):
        raise ValueError(f"Slice axis must be x, y, or z, got {ax!r}")
    pos = float(val.strip())
    if not math.isfinite(pos):
        raise ValueError("Slice position must be finite")
    field = parts[1].strip().lower() if len(parts) >= 2 and parts[1].strip() else "speed"
    if field not in ("speed", "temp", "pressure", "species"):
        raise ValueError(f"Slice field must be speed|temp|pressure|species, got {field!r}")
    return SliceSpec(ax, pos, field, True)

def evaluate_probes(grid: "Grid", data: dict, probes: tuple[Probe, ...], config: Config,
                    scale_ms: float = 10.0, slice_spec: SliceSpec | None = None) -> dict:
    nx, ny, nz = (int(v) for v in grid.shape)
    step_m = float(grid.step) * MM
    lo_m = np.asarray(grid.low, float) * MM
    vel3 = np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3))
    temp3 = (np.asarray(data["temperature"], np.float32) - K0).reshape((nz, ny, nx))
    rho3 = np.asarray(data["rho"], np.float32).reshape((nz, ny, nx))
    p_scale = float(config.air_density) * (float(scale_ms) ** 2) / 3.0
    pres3 = (rho3 - 1.0) * p_scale
    mat3 = np.asarray(data["material"], np.int32).reshape((nz, ny, nx))
    own3 = np.asarray(data["owner"], np.int32).reshape((nz, ny, nx))
    sp = data.get("species")
    sp3 = np.asarray(sp, np.float32).reshape((nz, ny, nx)) if sp is not None else None

    def _sample(arr, px, py, pz):
        fx = float(np.clip((px - lo_m[0]) / step_m - 0.5, 0.0, nx - 1.0001))
        fy = float(np.clip((py - lo_m[1]) / step_m - 0.5, 0.0, ny - 1.0001))
        fz = float(np.clip((pz - lo_m[2]) / step_m - 0.5, 0.0, nz - 1.0001))
        ix, iy, iz = int(fx), int(fy), int(fz)
        tx, ty, tz = fx - ix, fy - iy, fz - iz
        ix1, iy1, iz1 = min(ix + 1, nx - 1), min(iy + 1, ny - 1), min(iz + 1, nz - 1)
        c00 = arr[iz, iy, ix] * (1 - tx) + arr[iz, iy, ix1] * tx
        c10 = arr[iz, iy1, ix] * (1 - tx) + arr[iz, iy1, ix1] * tx
        c01 = arr[iz1, iy, ix] * (1 - tx) + arr[iz1, iy, ix1] * tx
        c11 = arr[iz1, iy1, ix] * (1 - tx) + arr[iz1, iy1, ix1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        return c0 * (1 - tz) + c1 * tz

    readings = []
    for pr in probes:
        px, py, pz = pr.position
        v = _sample(vel3, px, py, pz)
        spd = float(np.linalg.norm(v))
        tc = float(_sample(temp3, px, py, pz))
        pa = float(_sample(pres3, px, py, pz))
        sc = float(_sample(sp3, px, py, pz)) if sp3 is not None else 0.0
        readings.append({
            "name": pr.name, "pos": pr.position,
            "temp_c": tc, "speed_ms": spd, "vel": (float(v[0]), float(v[1]), float(v[2])),
            "pressure_pa": pa, "species": sc,
        })

    # Solid surface drag & lift (pressure integration on subject solid-fluid faces)
    subj = own3 >= 0
    air = mat3 == 0
    area = step_m * step_m
    fx = fy = fz = 0.0
    if subj.any():
        # Faces where fluid borders subject: force on solid = p * n_fluid_to_solid * dA
        # +X fluid neighbor -> pushes solid in -X; -X fluid neighbor -> pushes solid in +X
        fx += float(pres3[:, :, :-1][air[:, :, :-1] & subj[:, :, 1:]].sum()) * area
        fx -= float(pres3[:, :, 1:][air[:, :, 1:] & subj[:, :, :-1]].sum()) * area
        fy += float(pres3[:, :-1, :][air[:, :-1, :] & subj[:, 1:, :]].sum()) * area
        fy -= float(pres3[:, 1:, :][air[:, 1:, :] & subj[:, :-1, :]].sum()) * area
        fz += float(pres3[:-1, :, :][air[:-1, :, :] & subj[1:, :, :]].sum()) * area
        fz -= float(pres3[1:, :, :][air[1:, :, :] & subj[:-1, :, :]].sum()) * area
    w = np.asarray(data.get("wind", (1.0, 0.0, 0.0)), float)
    w_xy = float(np.linalg.norm(w[:2]))
    drag_n = (fx * (w[0] / w_xy) + fy * (w[1] / w_xy)) if w_xy > 1e-4 else fx
    lift_n = fz

    # Cut-plane volumetric & mass flow rate
    ax = slice_spec.axis if slice_spec is not None else "x"
    if ax == "x":
        idx = int(np.clip(round(((slice_spec.position_m if slice_spec else 0.0) - lo_m[0]) / step_m), 0, nx - 1))
        mask = air[:, :, idx]
        vn = vel3[:, :, idx, 0][mask]
    elif ax == "y":
        idx = int(np.clip(round(((slice_spec.position_m if slice_spec else 0.0) - lo_m[1]) / step_m), 0, ny - 1))
        mask = air[:, idx, :]
        vn = vel3[:, idx, :, 1][mask]
    else:
        idx = int(np.clip(round(((slice_spec.position_m if slice_spec else 0.25) - lo_m[2]) / step_m), 0, nz - 1))
        mask = air[idx, :, :]
        vn = vel3[idx, :, :, 2][mask]
    vol_flow = float(vn.sum()) * area if vn.size else 0.0
    mass_flow = vol_flow * float(config.air_density)
    heat_flux_w = float(np.asarray(data["power"], float).sum() * (step_m ** 3))
    return {
        "probes": readings,
        "force_n": (fx, fy, fz),
        "drag_n": float(drag_n),
        "lift_n": float(lift_n),
        "vol_flow_m3s": float(vol_flow),
        "mass_flow_kgs": float(mass_flow),
        "heat_flux_w": float(heat_flux_w),
    }

def export_vtk_snapshot(path: Path, grid: "Grid", data: dict, config: Config, scale_ms: float = 10.0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = (int(v) for v in grid.shape)
    step_m = float(grid.step) * MM
    lo_m = np.asarray(grid.low, float) * MM
    n = nx * ny * nz
    vel = np.asarray(data["velocity"], np.float32).reshape((n, 3))
    spd = np.linalg.norm(vel, axis=-1)
    temp_c = (np.asarray(data["temperature"], np.float32) - K0).ravel()
    p_scale = float(config.air_density) * (float(scale_ms) ** 2) / 3.0
    pres = ((np.asarray(data["rho"], np.float32) - 1.0) * p_scale).ravel()
    solid = (np.asarray(data["material"], np.int32) > 0).astype(np.float32).ravel()
    sp = data.get("species")
    lines = [
        "# vtk DataFile Version 3.0",
        "ForgeCAD Structured Grid Snapshot",
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {nx} {ny} {nz}",
        f"ORIGIN {lo_m[0]:.6f} {lo_m[1]:.6f} {lo_m[2]:.6f}",
        f"SPACING {step_m:.6f} {step_m:.6f} {step_m:.6f}",
        f"POINT_DATA {n}",
        "VECTORS velocity float",
    ]
    lines.extend(f"{row[0]:.5g} {row[1]:.5g} {row[2]:.5g}" for row in vel)
    for name, arr in (("speed_ms", spd), ("temperature_c", temp_c), ("pressure_pa", pres), ("solid_mask", solid)):
        lines.append(f"SCALARS {name} float 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(f"{float(val):.5g}" for val in arr)
    if sp is not None:
        lines.append("SCALARS species float 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(f"{float(val):.5g}" for val in np.asarray(sp, np.float32).ravel())
    path.write_text(chr(10).join(lines) + chr(10), encoding="ascii")
    print(f"Exported VTK snapshot: {path} ({nx}x{ny}x{nz})", flush=True)
    return path

@dataclass(frozen=True, slots=True)
class BodyMotion:
    name: str
    linear: XYZ
    angular: XYZ = (0.0, 0.0, 0.0)

def parse_move_body_cli(spec: str) -> BodyMotion:
    if ":" not in spec:
        raise ValueError("Move-body spec must be name:vx,vy,vz[,wx,wy,wz]")
    name, rest = spec.split(":", 1)
    name = name.strip()
    if not name:
        raise ValueError("Move-body name cannot be empty")
    parts = [float(s.strip()) for s in rest.split(",")]
    if len(parts) == 3:
        lin, ang = (parts[0], parts[1], parts[2]), (0.0, 0.0, 0.0)
    elif len(parts) == 6:
        lin, ang = (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5])
    else:
        raise ValueError("Move-body velocity must have 3 (vx,vy,vz) or 6 (vx,vy,vz,wx,wy,wz) numbers")
    if not all(math.isfinite(v) for v in (*lin, *ang)):
        raise ValueError("Move-body velocities must be finite")
    return BodyMotion(name, lin, ang)

def parse_body_motions_cfg(raw: list[dict] | None) -> tuple[BodyMotion, ...]:
    if not raw: return ()
    out = []
    for r in raw:
        lin = tuple(float(v) for v in r.get("linear", (0.0, 0.0, 0.0)))
        ang = tuple(float(v) for v in r.get("angular", (0.0, 0.0, 0.0)))
        out.append(BodyMotion(str(r["name"]), lin, ang))
    return tuple(out)

def make_heat_source(position: XYZ, half_size: XYZ, watts: float,
                     target_c: float | None = None, enabled: bool = True) -> HeatSource:
    pos = tuple(float(v) for v in position)
    hs = tuple(max(float(v), 1e-4) for v in half_size)
    w = float(watts)
    tc = None if target_c is None else float(target_c)
    if not (all(math.isfinite(v) for v in (*pos, *hs, w)) and (tc is None or math.isfinite(tc))):
        raise ValueError("Invalid HeatSource parameters")
    return HeatSource(pos, hs, w, tc, bool(enabled))

def parse_heat_source_cli(spec: str) -> HeatSource:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) not in (7, 8):
        raise ValueError("HeatSource spec must be x,y,z,rx,ry,rz,watts[,target_c]")
    v = [float(x) for x in parts[:7]]
    tc = None if len(parts) == 7 or not parts[7] or parts[7].lower() == "none" else float(parts[7])
    return make_heat_source((v[0], v[1], v[2]), (v[3], v[4], v[5]), v[6], tc, True)

def parse_heat_sources_cfg(raw: list[dict] | None) -> tuple[HeatSource, ...]:
    if not raw: return ()
    return tuple(make_heat_source(
        tuple(r["position"]), tuple(r["half_size"]), float(r.get("watts", 0.0)),
        None if r.get("target_c") is None else float(r["target_c"]), bool(r.get("enabled", True))
    ) for r in raw[:MAX_PRIMITIVES])

def make_outlet(position: XYZ, direction: XYZ, radius_m: float, dp_pa: float, enabled: bool = True) -> PressureOutlet:
    pos = tuple(float(v) for v in position)
    dx, dy, dz = (float(v) for v in direction)
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    odir = (dx / mag, dy / mag, dz / mag) if mag > 1e-8 else (1.0, 0.0, 0.0)
    rad, dp = float(radius_m), float(dp_pa)
    if not (all(math.isfinite(v) for v in (*pos, *odir, rad, dp)) and rad > 0.0):
        raise ValueError("Invalid PressureOutlet parameters")
    return PressureOutlet(pos, odir, rad, dp, bool(enabled))

def parse_outlet_cli(spec: str) -> PressureOutlet:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) != 8:
        raise ValueError("Outlet spec must be x,y,z,dx,dy,dz,radius_m,dp_pa")
    v = [float(x) for x in parts]
    return make_outlet((v[0], v[1], v[2]), (v[3], v[4], v[5]), v[6], v[7], True)

def parse_outlets_cfg(raw: list[dict] | None) -> tuple[PressureOutlet, ...]:
    if not raw: return ()
    return tuple(make_outlet(
        tuple(r["position"]), tuple(r["direction"]), float(r["radius_m"]), float(r["dp_pa"]), bool(r.get("enabled", True))
    ) for r in raw[:MAX_PRIMITIVES])

def make_porous(position: XYZ, half_size: XYZ, darcy: float, forchheimer: float, enabled: bool = True) -> PorousZone:
    pos = tuple(float(v) for v in position)
    hs = tuple(max(float(v), 1e-4) for v in half_size)
    da, fo = max(0.0, float(darcy)), max(0.0, float(forchheimer))
    if not all(math.isfinite(v) for v in (*pos, *hs, da, fo)):
        raise ValueError("Invalid PorousZone parameters")
    return PorousZone(pos, hs, da, fo, bool(enabled))

def parse_porous_cli(spec: str) -> PorousZone:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) != 8:
        raise ValueError("Porous spec must be x,y,z,rx,ry,rz,darcy,forchheimer")
    v = [float(x) for x in parts]
    return make_porous((v[0], v[1], v[2]), (v[3], v[4], v[5]), v[6], v[7], True)

def parse_porous_cfg(raw: list[dict] | None) -> tuple[PorousZone, ...]:
    if not raw: return ()
    return tuple(make_porous(
        tuple(r["position"]), tuple(r["half_size"]), float(r.get("darcy", 0.0)), float(r.get("forchheimer", 0.0)), bool(r.get("enabled", True))
    ) for r in raw[:MAX_PRIMITIVES])

def make_species(position: XYZ, radius_m: float, rate: float, diffusivity: float = 1.0e-4, enabled: bool = True) -> SpeciesSource:
    pos = tuple(float(v) for v in position)
    rad, rt, diff = float(radius_m), max(0.0, float(rate)), max(0.0, float(diffusivity))
    if not (all(math.isfinite(v) for v in (*pos, rad, rt, diff)) and rad > 0.0):
        raise ValueError("Invalid SpeciesSource parameters")
    return SpeciesSource(pos, rad, rt, diff, bool(enabled))

def parse_species_cli(spec: str) -> SpeciesSource:
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) not in (5, 6):
        raise ValueError("Species spec must be x,y,z,radius_m,rate[,diffusivity]")
    v = [float(x) for x in parts[:5]]
    diff = float(parts[5]) if len(parts) == 6 else 1.0e-4
    return make_species((v[0], v[1], v[2]), v[3], v[4], diff, True)

def parse_species_cfg(raw: list[dict] | None) -> tuple[SpeciesSource, ...]:
    if not raw: return ()
    return tuple(make_species(
        tuple(r["position"]), float(r["radius_m"]), float(r["rate"]), float(r.get("diffusivity", 1.0e-4)), bool(r.get("enabled", True))
    ) for r in raw[:MAX_PRIMITIVES])

@dataclass(frozen=True, slots=True)
class Scene:
    name: str
    environment: Environment
    materials: tuple[Material, ...]
    items: tuple[Item, ...]
    wind: tuple[XYZ, ...]
    sun: XYZ
    sky_light: float
    ground_enabled: bool
    ground_margin_m: float
    ground_depth_m: float
    visuals: dict
    up_axis: str | None = None
    jets: tuple[Jet, ...] = ()
    heat_sources: tuple[HeatSource, ...] = ()
    outlets: tuple[PressureOutlet, ...] = ()
    porous_zones: tuple[PorousZone, ...] = ()
    species_sources: tuple[SpeciesSource, ...] = ()
    body_motions: tuple[BodyMotion, ...] = ()
    probes: tuple[Probe, ...] = ()

def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def load_world(mesh_path: Path | None = None) -> dict:
    data = json.loads((ROOT / "world.json").read_text(encoding="utf-8"))
    if mesh_path is not None:
        for sidecar in (Path(f"{mesh_path}.json"), mesh_path.with_suffix(".json")):
            if sidecar.is_file():
                over = json.loads(sidecar.read_text(encoding="utf-8"))
                if "materials" in over:
                    by_name = {m["name"]: m for m in data["materials"]}
                    for m in over["materials"]:
                        by_name[m["name"]] = _deep_merge(by_name.get(m["name"], {}), m)
                    data["materials"] = list(by_name.values())
                    over = {k: v for k, v in over.items() if k != "materials"}
                data = _deep_merge(data, over)
                break
    return data

def build_materials(raw: list[dict]) -> tuple[Material, ...]:
    out = []
    for m in raw:
        out.append(Material(
            name=m["name"], density=float(m["density"]),
            cp=tuple((float(t), float(v)) for t, v in m["cp"]),
            conductivity=tuple((float(t), float(v)) for t, v in m["conductivity"]),
            color=tuple(float(c) for c in m["color"]),
            roughness=float(m["roughness"]),
            metallic=float(m.get("metallic", 0.)),
            emissivity=float(m.get("emissivity", 0.9)),
            grain_mm=float(m.get("grain_mm", 4.)),
            void=float(m.get("void", 0.)),
            particle_mm=float(m.get("particle_mm", 0.)),
            heating_value=float(m.get("heating_value", 0.)),
            ignition_c=float(m.get("ignition_c", 0.)),
            hot_c=float(m.get("hot_c", 0.)),
            rate=float(m.get("rate", 0.)),
            soot_yield=float(m.get("soot_yield", 0.)),
            finish=str(m.get("finish", GRAIN)),
        ))
    return tuple(out)

def parse_body(token: str) -> tuple[str, float, str, str]:
    parts = token.split("@")
    if len(parts) not in (3, 4) or any(not part for part in parts):
        raise ValueError(f"Object {token!r} must be Material@celsius@name or Material@celsius@name@fixedto")
    material, raw, name = parts[0], parts[1], parts[2]
    parent = parts[3] if len(parts) == 4 else ""
    try:
        temperature = float(raw)
    except ValueError as error:
        raise ValueError(f"Temperature in {token!r} is not a number") from error
    if not math.isfinite(temperature):
        raise ValueError(f"Temperature in {token!r} is not finite")
    return material, temperature, name, parent

SUPPORTED_MESH_EXTS = {".obj", ".stl", ".glb", ".gltf", ".fbx", ".ply", ".3mf"}
CAD_BREP_EXTS = {".step", ".stp", ".iges", ".igs"}
_TOKENS: dict[str, list[str]] = {}
_KIND: dict[str, str] = {}

def photo_mapped(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="replace") as lines:
        libraries = [word for line in lines if line.startswith("mtllib ") for word in line.split()[1:]]
    for library in libraries:
        mtl = path.parent / library
        if mtl.is_file():
            with mtl.open(encoding="utf-8", errors="replace") as lines:
                if any(line.startswith("map_Kd ") for line in lines):
                    return True
    return False

def body_tokens(path: Path) -> list[str]:
    key = str(path.resolve())
    if key not in _TOKENS:
        if path.suffix.lower() != ".obj":
            _KIND[key] = "plain"
            _TOKENS[key] = []
        else:
            with path.open(encoding="utf-8", errors="replace") as lines:
                tokens = [line[2:].strip() for line in lines if line.startswith("o ")]
            if any("@" in token for token in tokens):
                _KIND[key] = "bodies"
            else:
                _KIND[key] = "photo" if not tokens or photo_mapped(path) else "plain"
                tokens = []
            _TOKENS[key] = tokens
    return _TOKENS[key]

def plain_kind(path: Path) -> str:
    body_tokens(path)
    return _KIND[str(path.resolve())]

def make_wind_keys(speed: float, angle_deg: float) -> tuple[XYZ, ...]:
    if speed <= 0.:
        return ()
    ang = float(angle_deg) % 360.
    return ((0., float(speed), ang), (30., float(speed), ang))

def bodies_scene(path: Path, world_cfg: dict, config: Config, material: str, celsius: float,
                 wind_speed: float, wind_angle: float, jets: tuple[Jet, ...] = (),
                 heat_sources: tuple[HeatSource, ...] = (), outlets: tuple[PressureOutlet, ...] = (),
                 porous_zones: tuple[PorousZone, ...] = (), species_sources: tuple[SpeciesSource, ...] = (),
                 body_motions: tuple[BodyMotion, ...] = (), body_materials: dict[str, str] | None = None,
                 probes: tuple[Probe, ...] = ()) -> Scene:
    materials = build_materials(world_cfg["materials"])
    known = {row.name for row in materials}
    relative = path.resolve().relative_to(ROOT).as_posix()
    tokens = body_tokens(path)
    photo = plain_kind(path) == "photo"
    specs = [parse_body(token) for token in tokens] or [(material, celsius, path.stem, "")]
    names = [name for _, _, name, _ in specs]
    if len(names) != len(set(names)):
        raise ValueError(f"Body names in {path.name} must be unique")
    items = []
    bm_map = body_materials or {}
    for mat, temp, name, parent in specs:
        mat = bm_map.get(name, mat)
        if mat not in known:
            raise ValueError(f"Unknown material {mat} on {name}")
        if parent and parent not in names:
            raise ValueError(f"{name} is fixed to unknown body {parent}")
        items.append(Item(name, mat, (0., 0., 0.), initial_c=temp, fixed_to=parent, file=relative, photo=photo))
    w = world_cfg["world"]
    g = w["ground"]
    ground = Environment(g["material"], terrain=True, initial_c=config.ambient_c)
    sun = tuple(float(v) for v in w["sun"])
    cfg_jets = parse_jets_cfg(w.get("jets"))
    all_jets = (cfg_jets + tuple(jets))[:MAX_JETS]
    all_heat = (parse_heat_sources_cfg(w.get("heat_sources")) + tuple(heat_sources))[:MAX_PRIMITIVES]
    all_outlets = (parse_outlets_cfg(w.get("outlets")) + tuple(outlets))[:MAX_PRIMITIVES]
    all_porous = (parse_porous_cfg(w.get("porous_zones")) + tuple(porous_zones))[:MAX_PRIMITIVES]
    all_species = (parse_species_cfg(w.get("species_sources")) + tuple(species_sources))[:MAX_PRIMITIVES]
    return Scene(
        path.stem, ground, materials, tuple(items), make_wind_keys(wind_speed, wind_angle),
        sun, float(w["sky_light"]), bool(g.get("enabled", True)),
        float(g["margin_m"]), float(g["depth_m"]), world_cfg["visuals"],
        up_axis=world_cfg.get("up_axis"),
        jets=all_jets,
        heat_sources=all_heat,
        outlets=all_outlets,
        porous_zones=all_porous,
        species_sources=all_species,
        body_motions=(parse_body_motions_cfg(w.get("body_motions")) + tuple(body_motions)),
        probes=(parse_probes_cfg(w.get("probes")) + tuple(probes)),
    )

def basis(pose: np.ndarray) -> np.ndarray:
    return np.array(Quaternion(pose[3:]).normalized().to_matrix())

def rest(item: Item) -> np.ndarray:
    return np.array((*item.position, *item.rotation), float)

def bounds(item: Item, pose: np.ndarray, local=None) -> tuple[np.ndarray, np.ndarray]:
    if local is None:
        raise ValueError(f"Mesh bounds are unknown for {item.name}")
    lo, hi = (np.asarray(local[0], float), np.asarray(local[1], float))
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    world = corners @ basis(pose).T + pose[:3]
    return world.min(0), world.max(0)

def subject_bounds(items: tuple[Item, ...], local_bounds) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.stack([bounds(item, rest(item), local_bounds[i]) for i, item in enumerate(items)])
    return boxes[:, 0].min(0), boxes[:, 1].max(0)

def mesh_world(mesh: bpy.types.Mesh, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    world = (coords @ matrix[:3, :3].T + matrix[:3, 3]) / MM
    mesh.calc_loop_triangles()
    tris = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    return world, tris

@dataclass(slots=True)
class Grid:
    low: np.ndarray
    shape: np.ndarray
    step: float

    @classmethod
    def around(cls, items: tuple[Item, ...], config: Config, local_bounds=(),
               margin: tuple[float, ...] = MESH_MARGIN_MM, sink_mm: float = 0.):
        b_lo, b_hi = subject_bounds(items, local_bounds)
        if len(margin) == 6:
            mx0, mx1, my0, my1, mz0, mz1 = margin
        else:
            mx0 = mx1 = margin[0]; my0 = my1 = margin[1]; mz0 = min(mx0, my0); mz1 = margin[2]
        h = config.cell_mm
        below = sink_mm if sink_mm else mz0
        lo = np.floor((b_lo - (mx0, my0, below)) / h)
        hi = np.ceil((b_hi + (mx1, my1, mz1)) / h)
        return cls(lo * h, (hi - lo).astype(int), h)

    @property
    def count(self) -> int:
        return int(self.shape.prod())

    @property
    def high(self) -> np.ndarray:
        return self.low + self.shape * self.step

    def indices(self, xyz: np.ndarray) -> np.ndarray:
        x, y, z = np.clip(np.floor((xyz - self.low) / self.step).astype(int), 0, self.shape - 1).T
        return x + self.shape[0] * (y + self.shape[1] * z)

    def centres(self, ids: np.ndarray) -> np.ndarray:
        nx, ny, nz = self.shape
        xyz = np.column_stack((ids % nx, ids // nx % ny, ids // (nx * ny)))
        return self.low + (xyz + .5) * self.step

    def cells(self, low: XYZ, high: XYZ) -> np.ndarray:
        begin = np.maximum(0, np.floor((low - self.low) / self.step).astype(int))
        end = np.minimum(self.shape, np.ceil((high - self.low) / self.step).astype(int))
        x, y, z = (np.arange(a, b) for a, b in zip(begin, end))
        return (x + self.shape[0] * (y[:, None] + self.shape[1] * z[:, None, None])).ravel()

def domain_margins(
    b_lo: np.ndarray, b_hi: np.ndarray, wind_vec: np.ndarray,
    dx_outer: float, sink_mm: float, thermal_active: bool,
    nested: bool = False,
) -> tuple[float, float, float, float, float, float]:
    span = b_hi - b_lo
    l_wake = float(np.clip(max(float(span[2]), 0.45 * float(min(span[0], span[1]))), 400.0, 2200.0))
    m_min = np.array((MESH_MARGIN_MM[0], MESH_MARGIN_MM[0], MESH_MARGIN_MM[1], MESH_MARGIN_MM[1], MESH_MARGIN_MM[2]), float)
    m_lat = max(650.0, 1.35 * l_wake)
    m_top = max(900.0, 2.00 * l_wake) if thermal_active else max(700.0, 1.50 * l_wake)
    w_xy = np.array((float(wind_vec[0]), float(wind_vec[1])), float)
    w_spd = float(np.linalg.norm(w_xy))
    if w_spd > 0.05:
        wx, wy = float(w_xy[0] / w_spd), float(w_xy[1] / w_spd)
        m_up = max(600.0, 1.30 * l_wake)
        m_down = max(1800.0, 4.80 * l_wake)
        mx0 = m_lat + (m_down - m_lat) * max(0.0, -wx) + (m_up - m_lat) * max(0.0, wx)
        mx1 = m_lat + (m_down - m_lat) * max(0.0, wx) + (m_up - m_lat) * max(0.0, -wx)
        my0 = m_lat + (m_down - m_lat) * max(0.0, -wy) + (m_up - m_lat) * max(0.0, wy)
        my1 = m_lat + (m_down - m_lat) * max(0.0, wy) + (m_up - m_lat) * max(0.0, -wy)
    else:
        mx0 = mx1 = my0 = my1 = m_lat
    m_des = np.array((mx0, mx1, my0, my1, m_top), float)

    def _count(m5: np.ndarray) -> int:
        below = sink_mm if sink_mm else min(float(m5[0]), float(m5[2]))
        lo = np.floor((b_lo - (m5[0], m5[2], below)) / dx_outer)
        hi = np.ceil((b_hi + (m5[1], m5[3], m5[4])) / dx_outer)
        return int(np.maximum(hi - lo, 1).prod())

    n_subj = int(np.maximum(np.ceil(span / dx_outer), 1).prod())
    if thermal_active:
        budget = (max(180_000, min(580_000, int(3.0 * n_subj))) if nested
                  else max(620_000, min(950_000, int(3.2 * n_subj))))
    else:
        budget = max(550_000, min(1_150_000, int(2.6 * n_subj)))
    if _count(m_des) <= budget:
        m_use = m_des
    elif _count(m_min) >= budget:
        m_use = m_min
    else:
        a_lo, a_hi = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (a_lo + a_hi)
            if _count(m_min + mid * (m_des - m_min)) <= budget:
                a_lo = mid
            else:
                a_hi = mid
        m_use = m_min + a_lo * (m_des - m_min)
    return (float(m_use[0]), float(m_use[1]), float(m_use[2]), float(m_use[3]),
            min(float(m_use[0]), float(m_use[2])), float(m_use[4]))

def plan_nested_grids(
    items: tuple[Item, ...], config: Config, local_bounds,
    margin: XYZ, full_depth_mm: float, ground_enabled: bool,
    thermal_active: bool, allow_refine: bool = True,
    wind_keys: tuple[XYZ, ...] = (),
) -> tuple[Grid, Grid | None, tuple[int, int, int] | None]:
    dx_f = float(config.cell_mm)
    use_nested = bool(items) and allow_refine
    b_lo, b_hi = subject_bounds(items, local_bounds)
    w0 = wind_at(wind_keys, 0.)
    depth_u = (min(full_depth_mm, max(300., 4. * dx_f)) if thermal_active else min(full_depth_mm, 2. * dx_f)) if ground_enabled else 0.
    ext_u = domain_margins(b_lo, b_hi, w0, dx_f, depth_u, thermal_active, nested=False) if items else margin
    uniform = Grid.around(items, config, local_bounds, ext_u, depth_u)
    if not use_nested:
        return uniform, None, None

    span = b_hi - b_lo
    w_xy = np.array((float(w0[0]), float(w0[1])), float)
    w_spd = float(np.linalg.norm(w_xy))
    l_wake = float(np.clip(max(float(span[2]), 0.45 * float(min(span[0], span[1]))), 400.0, 2200.0))
    wx, wy = (float(w_xy[0] / w_spd), float(w_xy[1] / w_spd)) if w_spd > 0.05 else (0.0, 0.0)
    from nvidia import auto_fine_budget
    fine_budget = auto_fine_budget(thermal_active)

    def _build_pair(dx_f_cur: float, pad_scale: float):
        dx_c_cur = 2.0 * dx_f_cur
        depth_c = (
            (min(full_depth_mm, max(300.0, 3.0 * dx_c_cur)) if thermal_active else min(full_depth_mm, 2.0 * dx_c_cur))
            if ground_enabled else 0.0
        )
        ext_c = domain_margins(b_lo, b_hi, w0, dx_c_cur, depth_c, thermal_active, nested=True)
        coarse_cfg = replace(config, cell_mm=dx_c_cur)
        coarse = Grid.around(items, coarse_cfg, local_bounds, ext_c, depth_c)
        cnx, cny, cnz = (int(v) for v in coarse.shape)
        pad_xy_full = max(2.0 * dx_c_cur, 0.08 * float(min(span[0], span[1])))
        pad_top_full = max(2.0 * dx_c_cur, 0.15 * float(span[2]))
        pad_dn_full = min(0.35 * l_wake, 400.0) if w_spd > 0.05 else 0.0
        pad_xy = dx_c_cur + pad_scale * (pad_xy_full - dx_c_cur)
        pad_top = dx_c_cur + pad_scale * (pad_top_full - dx_c_cur)
        pad_dn = (pad_scale * pad_dn_full) if w_spd > 0.05 else 0.0
        pad_bot = dx_c_cur

        i0 = max(1, int(math.floor((float(b_lo[0]) - pad_xy - pad_dn * max(0.0, -wx) - float(coarse.low[0])) / dx_c_cur)))
        i1 = min(cnx - 1, int(math.ceil((float(b_hi[0]) + pad_xy + pad_dn * max(0.0, wx) - float(coarse.low[0])) / dx_c_cur)))
        j0 = max(1, int(math.floor((float(b_lo[1]) - pad_xy - pad_dn * max(0.0, -wy) - float(coarse.low[1])) / dx_c_cur)))
        j1 = min(cny - 1, int(math.ceil((float(b_hi[1]) + pad_xy + pad_dn * max(0.0, wy) - float(coarse.low[1])) / dx_c_cur)))
        k0_raw = int(math.floor((float(b_lo[2]) - pad_bot - float(coarse.low[2])) / dx_c_cur))
        k0 = 0 if k0_raw <= 0 else max(1, k0_raw)
        k1 = min(cnz - 1, int(math.ceil((float(b_hi[2]) + pad_top - float(coarse.low[2])) / dx_c_cur)))
        if (i1 - i0) < 4 or (j1 - j0) < 4 or (k1 - k0) < 3:
            return coarse, None, None
        fine_low = coarse.low + np.array([i0, j0, k0], float) * dx_c_cur
        fine_shape = np.array([(i1 - i0) * 2, (j1 - j0) * 2, (k1 - k0) * 2], dtype=int)
        return coarse, Grid(fine_low, fine_shape, dx_f_cur), (i0, j0, k0)

    coarse, fine, offset = _build_pair(dx_f, 1.0)
    if fine is None:
        return uniform, None, None

    stepped_up = False
    if fine.count > fine_budget:
        c_tight, f_tight, off_tight = _build_pair(dx_f, 0.0)
        if f_tight is not None and f_tight.count <= fine_budget:
            lo, hi = 0.0, 1.0
            coarse, fine, offset = c_tight, f_tight, off_tight
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                c_m, f_m, off_m = _build_pair(dx_f, mid)
                if f_m is not None and f_m.count <= fine_budget:
                    lo = mid
                    coarse, fine, offset = c_m, f_m, off_m
                else:
                    hi = mid
        elif f_tight is not None:
            est = dx_f * ((f_tight.count / float(fine_budget)) ** (1.0 / 3.0))
            cand = max(dx_f + 5.0, float(math.ceil(est / 5.0) * 5.0))
            while cand <= 200.0:
                c_s, f_s, off_s = _build_pair(cand, 0.0)
                if f_s is not None and f_s.count <= fine_budget:
                    coarse, fine, offset = c_s, f_s, off_s
                    stepped_up = True
                    break
                cand += 5.0

    n_u, n_c, n_f = uniform.count, coarse.count, fine.count
    n_u_equiv = max(n_u, 8 * n_c)
    fine_vol_frac = n_f / max(n_u_equiv, 1)
    work_ratio = (n_c + 2 * n_f) / max(2 * n_u_equiv, 1)
    if stepped_up or (fine_vol_frac < 0.60 and work_ratio < 0.68) or (n_u_equiv > 1_800_000 and fine_vol_frac < 0.75):
        return coarse, fine, offset
    return uniform, None, None

def wind_at(keys: tuple[XYZ, ...], seconds: float) -> np.ndarray:
    if not keys:
        return np.zeros(3)
    t = seconds % keys[-1][0]
    for a, b in zip(keys, keys[1:]):
        if t < b[0]:
            f = .5 - .5 * math.cos(math.pi * (t - a[0]) / (b[0] - a[0]))
            speed = a[1] + f * (b[1] - a[1])
            angle = math.radians(a[2] + f * math.remainder(b[2] - a[2], 360))
            return speed * np.array((math.cos(angle), math.sin(angle), 0.))
    raise ValueError("Wind keys must start at zero and end at a positive time")

class Tables:
    def __init__(self, materials: tuple[Material, ...], config: Config):
        self.ids = {m.name: i for i, m in enumerate(materials, 1)}
        air = Material("Atmosphere", config.air_density, config.air_cp, (), (1, 1, 1), 0)
        self.rows = (air, *materials)
        self.capacity = np.array([m.density * m.heating_value / config.heat_per_oxygen for m in self.rows])
        count = TABLE_COUNT
        t = np.linspace(config.ambient_c, TABLE_TOP_C, count)
        kelvin = t + K0
        self.step = np.empty(len(self.rows))
        self.curves = np.empty((len(self.rows), count, 3), np.float32)
        for i, m in enumerate(self.rows):
            cp = np.interp(t, *zip(*m.cp)) * m.density
            k = np.interp(t, *zip(*m.conductivity)) if i else .0241 * (kelvin / 273.) ** 1.5 * 467. / (kelvin + 194.)
            h = np.r_[0., np.cumsum(.5 * (cp[1:] + cp[:-1]) * np.diff(t))]
            self.step[i] = h[-1] / (count - 1)
            energy = np.arange(count) * self.step[i]
            self.curves[i] = np.column_stack([np.interp(energy, h, v) for v in (kelvin, k, cp)])
        from nvidia import bind_tables
        self.device = bind_tables(self)

    def enthalpy(self, m: int, celsius: float) -> float:
        curve = self.curves[m, :, 0]
        return self.step[m] * np.interp(celsius + K0, curve, np.arange(curve.size))

def sample_environment(grid: Grid, env: Environment, objects: list[bpy.types.Object],
                       tables: Tables) -> tuple[np.ndarray, np.ndarray]:
    air = np.zeros(grid.count, np.int32), np.ones(grid.count, np.float32)
    if not objects:
        return air
    vertices, faces, offset = [], [], 0
    for ob in objects:
        world, tris = mesh_world(ob.data, np.array(ob.matrix_world))
        for chunk in np.array_split(tris, 1 + len(tris) // 100000):
            points = world[chunk]
            choose = np.all((points.max(1) >= grid.low) & (points.min(1) <= grid.high), axis=1)
            faces.append(chunk[choose] + offset)
        vertices.append(world)
        offset += len(world)
    chunks = [chunk for chunk in faces if len(chunk)]
    if not chunks:
        return air
    indices = np.concatenate(chunks)
    if not indices.size:
        return air
    used, flat = np.unique(indices.ravel(), return_inverse=True)
    points = np.vstack(vertices)[used]
    from nvidia import sample_solid
    solid = sample_solid(grid, points, flat, env.terrain)
    mid = np.where(solid > 0, tables.ids[env.material], 0).astype(np.int32)
    return mid, 1. - solid * np.array([1. - r.void for r in tables.rows], np.float32)[mid]

def shift_stored(grid: Grid, shift: tuple[int, int, int], fields) -> None:
    ox, oy, oz = (int(v) for v in shift)
    if (ox, oy, oz) == (0, 0, 0):
        return
    nx, ny, nz = (int(v) for v in grid.shape)
    span = lambda n, d: (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))
    (zs, zd), (ys, yd), (xs, xd) = span(nz, oz), span(ny, oy), span(nx, ox)
    for read, write, stride, population in fields:
        data = read()
        orig_dtype = np.asarray(data).dtype
        flat = np.ascontiguousarray(data, orig_dtype).ravel()
        vol = flat.reshape(stride, nz, ny, nx).transpose(1, 2, 3, 0) if population else flat.reshape(nz, ny, nx, stride)
        out = vol.copy()
        out[zd, yd, xd] = vol[zs, ys, xs]
        moved = out.transpose(3, 0, 1, 2) if population else out
        write(np.ascontiguousarray(moved, orig_dtype).reshape(np.shape(data)))

def nearest_occupied(grid: Grid, occupied: np.ndarray, points: np.ndarray) -> np.ndarray:
    guess = grid.indices(np.asarray(points, np.float64))
    occupied = np.asarray(occupied, np.int64)
    member = np.zeros(int(grid.count), np.bool_); member[occupied] = True
    donor = guess.copy()
    missing = np.flatnonzero(~member[guess])
    if not missing.size:
        return donor
    nx, ny, nz = (int(v) for v in grid.shape)
    base = guess[missing]
    bx, by, bz = (base % nx).astype(np.int32), ((base // nx) % ny).astype(np.int32), (base // (nx * ny)).astype(np.int32)
    unresolved = np.ones(missing.size, np.bool_)
    chosen = np.full(missing.size, int(occupied[0]), np.int64)
    for r in range(1, 31):
        still = np.flatnonzero(unresolved)
        if not still.size: break
        ax = np.arange(-r, r + 1, dtype=np.int32)
        ox, oy, oz = (a.ravel() for a in np.meshgrid(ax, ax, ax, indexing="ij"))
        sh = np.maximum(np.maximum(np.abs(ox), np.abs(oy)), np.abs(oz)) == r
        ox, oy, oz = ox[sh], oy[sh], oz[sh]
        for s in range(0, still.size, 2048):
            part = still[s:s + 2048]
            x, y, z = bx[part, None] + ox, by[part, None] + oy, bz[part, None] + oz
            valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
            lin = np.where(valid, x + nx * (y + ny * z), 0).astype(np.int64)
            hit = np.where(valid, member[lin], False)
            rows = np.flatnonzero(hit.any(axis=1))
            if rows.size:
                chosen[part[rows]] = lin[rows, hit[rows].argmax(axis=1)]
                unresolved[part[rows]] = False
    donor[missing] = chosen
    return donor

def relocate_bodies(solver, poses: np.ndarray, expose, read_extensive, write_extensive) -> None:
    geo = solver.geo
    old_cells, old_p, old_poses, old_owner = geo.cells, geo.p, geo.poses, geo.owner
    geo.update(poses, 1. / solver.config.fps)
    poses = geo.poses
    solver.carry_fields(geo.carry)
    freed = np.flatnonzero((old_p == 0) & (geo.p > 0))
    if freed.size:
        expose(freed)
    energy, fuel = read_extensive()
    previous = np.column_stack((energy, fuel))
    covered = (old_owner < 0) & (geo.owner >= 0)
    solver.buried[covered] = previous[covered]
    uncovered = (old_owner >= 0) & (geo.owner < 0)
    energy[uncovered], fuel[uncovered] = solver.buried[uncovered].T
    for old, new, before, now in zip(old_cells, geo.cells, old_poses, poses):
        if not len(new): continue
        if not len(old):
            energy[new], fuel[new] = 0., solver.tables.capacity[geo.mid[new]]
            continue
        points = (solver.grid.centres(new) - now[:3]) @ basis(now) @ basis(before).T + before[:3]
        sample = nearest_occupied(solver.grid, old, points)
        values = previous[sample]
        total = (1. - old_p[old]).astype(float) @ previous[old]
        weight = 1. - geo.p[new]
        for k in range(2):
            integral = weight.astype(float) @ values[:, k]
            values[:, k] = values[:, k] * (total[k] / integral) if integral > 0. else total[k] / weight.sum()
        energy[new], fuel[new] = values.T
    write_extensive(energy, fuel)

def require_physical(frame: int, data: dict) -> dict:
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError(f"Nonfinite physical state at frame {frame}")
    if min(data["temperature"].min(), data["surface"].min()) <= 0.:
        raise FloatingPointError(f"Invalid absolute temperature at frame {frame}")
    if data["rho"].min() <= 0. or data["gas"][:, 1:].min() < -1.e-6:
        raise FloatingPointError(f"Invalid density or concentration at frame {frame}")
    return data

def body_fingerprint(obj: bpy.types.Object) -> tuple:
    mw = obj.matrix_world
    mat_t = tuple(round(float(mw[r][c]), 4) for r in range(4) for c in range(4))
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    try:
        nv, npoly = len(mesh.vertices), len(mesh.polygons)
        bb = tuple(round(float(v), 4) for v in obj.dimensions)
    finally:
        ev.to_mesh_clear()
    return (obj.name, mat_t, nv, npoly, bb)

def live_mesh(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        world, triangles = mesh_world(mesh, np.array(evaluated.matrix_world))
    finally:
        evaluated.to_mesh_clear()
    pose = np.array((*(evaluated.matrix_world.translation / MM), *evaluated.matrix_world.to_quaternion()), float)
    return world, triangles, pose

class Occupancy:
    def __init__(self, grid: Grid, items: tuple[Item, ...], tables: Tables, background: tuple[np.ndarray, np.ndarray], scale: float, bodies=(), min_wall_cells: int = 1):
        self.grid, self.items, self.db, self.background, self.scale, self.bodies = grid, items, tables, background, scale, tuple(bodies)
        self.min_wall_cells = max(0, int(min_wall_cells))
        from nvidia import bind_geometry
        self.device = bind_geometry(grid)
        self.poses = np.stack([rest(item) for item in items]) if items else np.zeros((0, 7))
        self.carry = (0, 0, 0)
        self.revision = 0
        self.update(self.poses, 1.)

    def update(self, poses: np.ndarray, dt: float):
        from nvidia import sample_solid
        n = self.grid.count; poses = np.array(poses, float, copy=True)
        bpy.context.view_layer.update()
        live = []
        for idx, item in enumerate(self.items):
            if idx >= len(self.bodies): raise RuntimeError(f"No Blender object for {item.name}")
            world, tris, pose = live_mesh(self.bodies[idx]); poses[idx] = pose
            live.append(None if not world.size or not tris.size else (world, tris))
        self.mid, self.p = (a.copy() for a in self.background)
        self.owner, self.wall = np.full(n, -1, np.int32), np.zeros((n, 3), np.float32)
        self.cells, mesh_shifts, kept = [], [], []
        for i, (item, old, pose) in enumerate(zip(self.items, self.poses, poses)):
            if live[i] is None:
                ids, share = np.empty(0, np.int64), np.empty(0, np.float32)
            else:
                world, tris = live[i]
                cand = self.grid.cells(tuple(world.min(0).tolist()), tuple(world.max(0).tolist()))
                if cand.size:
                    frac = sample_solid(self.grid, world, tris, False, cand, min_wall_cells=self.min_wall_cells)
                    hit = frac > 0.
                    ids, share = cand[hit], frac[hit]
                else:
                    ids, share = np.empty(0, np.int64), np.empty(0, np.float32)
            mat = self.db.ids[item.material]
            keep = share >= 1. - self.p[ids]; ids, share = ids[keep], share[keep]
            self.mid[ids], self.owner[ids], self.p[ids] = mat, i, 1. - share * (1. - self.db.rows[mat].void)
            local, slide = (self.grid.centres(ids) - pose[:3]) @ basis(pose), pose[:3] - old[:3]
            whole = np.rint(slide / float(self.grid.step))
            mesh_shifts.append(tuple(int(v) for v in whole))
            full = slide + local @ (basis(pose) - basis(old)).T
            kept.append((ids, full, full - whole * float(self.grid.step))); self.cells.append(ids)
        self.cells = [ids[self.owner[ids] == i] for i, ids in enumerate(self.cells)]
        self.carry = mesh_shifts[0] if mesh_shifts and all(s == mesh_shifts[0] for s in mesh_shifts) else (0, 0, 0)
        factor = MM / (dt * self.scale)
        for ids, full, rem in kept:
            wv = (rem if self.carry != (0, 0, 0) else full) * factor
            spd = np.linalg.norm(wv, axis=-1, keepdims=True)
            wv = np.where(spd > 0.14, wv * (0.14 / np.maximum(spd, 1e-8)), wv)
            self.wall[ids] = wv
        self.poses = poses
        self.device.material.assign(self.mid); self.device.porosity.assign(self.p)
        self.device.wall.assign(self.wall)
        self.revision += 1

    def update_dirty(self, dirty_indices: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        from nvidia import sample_solid
        bpy.context.view_layer.update()
        old_p = self.p.copy()
        idxs = list(range(len(self.items))) if dirty_indices is None else [i for i in dirty_indices if 0 <= i < len(self.items)]
        if not idxs:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        # Compute union dirty AABB padded by 2 cells
        pad = 2.0 * float(self.grid.step)
        lo_all, hi_all = None, None
        live_map = {}
        for i in idxs:
            if len(self.cells[i]):
                c_pts = self.grid.centres(self.cells[i])
                c_lo, c_hi = c_pts.min(0) - pad, c_pts.max(0) + pad
                lo_all = c_lo if lo_all is None else np.minimum(lo_all, c_lo)
                hi_all = c_hi if hi_all is None else np.maximum(hi_all, c_hi)
            if i < len(self.bodies):
                world, tris, pose = live_mesh(self.bodies[i])
                self.poses[i] = pose
                if world.size and tris.size:
                    live_map[i] = (world, tris)
                    w_lo, w_hi = world.min(0) - pad, world.max(0) + pad
                    lo_all = w_lo if lo_all is None else np.minimum(lo_all, w_lo)
                    hi_all = w_hi if hi_all is None else np.maximum(hi_all, w_hi)
        if lo_all is None:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        dirty_cells = self.grid.cells(tuple(lo_all.tolist()), tuple(hi_all.tolist()))
        if not dirty_cells.size:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        # Reset only dirty_cells to background
        self.mid[dirty_cells] = self.background[0][dirty_cells]
        self.p[dirty_cells] = self.background[1][dirty_cells]
        self.owner[dirty_cells] = -1
        self.wall[dirty_cells] = 0.0
        # Re-voxelize every body that overlaps dirty_cells
        dirty_set_lo, dirty_set_hi = lo_all, hi_all
        for i, item in enumerate(self.items):
            if i >= len(self.bodies):
                continue
            if i in live_map:
                world, tris = live_map[i]
            else:
                world, tris, pose = live_mesh(self.bodies[i])
                self.poses[i] = pose
                if not world.size or not tris.size:
                    self.cells[i] = np.empty(0, np.int64)
                    continue
            w_lo, w_hi = world.min(0), world.max(0)
            if np.any(w_hi < dirty_set_lo) or np.any(w_lo > dirty_set_hi):
                continue
            ov_lo = np.maximum(w_lo - float(self.grid.step), dirty_set_lo)
            ov_hi = np.minimum(w_hi + float(self.grid.step), dirty_set_hi)
            cand = self.grid.cells(tuple(ov_lo.tolist()), tuple(ov_hi.tolist()))
            if not cand.size:
                if i in live_map:
                    self.cells[i] = np.empty(0, np.int64)
                continue
            frac = sample_solid(self.grid, world, tris, False, cand, min_wall_cells=self.min_wall_cells)
            hit = frac > 0.0
            ids, share = cand[hit], frac[hit]
            mat = self.db.ids[item.material]
            keep = share >= 1.0 - self.p[ids]
            ids, share = ids[keep], share[keep]
            self.mid[ids] = mat
            self.owner[ids] = i
            self.p[ids] = 1.0 - share * (1.0 - self.db.rows[mat].void)
            if i in live_map:
                self.cells[i] = ids
        self.cells = [np.flatnonzero(self.owner == i) for i in range(len(self.items))]
        self.device.material.assign(self.mid)
        self.device.porosity.assign(self.p)
        self.device.wall.assign(self.wall)
        self.revision += 1
        freed = np.flatnonzero((old_p == 0.0) & (self.p > 0.0))
        newly_solid = np.flatnonzero((old_p > 0.0) & (self.p == 0.0))
        return freed, newly_solid

def scene_physics_flags(scene: Scene, items: tuple[Item, ...], config: Config) -> tuple[bool, bool, float]:
    jet_temps = [j.temperature_c for j in getattr(scene, "jets", ()) if j.enabled and j.temperature_c is not None]
    heat_srcs = [h for h in getattr(scene, "heat_sources", ()) if h.enabled and (abs(h.watts) > 1e-6 or h.target_c is not None)]
    heat_temps = [h.target_c for h in heat_srcs if h.target_c is not None]
    temps = [config.ambient_c, scene.environment.initial_c, *(item.initial_c for item in items), *jet_temps, *heat_temps]
    max_c, min_c = max(temps), min(temps)
    has_contrast = max(abs(max_c - config.ambient_c), abs(min_c - config.ambient_c)) > 1e-3
    used = {item.material for item in items}
    if scene.environment.material:
        used.add(scene.environment.material)
    combustibles = [m for m in scene.materials if m.name in used and m.rate > 0. and m.heating_value > 0.]
    self_igniting = any(max_c > m.ignition_c for m in combustibles)
    thermal_active = has_contrast or self_igniting or bool(heat_srcs)
    combustion_active = thermal_active and bool(combustibles)
    return thermal_active, combustion_active, max_c

def paces(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...],
          thermal_active: bool = True, ground_enabled: bool = True,
          jets: tuple[Jet, ...] = ()) -> tuple[float, float, int]:
    dx = float(grid.step) * MM
    wind_speeds = [float(key[1]) for key in keys]
    jet_speeds = [min(float(j.speed_ms), 15.0) for j in jets if j.enabled and j.speed_ms > 0.0]
    if thermal_active:
        z_floor = max(0., float(grid.low[2]) * MM) if ground_enabled else float(grid.low[2]) * MM
        h_air = max(dx, float(grid.high[2]) * MM - z_floor)
        speeds = [math.sqrt(2. * config.gravity * h_air), *wind_speeds, *jet_speeds]
    else:
        max_wind = max(wind_speeds) if wind_speeds else 0.
        max_jet = max(jet_speeds) if jet_speeds else 0.
        speeds = [max(1.35 * max_wind, max_jet, 0.5)]
    steps = max(1, math.ceil(max(speeds) / (config.lattice_speed * dx * config.fps)))
    return dx, 1. / (config.fps * steps), steps

def prime_state(gas: np.ndarray, solid: np.ndarray, geo: Occupancy, scene: Scene) -> None:
    tables = geo.db
    for item, ids in zip(geo.items, geo.cells):
        if len(ids) == 0: continue
        solid[ids] = tables.enthalpy(tables.ids[item.material], item.initial_c)
        gas[ids, GAS_ENTHALPY] = tables.enthalpy(0, item.initial_c)
    name = scene.environment.material
    if not name or name not in tables.ids:
        return
    earth = tables.ids[name]
    body = np.flatnonzero((geo.mid == earth) & (geo.owner < 0) & (geo.p < 1.))
    if body.size:
        solid[body] = tables.enthalpy(earth, scene.environment.initial_c)
        pores = body[geo.p[body] > 0.]
        gas[pores, GAS_ENTHALPY] = tables.enthalpy(0, scene.environment.initial_c)

def project(path: str | Path) -> Path:
    result = (ROOT / path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError(f"Outside the project directory: {path}")
    return result

def link(name: str, data) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj

def select(obj: bpy.types.Object):
    for selected in bpy.context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

def _closed_volume(mesh: bpy.types.Mesh, label: str) -> float:
    bm = bmesh.new(); bm.from_mesh(mesh); bm.normal_update()
    vol = float(bm.calc_volume())
    if vol < 0.:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces)); vol = float(bm.calc_volume())
    area = sum(float(f.calc_area()) for f in bm.faces)
    for f in bm.faces: f.smooth = False
    bm.to_mesh(mesh); bm.free(); mesh.update()
    if vol <= 0. or not math.isfinite(vol):
        if area > 0. and math.isfinite(area):
            vol = max(area * 0.005, 1e-4)
            print(f"Open/thin-shell CAD mesh {label}: estimated volume {vol:.5f} m^3 from area {area:.4f} m^2", flush=True)
        else:
            raise ValueError(f"Non-positive volume for {label}")
    return vol

def _import_3mf(path: Path) -> list[bpy.types.Object]:
    unit_map = {"millimeter": 0.001, "centimeter": 0.01, "meter": 1.0, "inch": 0.0254, "foot": 0.3048, "micron": 1e-6}
    verts, tris = [], []
    with zipfile.ZipFile(path, "r") as zf:
        model_names = [n for n in zf.namelist() if n.lower().endswith(".model")]
        if not model_names:
            raise ValueError(f"No .model XML found inside 3MF archive {path.name}")
        root = ET.fromstring(zf.read(model_names[0]))
        scale = unit_map.get(root.attrib.get("unit", "millimeter").lower(), 0.001)
        for obj_el in root.iter():
            if obj_el.tag.endswith("mesh"):
                base = len(verts)
                for child in obj_el:
                    if child.tag.endswith("vertices"):
                        for v in child:
                            verts.append((float(v.attrib["x"]) * scale, float(v.attrib["y"]) * scale, float(v.attrib["z"]) * scale))
                    elif child.tag.endswith("triangles"):
                        for t in child:
                            tris.append((base + int(t.attrib["v1"]), base + int(t.attrib["v2"]), base + int(t.attrib["v3"])))
    if not verts or not tris:
        raise ValueError(f"Empty mesh in 3MF file {path.name}")
    mesh = bpy.data.meshes.new(path.stem)
    mesh.from_pydata(verts, [], tris)
    mesh.update()
    return [link(path.stem, mesh)]

def _import_cad_brep(path: Path) -> list[bpy.types.Object]:
    import sys, tempfile
    warp_dir = str((ROOT / ".warp").resolve())
    if Path(warp_dir).is_dir() and warp_dir not in sys.path:
        sys.path.insert(0, warp_dir)
    ext = path.suffix.lower()
    ftype = "iges" if ext in (".igs", ".iges") else "step"
    try:
        import cascadio
        glb_bytes = cascadio.load(path.read_bytes(), file_type=ftype, tol_linear=0.01, tol_angular=0.5)
        tmp_glb = Path(tempfile.gettempdir()) / f"forgecad_brep_{path.stem}.glb"
        tmp_glb.write_bytes(glb_bytes)
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(tmp_glb))
        return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    except ImportError:
        pass
    tmp_stl = Path(tempfile.gettempdir()) / f"forgecad_brep_{path.stem}.stl"
    try:
        import gmsh
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.write(str(tmp_stl))
        gmsh.finalize()
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=str(tmp_stl))
        return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    except ImportError:
        pass
    try:
        import cadquery as cq
        shape = cq.importers.importStep(str(path))
        cq.exporters.export(shape, str(tmp_stl), tolerance=0.5)
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=str(tmp_stl))
        return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    except ImportError:
        pass
    raise RuntimeError(
        f"Cannot import CAD B-Rep file {path.name}: no STEP/IGES tessellator (cascadio, gmsh, or cadquery) is installed "
        f"in Blender's Python. Install with: pip install --no-deps --target .warp cascadio"
    )

def _unit_scale_factor(ext: str, units: str, verts: np.ndarray) -> float:
    u = (units or "auto").strip().lower()
    explicit = {"m": 1.0, "mm": 0.001, "cm": 0.01, "in": 0.0254}
    if u in explicit:
        return explicit[u]
    if u != "auto":
        raise ValueError(f"Unknown --units value {units!r}; expected auto|m|mm|cm|in")
    if ext in (".obj", ".3mf"):
        return 1.0
    if verts.size:
        extent = float((verts.max(0) - verts.min(0)).max())
        if extent > 25.0:
            print(f"Auto-units: detected mm-scale {ext} mesh (max extent {extent:.1f} -> {extent * 0.001:.3f} m)", flush=True)
            return 0.001
    return 1.0

def import_named_meshes(path: Path, up_axis: str | None = None, units: str = "auto",
                        align_wind_angle: float | None = None) -> dict[str, tuple[bpy.types.Mesh, float]]:
    _pt0 = time.perf_counter() if ACTIVE_PROFILER is not None else 0.0
    before = set(bpy.data.objects)
    ext = path.suffix.lower()
    if ext == ".obj":
        use_y = (up_axis == "Y") if up_axis is not None else (plain_kind(path) == "photo")
        if use_y:
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
        else:
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
        added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
        added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
        added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    elif ext == ".fbx":
        if hasattr(bpy.ops.wm, "fbx_import"):
            bpy.ops.wm.fbx_import(filepath=str(path))
        else:
            bpy.ops.import_scene.fbx(filepath=str(path))
        added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path))
        added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    elif ext == ".3mf":
        added = _import_3mf(path)
    elif ext in CAD_BREP_EXTS:
        added = _import_cad_brep(path)
    else:
        raise ValueError(f"Unsupported mesh/CAD format: {ext}")
    if not added: raise ValueError(f"No mesh in {path.name}")
    if not body_tokens(path):
        if len(added) > 1:
            with bpy.context.temp_override(active_object=added[0], selected_editable_objects=added):
                bpy.ops.object.join()
        added = [added[0]]
        added[0].data.transform(added[0].matrix_world); added[0].matrix_world = Matrix.Identity(4)
        added[0].name = f"Body@0@{path.stem}"
    all_verts = []
    for obj in added:
        co = np.empty((len(obj.data.vertices), 3), np.float32)
        obj.data.vertices.foreach_get("co", co.ravel())
        if co.size:
            all_verts.append(co)
    stacked = np.vstack(all_verts) if all_verts else np.zeros((0, 3), np.float32)
    u_scale = _unit_scale_factor(ext, units, stacked)
    rot_mat = Matrix.Identity(4)
    if align_wind_angle is not None and stacked.shape[0] >= 3:
        xy = stacked[:, :2] - stacked[:, :2].mean(axis=0)
        cov = np.cov(xy.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        cur_ang = math.atan2(float(principal[1]), float(principal[0]))
        tgt_ang = math.radians(float(align_wind_angle))
        rot_mat = Matrix.Rotation(tgt_ang - cur_ang, 4, "Z")
    if abs(u_scale - 1.0) > 1e-9 or align_wind_angle is not None:
        xform = rot_mat @ Matrix.Scale(u_scale, 4)
        for obj in added:
            obj.data.transform(xform)
            obj.data.update()
    found = {}
    for obj in added:
        _, _, name, _ = parse_body(obj.name)
        if name in found: raise ValueError(f"Duplicate body {name} in {path.name}")
        found[name] = (obj.data, _closed_volume(obj.data, name))
        bpy.data.objects.remove(obj, do_unlink=True)
    if ACTIVE_PROFILER is not None:
        ACTIVE_PROFILER.add_startup("obj_import_s", time.perf_counter() - _pt0)
    return found

def place(obj: bpy.types.Object, pose: np.ndarray):
    obj.location = pose[:3] * MM
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = pose[3:]

