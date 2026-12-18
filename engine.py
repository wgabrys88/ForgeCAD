import argparse
import atexit
import copy
import json
import math
import os
import shutil
import socket
import sys
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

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


import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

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

WORK_AREA_SHARE = 4
EEVEE_VOLUME_TILE, EEVEE_VOLUME_SAMPLES, EEVEE_VOLUME_END_M = "2", 128, 80.
SHOT_WIDTH, SHOT_HEIGHT, SENSOR_HEIGHT_MM, VIEW_EXPOSURE, SHOT_SETTLE_S = 1600, 900, 24., 0., 0.35
SOLVE_SLICE_S, DRAW_YIELD_S = 1., 0.01
VIEW_ELEVATION, VIEW_AZIMUTH = 64., -36.
ORBIT_HZ, ORBIT_DEG_S = 30., 6.
SUBJECT_LENS_MM, SUBJECT_SENSOR_MM, SUBJECT_FILL, SUBJECT_AIM, SUBJECT_HEADROOM, SUBJECT_MIN_DISTANCE_M = 50., 72., 0.76, 0.42, 0.22, 0.8
CLIP_START, CLIP_END = 0.01, 1000.
AIR_FOLDER = "forgecad-air"
STREAM_ACROSS, STREAM_HEIGHT, STREAM_CAVITY_TARGET, STREAM_MIN_SPEED, STREAM_SIDES, AIR_MAX_VOXELS = 19, 5, 90, 0.005, 5, 2_400_000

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
                 wind_speed: float, wind_angle: float) -> Scene:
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
    for mat, temp, name, parent in specs:
        if mat not in known:
            raise ValueError(f"Unknown material {mat} on {name}")
        if parent and parent not in names:
            raise ValueError(f"{name} is fixed to unknown body {parent}")
        items.append(Item(name, mat, (0., 0., 0.), initial_c=temp, fixed_to=parent, file=relative, photo=photo))
    w = world_cfg["world"]
    g = w["ground"]
    ground = Environment(g["material"], terrain=True, initial_c=config.ambient_c)
    sun = tuple(float(v) for v in w["sun"])
    return Scene(
        path.stem, ground, materials, tuple(items), make_wind_keys(wind_speed, wind_angle),
        sun, float(w["sky_light"]), bool(g.get("enabled", True)),
        float(g["margin_m"]), float(g["depth_m"]), world_cfg["visuals"],
        up_axis=world_cfg.get("up_axis"),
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
    budget = (max(620_000, min(950_000, int(3.2 * n_subj))) if thermal_active
              else max(550_000, min(1_150_000, int(2.6 * n_subj))))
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
    dx_c = 2.0 * dx_f
    use_nested = bool(items) and allow_refine and not thermal_active
    b_lo, b_hi = subject_bounds(items, local_bounds)
    w0 = wind_at(wind_keys, 0.)
    depth_u = (min(full_depth_mm, max(300., 4. * dx_f)) if thermal_active else min(full_depth_mm, 2. * dx_f)) if ground_enabled else 0.
    depth_c = min(full_depth_mm, 2.0 * dx_c) if ground_enabled else 0.0
    ext_margin = domain_margins(b_lo, b_hi, w0, dx_c if use_nested else dx_f,
                                depth_c if use_nested else depth_u, thermal_active) if items else margin
    uniform = Grid.around(items, config, local_bounds, ext_margin, depth_u)
    if not use_nested:
        return uniform, None, None
    coarse_cfg = replace(config, cell_mm=dx_c)
    coarse = Grid.around(items, coarse_cfg, local_bounds, ext_margin, depth_c)
    cnx, cny, cnz = (int(v) for v in coarse.shape)
    span = b_hi - b_lo
    pad_xy = max(2.0 * dx_c, 0.08 * float(min(span[0], span[1])))
    pad_top = max(2.0 * dx_c, 0.15 * float(span[2]))
    pad_bot = dx_c
    w_xy = np.array((float(w0[0]), float(w0[1])), float)
    w_spd = float(np.linalg.norm(w_xy))
    l_wake = float(np.clip(max(float(span[2]), 0.45 * float(min(span[0], span[1]))), 400.0, 2200.0))
    pad_dn = min(0.35 * l_wake, 400.0) if w_spd > 0.05 else 0.0
    wx, wy = (float(w_xy[0] / w_spd), float(w_xy[1] / w_spd)) if w_spd > 0.05 else (0.0, 0.0)

    i0 = max(1, int(math.floor((float(b_lo[0]) - pad_xy - pad_dn * max(0.0, -wx) - float(coarse.low[0])) / dx_c)))
    i1 = min(cnx - 1, int(math.ceil((float(b_hi[0]) + pad_xy + pad_dn * max(0.0, wx) - float(coarse.low[0])) / dx_c)))
    j0 = max(1, int(math.floor((float(b_lo[1]) - pad_xy - pad_dn * max(0.0, -wy) - float(coarse.low[1])) / dx_c)))
    j1 = min(cny - 1, int(math.ceil((float(b_hi[1]) + pad_xy + pad_dn * max(0.0, wy) - float(coarse.low[1])) / dx_c)))
    k0_raw = int(math.floor((float(b_lo[2]) - pad_bot - float(coarse.low[2])) / dx_c))
    k0 = 0 if k0_raw <= 0 else max(1, k0_raw)
    k1 = min(cnz - 1, int(math.ceil((float(b_hi[2]) + pad_top - float(coarse.low[2])) / dx_c)))

    if (i1 - i0) < 4 or (j1 - j0) < 4 or (k1 - k0) < 3:
        return uniform, None, None
    fine_low = coarse.low + np.array([i0, j0, k0], float) * dx_c
    fine_shape = np.array([(i1 - i0) * 2, (j1 - j0) * 2, (k1 - k0) * 2], dtype=int)
    fine = Grid(fine_low, fine_shape, dx_f)

    n_u, n_c, n_f = uniform.count, coarse.count, fine.count
    fine_vol_frac = n_f / max(n_u, 1)
    work_ratio = (n_c + 2 * n_f) / max(2 * n_u, 1)
    if (fine_vol_frac < 0.60 and work_ratio < 0.68) or (n_u > 1_800_000 and fine_vol_frac < 0.75):
        return coarse, fine, (i0, j0, k0)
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
    def __init__(self, grid: Grid, items: tuple[Item, ...], tables: Tables, background: tuple[np.ndarray, np.ndarray], scale: float, bodies=()):
        self.grid, self.items, self.db, self.background, self.scale, self.bodies = grid, items, tables, background, scale, tuple(bodies)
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
                    frac = sample_solid(self.grid, world, tris, False, cand)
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
            self.wall[ids] = (rem if self.carry != (0, 0, 0) else full) * factor
        self.poses = poses
        self.device.material.assign(self.mid); self.device.porosity.assign(self.p)
        self.device.wall.assign(self.wall)
        self.revision += 1

def scene_physics_flags(scene: Scene, items: tuple[Item, ...], config: Config) -> tuple[bool, bool, float]:
    temps = [config.ambient_c, scene.environment.initial_c, *(item.initial_c for item in items)]
    max_c, min_c = max(temps), min(temps)
    has_contrast = max(abs(max_c - config.ambient_c), abs(min_c - config.ambient_c)) > 1e-3
    used = {item.material for item in items}
    if scene.environment.material:
        used.add(scene.environment.material)
    combustibles = [m for m in scene.materials if m.name in used and m.rate > 0. and m.heating_value > 0.]
    self_igniting = any(max_c > m.ignition_c for m in combustibles)
    thermal_active = has_contrast or self_igniting
    combustion_active = thermal_active and bool(combustibles)
    return thermal_active, combustion_active, max_c

def paces(config: Config, grid: Grid, keys: tuple[XYZ, ...], items: tuple[Item, ...],
          thermal_active: bool = True, ground_enabled: bool = True) -> tuple[float, float, int]:
    dx = float(grid.step) * MM
    wind_speeds = [float(key[1]) for key in keys]
    if thermal_active:
        z_floor = max(0., float(grid.low[2]) * MM) if ground_enabled else float(grid.low[2]) * MM
        h_air = max(dx, float(grid.high[2]) * MM - z_floor)
        speeds = [math.sqrt(2. * config.gravity * h_air), *wind_speeds]
    else:
        max_wind = max(wind_speeds) if wind_speeds else 0.
        speeds = [max(1.35 * max_wind, 0.5)]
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
    for f in bm.faces: f.smooth = False
    bm.to_mesh(mesh); bm.free(); mesh.update()
    if vol <= 0. or not math.isfinite(vol): raise ValueError(f"Non-positive volume for {label}")
    return vol

def import_named_meshes(path: Path, up_axis: str | None = None) -> dict[str, tuple[bpy.types.Mesh, float]]:
    _pt0 = time.perf_counter() if ACTIVE_PROFILER is not None else 0.0
    before = set(bpy.data.objects)
    use_y = (up_axis == "Y") if up_axis is not None else (plain_kind(path) == "photo")
    if use_y:
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not added: raise ValueError(f"No mesh in {path.name}")
    if not body_tokens(path):
        if len(added) > 1:
            with bpy.context.temp_override(active_object=added[0], selected_editable_objects=added):
                bpy.ops.object.join()
        added = [added[0]]
        added[0].data.transform(added[0].matrix_world); added[0].matrix_world = Matrix.Identity(4)
        added[0].name = f"Body@0@{path.stem}"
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

class Dynamics:
    def __init__(self, view, items: tuple[Item, ...], config: Config):
        scene = bpy.context.scene; scene.gravity = (0., 0., -config.gravity)
        for obj in view.environment: self.attach(obj, "PASSIVE", "MESH")
        self.objects = {}
        for item, visible, mass in zip(items, view.bodies, view.masses):
            ob = link(f"Motion {item.name}", visible.data)
            place(ob, rest(item)); ob.hide_render = True
            self.attach(ob, "ACTIVE", "CONVEX_HULL")
            ob.rigid_body.mass, ob.rigid_body.use_deactivation = mass, True
            self.objects[item.name] = ob
        w = scene.rigidbody_world
        w.substeps_per_frame, w.solver_iterations = 24, 40
        w.point_cache.frame_start, w.point_cache.frame_end = 1, config.end_frame
        for item in items:
            if item.fixed_to:
                j = link(f"Mount {item.name}", None); j.location = self.objects[item.name].location
                bpy.context.view_layer.update(); select(j); bpy.ops.rigidbody.constraint_add(type="FIXED")
                c = j.rigid_body_constraint
                c.object1, c.object2, c.disable_collisions = self.objects[item.fixed_to], self.objects[item.name], True
                j.hide_set(True)
        for obj in self.objects.values(): obj.hide_set(True)
        scene.frame_set(1)

    @staticmethod
    def attach(obj: bpy.types.Object, kind: str, shape: str):
        was_hidden = obj.hide_viewport
        if was_hidden: obj.hide_viewport = False
        bpy.context.view_layer.update(); select(obj); bpy.ops.rigidbody.object_add(type=kind)
        b = obj.rigid_body
        b.collision_shape, b.mesh_source, b.use_margin, b.collision_margin, b.friction, b.restitution = shape, "BASE", True, .0001, .75, 0.
        if was_hidden: obj.hide_viewport = True

    def advance(self, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        g = bpy.context.evaluated_depsgraph_get()
        return np.array([(*(m.translation / MM), *m.to_quaternion()) for m in (o.evaluated_get(g).matrix_world for o in self.objects.values())])

class Nodes:
    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree

    def node(self, kind: str, **inputs):
        node = self.tree.nodes.new(kind)
        for name, value in inputs.items():
            node.inputs[name.replace("_", " ")].default_value = value
        return node

    def wire(self, src, output: str | int, dst, socket: str | int):
        self.tree.links.new(src.outputs[output], dst.inputs[socket])

    def attribute(self, name: str):
        node = self.node("ShaderNodeAttribute")
        node.attribute_name = name
        return node

    def scalar(self, op: str, source, output: str | int, value: float):
        node = self.node("ShaderNodeMath"); node.operation = op
        self.wire(source, output, node, 0)
        node.inputs[1].default_value = value
        return node

def incandescence(nodes: Nodes, emissivity: float, vis: dict):
    temperature = nodes.attribute("kelvin")
    color = nodes.node("ShaderNodeBlackbody")
    nodes.wire(temperature, "Fac", color, "Temperature")
    ratio = nodes.node("ShaderNodeMath"); ratio.operation = "DIVIDE"
    ratio.inputs[0].default_value = float(vis["planck_slope"])
    nodes.wire(temperature, "Fac", ratio, 1)
    intensity = nodes.scalar("EXPONENT", ratio, 0, 0.)
    strength = nodes.scalar("MULTIPLY", intensity, 0, emissivity * float(vis["incandescent_gain"]))
    return color, strength

def rgba(color, gain: float = 1.) -> tuple[float, float, float, float]:
    r, g, b = np.clip(np.multiply(color, gain), 0., 1.)
    return (float(r), float(g), float(b), 1.)

def course_vector(nodes: Nodes):
    parts = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(nodes.node("ShaderNodeTexCoord"), "Object", parts, "Vector")
    ab = nodes.node("ShaderNodeVectorMath"); ab.operation = "ABSOLUTE"
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Normal", ab, 0)
    w = nodes.node("ShaderNodeSeparateXYZ"); nodes.wire(ab, "Vector", w, "Vector")
    sy = nodes.node("ShaderNodeMath"); sy.operation = "ADD"
    nodes.wire(w, "Y", sy, 0); nodes.wire(w, "Z", sy, 1)
    span = nodes.node("ShaderNodeMath"); span.operation = "ADD"
    nodes.wire(w, "X", span, 0); nodes.wire(sy, "Value", span, 1)
    total = None
    for wt, along, up in (("X", "Y", "Z"), ("Y", "X", "Z"), ("Z", "X", "Y")):
        share = nodes.node("ShaderNodeMath"); share.operation = "DIVIDE"
        nodes.wire(w, wt, share, 0); nodes.wire(span, "Value", share, 1)
        made = nodes.node("ShaderNodeCombineXYZ")
        nodes.wire(parts, along, made, "X"); nodes.wire(parts, up, made, "Y")
        sc = nodes.node("ShaderNodeVectorMath"); sc.operation = "SCALE"
        nodes.wire(made, "Vector", sc, 0); nodes.wire(share, "Value", sc, "Scale")
        if total is None:
            total = sc
        else:
            add = nodes.node("ShaderNodeVectorMath"); add.operation = "ADD"
            nodes.wire(total, "Vector", add, 0); nodes.wire(sc, "Vector", add, 1)
            total = add
    return total

def brick_node(nodes: Nodes, vector, cfg: dict, mortar_smooth: float, primary, secondary, mortar_color):
    brick = nodes.node("ShaderNodeTexBrick", Scale=cfg["scale"], Mortar_Size=cfg["mortar"],
                       Mortar_Smooth=mortar_smooth, Brick_Width=cfg["width"], Row_Height=cfg["row"])
    brick.inputs["Color1"].default_value = primary
    brick.inputs["Color2"].default_value = secondary
    brick.inputs["Mortar"].default_value = mortar_color
    nodes.wire(vector, "Vector", brick, "Vector")
    return brick

def _glow_bsdf(nodes: Nodes, data: Material, vis: dict):
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=data.roughness, Metallic=data.metallic)
    color, strength = incandescence(nodes, data.emissivity, vis)
    nodes.wire(color, "Color", bsdf, "Emission Color")
    nodes.wire(strength, 0, bsdf, "Emission Strength")
    return bsdf

def patterned_bsdf(nodes: Nodes, data: Material, texture, bump: float, vis: dict):
    bsdf = _glow_bsdf(nodes, data, vis)
    nodes.wire(texture, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=bump, Distance=vis["brick"]["bump_m"])
    nodes.wire(texture, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    return bsdf

def _noise_surface(nodes: Nodes, data: Material, output, scale: float, detail: float,
                   colors: tuple[tuple, tuple], bump: float, distance: float, vis: dict) -> None:
    gr = vis["grain"]
    bsdf = _glow_bsdf(nodes, data, vis)
    nodes.wire(bsdf, "BSDF", output, "Surface")
    tex = nodes.node("ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=gr["noise_roughness"])
    nodes.wire(nodes.node("ShaderNodeTexCoord"), "Object", tex, "Vector")
    tone = nodes.node("ShaderNodeValToRGB")
    for marker, level, col in zip(tone.color_ramp.elements, gr["stops"], colors):
        marker.position, marker.color = level, col
    nodes.wire(tex, "Fac", tone, "Fac")
    nodes.wire(tone, "Color", bsdf, "Base Color")
    relief = nodes.node("ShaderNodeBump", Strength=bump, Distance=distance)
    nodes.wire(tex, "Fac", relief, "Height")
    nodes.wire(relief, "Normal", bsdf, "Normal")
    return bsdf

def coursed_surface(nodes: Nodes, data: Material, output, vis: dict) -> None:
    br, ti = vis["brick"], vis["tile"]
    split = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Normal", split, "Vector")
    slope = nodes.scalar("GREATER_THAN", split, "Z", vis["roof_normal_z"])
    mortar, vector = rgba(vis["mortar_color"]), course_vector(nodes)
    brick = brick_node(nodes, vector, br, br["mortar_smooth"],
                       rgba(data.color, br["light_gain"]), rgba(data.color, br["dark_gain"]), mortar)
    tile = brick_node(nodes, vector, ti, br["mortar_smooth"],
                      rgba(ti["color"], ti["light_gain"]), rgba(ti["color"], ti["dark_gain"]), mortar)
    mix = nodes.node("ShaderNodeMixShader")
    nodes.wire(slope, "Value", mix, 0)
    nodes.wire(patterned_bsdf(nodes, data, brick, br["bump"], vis), "BSDF", mix, 1)
    nodes.wire(patterned_bsdf(nodes, data, tile, ti["bump"], vis), "BSDF", mix, 2)
    nodes.wire(mix, "Shader", output, "Surface")

def _apply_radial_fade(nodes: Nodes, material: bpy.types.Material, bsdf, fade: tuple[float, float, float, float]) -> None:
    cx, cy, r_in, r_out = fade
    pos = nodes.node("ShaderNodeSeparateXYZ")
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Position", pos, "Vector")
    xy = nodes.node("ShaderNodeCombineXYZ")
    nodes.wire(pos, "X", xy, "X"); nodes.wire(pos, "Y", xy, "Y")
    dist = nodes.node("ShaderNodeVectorMath"); dist.operation = "DISTANCE"
    nodes.wire(xy, "Vector", dist, 0); dist.inputs[1].default_value = (cx, cy, 0.)
    ramp = nodes.node("ShaderNodeMapRange")
    ramp.interpolation_type, ramp.clamp = "SMOOTHERSTEP", True
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = r_in, r_out
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 1., 0.
    nodes.wire(dist, "Value", ramp, "Value")
    alpha = nodes.scalar("POWER", ramp, "Result", 1.5)
    nodes.wire(alpha, "Value", bsdf, "Alpha")
    if hasattr(material, "surface_render_method"): material.surface_render_method = "BLENDED"
    if hasattr(material, "use_transparency_overlap"): material.use_transparency_overlap = False

def surface_material(data: Material, vis: dict, ground_fade: tuple[float, float, float, float] | None = None) -> bpy.types.Material:
    material = bpy.data.materials.new(data.name)
    material.use_nodes = True
    nodes = Nodes(material.node_tree); nodes.tree.nodes.clear()
    output = nodes.node("ShaderNodeOutputMaterial")
    if data.finish == COURSED:
        coursed_surface(nodes, data, output, vis)
    elif data.finish == SOIL:
        gr = vis["ground"]
        bsdf = _glow_bsdf(nodes, data, vis)
        bsdf.inputs["Roughness"].default_value = 0.92
        geom = nodes.node("ShaderNodeNewGeometry")
        grid_tex = nodes.node(
            "ShaderNodeTexBrick", Scale=1.0,
            Color1=rgba(gr["base"]), Color2=rgba(gr["base"]), Mortar=rgba(gr["grid"]),
            Brick_Width=float(gr["cell_m"]), Row_Height=float(gr["cell_m"]),
            Mortar_Size=float(gr["line_m"]), Mortar_Smooth=0.008,
        )
        grid_tex.offset = 0.0
        nodes.wire(geom, "Position", grid_tex, "Vector")
        nodes.wire(grid_tex, "Color", bsdf, "Base Color")
        nodes.wire(bsdf, "BSDF", output, "Surface")
        if ground_fade is not None:
            _apply_radial_fade(nodes, material, bsdf, ground_fade)
    elif data.finish == METAL:
        bsdf = _glow_bsdf(nodes, data, vis)
        bsdf.inputs["Base Color"].default_value = rgba(data.color)
        nodes.wire(bsdf, "BSDF", output, "Surface")
    else:
        gr = vis["grain"]
        _noise_surface(nodes, data, output, 1. / (data.grain_mm * MM), gr["detail"],
                       tuple(rgba(data.color, g) for g in gr["gains"]), gr["bump"], data.grain_mm * gr["relief"], vis)
    return material

def add_glow(existing: bpy.types.Material, emissivity: float, vis: dict) -> None:
    existing.use_nodes = True
    nodes = Nodes(existing.node_tree)
    for output in list(nodes.tree.nodes):
        if output.type != "OUTPUT_MATERIAL" or not output.inputs["Surface"].is_linked:
            continue
        prior = output.inputs["Surface"].links[0].from_socket
        color, strength = incandescence(nodes, emissivity, vis)
        light = nodes.node("ShaderNodeEmission")
        nodes.wire(color, "Color", light, "Color")
        nodes.wire(strength, 0, light, "Strength")
        add = nodes.node("ShaderNodeAddShader")
        nodes.tree.links.new(prior, add.inputs[0])
        nodes.wire(light, 0, add, 1)
        nodes.wire(add, 0, output, "Surface")

class EnvironmentHeat:
    def __init__(self, objects: list[bpy.types.Object], grid: Grid, default, ambient: float, vis: dict):
        self.samples, self.ambient, linked = [], ambient, set()
        material, shader = default
        for obj in objects:
            mesh = obj.data
            world, _ = mesh_world(mesh, np.array(obj.matrix_world))
            verts = np.flatnonzero(np.all((world >= grid.low) & (world < grid.high), axis=1))
            if not verts.size: continue
            kelvin = np.full(len(world), ambient, np.float32)
            attr = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
            attr.data.foreach_set("value", kelvin)
            self.samples.append((mesh, verts, grid.indices(world[verts]), kelvin))
            if not mesh.materials: mesh.materials.append(shader)
            for m in mesh.materials:
                if m != shader and m not in linked:
                    linked.add(m); add_glow(m, material.emissivity, vis)

    def update(self, frame: Arrays):
        for mesh, verts, ids, kelvin in self.samples:
            vals = frame["surface"][ids]
            hot = (frame["owner"][ids] < 0) & (frame["void"][ids] < 1.) & (vals > 700.)
            if hot.any() or kelvin.max() > 700.:
                kelvin[verts] = np.where(hot, vals, self.ambient)
                mesh.attributes["kelvin"].data.foreach_set("value", kelvin)
                mesh.update()

def lighting(spec: Scene):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = VIEW_EXPOSURE
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    nodes = Nodes(scene.world.node_tree); nodes.tree.nodes.clear()
    alt, az, _ = spec.sun
    sky = nodes.node("ShaderNodeTexSky")
    sky.sky_type, sky.sun_elevation, sky.sun_rotation, sky.sun_disc = "MULTIPLE_SCATTERING", math.radians(alt), math.radians(az), False
    dome = nodes.node("ShaderNodeBackground", Strength=spec.sky_light)
    nodes.wire(sky, "Color", dome, "Color")
    # Soft studio/sky horizon gradient for camera rays (eliminates harsh dark sky-hemisphere band)
    neg = nodes.node("ShaderNodeVectorMath"); neg.operation = "SCALE"
    nodes.wire(nodes.node("ShaderNodeNewGeometry"), "Incoming", neg, 0); neg.inputs["Scale"].default_value = -1.
    sep = nodes.node("ShaderNodeSeparateXYZ"); nodes.wire(neg, "Vector", sep, "Vector")
    elev = nodes.node("ShaderNodeMapRange"); elev.clamp = True
    elev.inputs["From Min"].default_value, elev.inputs["From Max"].default_value = -0.25, 0.55
    nodes.wire(sep, "Z", elev, "Value")
    grad = nodes.node("ShaderNodeValToRGB"); grad.color_ramp.interpolation = "B_SPLINE"
    e0, e1 = grad.color_ramp.elements[0], grad.color_ramp.elements[1]
    e0.position, e0.color = 0.0, (0.13, 0.15, 0.19, 1.0)
    e1.position, e1.color = 1.0, (0.34, 0.43, 0.56, 1.0)
    em = grad.color_ramp.elements.new(0.34); em.color = (0.22, 0.26, 0.32, 1.0)
    nodes.wire(elev, "Result", grad, "Fac")
    backdrop = nodes.node("ShaderNodeBackground", Strength=1.0)
    nodes.wire(grad, "Color", backdrop, "Color")
    mix = nodes.node("ShaderNodeMixShader")
    nodes.wire(nodes.node("ShaderNodeLightPath"), "Is Camera Ray", mix, "Fac")
    nodes.wire(dome, "Background", mix, 1); nodes.wire(backdrop, "Background", mix, 2)
    nodes.wire(mix, "Shader", nodes.node("ShaderNodeOutputWorld"), "Surface")
    if hasattr(scene.world, "use_sun_shadow"): scene.world.use_sun_shadow = False
    if hasattr(scene.world, "sun_threshold"): scene.world.sun_threshold = 1e4

def _upsample(field: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return field
    from nvidia import upsample_trilinear_gpu
    return upsample_trilinear_gpu(field, factor)

def _into_solids(field: np.ndarray, air: np.ndarray, reach: int) -> np.ndarray:
    from nvidia import into_solids_gpu
    return into_solids_gpu(field, air, reach)

_VOLUME_FADE_CACHE: dict[tuple[tuple[int, int, int], bool], np.ndarray] = {}

def _volume_fade_envelope(shape: tuple[int, int, int], ground_enabled: bool = True) -> np.ndarray:
    key = (shape, bool(ground_enabled))
    cached = _VOLUME_FADE_CACHE.get(key)
    if cached is not None:
        return cached
    def _sstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0., 1.)
        return (t * t * (3. - 2. * t)).astype(np.float32)
    nx, ny, nz = shape
    fx = (np.arange(nx, dtype=np.float32) + 0.5) / float(nx)
    fy = (np.arange(ny, dtype=np.float32) + 0.5) / float(ny)
    fz = (np.arange(nz, dtype=np.float32) + 0.5) / float(nz)
    ex = _sstep(0.0, 0.10, fx) * (1. - _sstep(0.90, 1.0, fx))
    ey = _sstep(0.0, 0.10, fy) * (1. - _sstep(0.90, 1.0, fy))
    ez = 1. - _sstep(0.86, 1.0, fz)
    if not ground_enabled:
        ez = ez * _sstep(0.0, 0.10, fz)
    env = (ex[:, None, None] * ey[None, :, None] * ez[None, None, :]).astype(np.float32)
    if len(_VOLUME_FADE_CACHE) > 8:
        _VOLUME_FADE_CACHE.clear()
    _VOLUME_FADE_CACHE[key] = env
    return env

def air_signals(grid: Grid, data: Arrays, ambient_c: float, reach: int) -> dict[str, np.ndarray | np.float32]:
    nx, ny, nz = (int(v) for v in grid.shape); shape = (nz, ny, nx)
    gas = np.asarray(data["gas"], np.float32)
    air = np.asarray(data["material"]).reshape(shape) == 0
    zero = np.float32(0.)
    t_arr = np.asarray(data["temperature"], np.float32)
    t_amb = np.float32(ambient_c + K0)
    heat = np.maximum(t_arr.reshape(shape) - t_amb, 0.) if float(t_arr.max()) > float(t_amb) else zero
    ox = gas[:, GAS_OXYGEN]
    if float(ox.max()) - float(ox.min()) > 1e-6:
        ox3 = ox.reshape(shape)
        spent = np.clip(1. - ox3 / max(float(np.median(ox3[air])), 1e-4), 0., 1.)
    else:
        spent = zero
    vap = gas[:, GAS_VAPOR]
    if float(vap.max()) > 0.:
        vap3 = vap.reshape(shape)
        vapor = np.maximum(vap3 - float(np.median(vap3[air])), 0.)
    else:
        vapor = zero
    fuel_raw = gas[:, GAS_FUEL]
    fuel = np.maximum(fuel_raw.reshape(shape), 0.) if float(fuel_raw.max()) > 0. else zero
    flame_raw = np.asarray(data["flame"], np.float32)
    flame = np.maximum(flame_raw.reshape(shape), 0.) if float(flame_raw.max()) > 0. else zero
    raw = {"heat": heat, "spent": spent, "vapor": vapor, "fuel": fuel, "flame": flame}
    return {k: (_into_solids(v, air, reach) if isinstance(v, np.ndarray) and v.any() else zero) for k, v in raw.items()}

def _air_factor(grid: Grid, vis: dict) -> int:
    factor = max(1, round(float(grid.step) / float(vis["air_voxel_mm"])))
    while factor > 1 and grid.count * (factor ** 3) > AIR_MAX_VOXELS:
        factor -= 1
    return factor

def air_look(grid: Grid, data: Arrays, ambient_c: float, vis: dict, tracer: np.ndarray | None = None, ground_enabled: bool = True):
    pad, reach = int(vis["air_pad"]), int(vis["air_reach"])
    factor = _air_factor(grid, vis)
    shape = tuple(int(v) * factor + 2 * pad for v in grid.shape)
    zero = np.float32(0.)
    signals = air_signals(grid, data, ambient_c, reach)
    s = {k: (np.pad(_upsample(v, factor), pad).transpose(2, 1, 0) if isinstance(v, np.ndarray) and v.any() else zero) for k, v in signals.items()}
    heat = s["heat"]
    has_heat = isinstance(heat, np.ndarray)
    incand = np.clip((heat - 380.) / 720., 0., 1.).astype(np.float32) if has_heat else zero
    has_flame = isinstance(s["flame"], np.ndarray)
    fire = (1. - np.exp(-s["flame"] / 1.8e4)).astype(np.float32) if has_flame else zero
    comb_parts = []
    if isinstance(s["spent"], np.ndarray):
        soot = np.clip(s["spent"], 0., 1.).astype(np.float32)
        comb_parts.append((6.5 * (1. - np.exp(-soot / 0.12)), (0.09, 0.09, 0.10)))
    if isinstance(s["vapor"], np.ndarray):
        comb_parts.append((2.6 * (1. - np.exp(-s["vapor"] / 0.004)), (0.92, 0.94, 0.96)))
    if isinstance(s["fuel"], np.ndarray):
        comb_parts.append((1.6 * (1. - np.exp(-s["fuel"] / 0.004)), (0.26, 0.20, 0.14)))
    if has_flame or has_heat:
        flame_d = np.maximum(fire, np.power(incand, 1.35)) if (has_flame and has_heat) else (fire if has_flame else np.power(incand, 1.35))
        if isinstance(flame_d, np.ndarray) and flame_d.any():
            comb_parts.append((0.65 * flame_d, (1.00, 0.60, 0.16)))
    parts = list(comb_parts)
    opacity = float(np.clip(vis.get("wind_smoke_opacity", 0.22), 0., 1.))
    if tracer is not None and opacity > 1e-4 and tracer.any():
        t_grid = np.pad(tracer, pad).transpose(2, 1, 0)
        tf = float(vis.get("tracer_floor", 0.015))
        t_norm = np.clip((t_grid - tf) / max(0.55 - tf, 0.05), 0., 1.)
        t_d = (1.10 * opacity) * (t_norm * t_norm * (3.0 - 2.0 * t_norm))
        if comb_parts:
            comb_d = np.zeros(shape, np.float32)
            for p, _ in comb_parts: comb_d += p
            t_d = (t_d * np.exp(-3.8 * comb_d)).astype(np.float32)
        smoke_rgb = tuple(float(np.clip(c, 0., 1.)) for c in vis.get("wind_smoke_color", (0.58, 0.78, 0.96)))
        parts.append((t_d, smoke_rgb))
    env = _volume_fade_envelope(shape, ground_enabled)
    density = np.zeros(shape, np.float32)
    for part, _ in parts: density += part
    density *= env
    active = density >= float(vis["air_floor"]); density[~active] = 0.
    color, glow = np.zeros(shape + (3,), np.float32), np.zeros(shape + (3,), np.float32)
    if active.any():
        d_raw = np.maximum(density[active] / np.maximum(env[active], 1e-4), 1e-6)[..., None]
        col_acc = np.zeros((int(active.sum()), 3), np.float32)
        for p, t in parts:
            col_acc += p[active][..., None] * np.array(t, np.float32)
        color[active] = col_acc / d_raw
        if has_heat or has_flame:
            lit = np.zeros((int(active.sum()), 3), np.float32)
            if has_heat:
                shine = heat[active]
                hs, hc = vis["heat_stops"], vis["heat_colors"]
                ramp = np.stack([np.interp(shine, hs, [c[k] for c in hc]).astype(np.float32) for k in range(3)], -1)
                lit += ramp * (45. * np.power(incand[active], 1.6))[..., None]
            if has_flame:
                lit += np.array((1.00, 0.76, 0.28), np.float32) * (28. * fire[active])[..., None]
            glow[active] = lit * env[active][..., None]
    return density, color, glow, factor

def _air_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Air volume"); mat.use_nodes = True
    nodes = Nodes(mat.node_tree); nodes.tree.nodes.clear()
    gas = nodes.node("ShaderNodeVolumePrincipled", Anisotropy=0.3, Emission_Strength=1.)
    nodes.wire(nodes.attribute("density"), "Fac", gas, "Density")
    nodes.wire(nodes.attribute("color"), "Color", gas, "Color")
    nodes.wire(nodes.attribute("glow"), "Color", gas, "Emission Color")
    nodes.wire(gas, "Volume", nodes.node("ShaderNodeOutputMaterial"), "Volume")
    return mat

class AirVolume:
    def __init__(self, vis: dict):
        import openvdb
        self.vdb, self.vis = openvdb, vis
        self.folder = Path(bpy.app.tempdir) / AIR_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        bpy.context.preferences.system.memory_cache_limit = int(vis["air_cache_mb"])
        bpy.context.preferences.is_dirty = False
        self.obj, self.serial, self.files = None, 0, []
        atexit.register(self.cleanup)

    def cleanup(self) -> None:
        for p in list(self.files):
            try: p.unlink(missing_ok=True)
            except OSError: pass
        self.files.clear()
        shutil.rmtree(self.folder, ignore_errors=True)

    def _grid(self, kind, name: str, values: np.ndarray, voxel: float):
        g = kind(); g.copyFromArray(values); g.name = name
        g.transform = self.vdb.createLinearTransform(voxelSize=voxel)
        return g

    def update(self, grid: Grid, data: Arrays, ambient_c: float, tracer: np.ndarray | None = None, ground_enabled: bool = True) -> None:
        clock = time.perf_counter()
        _p = ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        density, color, glow, factor = air_look(grid, data, ambient_c, self.vis, tracer, ground_enabled)
        if _p is not None:
            _p.add_stage("air_look_cpu", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        n_active = int(np.count_nonzero(density))
        if n_active == 0:
            if self.obj is not None:
                self.obj.hide_viewport = self.obj.hide_render = True
            return
        voxel = float(grid.step) * MM / factor
        self.serial += 1
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"air-{self.serial:06d}.vdb"
        self.vdb.write(str(path), grids=[
            self._grid(self.vdb.FloatGrid, "density", density, voxel),
            self._grid(self.vdb.Vec3SGrid, "color", color, voxel),
            self._grid(self.vdb.Vec3SGrid, "glow", glow, voxel),
        ])
        if _p is not None:
            _p.add_stage("vdb_build_write_disk", time.perf_counter() - _t0)
            try: _p.vdb_bytes.append(path.stat().st_size)
            except OSError: pass
            _t0 = time.perf_counter()
        loc = Vector((np.asarray(grid.low, float) * MM + (HALF - int(self.vis["air_pad"])) * voxel).tolist())
        if self.obj is None:
            vol = bpy.data.volumes.new("Air"); vol.filepath = str(path); vol.materials.append(_air_material())
            self.obj = link("Air", vol)
        else:
            self.obj.data.filepath = str(path)
        self.obj.location = loc
        self.obj.hide_viewport = self.obj.hide_render = False
        self.files.append(path)
        while len(self.files) > int(self.vis["air_files"]):
            try: self.files.pop(0).unlink(missing_ok=True)
            except OSError: pass
        if _p is not None:
            _p.add_stage("vdb_blender_reload", time.perf_counter() - _t0)
        print(f"Air volume {density.shape[0]}x{density.shape[1]}x{density.shape[2]} voxels of {voxel / MM:.0f} mm, {n_active} active, peak density {float(density.max()):.2f}, written in {time.perf_counter() - clock:.3f} s", flush=True)
def _wind_basis(wind: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    w = np.asarray(wind, np.float32).reshape(3)
    horiz = np.array((float(w[0]), float(w[1]), 0.), np.float32)
    speed = float(np.linalg.norm(horiz))
    w_dir = horiz / speed if speed > 0.05 else np.array((1., 0., 0.), np.float32)
    w_perp = np.array((-w_dir[1], w_dir[0], 0.), np.float32)
    return w_dir, w_perp, max(float(np.linalg.norm(w)), 0.5)

def _rake_bounds(grid: Grid, subject_box: tuple[np.ndarray, np.ndarray] | None, w_dir: np.ndarray, w_perp: np.ndarray):
    lo_g, hi_g = np.asarray(grid.low, np.float32) * MM, np.asarray(grid.high, np.float32) * MM
    lo_s, hi_s = (np.asarray(subject_box[0], np.float32), np.asarray(subject_box[1], np.float32)) if subject_box is not None else (lo_g, hi_g)
    corners = np.array([(x, y, z) for x in (lo_s[0], hi_s[0]) for y in (lo_s[1], hi_s[1]) for z in (lo_s[2], hi_s[2])], np.float32)
    u_vals, v_vals = corners @ w_dir, corners @ w_perp
    return lo_g, hi_g, lo_s, hi_s, float(u_vals.min()), float(u_vals.max()), float(v_vals.min()), float(v_vals.max())

def _stream_material() -> bpy.types.Material:
    if (existing := bpy.data.materials.get("Wind streamlines")) is not None: return existing
    mat = bpy.data.materials.new("Wind streamlines"); mat.use_nodes = True
    nodes = Nodes(mat.node_tree); nodes.tree.nodes.clear()
    col = nodes.attribute("stream_color")
    bsdf = nodes.node("ShaderNodeBsdfPrincipled", Roughness=0.45, Emission_Strength=0.30)
    nodes.wire(col, "Color", bsdf, "Base Color"); nodes.wire(col, "Color", bsdf, "Emission Color")
    nodes.wire(bsdf, "BSDF", nodes.node("ShaderNodeOutputMaterial"), "Surface")
    return mat

def _speed_rgba(ratio: np.ndarray, vis: dict) -> np.ndarray:
    stops = np.array(vis["stream_stops"], np.float32)
    rgb = vis["stream_rgb"]
    ch = [np.interp(ratio, stops, [c[k] for c in rgb]).astype(np.float32) for k in range(3)]
    return np.stack((*ch, np.ones_like(ch[0])), axis=-1)

def _rake_seeds(lo_g, hi_g, w_dir, w_perp, step_m, u_pos, v0, v1, n_v, z0, z1, n_z) -> np.ndarray:
    vs = np.linspace(v0, v1, n_v, dtype=np.float32)
    zs = np.linspace(z0, max(z1, z0 + 0.08), n_z, dtype=np.float32)
    pts = [np.clip(u_pos * w_dir + v * w_perp + np.array((0., 0., float(z)), np.float32),
                   lo_g + 0.75 * step_m, hi_g - 0.75 * step_m) for z in zs for v in vs]
    return np.asarray(pts, np.float32)

def _interior_cavity_mask(grid: Grid, air: np.ndarray, subject_box: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    nz, ny, nx = air.shape
    step_m, lo_g = float(grid.step) * MM, np.asarray(grid.low, np.float32) * MM
    solid = (~air).astype(np.int32)
    if subject_box is not None:
        lo_s, hi_s = (np.asarray(subject_box[0], np.float32), np.asarray(subject_box[1], np.float32))
        span = hi_s - lo_s
        i0 = np.clip(np.floor((lo_s - lo_g) / step_m).astype(int), 0, (nx, ny, nz))
        i1 = np.clip(np.ceil((hi_s - lo_g) / step_m).astype(int), 0, (nx, ny, nz))
    else:
        span = np.asarray(grid.shape, np.float32) * step_m
        i0, i1 = np.zeros(3, int), np.array((nx, ny, nz), int)
    r_xy = max(4, min(32, int(round(max(0.15, 0.26 * min(float(span[0]), float(span[1]))) / step_m))))
    r_z = max(3, min(24, int(round(max(0.15, 0.31 * float(span[2])) / step_m))))
    cx = np.pad(np.cumsum(solid, axis=2), ((0, 0), (0, 0), (1, 0)))
    cy = np.pad(np.cumsum(solid, axis=1), ((0, 0), (1, 0), (0, 0)))
    cz = np.pad(np.cumsum(solid, axis=0), ((1, 0), (0, 0), (0, 0)))
    xi, yi, zi = np.arange(nx), np.arange(ny), np.arange(nz)
    spx = (cx[:, :, np.minimum(nx, xi + r_xy + 1)] - cx[:, :, xi + 1]) > 0
    snx = (cx[:, :, xi] - cx[:, :, np.maximum(0, xi - r_xy)]) > 0
    spy = (cy[:, np.minimum(ny, yi + r_xy + 1), :] - cy[:, yi + 1, :]) > 0
    sny = (cy[:, yi, :] - cy[:, np.maximum(0, yi - r_xy), :]) > 0
    below = (cz[zi, :, :] - cz[np.maximum(0, zi - r_z), :, :]) > 0
    enclosed = ((spx.astype(np.int8) + snx + spy + sny) >= 3) | (spx & snx) | (spy & sny)
    in_box = np.zeros_like(air, dtype=bool)
    in_box[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]] = True
    return air & in_box & below & enclosed

def _sample_cavity_seeds(grid: Grid, cavity_mask: np.ndarray, target: int) -> np.ndarray:
    coords = np.argwhere(cavity_mask)
    if not len(coords) or target <= 0: return np.empty((0, 3), np.float32)
    if len(coords) > target:
        s = max(1, int(round((len(coords) / float(target)) ** (1. / 3.))))
        sub = coords[(coords[:, 0] % s == 0) & (coords[:, 1] % s == 0) & (coords[:, 2] % s == 0)]
        coords = sub if len(sub) >= max(8, target // 3) else coords[::max(1, len(coords) // target)]
    if len(coords) > int(target * 1.4):
        coords = coords[np.linspace(0, len(coords) - 1, target, dtype=np.intp)]
    step_m, lo_g = float(grid.step) * MM, np.asarray(grid.low, np.float32) * MM
    return lo_g + (coords[:, ::-1].astype(np.float32) + 0.5) * step_m

class WindStreamlines:
    def __init__(self, vis: dict):
        self.obj, self.vis, self._gpu = None, vis, None

    def hide(self) -> None:
        if self.obj is not None:
            self.obj.hide_viewport = self.obj.hide_render = True

    def update(self, grid: Grid, data: Arrays, subject_box: tuple[np.ndarray, np.ndarray] | None,
               cavity_mask: np.ndarray | None = None, solver=None, cavity_grid: Grid | None = None) -> None:
        clock = time.perf_counter()
        nx, ny, nz = (int(v) for v in grid.shape); shape, step_m = (nz, ny, nx), float(grid.step) * MM
        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        dom_corners = np.array([(x, y, z) for x in (lo_g[0], hi_g[0]) for y in (lo_g[1], hi_g[1]) for z in (lo_g[2], hi_g[2])], np.float32)
        u_dom, v_dom = dom_corners @ w_dir, dom_corners @ w_perp
        u_dom_min, u_dom_max = float(u_dom.min()), float(u_dom.max())
        v_dom_min, v_dom_max = float(v_dom.min()), float(v_dom.max())
        v_pad = max(2.0 * step_m, 0.06 * (v_dom_max - v_dom_min))
        v_seed0, v_seed1 = v_dom_min + v_pad, v_dom_max - v_pad
        if v_seed1 <= v_seed0: v_seed0, v_seed1 = v_min, v_max
        z_seed0 = max(float(lo_s[2]) + 0.03, float(lo_g[2]) + 1.1 * step_m, 0.03)
        z_seed1 = min(float(hi_s[2]) + 0.35 * max(float(hi_s[2] - lo_s[2]), 0.5), float(hi_g[2]) - 1.5 * step_m)
        if z_seed1 <= z_seed0 + 0.08: z_seed1 = min(float(hi_g[2]) - step_m, z_seed0 + 0.16)
        rake_pts = _rake_seeds(lo_g, hi_g, w_dir, w_perp, step_m, u_dom_min + 1.5 * step_m,
                               v_seed0, v_seed1, STREAM_ACROSS, z_seed0, z_seed1, STREAM_HEIGHT)
        _p = ACTIVE_PROFILER
        fg = solver.fine_grid if (solver is not None and getattr(solver, "fine_grid", None) is not None) else None
        fine_step_m = float(fg.step) * MM if fg is not None else step_m
        ds, span = 0.45 * fine_step_m, float(np.linalg.norm(hi_g - lo_g))
        if self._gpu is None:
            from nvidia import StreamlinesGPU
            self._gpu = StreamlinesGPU()
        gpu_vel = solver.s.velocity
        gpu_mat = solver.geo.device.material
        vel_scale = float(solver.scale)
        fine_kw = {}
        if fg is not None:
            fnx, fny, fnz = (int(v) for v in fg.shape)
            fine_kw = dict(
                fine_vel=solver.fine_s.velocity,
                fine_mat=solver.fine_geo.device.material,
                fine_lo=fg.low * MM,
                fine_hi=fg.high * MM,
                fine_step_m=fine_step_m,
                fine_shape=(fnz, fny, fnx),
            )

        _t_int = time.perf_counter() if _p is not None else 0.0
        rake_steps = max(48, min(720, int(math.ceil(1.55 * span / ds))))
        traces, speeds = self._gpu.integrate(
            rake_pts, shape, lo_g, hi_g, step_m, 1.0, STREAM_MIN_SPEED, rake_steps,
            gpu_vel=gpu_vel, gpu_mat=gpu_mat, vel_scale=vel_scale,
            **fine_kw,
        )
        _dt_int = (time.perf_counter() - _t_int) if _p is not None else 0.0
        is_cavity = [False] * len(traces)

        _t_cav = time.perf_counter() if _p is not None else 0.0
        cgrid = cavity_grid if cavity_grid is not None else grid
        if cavity_mask is None:
            air = np.asarray(data["material"]).reshape(shape) == 0
            cmask = _interior_cavity_mask(grid, air, subject_box)
            cgrid = grid
        else:
            cmask = cavity_mask
        cavity_pts = _sample_cavity_seeds(cgrid, cmask, STREAM_CAVITY_TARGET)
        if _p is not None: _p.add_stage("streamlines_cavity_mask", time.perf_counter() - _t_cav)

        n_cav = 0
        if len(cavity_pts):
            _t_int2 = time.perf_counter() if _p is not None else 0.0
            c_steps = max(40, min(460, int(math.ceil(span / ds))))
            ft_l, fs_l = self._gpu.integrate(
                cavity_pts, shape, lo_g, hi_g, step_m, 1.0, STREAM_MIN_SPEED, c_steps,
                gpu_vel=gpu_vel, gpu_mat=gpu_mat, vel_scale=vel_scale,
                **fine_kw,
            )
            bt_l, bs_l = self._gpu.integrate(
                cavity_pts, shape, lo_g, hi_g, step_m, -1.0, STREAM_MIN_SPEED, c_steps,
                gpu_vel=gpu_vel, gpu_mat=gpu_mat, vel_scale=vel_scale,
                **fine_kw,
            )
            for ft, fs, bt, bs in zip(ft_l, fs_l, bt_l, bs_l):
                if len(bt) > 1 and len(ft):
                    ct, cs = np.concatenate((bt[:0:-1], ft)), np.concatenate((bs[:0:-1], fs))
                elif len(ft) >= len(bt):
                    ct, cs = ft, fs
                else:
                    ct, cs = bt[::-1], bs[::-1]
                if len(ct) >= 4:
                    n_cav += 1; traces.append(ct); speeds.append(cs); is_cavity.append(True)
            if _p is not None: _dt_int += time.perf_counter() - _t_int2
        if _p is not None:
            _p.add_stage("streamlines_integrate_gpu", _dt_int)
            _t_mesh = time.perf_counter()

        # Zero-cost analytic far-field continuation beyond active physics domain (steady u_inf)
        has_wind = float(np.linalg.norm(data["wind"][:2])) > 0.05
        r_ext, r_cav = max(0.0024, 0.068 * step_m), max(0.0036, 0.105 * step_m)
        l_far = max(24.0, 5.5 * span)
        z_floor = max(float(lo_g[2]) + 0.04, 0.03)
        u_inf = w_ref * w_dir
        up_dists = np.array([0.22, 0.60, 1.25, 2.3, 4.0, 6.8, 10.8, 16.0, 21.5, l_far], dtype=np.float32)
        dn_steps = np.array([0.14, 0.22, 0.34, 0.52, 0.80, 1.25, 1.9, 2.8, 3.8, 4.8, 5.5, max(2.0, l_far - 22.07)], dtype=np.float32)
        lam_relax = max(0.85, 0.35 * max(u_dom_max - u_dom_min, 1.0))
        lo_bnd, hi_bnd = lo_g + 2.6 * step_m, hi_g - 2.6 * step_m

        def _taper(dist: np.ndarray, d_max: float) -> np.ndarray:
            t = np.clip((dist - 0.72 * d_max) / max(0.28 * d_max, 1e-3), 0.0, 1.0)
            return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)

        ext_valid = []
        for P, S, cav in zip(traces, speeds, is_cavity):
            if len(P) < 4:
                continue
            r0 = r_cav if cav else r_ext
            R = np.full(len(P), r0, dtype=np.float32)
            if has_wind:
                # Upstream analytic continuation for any line starting at an open boundary
                if (not cav) or bool(np.any(P[0] <= lo_bnd) or np.any(P[0] >= hi_bnd)):
                    p0, s0 = P[0], float(S[0])
                    t0 = P[1] - P[0]
                    t0_n = float(np.linalg.norm(t0))
                    t0_dir = (t0 / t0_n) if t0_n > 1e-5 else w_dir
                    up_p, up_s, prev_p, prev_d = [], [], p0, 0.0
                    for d in up_dists:
                        dd = float(d) - prev_d
                        blend = 1.0 - math.exp(-float(d) / 0.85)
                        v_dir = (1.0 - blend) * t0_dir + blend * w_dir
                        v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-6)
                        prev_p = prev_p - dd * v_dir
                        prev_p[2] = max(float(prev_p[2]), z_floor)
                        up_p.append(prev_p.copy())
                        up_s.append((1.0 - blend) * s0 + blend * w_ref)
                        prev_d = float(d)
                    up_p_arr = np.asarray(up_p[::-1], np.float32)
                    up_s_arr = np.asarray(up_s[::-1], np.float32)
                    up_r_arr = r0 * _taper(up_dists[::-1], float(up_dists[-1]))
                    P = np.concatenate((up_p_arr, P), axis=0)
                    S = np.concatenate((up_s_arr, S), axis=0)
                    R = np.concatenate((up_r_arr, R), axis=0)
                # Downstream C1 exponential relaxation for lines exiting an open boundary
                pend, send = P[-1], float(S[-1])
                at_open = bool(np.any(pend <= lo_bnd) or np.any(pend >= hi_bnd))
                if at_open and send > 0.15 * w_ref:
                    te = P[-1] - P[-2]
                    te_n = float(np.linalg.norm(te))
                    v_cur = (te / te_n) * send if te_n > 1e-5 else u_inf.copy()
                    dn_p, dn_s, dn_d = [], [], []
                    p_cur, d_acc = pend.copy(), 0.0
                    for ds_k in dn_steps:
                        dsk = float(ds_k)
                        alpha = 1.0 - math.exp(-dsk / lam_relax)
                        v_cur = v_cur + alpha * (u_inf - v_cur)
                        v_spd = max(float(np.linalg.norm(v_cur)), 1e-4)
                        p_cur = p_cur + (dsk / v_spd) * v_cur
                        p_cur[2] = max(float(p_cur[2]), z_floor)
                        d_acc += dsk
                        dn_p.append(p_cur.copy()); dn_s.append(v_spd); dn_d.append(d_acc)
                    dn_d_arr = np.asarray(dn_d, np.float32)
                    P = np.concatenate((P, np.asarray(dn_p, np.float32)), axis=0)
                    S = np.concatenate((S, np.asarray(dn_s, np.float32)), axis=0)
                    R = np.concatenate((R, r0 * _taper(dn_d_arr, float(dn_d_arr[-1]))), axis=0)
            ext_valid.append((P, S, R))

        # Far-lateral pure-analytic ambient streamlines (zero physics cost) so wide zoom has no side edges
        if has_wind and ext_valid:
            v_pitch = max(0.35, (v_seed1 - v_seed0) / max(STREAM_ACROSS - 1, 1))
            lat_vs = []
            for k in range(1, 5):
                off = v_pitch * (k + 0.15 * k * k)
                lat_vs.append(v_seed0 - off)
                lat_vs.append(v_seed1 + off)
            zs_lat = np.linspace(z_seed0, z_seed1, max(3, STREAM_HEIGHT - 1), dtype=np.float32)
            u_mid = 0.5 * (u_dom_min + u_dom_max)
            half_len = 0.5 * (u_dom_max - u_dom_min) + l_far
            u_rel = np.array([-1.0, -0.78, -0.52, -0.22, 0.0, 0.22, 0.52, 0.78, 1.0], dtype=np.float32) * half_len
            lat_r = r_ext * _taper(np.abs(u_rel), half_len)
            lat_s = np.full(len(u_rel), w_ref, dtype=np.float32)
            for z in zs_lat:
                for v in lat_vs:
                    base_pt = u_mid * w_dir + float(v) * w_perp + np.array((0., 0., float(z)), np.float32)
                    pts = base_pt[None, :] + u_rel[:, None] * w_dir[None, :]
                    ext_valid.append((pts.astype(np.float32), lat_s, lat_r))

        if not ext_valid:
            self.hide(); return
        kept = len(ext_valid)
        lengths = np.array([len(P) for P, _, _ in ext_valid], dtype=np.int32)
        starts = np.empty(kept, dtype=np.int32)
        starts[0] = 0
        if kept > 1:
            np.cumsum(lengths[:-1], out=starts[1:])
        ends = starts + lengths - 1
        P_all = np.concatenate([P for P, _, _ in ext_valid], axis=0)
        S_all = np.concatenate([S for _, S, _ in ext_valid], axis=0)
        rad_all = np.concatenate([R for _, _, R in ext_valid], axis=0)

        m_pts = len(P_all)
        T = np.empty_like(P_all)
        T[1:-1] = P_all[2:] - P_all[:-2]
        T[starts] = P_all[starts + 1] - P_all[starts]
        T[ends] = P_all[ends] - P_all[ends - 1]
        T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)

        # Per-line stable reference axis to avoid twist discontinuities
        axes = np.eye(3, dtype=np.float32)
        abs_T = np.abs(T)
        ref_idx = np.empty(kept, dtype=np.int32)
        for li in range(kept):
            ref_idx[li] = int(np.argmin(abs_T[starts[li]:ends[li] + 1].max(axis=0)))
        ref_per_pt = axes[np.repeat(ref_idx, lengths)]
        N = np.cross(T, ref_per_pt)
        nl = np.linalg.norm(N, axis=-1, keepdims=True)
        bad = nl[:, 0] < 1e-4
        if bad.any():
            alt_idx = (np.repeat(ref_idx, lengths)[bad] + 1) % 3
            N[bad] = np.cross(T[bad], axes[alt_idx])
            nl[bad] = np.linalg.norm(N[bad], axis=-1, keepdims=True)
        N /= np.maximum(nl, 1e-6)
        B = np.cross(T, N)

        ang = np.linspace(0., math.tau, STREAM_SIDES, endpoint=False, dtype=np.float32)
        cos_b = np.cos(ang)[None, :, None]
        sin_b = np.sin(ang)[None, :, None]
        rings = P_all[:, None, :] + rad_all[:, None, None] * (cos_b * N[:, None, :] + sin_b * B[:, None, :])
        verts = np.ascontiguousarray(rings.reshape(-1, 3), dtype=np.float32)
        colors = np.ascontiguousarray(np.repeat(_speed_rgba(S_all / w_ref, self.vis), STREAM_SIDES, axis=0), dtype=np.float32)

        # Build quad indices in one vectorized pass (skip line-end rings)
        is_seg = np.ones(m_pts, dtype=bool)
        is_seg[ends] = False
        seg_base = (np.flatnonzero(is_seg).astype(np.int32) * STREAM_SIDES)[:, None]
        k_idx = np.arange(STREAM_SIDES, dtype=np.int32)[None, :]
        k_next = (k_idx + 1) % STREAM_SIDES
        v00 = seg_base + k_idx
        v01 = seg_base + k_next
        faces = np.ascontiguousarray(
            np.stack((v00, v01, v01 + STREAM_SIDES, v00 + STREAM_SIDES), axis=-1).reshape(-1, 4),
            dtype=np.int32,
        )

        n_verts, n_polys = len(verts), len(faces)
        n_loops = n_polys * 4
        mesh = bpy.data.meshes.new("Wind Streamlines")
        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set("co", verts.ravel())
        mesh.loops.add(n_loops)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(n_polys)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n_loops, 4, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(n_polys, 4, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(n_polys, dtype=bool))
        mesh.color_attributes.new("stream_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel())
        mesh.materials.append(_stream_material()); mesh.update(calc_edges=True)
        if self.obj is None: self.obj = link("Wind Streamlines", mesh)
        else:
            old, self.obj.data = self.obj.data, mesh
            if old.users == 0: bpy.data.meshes.remove(old)
        self.obj.hide_viewport = self.obj.hide_render = False
        if _p is not None: _p.add_stage("streamlines_mesh_build", time.perf_counter() - _t_mesh)
        print(f"Wind streamlines: {kept} lines ({n_cav} cavity), {len(verts)} verts in {time.perf_counter() - clock:.3f} s", flush=True)

class WindSmokeTracer:
    def __init__(self):
        self.field = self.last_frame = self._shape = self._emitter_key = self._gpu = None
        self._u_min = self._u_max = 0.0

    def reset(self) -> None:
        self.field = self.last_frame = self._emitter_key = None
        if self._gpu is not None: self._gpu.reset()

    def step(self, grid: Grid, data: Arrays, frame: int, fps: float, subject_box,
             vis: dict, geo_rev: int = -1, solver=None) -> np.ndarray:
        clock = time.perf_counter()
        factor = _air_factor(grid, vis)
        nx, ny, nz = (int(v) for v in grid.shape)
        shape = (nz * factor, ny * factor, nx * factor)
        c_step_m = float(grid.step) * MM
        t_step_m = c_step_m / factor
        if self._shape != shape:
            self.field, self._shape = None, shape
            self.last_frame = self._emitter_key = self._gpu = None
        w_dir, w_perp, w_ref = _wind_basis(data["wind"])
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(grid, subject_box, w_dir, w_perp)
        dom_corners = np.array([(x, y, z) for x in (lo_g[0], hi_g[0]) for y in (lo_g[1], hi_g[1]) for z in (lo_g[2], hi_g[2])], np.float32)
        u_dom, v_dom = dom_corners @ w_dir, dom_corners @ w_perp
        u_dom_min, u_dom_max = float(u_dom.min()), float(u_dom.max())
        v_dom_min, v_dom_max = float(v_dom.min()), float(v_dom.max())
        u_dom_span = max(u_dom_max - u_dom_min, 0.5)
        v_dom_span = max(v_dom_max - v_dom_min, 0.5)
        u_emit = max(u_dom_min + 0.08 * u_dom_span, min(u_min - max(0.28, 3.0 * c_step_m), u_min - 2.0 * t_step_m))
        sigma_u = max(0.14, 4.0 * t_step_m)
        v_margin = max(0.20, 0.25 * (v_max - v_min))
        v0 = max(v_dom_min + 0.10 * v_dom_span, v_min - v_margin)
        v1 = min(v_dom_max - 0.10 * v_dom_span, v_max + v_margin)
        if v1 <= v0 + 0.15: v0, v1 = v_min, v_max
        feather_v = max(0.22, 0.30 * max(v1 - v0, 0.2))
        z0 = max(float(lo_s[2]) + 0.03, float(lo_g[2]) + 1.2 * t_step_m, 0.03)
        z1 = min(float(hi_s[2]) + 0.18 * max(float(hi_s[2] - lo_s[2]), 0.4), float(hi_g[2]) - 2.0 * t_step_m)
        if z1 <= z0 + 0.10: z1 = min(float(hi_g[2]) - t_step_m, z0 + 0.16)
        feather_z = max(0.08, 0.22 * max(z1 - z0, 0.16))
        key = (shape, geo_rev, round(float(w_dir[0]), 3), round(float(w_dir[1]), 3), round(u_emit, 3))
        if self._emitter_key != key:
            self._emitter_key, self.last_frame = key, None
            self._u_min, self._u_max = u_dom_min, u_dom_max
            if self._gpu is not None: self._gpu.reset()
        priming = self.last_frame is None or frame <= self.last_frame
        dt_sim = (min(4.2, 1.15 * u_dom_span / max(w_ref, 0.5))
                  if priming
                  else min((frame - self.last_frame) / max(fps, 1.), 1.5))
        self.last_frame = frame
        sub_cap = 48 if priming else 24
        n_sub = max(1, min(sub_cap, int(math.ceil(max(2.2 * w_ref, 1.0) * dt_sim / (1.15 * t_step_m)))))
        from nvidia import TracerGPU
        if self._gpu is None or self._gpu.shape != shape: self._gpu = TracerGPU(shape)
        emitter_params = (w_dir, w_perp, u_emit, sigma_u, v0, v1, feather_v, z0, z1, feather_z, u_dom_min, u_dom_max)
        self.field = self._gpu.step(
            solver, lo_g, t_step_m, emitter_params, key, n_sub,
            float(dt_sim / (n_sub * t_step_m)), int(vis["air_reach"]),
        )
        print(f"Wind smoke volume (GPU {t_step_m / MM:.0f} mm): {n_sub} substeps ({dt_sim:.2f} s sim), peak {float(self.field.max()):.2f} in {time.perf_counter() - clock:.3f} s", flush=True)
        return self.field
class View:
    def __init__(self, config: Config, view_azimuth: float = VIEW_AZIMUTH, view_elevation: float = VIEW_ELEVATION, orbit_deg_s: float = ORBIT_DEG_S, view_distance_scale: float = 1.0):
        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.ui = next(r for r in self.area.regions if r.type == "UI")
        self.space = self.area.spaces.active
        self.space.overlay.show_overlays = self.space.show_gizmo = False
        self.config, self.bodies, self.environment, self.glowing = config, [], [], set()
        self.view_azimuth, self.view_elevation, self.view_distance_scale = float(view_azimuth), float(view_elevation), float(view_distance_scale)
        self.orbit_deg_s, self.orbit_active, self._orbit_angle_deg = float(orbit_deg_s), False, 0.0
        self._orbit_last_t = self._orbit_last_rot = None
        self._shot_warm = False
        self.subject_box = self.streamlines = self.smoke_tracer = self.fields = self.vis = None
        self._cavity_cache = None
        self._body_ids_cache, self._body_kelvin_cache, self._body_pose_cache = [], [], []

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def load(self, spec: Scene):
        if self.fields is not None:
            self.fields.cleanup()
        if bpy.context.scene.rigidbody_world is not None:
            bpy.ops.rigidbody.world_remove()
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for col in (bpy.data.meshes, bpy.data.volumes, bpy.data.materials):
            for block in list(col):
                if block.users == 0: col.remove(block)
        self.bodies.clear(); self.environment.clear(); self.glowing.clear()
        self.fields = self.streamlines = self.smoke_tracer = self.subject_box = self._cavity_cache = None
        self._body_ids_cache, self._body_kelvin_cache, self._body_pose_cache = [], [], []
        self.vis = spec.visuals
        self.materials = {m.name: (m, surface_material(m, self.vis)) for m in spec.materials}
        self.ground = spec.environment.material
        self.ground_enabled = spec.ground_enabled
        lighting(spec)
        self.space.region_3d.view_perspective = "PERSP"
        self.space.clip_start, self.space.clip_end = CLIP_START, CLIP_END
        eevee = bpy.context.scene.eevee
        eevee.use_taa_reprojection, eevee.use_volumetric_shadows = False, True
        eevee.volumetric_tile_size, eevee.volumetric_samples, eevee.volumetric_end = EEVEE_VOLUME_TILE, EEVEE_VOLUME_SAMPLES, EEVEE_VOLUME_END_M
        sh = self.space.shading; sh.type = "MATERIAL"
        sh.use_scene_lights = sh.use_scene_world = sh.use_scene_lights_render = sh.use_scene_world_render = True

    def assemble(self, items: tuple[Item, ...], up_axis: str | None = None):
        for body in self.bodies:
            m = body.data; bpy.data.objects.remove(body, do_unlink=True); bpy.data.meshes.remove(m)
        self.bodies, self.masses, self.vertices, self.local_bounds = [], [], [], []
        self._body_ids_cache, self._body_kelvin_cache, self._body_pose_cache = [], [], []
        by_file: dict[str, dict[str, tuple[bpy.types.Mesh, float]]] = {}
        for item in items:
            material, shader = self.materials[item.material]
            if item.file not in by_file:
                by_file[item.file] = import_named_meshes(project(item.file), up_axis)
            mesh, volume = by_file[item.file][item.name]
            if item.photo and len(mesh.materials):
                for skin in mesh.materials:
                    if skin is not None and skin.name not in self.glowing:
                        add_glow(skin, material.emissivity, self.vis); self.glowing.add(skin.name)
            else:
                mesh.materials.clear()
                for poly in mesh.polygons: poly.material_index = 0
                mesh.materials.append(shader)
            coords = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", coords.ravel())
            local = coords / MM
            self.vertices.append(local); self.local_bounds.append((local.min(0), local.max(0)))
            init_k = np.full(len(coords), item.initial_c + K0, np.float32)
            mesh.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", init_k)
            obj = link(item.name, mesh); place(obj, rest(item))
            self.bodies.append(obj); self.masses.append(volume * material.density * (1. - material.void))
            self._body_ids_cache.append(None); self._body_kelvin_cache.append(init_k); self._body_pose_cache.append(None)
        bpy.context.view_layer.objects.active = None
        self.area.tag_redraw()

    def frame_subject(self, items: tuple[Item, ...]) -> None:
        lo, hi = subject_bounds(items, self.local_bounds)
        lo_m, hi_m = lo * MM, hi * MM; self.subject_box = (lo_m, hi_m)
        span = hi_m - lo_m; hi_f = hi_m.copy(); hi_f[2] += SUBJECT_HEADROOM * max(float(span[0]), float(span[1]))
        center_m = (lo_m + hi_m) * HALF; center_m[2] = lo_m[2] + span[2] * SUBJECT_AIM
        rot_e = Euler((math.radians(self.view_elevation), 0., math.radians(self.view_azimuth)), "XYZ")
        corners = np.array([(x, y, z) for x in (lo_m[0], hi_f[0]) for y in (lo_m[1], hi_f[1]) for z in (lo_m[2], hi_f[2])], float)
        rel = (corners - center_m) @ np.array(rot_e.to_matrix(), float)
        aspect = (self.region.width / self.region.height) if self.region.height > 1 and self.region.width > 1 else 1.35
        base_tan = (SUBJECT_SENSOR_MM * HALF) / SUBJECT_LENS_MM
        tan_x, tan_y = (base_tan, base_tan / aspect) if aspect >= 1. else (base_tan * aspect, base_tan)
        dx = np.max(np.abs(rel[:, 0]) / (SUBJECT_FILL * tan_x) + rel[:, 2])
        dy = np.max(np.abs(rel[:, 1]) / (SUBJECT_FILL * tan_y) + rel[:, 2])
        distance = max(float(dx), float(dy), SUBJECT_MIN_DISTANCE_M) * self.view_distance_scale
        self.space.lens = SUBJECT_LENS_MM; reg = self.space.region_3d
        reg.view_perspective, reg.view_location, reg.view_distance, reg.view_rotation = "PERSP", Vector(center_m.tolist()), distance, rot_e.to_quaternion()
        self._orbit_last_rot, self._orbit_last_t, self._orbit_angle_deg = reg.view_rotation.copy(), time.perf_counter(), 0.0
        self.area.tag_redraw()
        print(f"Camera {distance:.2f} m  lens {SUBJECT_LENS_MM:.0f} mm  subject {span[0]:.2f}x{span[1]:.2f}x{span[2]:.2f} m", flush=True)

    def set_orbit(self, active: bool, deg_s: float | None = None) -> None:
        if deg_s is not None:
            self.orbit_deg_s = float(deg_s)
        self.orbit_active = bool(active) and abs(self.orbit_deg_s) > 1e-6
        if self.orbit_active:
            self._orbit_last_rot = self.space.region_3d.view_rotation.copy()
            self._orbit_last_t = time.perf_counter()
        else:
            self._orbit_last_rot = self._orbit_last_t = None
        self.ui.tag_redraw()

    def step_orbit(self) -> bool:
        if not self.orbit_active or abs(self.orbit_deg_s) <= 1e-6:
            return False
        reg = self.space.region_3d
        cur = reg.view_rotation.copy()
        if self._orbit_last_rot is not None and abs(cur.dot(self._orbit_last_rot)) < 0.99999:
            self.orbit_active = False
            self._orbit_last_rot = self._orbit_last_t = None
            self.ui.tag_redraw()
            return False
        now = time.perf_counter()
        dt = 0.0 if self._orbit_last_t is None else min(max(now - self._orbit_last_t, 0.0), 2.0)
        if dt > 1e-5:
            d_deg = self.orbit_deg_s * dt
            reg.view_rotation = (Quaternion((0., 0., 1.), math.radians(d_deg)) @ cur).normalized()
            self._orbit_angle_deg += d_deg
            self.area.tag_redraw()
        self._orbit_last_rot, self._orbit_last_t = reg.view_rotation.copy(), now
        return True

    def clear_earth(self) -> None:
        kept = []
        for obj in self.environment:
            if obj.name != "Ground": kept.append(obj); continue
            m = obj.data; bpy.data.objects.remove(obj, do_unlink=True)
            if m.users == 0: bpy.data.meshes.remove(m)
        self.environment = kept

    def build_earth(self, items: tuple[Item, ...], spec: Scene) -> None:
        if not spec.ground_enabled: return
        lo, hi = subject_bounds(items, self.local_bounds)
        apron, depth = spec.ground_margin_m / MM, spec.ground_depth_m / MM
        low = np.array((lo[0] - apron, lo[1] - apron, -depth), float)
        high = np.array((hi[0] + apron, hi[1] + apron, 0.), float)
        mesh, bm = bpy.data.meshes.new("Ground"), bmesh.new()
        bmesh.ops.create_cube(bm, size=1.)
        bmesh.ops.scale(bm, vec=Vector(((high - low) * MM).tolist()), verts=list(bm.verts))
        bmesh.ops.translate(bm, vec=Vector(((high + low) * 0.5 * MM).tolist()), verts=list(bm.verts))
        for f in bm.faces: f.smooth = False
        bm.to_mesh(mesh); bm.free(); mesh.update()
        mesh.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", np.full(len(mesh.vertices), self.config.ambient_c + K0, np.float32))
        cx, cy = float((lo[0] + hi[0]) * HALF * MM), float((lo[1] + hi[1]) * HALF * MM)
        r_subj = 0.5 * math.hypot(float(hi[0] - lo[0]) * MM, float(hi[1] - lo[1]) * MM)
        r_in = max(2.2, 2.4 * r_subj)
        r_out = min(max(r_in + 4.0, 5.5 * r_subj), spec.ground_margin_m * 0.94)
        mesh.materials.append(surface_material(replace(self.materials[self.ground][0], name="Ground", finish=SOIL), self.vis, ground_fade=(cx, cy, r_in, r_out)))
        ground_obj = link("Ground", mesh)
        if any(item.photo for item in items):
            ground_obj.hide_viewport = ground_obj.hide_render = True
        self.environment.append(ground_obj)
        bpy.context.view_layer.update()

    def _get_cavity_mask(self, grid: Grid, data: Arrays, geo_rev: int, solver=None) -> tuple[np.ndarray, Grid]:
        fg = solver.fine_grid if (solver is not None and getattr(solver, "fine_grid", None) is not None) else None
        cgrid = fg if fg is not None else grid
        nx, ny, nz = (int(v) for v in cgrid.shape); shape = (nz, ny, nx)
        sbox_key = None if self.subject_box is None else (tuple(np.asarray(self.subject_box[0], float).tolist()),
                                                          tuple(np.asarray(self.subject_box[1], float).tolist()))
        key = (geo_rev, shape, sbox_key, fg is not None)
        if self._cavity_cache is not None and self._cavity_cache[0] == key:
            return self._cavity_cache[1], cgrid
        if fg is not None:
            air = np.asarray(solver.fine_geo.mid).reshape(shape) == 0
        else:
            air = np.asarray(data["material"]).reshape(shape) == 0
        mask = _interior_cavity_mask(cgrid, air, self.subject_box)
        self._cavity_cache = (key, mask)
        return mask, cgrid

    def present(self, grid: Grid, data: Arrays, frame: int = 1, wind_streamlines: bool = False, wind_smoke: bool = False, geo_rev: int = -1, solver=None, reuse_tracer: bool = False):
        _p = ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.environment_heat.update(data)
        if _p is not None:
            _p.add_stage("present_env_heat", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        for index, (obj, coords, pose) in enumerate(zip(self.bodies, self.vertices, data["pose"])):
            last_pose = self._body_pose_cache[index]
            pose_changed = last_pose is None or not np.allclose(pose, last_pose, rtol=0., atol=1e-6)
            if pose_changed:
                place(obj, pose)
                self._body_pose_cache[index] = np.array(pose, float, copy=True)
            cached = self._body_ids_cache[index]
            if cached is not None and not pose_changed and cached[0] == geo_rev and geo_rev >= 0:
                ids = cached[1]
            else:
                world = coords @ basis(pose).T + pose[:3]
                ids = grid.indices(world)
                missed = data["owner"][ids] != index
                if missed.any():
                    samples = np.flatnonzero(data["owner"] == index)
                    if not samples.size: continue
                    centres = grid.centres(samples)
                    for k in np.flatnonzero(missed):
                        ids[k] = samples[np.argmin(np.sum((centres - world[k]) ** 2, axis=1))]
                self._body_ids_cache[index] = (geo_rev, ids)
            new_k = data["surface"][ids]
            last_k = self._body_kelvin_cache[index]
            if last_k is None or pose_changed or float(np.max(np.abs(new_k - last_k))) >= 0.05:
                obj.data.attributes["kelvin"].data.foreach_set("value", new_k)
                obj.data.update()
                self._body_kelvin_cache[index] = np.array(new_k, np.float32, copy=True)
        if _p is not None:
            _p.add_stage("present_bodies_kelvin", time.perf_counter() - _t0)
        cmask, cgrid = self._get_cavity_mask(grid, data, geo_rev, solver=solver) if wind_streamlines else (None, grid)
        tracer = None
        if wind_smoke:
            if self.smoke_tracer is None: self.smoke_tracer = WindSmokeTracer()
            if reuse_tracer and self.smoke_tracer.field is not None:
                tracer = self.smoke_tracer.field
            else:
                tracer = self.smoke_tracer.step(grid, data, frame, self.config.fps, self.subject_box, self.vis, geo_rev, solver=solver)
        elif self.smoke_tracer is not None:
            self.smoke_tracer.reset()
        if self.fields is None: self.fields = AirVolume(self.vis)
        self.fields.update(grid, data, self.config.ambient_c, tracer, ground_enabled=getattr(self, 'ground_enabled', True))
        if wind_streamlines:
            if self.streamlines is None: self.streamlines = WindStreamlines(self.vis)
            self.streamlines.update(grid, data, self.subject_box, cmask, solver=solver, cavity_grid=cgrid)
        elif self.streamlines is not None:
            self.streamlines.hide()
        self.area.tag_redraw()

    def screenshot(self, path: Path):
        self.step_orbit()
        dest = project(path); dest.parent.mkdir(exist_ok=True, parents=True)
        print(f"Screenshot {dest.name} (orbit {self._orbit_angle_deg:+.1f} deg)", flush=True)
        if not bpy.app.background:
            wait = SHOT_SETTLE_S if self._shot_warm else max(SHOT_SETTLE_S, 1.8)
            settle = time.perf_counter() + wait
            while time.perf_counter() < settle:
                bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            self._shot_warm = True
            bpy.ops.screen.screenshot(filepath=str(dest), check_existing=False); return
        scene, reg = bpy.context.scene, self.space.region_3d
        cam = bpy.data.objects.get("Shot camera") or link("Shot camera", bpy.data.cameras.new("Shot camera"))
        cam.location = Vector(reg.view_location) + reg.view_rotation @ Vector((0., 0., reg.view_distance))
        cam.rotation_mode, cam.rotation_quaternion = "QUATERNION", reg.view_rotation
        cam.data.lens, cam.data.sensor_fit, cam.data.sensor_height = self.space.lens, "VERTICAL", SENSOR_HEIGHT_MM
        cam.data.clip_start, cam.data.clip_end = self.space.clip_start, self.space.clip_end
        scene.camera, scene.render.resolution_x, scene.render.resolution_y = cam, SHOT_WIDTH, SHOT_HEIGHT
        scene.render.image_settings.file_format, scene.render.filepath = "PNG", str(dest)
        bpy.context.view_layer.update(); bpy.ops.render.render(write_still=True)

class Phase(StrEnum):
    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"

def processor_name() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(name).strip()
    import platform
    return platform.processor() or platform.machine()

def log_hardware():
    threads = os.cpu_count()
    if not threads: raise RuntimeError("CPU thread count is unavailable")
    print(f"CPU {processor_name()} {threads} threads", flush=True)
    print("Backend warp CUDA device cuda:0", flush=True)

class Application:
    def __init__(self, args: argparse.Namespace):
        global ACTIVE_PROFILER
        ACTIVE_PROFILER = Profiler(args.profile) if getattr(args, "profile", None) is not None else None
        log_hardware()
        self.server_sock = self._pending_client = self._reload_t0 = None
        self._orbit_timer_running = False
        self.view = None
        self._apply_args(args)

    def _apply_args(self, args: argparse.Namespace):
        self.args, self.phase, self.frame, self.last_data, self.shots = args, Phase.READY, 0, None, {}
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        world_cfg = load_world(args.mesh)
        w = world_cfg["world"]
        ambient_c = float(w["ambient_c"])
        self.config = Config(cell_mm=args.cell, ambient_c=ambient_c)
        self.calm = args.calm
        wind_speed = float(w["wind"]["speed"]) if args.wind_speed is None else float(args.wind_speed)
        wind_angle = float(w["wind"]["angle"]) if args.wind_angle is None else float(args.wind_angle)
        self.wind_speed = 0. if args.calm else wind_speed
        self.wind_angle = wind_angle % 360.
        self.wind_streamlines, self.wind_smoke = bool(args.wind_streamlines), bool(args.wind_smoke)
        vis = world_cfg["visuals"]
        if getattr(args, "wind_smoke_color", None) is not None:
            vis["wind_smoke_color"] = list(args.wind_smoke_color)
        if getattr(args, "wind_smoke_opacity", None) is not None:
            vis["wind_smoke_opacity"] = float(args.wind_smoke_opacity)
        _sync_wind_smoke_props(vis)
        self.last = min(self.config.end_frame, args.stop_at) if args.stop_at else self.config.end_frame
        bs = bpy.context.scene
        bs.render.fps, bs.render.fps_base = self.config.fps, 1.
        bs.frame_start, bs.frame_end = 1, self.config.end_frame
        bs.frame_set(1); bs.unit_settings.system = "METRIC"
        az = VIEW_AZIMUTH if args.view_azimuth is None else float(args.view_azimuth)
        el = VIEW_ELEVATION if args.view_elevation is None else float(args.view_elevation)
        d_scale = 1.0 if getattr(args, "view_distance_scale", None) is None else float(args.view_distance_scale)
        self.orbit_deg_s = float(w.get("orbit_deg_s", ORBIT_DEG_S)) if args.orbit is None else float(args.orbit)
        if self.view is None:
            self.view = View(self.config, view_azimuth=az, view_elevation=el, orbit_deg_s=self.orbit_deg_s, view_distance_scale=d_scale)
        else:
            self.view.config, self.view.view_azimuth, self.view.view_elevation, self.view.view_distance_scale = self.config, az, el, d_scale
            self.view.set_orbit(False, self.orbit_deg_s)
        if args.mesh is not None:
            mat = args.material or world_cfg.get("material") or w["default_material"]
            temp = float(world_cfg.get("temperature", ambient_c)) if args.temperature is None else float(args.temperature)
            scene = bodies_scene(args.mesh, world_cfg, self.config, mat, temp, self.wind_speed, self.wind_angle)
            with self.view.context():
                self.view.load(scene); self.choose(scene)
        else:
            self.spec = None; self.items = ()

    def reload(self, argv: list[str]) -> None:
        self._reload_t0 = time.perf_counter()
        new_args = arguments(argv)
        new_args.serve = self.args.serve
        self._apply_args(new_args)
        if new_args.start and new_args.mesh is not None:
            with self.view.context():
                self.start()
            bpy.app.timers.register(self.timer, first_interval=0.)

    def start_server(self, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(4); sock.setblocking(False)
        self.server_sock = sock
        print(f"ForgeCAD server listening on 127.0.0.1:{port}", flush=True)
        bpy.app.timers.register(self._poll_server, first_interval=0.05)

    def _reply_client(self, payload: dict) -> None:
        if self._pending_client is None: return
        try:
            self._pending_client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        finally:
            self._pending_client.close(); self._pending_client = None

    def _poll_server(self) -> float | None:
        if self.server_sock is None: return None
        if self._pending_client is not None: return 0.05
        try:
            conn, _ = self.server_sock.accept()
        except BlockingIOError:
            return 0.05
        conn.settimeout(5.)
        chunks = []
        while data := conn.recv(4096):
            chunks.append(data)
        req = json.loads(b"".join(chunks).decode("utf-8") or "{}")
        if req.get("cmd") == "quit":
            if self.view and self.view.fields: self.view.fields.cleanup()
            try: conn.sendall((json.dumps({"ok": True, "quit": True}) + "\n").encode("utf-8"))
            finally: conn.close()
            self.server_sock.close(); self.server_sock = None
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()
            return None
        self._pending_client = conn
        try:
            self.reload(req.get("argv", []))
            if not self.args.start:
                self._reply_client({"ok": True, "reload_s": round(time.perf_counter() - self._reload_t0, 3)})
        except Exception as exc:
            self._reply_client({"ok": False, "error": str(exc)})
        return 0.05

    def choose(self, scene: Scene):
        self.spec, self.items = scene, scene.items
        self.view.assemble(self.items, scene.up_axis)
        self.items = self.seat_imported(self.items)
        _t_e = time.perf_counter() if ACTIVE_PROFILER is not None else 0.0
        self.view.clear_earth(); self.view.build_earth(self.items, scene)
        if ACTIVE_PROFILER is not None: ACTIVE_PROFILER.add_startup("ground_build_s", time.perf_counter() - _t_e)

    def seat_imported(self, items: tuple[Item, ...]) -> tuple[Item, ...]:
        boxes = [b for b in self.view.local_bounds if b is not None]
        if not boxes: return items
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        mid = (lo + hi) * HALF
        offset = (float(-mid[0]), float(-mid[1]), float(-lo[2] + SEAT_CLEARANCE_MM))
        seated = []
        for item, local in zip(items, self.view.local_bounds):
            seated.append(item if local is None else replace(item, position=offset))
            if local is not None:
                print(f"Seated {item.name} {item.material} {item.initial_c:.0f} C at {offset[0]:.1f} {offset[1]:.1f} {offset[2]:.1f} mm", flush=True)
        for item, obj in zip(seated, self.view.bodies): place(obj, rest(item))
        return tuple(seated)

    def report_wake_decay(self, data: Arrays) -> None:
        w = np.asarray(data["wind"], np.float32).reshape(3)
        w_spd = float(np.linalg.norm(w[:2]))
        if w_spd < 0.1 or self.view.subject_box is None:
            return
        w_dir, w_perp, _ = _wind_basis(w)
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(self.grid, self.view.subject_box, w_dir, w_perp)
        nx, ny, nz = (int(v) for v in self.grid.shape)
        step_m = float(self.grid.step) * MM
        air = np.asarray(data["material"]).reshape((nz, ny, nx)) == 0
        vel = np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3))
        xs = lo_g[0] + (np.arange(nx, dtype=np.float32) + 0.5) * step_m
        ys = lo_g[1] + (np.arange(ny, dtype=np.float32) + 0.5) * step_m
        zs = lo_g[2] + (np.arange(nz, dtype=np.float32) + 0.5) * step_m
        ug = xs[None, None, :] * w_dir[0] + ys[None, :, None] * w_dir[1]
        vg = xs[None, None, :] * w_perp[0] + ys[None, :, None] * w_perp[1]
        u_dom_max = float(ug.max())
        d_down = u_dom_max - u_max
        if d_down < 4.0 * step_m:
            return
        in_v = (vg >= v_min - 0.35) & (vg <= v_max + 0.35)
        in_z = (zs[:, None, None] >= max(float(lo_s[2]), 0.02)) & (zs[:, None, None] <= float(hi_s[2]) + 0.45)
        corr = air & in_v & in_z
        pert = np.linalg.norm(vel - w[None, None, None, :], axis=-1) / w_spd
        m_near = corr & (ug >= u_max + 0.08 * d_down) & (ug <= u_max + 0.25 * d_down)
        m_mid = corr & (ug >= u_max + 0.45 * d_down) & (ug <= u_max + 0.62 * d_down)
        m_out = corr & (ug >= u_max + 0.82 * d_down) & (ug <= u_dom_max - 1.5 * step_m)
        if m_near.any() and m_out.any():
            p_near = float(np.percentile(pert[m_near], 90))
            p_mid = float(np.percentile(pert[m_mid], 90)) if m_mid.any() else float("nan")
            p_out = float(np.percentile(pert[m_out], 90))
            decay_pct = 100.0 * (1.0 - p_out / max(p_near, 1e-6))
            l_ref = max(float(hi_s[2] - lo_s[2]), 0.45 * min(float(hi_s[0] - lo_s[0]), float(hi_s[1] - lo_s[1])))
            print(f"Wake decay (downwind {d_down:.2f} m = {d_down / max(l_ref, 0.1):.1f}x L): near p90={p_near:.3f}, mid p90={p_mid:.3f}, outflow p90={p_out:.3f} (decay {decay_pct:.1f}%)", flush=True)

    def report_heat(self, data: Arrays) -> None:
        surface, parts, ignition, tables = np.asarray(data["surface"], float) - K0, [], None, self.solver.tables
        for i, item in enumerate(self.items):
            cells = data["owner"] == i
            if np.any(cells):
                t = surface[cells]
                parts.append(f"{item.name} mean {float(np.mean(t)):.2f} max {float(np.max(t)):.1f} C")
                ignition = tables.rows[tables.ids[item.material]].ignition_c
        if parts:
            print("  ".join(parts) + (f"  ignition {ignition:.0f} C" if ignition is not None else ""), flush=True)

    def start(self):
        self.phase, self.frame, self.clock, self._poses, self._continued = Phase.RUNNING, 1, time.perf_counter(), None, False
        thermal_active, _, _ = scene_physics_flags(self.spec, self.items, self.config)
        full_depth_mm = (self.spec.ground_depth_m / MM) if self.spec.ground_enabled else 0.0
        allow_refine = not bool(getattr(self.args, "no_refine", False))
        self.grid, self.fine_grid, self.fine_offset = plan_nested_grids(
            self.items, self.config, self.view.local_bounds, MESH_MARGIN_MM,
            full_depth_mm, self.spec.ground_enabled, thermal_active, allow_refine,
            wind_keys=() if self.calm else self.spec.wind,
        )
        if self.fine_grid is not None:
            print(f"Nested grid: coarse {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm + fine {'x'.join(str(int(v)) for v in self.fine_grid.shape)} at {self.fine_grid.step:g} mm (offset {self.fine_offset})", flush=True)
        else:
            print(f"Grid {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm", flush=True)
        _p = ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.motion = Dynamics(self.view, self.items, self.config)
        if _p is not None:
            _p.add_startup("dynamics_init_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        from nvidia import Solver
        self.solver = Solver(
            self.spec, self.items, self.grid, self.config, self.view.environment,
            self.calm, self.view.bodies, fine_grid=self.fine_grid, fine_offset=self.fine_offset,
        )
        if _p is not None:
            _p.add_startup("solver_init_total_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        self.view.frame_subject(self.items)
        if abs(self.orbit_deg_s) > 1e-6:
            self.view.set_orbit(True, self.orbit_deg_s)
            self.ensure_orbit_timer()
        self.view.environment_heat = EnvironmentHeat(self.view.environment, self.grid, self.view.materials[self.spec.environment.material], self.config.ambient_c + K0, self.spec.visuals)
        if _p is not None:
            _p.add_startup("env_heat_init_s", time.perf_counter() - _t0)
            _p.add_startup("total_to_start_done_s", time.perf_counter() - _p.t_app_start)
        if bpy.app.background and self.args.wall is not None and not self.args.stop_at:
            self._poses = self.motion.advance(self.frame)
            self.frame = self.solver.burst(self._poses, self.frame, self.clock + self.args.wall)
            self.finish()

    def solve_slice(self):
        _p = ACTIVE_PROFILER
        _slice_t0 = time.perf_counter() if _p is not None else 0.0
        if _p is not None:
            if _p.last_slice_end is None:
                _p.add_startup("total_to_first_slice_s", _slice_t0 - _p.t_app_start)
            else:
                _p.add_stage("between_slices_blender_render", _slice_t0 - _p.last_slice_end)
        wall_hit = lambda: self.args.wall is not None and time.perf_counter() >= self.clock + self.args.wall
        if self.frame >= self.last: self.finish(); return
        if wall_hit(): self.solver.snapshot(self.frame); self.finish(); return
        horizon = time.perf_counter() + SOLVE_SLICE_S
        if self.args.wall is not None: horizon = min(horizon, self.clock + self.args.wall)
        if self._poses is None:
            _t0 = time.perf_counter() if _p is not None else 0.0
            self._poses = self.motion.advance(self.frame)
            if _p is not None: _p.add_stage("dynamics_advance", time.perf_counter() - _t0)
        _start_frame = self.frame + int(self._continued)
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.frame = self.solver.burst(self._poses, _start_frame, horizon)
        if _p is not None:
            _p.add_stage("solver_burst_gpu", time.perf_counter() - _t0)
            _p.frames_per_slice.append(self.frame - _start_frame + 1)
        self._continued = True
        data = self.last_data = self.solver.snapshot(self.frame)
        self.view.step_orbit()
        self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke, self.solver.geo.revision, solver=self.solver)
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.report_heat(data)
        if _p is not None:
            _p.add_stage("report_heat_cpu", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        bpy.context.scene.frame_current = min(self.frame, self.config.end_frame)
        for n in [k for k in self.shots if k <= self.frame]:
            for path in self.shots.pop(n): self.view.screenshot(path)
        self.view.ui.tag_redraw()
        if _p is not None:
            _p.add_stage("scene_frame_ui_redraw", time.perf_counter() - _t0)
            _end = time.perf_counter()
            _p.add_stage("solve_slice_total", _end - _slice_t0)
            _p.last_slice_end = _end
        if self.frame >= self.last or wall_hit(): self.finish()

    def finish(self):
        if self.phase == Phase.FINISHED: return
        self.phase = Phase.FINISHED; self.view.area.tag_redraw()
        if self.args.shot:
            self.view.screenshot(self.args.shot)
        elif not bpy.app.background:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        solver = getattr(self, "solver", None)
        if bpy.app.background and solver is not None and solver.done.is_complete:
            solver.snapshot(self.frame)
        elapsed = time.perf_counter() - self.clock
        print(f"Frames {self.frame}\nState stayed finite\nElapsed {elapsed:.3f} s", flush=True)
        if ACTIVE_PROFILER is not None and solver is not None:
            ACTIVE_PROFILER.record_run(self, solver, elapsed)
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            self.report_wake_decay(self.last_data)
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self._pending_client is not None:
            reload_s = round(time.perf_counter() - self._reload_t0, 3) if self._reload_t0 else round(elapsed, 3)
            self._reply_client({"ok": True, "frames": self.frame, "elapsed_s": round(elapsed, 3), "total_s": reload_s})
            return
        if self.args.start and self.server_sock is None:
            if self.view.fields is not None: self.view.fields.cleanup()
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()

    def tick(self):
        if self.phase == Phase.RUNNING: self.solve_slice()

    def set_wind_angle(self, angle_deg: float) -> None:
        self.wind_angle = float(angle_deg) % 360.
        keys = () if self.calm else make_wind_keys(self.wind_speed, self.wind_angle)
        self.spec = replace(self.spec, wind=keys)
        if (solver := getattr(self, "solver", None)) is not None: solver.wind = keys
        if self.view.smoke_tracer is not None: self.view.smoke_tracer.reset()
        self.view.ui.tag_redraw()

    def refresh_wind_viz(self, reuse_tracer: bool = False) -> None:
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            with self.view.context():
                _rev = self.solver.geo.revision if getattr(self, "solver", None) is not None else -1
                self.view.present(self.grid, self.last_data, self.frame, self.wind_streamlines, self.wind_smoke, _rev, solver=getattr(self, "solver", None), reuse_tracer=reuse_tracer)
        self.view.ui.tag_redraw()

    def ensure_orbit_timer(self) -> None:
        if not bpy.app.background and self.view.orbit_active and not self._orbit_timer_running:
            self._orbit_timer_running = True
            bpy.app.timers.register(self._orbit_timer, first_interval=1. / ORBIT_HZ)

    def _orbit_timer(self) -> float | None:
        if self.phase == Phase.FINISHED or self.view is None or not self.view.orbit_active:
            self._orbit_timer_running = False
            return None
        with self.view.context():
            active = self.view.step_orbit()
        if not active:
            self._orbit_timer_running = False
            return None
        return 1. / ORBIT_HZ

    def timer(self) -> float | None:
        with self.view.context(): self.tick()
        return DRAW_YIELD_S if self.phase != Phase.FINISHED else None

_SYNCING_PROPS = False

def _on_wind_smoke_style(scene, _context):
    if _SYNCING_PROPS or globals().get("APP") is None or APP.view is None or APP.view.vis is None:
        return
    APP.view.vis["wind_smoke_color"] = [float(c) for c in scene.forgecad_wind_smoke_color]
    APP.view.vis["wind_smoke_opacity"] = float(scene.forgecad_wind_smoke_opacity)
    if APP.wind_smoke:
        APP.refresh_wind_viz(reuse_tracer=True)

def _sync_wind_smoke_props(vis: dict) -> None:
    global _SYNCING_PROPS
    scene = bpy.context.scene
    if not hasattr(scene, "forgecad_wind_smoke_color"):
        return
    _SYNCING_PROPS = True
    try:
        scene.forgecad_wind_smoke_color = tuple(float(c) for c in vis.get("wind_smoke_color", (0.45, 0.75, 0.96)))
        scene.forgecad_wind_smoke_opacity = float(vis.get("wind_smoke_opacity", 0.35))
    finally:
        _SYNCING_PROPS = False

def register_props() -> None:
    bpy.types.Scene.forgecad_wind_smoke_color = bpy.props.FloatVectorProperty(
        name="Color", subtype="COLOR", size=3, min=0.0, max=1.0,
        default=(0.45, 0.75, 0.96), update=_on_wind_smoke_style,
    )
    bpy.types.Scene.forgecad_wind_smoke_opacity = bpy.props.FloatProperty(
        name="Opacity", subtype="FACTOR", min=0.0, max=1.0,
        default=0.35, update=_on_wind_smoke_style,
    )
    if globals().get("APP") is not None and APP.view is not None and APP.view.vis is not None:
        _sync_wind_smoke_props(APP.view.vis)

class Playback(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.playback", "Run"
    def execute(self, context):
        if APP.phase == Phase.READY:
            APP.start(); bpy.app.timers.register(APP.timer, first_interval=0.)
        elif APP.phase == Phase.RUNNING: APP.phase = Phase.PAUSED
        elif APP.phase == Phase.PAUSED: APP.phase = Phase.RUNNING
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ToggleWindViz(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_wind_viz", "Toggle Wind Visualization"
    mode: bpy.props.StringProperty()
    def execute(self, context):
        if self.mode == "streamlines": APP.wind_streamlines = not APP.wind_streamlines
        elif self.mode == "smoke": APP.wind_smoke = not APP.wind_smoke
        APP.refresh_wind_viz()
        return {"FINISHED"}

class SetWindDirection(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.set_wind_dir", "Set Wind Direction"
    delta: bpy.props.FloatProperty(default=0.)
    def execute(self, context):
        APP.set_wind_angle(180. if abs(self.delta - 180.) < 1e-3 else APP.wind_angle + self.delta)
        return {"FINISHED"}

class ToggleOrbit(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_orbit", "Toggle Camera Orbit"
    def execute(self, context):
        speed = APP.orbit_deg_s if abs(APP.orbit_deg_s) > 1e-6 else ORBIT_DEG_S
        APP.view.set_orbit(not APP.view.orbit_active, speed)
        APP.ensure_orbit_timer()
        return {"FINISHED"}

class Sidebar(bpy.types.Panel):
    bl_idname, bl_label, bl_category, bl_space_type, bl_region_type = "FORGECAD_PT_panel", "ForgeCAD", "ForgeCAD", "VIEW_3D", "UI"
    def draw(self, context):
        layout = self.layout
        if APP.spec is None:
            layout.label(text="Waiting for scene..."); return
        layout.label(text=APP.spec.name)
        if APP.phase == Phase.FINISHED:
            layout.label(text="Finished")
        else:
            lbl = {Phase.READY: "Start", Phase.RUNNING: "Pause", Phase.PAUSED: "Resume"}[APP.phase]
            layout.operator(Playback.bl_idname, text=lbl, icon="PAUSE" if APP.phase == Phase.RUNNING else "PLAY")
        layout.label(text=f"Frame {APP.frame}")
        layout.label(text=f"Solved {(APP.frame - 1) / APP.config.fps if APP.frame else 0.:.2f} s")
        box = layout.box(); box.label(text="Wind Visualization")
        box.operator(ToggleWindViz.bl_idname, text="Streamlines", depress=APP.wind_streamlines, icon="FORCE_WIND").mode = "streamlines"
        box.operator(ToggleWindViz.bl_idname, text="Smoke Tracer", depress=APP.wind_smoke, icon="VOLUME_DATA").mode = "smoke"
        if hasattr(context.scene, "forgecad_wind_smoke_color"):
            row = box.row(align=True)
            row.prop(context.scene, "forgecad_wind_smoke_color", text="")
            row.prop(context.scene, "forgecad_wind_smoke_opacity", text="Opacity", slider=True)
        if not APP.calm and APP.wind_speed > 0.:
            box.label(text=f"Wind {APP.wind_speed:.1f} m/s @ {APP.wind_angle:.0f} deg")
            row = box.row(align=True)
            for txt, val in (("-45", -45.), ("180", 180.), ("+45", 45.)):
                row.operator(SetWindDirection.bl_idname, text=txt).delta = val
        cam = layout.box(); cam.label(text="Camera")
        cam.operator(ToggleOrbit.bl_idname, text="Orbit On" if APP.view.orbit_active else "Orbit Off",
                     depress=APP.view.orbit_active, icon="ORIENTATION_GIMBAL")

def dock_window() -> bool:
    if sys.platform != "win32": return True
    import ctypes
    from ctypes import wintypes
    u32, work, found, pid = ctypes.windll.user32, wintypes.RECT(), [], os.getpid()
    u32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner)); u32.GetClassNameW(hwnd, name, 64)
        if owner.value == pid and name.value == "GHOST_WindowClass" and u32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    u32.EnumWindows(visit, 0)
    if not found: return False
    hwnd = found[0]
    if u32.IsZoomed(hwnd) or u32.IsIconic(hwnd): u32.ShowWindow(hwnd, 9)
    width, height = work.right - work.left, work.bottom - work.top
    x, y, w, h = work.left + width // WORK_AREA_SHARE, work.top, width - width // WORK_AREA_SHARE, height
    outer, frame = wintypes.RECT(), wintypes.RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(outer))
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)):
        frame = outer
    l, t, r, b = frame.left - outer.left, frame.top - outer.top, outer.right - frame.right, outer.bottom - frame.bottom
    u32.SetWindowPos(hwnd, 0, x - l, y - t, w + l + r, h + t + b, 0x0014)
    print(f"Window {x} {y} {w}x{h} in work area {work.left} {work.top} {work.right} {work.bottom}", flush=True)
    return True

def setup_ui(view: View, show_panel: bool = False) -> float | None:
    screen = view.window.screen
    for area in [a for a in screen.areas if a.type != "VIEW_3D"]:
        with bpy.context.temp_override(window=view.window, screen=screen, area=area):
            bpy.ops.screen.area_close()
    with bpy.context.temp_override(window=view.window, screen=screen, area=view.area, region=view.region):
        if hasattr(screen, "show_statusbar"):
            screen.show_statusbar = False
        view.space.show_region_toolbar = False
        view.space.show_region_tool_header = False
        view.space.show_region_ui = bool(show_panel)
        if show_panel:
            try:
                next(r for r in view.area.regions if r.type == "UI").active_panel_category = Sidebar.bl_category
            except (AttributeError, TypeError, StopIteration):
                pass
    view.area.tag_redraw()
    return None if dock_window() else 0.05

def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ForgeCAD")
    p.add_argument("target", nargs="?")
    p.add_argument("--cell", type=float, default=Config().cell_mm)
    p.add_argument("--material", default=None)
    p.add_argument("--temperature", type=float, default=None)
    for flag in ("calm", "start", "wind-streamlines", "wind-smoke", "panel", "no-refine"):
        p.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--wind-angle", type=float, default=None)
    p.add_argument("--wind-speed", type=float, default=None)
    p.add_argument("--wind-smoke-color", default=None, metavar="R,G,B|#RRGGBB")
    p.add_argument("--wind-smoke-opacity", type=float, default=None, metavar="0..1")
    p.add_argument("--view-azimuth", type=float, default=None)
    p.add_argument("--view-elevation", type=float, default=None)
    p.add_argument("--view-distance-scale", type=float, default=None)
    p.add_argument("--orbit", type=float, default=None, metavar="DEG_PER_SEC")
    p.add_argument("--shot", type=Path)
    p.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    p.add_argument("--stop-at", type=int)
    p.add_argument("--wall", type=float, metavar="SECONDS")
    p.add_argument("--serve", nargs="?", const=47420, type=int, default=None, metavar="PORT")
    p.add_argument("--profile", type=Path, default=None, metavar="PATH")
    raw = argv if argv is not None else sys.argv[sys.argv.index("--") + 1:]
    args = p.parse_args(raw)
    if args.target:
        mesh = project(args.target)
        if mesh.suffix.lower() != ".obj" or not mesh.is_file():
            p.error("Pass an OBJ file")
        args.mesh = mesh
    elif args.serve is not None:
        args.mesh = None
    else:
        p.error("Pass an OBJ file")
    if args.temperature is not None and not math.isfinite(args.temperature):
        p.error("Temperature must be finite")
    if args.wind_angle is not None and not math.isfinite(args.wind_angle):
        p.error("Wind angle must be finite")
    if args.cell <= 0. or not math.isfinite(args.cell) or args.cell >= 400.:
        p.error("Cell size must be positive, finite, and finer than 400 mm")
    if args.wall is not None and (args.wall <= 0. or not math.isfinite(args.wall)):
        p.error("Wall-clock limit must be positive and finite")
    if args.wind_speed is not None and (args.wind_speed < 0. or not math.isfinite(args.wind_speed)):
        p.error("Wind speed must be non-negative and finite")
    if args.view_distance_scale is not None and (args.view_distance_scale <= 0. or not math.isfinite(args.view_distance_scale)):
        p.error("--view-distance-scale must be positive and finite")
    if args.orbit is not None and not math.isfinite(args.orbit):
        p.error("Orbit speed must be finite")
    if args.wind_smoke_color is not None:
        raw_c = args.wind_smoke_color.strip()
        try:
            if raw_c.startswith("#") and len(raw_c) == 7:
                rgb = [int(raw_c[k:k + 2], 16) / 255.0 for k in (1, 3, 5)]
            else:
                rgb = [float(x) for x in raw_c.split(",")]
                if len(rgb) != 3: raise ValueError
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in rgb): raise ValueError
            args.wind_smoke_color = tuple(rgb)
        except ValueError:
            p.error("--wind-smoke-color must be R,G,B in 0..1 or #RRGGBB")
    if args.wind_smoke_opacity is not None and (not math.isfinite(args.wind_smoke_opacity) or not (0.0 <= args.wind_smoke_opacity <= 1.0)):
        p.error("--wind-smoke-opacity must be in 0..1")
    return args
