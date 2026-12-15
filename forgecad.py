import argparse
import hashlib
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".warp"))
import blf
import bpy
import gpu
import numpy as np
import warp as wp
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector
class Config:
    WARP_DEVICE = "cuda:0"
    WIND_CELL_MM, REFERENCE_MS, WIND_MS = 40.0, 5.0, 5.0
    WIND_DIRECTION, GROUND_Z_MM = (-1.0, 0.0, 0.0), 0.0
    FRAME_END, GRAVITY_MS2 = 1_000_000, 9.81
    NU_AIR, U_LB, CS, MARGIN_MM = 1.5e-5, 0.05, 0.14, {"up": 650.0, "down": 1600.0, "side": 450.0, "top": 550.0}
    SPONGE_MM, SPONGE_MAX, DEAD = 300.0, 0.3, 0.2
    GROUND_MARGIN_MM, GROUND_THICK_MM, GRID_PAD_MM = 200.0, 100.0, 0.0
    POSE_POS_DIGITS, POSE_ROT_DIGITS, WALL_EPS = 1, 4, 1e-4
    LIVE_FPS, LIVE_TIMER_S, SHOT_DELAY_S, START_DELAY_S = 24, 0.02, 0.4, 3.0
    LIVE_VIEW = (0.256, 0.179, 0.22, 0.87789, 0.43240, 0.09092, 0.18460, 1.72264)
    SUN_ELEVATION_DEG, SUN_ROTATION_DEG, SUN_STRENGTH = 42.0, -35.0, 0.8
    AMBIENT_C, ENTHALPY_BINS = 20.0, 4096
    CALM_MARGIN_MM, CALM_SPONGE_MM = {"up": 200.0, "down": 200.0, "side": 200.0, "top": 450.0}, 100.0
    ERGUN_A, ERGUN_B, BED_NU = 150.0, 1.75, (2.0, 1.1, 0.6)
    TEMP_PALETTE = (
        (20, 0.125, 0.164, 0.23), (60, 0.075, 0.31, 0.51),
        (180, 0.04, 0.65, 0.62), (350, 0.95, 0.22, 0.045),
        (650, 1.0, 0.045, 0.005), (1000, 1.6, 0.32, 0.018),
        (1600, 2.0, 1.3, 0.35), (2600, 2.5, 2.4, 1.8))
    PANEL_SCALE, HEAT_MARK_C = 0.74, 350.0
    HEAT_CAP, ARROW_PX, SKIN_ALPHA, FLOW_CELL = 2500, 3.0, 1.0, 0.8
    FLOW_COLOR = (0.95, 0.85, 0.25, 0.95)
    VIEW_SPAN = 1.8
    ARROW_STRIDE, ARROW_CAP = 4, 200
    AXIS_EPS, QUAT_EPS, MARKER_MIN_MS = 1e-8, 1e-8, 0.025
    KELVIN, MM, HOUR_S, JET_MM, MIB = 273.15, 1000.0, 3600.0, 1e6, 1048576.0
    RESTITUTION, USE_MARGIN = 0.0, False
    LINEAR_DAMPING, ANGULAR_DAMPING = 0.0, 0.0
    USE_DEACTIVATION, USE_START_DEACTIVATED = False, False
    SCAN_SCALE_MM, SCAN_RGBA = 874.4958, (0.55, 0.55, 0.55, 1.0)
    SCAN_ROTATION = (
        0.7151590670110168, 0.6976290443002910,
        0.0016108533543516, 0.0431118379574036)
    SCAN_SHIFT_MM, GATE_YAW_DEG, GATE_OFFSET_MM, GATE_YAW_BIAS_DEG = (337.4381072432, 145.5509710861, -124.3386556551), 3.0, 40.0, 0.0
    GATE_GAP_TOL, GATE_ANGLE = 0.25, 25.0
    GATE_PILE_MIN, GATE_TAPER = 4.0, 0.75
    GATE_FOG, GATE_CORR, GATE_ARROW, FOG_PAD_MM, FOG_SPEED, FOG_RISE = 0.22, 0.40, 0.70, 360.0, 3.0, 80.0
    GATE_REPLAY_MM, GATE_REPLAY_FRAC = 8.0, 0.08
    LIVE_TAB, GATE_EDGE_Z0, GATE_EDGE_Z1, GATE_EDGE_PAD = "ForgeCAD Live", 80.0, 40.0, 150.0
    SCAN_OBJ = (
        "%USERPROFILE%/Downloads/forge-videos-to-process/MeshroomCache/"
        "Texturing/c59c0d5ef2260fb2967dcc07691051037baf1420/texturedMesh.obj")
    W_REST, W_FACE, W_DIAG = 1.0 / 3.0, 1.0 / 18.0, 1.0 / 36.0
    FEQ1, FEQ2, FEQ3, AUDIT_SLACK_MM = 3.0, 4.5, 1.5, 1e-3
IDENTITY = (1.0, 0.0, 0.0, 0.0)
C = [
    (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, -1),
    (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
def lattice_weight(offset):
    span = abs(offset[0]) + abs(offset[1]) + abs(offset[2])
    if span == 0:
        return Config.W_REST
    if span == 1:
        return Config.W_FACE
    return Config.W_DIAG
W = [lattice_weight(offset) for offset in C]
OPP = [C.index(tuple(-a for a in offset)) for offset in C]
AIR, FIREBRICK, STEEL, COKE = range(4)
P_BRICK, P_FAN, P_TUBE, P_BED, P_LUMP = range(5)
def rotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx))
def unit(direction):
    vector = np.asarray(direction, float)
    return vector / np.linalg.norm(vector)
def wind_velocity(keys, t):
    if t <= keys[0].t:
        return keys[0].speed * unit(keys[0].direction)
    if t >= keys[-1].t:
        return keys[-1].speed * unit(keys[-1].direction)
    for earlier, later in zip(keys, keys[1:]):
        if t <= later.t:
            span = later.t - earlier.t
            blend = 0.0 if span == 0.0 else (t - earlier.t) / span
            ease = 0.5 - 0.5 * math.cos(math.pi * blend)
            direction, speed = (1.0 - ease) * unit(earlier.direction) + ease * unit(later.direction), (1.0 - ease) * earlier.speed + ease * later.speed
            return speed * direction / np.linalg.norm(direction)
def swings(keys):
    axes = []
    for key in keys:
        direction = np.asarray(key.direction, float)
        horizontal = np.abs(direction[:2])
        if horizontal[0] > Config.AXIS_EPS and horizontal[1] > Config.AXIS_EPS:
            return True
        axes.append((
            horizontal[0] > Config.AXIS_EPS, horizontal[1] > Config.AXIS_EPS,
            np.sign(direction[0]), np.sign(direction[1])))
    return len(set(axes)) > 1
def pose_key(poses):
    pd, rd = Config.POSE_POS_DIGITS, Config.POSE_ROT_DIGITS
    return tuple(
        tuple(round(float(v), pd) for v in p[:3]) + tuple(round(float(v), rd) for v in p[3:])
        for p in poses)
def omega(q0, q1, dt):
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    cw, cx, cy, cz = w0, -x0, -y0, -z0
    dw, dx, dy, dz = w1 * cw - x1 * cx - y1 * cy - z1 * cz, w1 * cx + x1 * cw + y1 * cz - z1 * cy, w1 * cy - x1 * cz + y1 * cw + z1 * cx, w1 * cz + x1 * cy - y1 * cx + z1 * cw
    if dw < 0.0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    scale = math.sqrt(dx * dx + dy * dy + dz * dz)
    if scale < Config.QUAT_EPS:
        return (0.0, 0.0, 0.0)
    ang = 2.0 * math.atan2(scale, dw) / dt
    return (dx / scale * ang, dy / scale * ang, dz / scale * ang)
def rgb_of(text):
    return tuple(int(text[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
def rest_pose(box):
    return (box.x, box.y, box.z, *box.rotation)
def centre_of(box, pose):
    return (
        pose[0] + box.dx / 2.0,
        pose[1] + box.dy / 2.0,
        pose[2] + box.dz / 2.0)
def axes_of(quat):
    return np.array([rotate(quat, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)], float)
def aabb_of(box, pose):
    centre, half = np.array(centre_of(box, pose), float), np.array((box.dx, box.dy, box.dz), float) / 2.0
    corners = [
        centre + np.array(rotate(pose[3:], half * (sx, sy, sz)), float)
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    pts = np.stack(corners, 0)
    return pts.min(0), pts.max(0)
@dataclass(frozen=True, slots=True)
class Mat:
    density: float
    k: float
    cp: float
    color: str
    cp_curve: tuple = ()
    k_curve: tuple = ()
    pressure: float = 0.0
    r: float = 0.0
    t0_k: float = 0.0
    mu0: float = 0.0
    s_mu: float = 0.0
    k0: float = 0.0
    s_k: float = 0.0
    oxygen: float = 0.0
    j_kg_o2: float = 0.0
    diffusivity: float = 0.0
    diameter: float = 0.0
    drag: str = ""
    voidage: float = 0.0
    lhv: float = 0.0
    ignition_c: float = 0.0
    hot_c: float = 0.0
    rate: float = 0.0
@dataclass(frozen=True, slots=True)
class Part:
    shape: str
    material: int
    outer_mm: float = 0.0
    inner_mm: float = 0.0
    segments: int = 0
    fit_cells: float = 1.0
@dataclass(frozen=True, slots=True)
class Zone:
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    initial_c: float
@dataclass(frozen=True, slots=True)
class Box:
    name: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    part: int
    rotation: tuple = IDENTITY
    dynamic: bool = False
    zones: tuple = ()
    blower: str = ""
    outlet: tuple = ()
    flow_m3_h: float = 0.0
    role: str = ""
@dataclass(frozen=True, slots=True)
class Region:
    name: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    role: str = ""
@dataclass(frozen=True, slots=True)
class Hole:
    host: str
    pipe: str
    diameter_mm: float
@dataclass(frozen=True, slots=True)
class Wind:
    t: float
    speed: float
    direction: tuple
@dataclass(frozen=True, slots=True)
class Build:
    boxes: tuple
    regions: tuple
    holes: tuple = ()
    wind: tuple = ()
AIR_CP = (
    (20, 1006), (500, 1093), (1000, 1185), (1500, 1235), (2000, 1265), (2500, 1286))
STEEL_K = ((20, 53.334), (800, 27.3), (1200, 27.3))
STEEL_CP = (
    (20, 439.8), (100, 487.6), (200, 529.8), (300, 564.7), (400, 605.9), (500, 666.5), (600, 760.2), (650, 813.8), (700, 1008.2), (720, 1388.3), (730, 2291.2), (733, 3266.4),
    (734, 3916.5), (735, 5000), (736, 4109), (737, 3515), (740, 2525), (750, 1482.9), (760, 1159.5), (800, 803.3), (850, 694.7), (900, 650), (1200, 650))
MATERIALS = (
    Mat(1.2041183, 0.025708, 1006, "#d7e3ea", cp_curve=AIR_CP, pressure=101325,
        r=287.05, t0_k=273, mu0=0.00001716, s_mu=111, k0=0.0241, s_k=194,
        oxygen=0.2314, j_kg_o2=12298000, diffusivity=2e-5),
    Mat(2085.7170099160945, 1.04, 962, "#e9b48a"),
    Mat(7850, 53.334, 439.8, "#7a8a99", cp_curve=STEEL_CP, k_curve=STEEL_K),
    Mat(980, 1.7, 850, "#302b28", diameter=0.015, drag="ergun",
        voidage=0.45, lhv=28200000, ignition_c=650, hot_c=1000, rate=100),
    Mat(2085.7170099160945, 1.04, 962, "#b9b1a8"))
SURROUNDINGS = len(MATERIALS) - 1
MATERIAL_RGB = np.array([rgb_of(item.color) for item in MATERIALS], np.float32)
PARTS = (
    Part("box", FIREBRICK),
    Part("box", STEEL),
    Part("tube", STEEL, outer_mm=33.7, inner_mm=27.3, segments=48, fit_cells=2.0),
    Part("porous", COKE),
    Part("box", COKE))
BRICK_ROWS = (
    ("A1", 0, 0, 0, 114, 64, 230), ("B1", 116, 0, 0, 114, 64, 230), ("C1", 0, 0, 230, 230, 64, 114), ("D1", 0, 0, 344, 230, 64, 114),
    ("A2", 232, 0, 0, 114, 64, 230), ("B2", 348, 0, 0, 114, 64, 230), ("C2", 232, 0, 230, 230, 64, 114), ("D2", 232, 0, 344, 230, 64, 114),
    ("A3", 464, 0, 0, 114, 64, 230), ("A1'", 0, 294, 0, 114, 64, 230), ("B1'", 116, 294, 0, 114, 64, 230), ("C1'", 0, 294, 230, 230, 64, 114),
    ("D1'", 0, 294, 344, 230, 64, 114), ("A2'", 232, 294, 0, 114, 64, 230), ("B2'", 348, 294, 0, 114, 64, 230), ("C2'", 232, 294, 230, 230, 64, 114),
    ("D2'", 232, 294, 344, 230, 64, 114), ("A3'", 464, 294, 0, 114, 64, 230), ("F1", 0, 64, 0, 114, 230, 64), ("F2", 116, 64, 0, 114, 230, 64),
    ("F3", 232, 64, 0, 114, 230, 64), ("F4", 348, 64, 0, 114, 230, 64), ("F5", 464, 64, 0, 114, 230, 64), ("E1", -66, 6, 0, 64, 114, 230),
    ("E2", -66, 122, 0, 64, 114, 230), ("E3", -66, 238, 0, 64, 114, 230), ("E4", -66, 64, 230, 64, 230, 114), ("E5", -66, 64, 344, 64, 230, 114))
BRICKS = tuple(Box(name, x, y, z, dx, dy, dz, P_BRICK) for name, x, y, z, dx, dy, dz in BRICK_ROWS)
ANCHOR = tuple(row[0] for row in BRICK_ROWS)
def anchor_boxes(build):
    wanted = set(ANCHOR)
    return tuple(box for box in build.boxes if box.name in wanted)
def anchor_span(boxes):
    los, his, centres = [], [], []
    for box in boxes:
        lo, hi = aabb_of(box, rest_pose(box))
        los.append(lo)
        his.append(hi)
        centres.append(centre_of(box, rest_pose(box)))
    return np.min(los, 0), np.max(his, 0), np.mean(centres, 0)
def place_scan(rotation, shift_mm, scale_mm, centre_mm):
    quat, shift = Quaternion((rotation[0], rotation[1], rotation[2], rotation[3])), Vector((shift_mm[0], shift_mm[1], shift_mm[2])) / Config.MM
    if Config.GATE_YAW_BIAS_DEG != 0.0:
        turn, centre = Quaternion((0.0, 0.0, 1.0), math.radians(Config.GATE_YAW_BIAS_DEG)), Vector((centre_mm[0], centre_mm[1], centre_mm[2])) / Config.MM
        quat, shift = turn @ quat, centre + turn @ (shift - centre)
    scale = scale_mm / Config.MM
    return Matrix.LocRotScale(shift, quat, Vector((scale, scale, scale)))
def score_scan(world, boxes):
    lo, hi, centre = anchor_span(boxes)
    pad = Config.GATE_OFFSET_MM
    band = np.all((world > lo - pad) & (world < hi + pad), axis=1)
    pts = world[band]
    offset = float(np.linalg.norm(pts.mean(0) - centre))
    return offset, lo, hi
def edge_yaw(world, loops, lo, hi):
    folded, step = [], max(len(loops) // 60000, 1)
    for index in range(0, len(loops), step):
        tri = loops[index]
        for slot in (0, 1):
            edge = world[tri[slot + 1]] - world[tri[slot]]
            length = float(np.linalg.norm(edge))
            if abs(edge[2]) >= 0.25 * max(length, 1e-6):
                continue
            mid = (world[tri[slot]] + world[tri[slot + 1]]) * 0.5
            outside = mid[2] <= lo[2] + Config.GATE_EDGE_Z0 or mid[2] >= hi[2] - Config.GATE_EDGE_Z1
            outside = outside or mid[0] < lo[0] - Config.GATE_EDGE_PAD or mid[0] > hi[0] + Config.GATE_EDGE_PAD
            outside = outside or mid[1] < lo[1] - Config.GATE_EDGE_PAD or mid[1] > hi[1] + Config.GATE_EDGE_PAD
            if outside:
                continue
            ang = math.degrees(math.atan2(float(edge[1]), float(edge[0])))
            folded.append((ang + 45.0) % 90.0 - 45.0)
    if len(folded) == 0:
        return 90.0
    hist, edges = np.histogram(folded, bins=90, range=(-45, 45))
    peak = int(np.argmax(hist))
    return float(0.5 * (edges[peak] + edges[peak + 1]))
def region_means(build, lo, dx, n, matrix, por):
    result = {}
    coords = [np.asarray(lo)[k] + (np.arange(int(n[k])) + 0.5) * dx for k in range(3)]
    field, void = np.asarray(matrix, np.float32), np.asarray(por, np.float32)
    for region in build.regions:
        idx = []
        for axis, low, length in zip(
                coords, (region.x, region.y, region.z), (region.dx, region.dy, region.dz)):
            idx.append(np.flatnonzero((axis > low) & (axis < low + length)))
        if min(item.size for item in idx) == 0:
            continue
        sl = np.ix_(*idx[::-1])
        block = void[sl] < 1.0
        if np.any(block):
            result[region.name] = float(field[sl][block].mean())
    return result
def voxel_shell(world, tris, lo, dx, n):
    mask, floor, origin = np.zeros(int(np.prod(n)), np.uint8), np.full((int(n[0]), int(n[1])), np.iinfo(np.int32).max, np.int32), np.asarray(lo, np.float64)
    step, shape = float(dx), np.asarray(n, np.int32)
    for start in range(0, len(tris), 200000):
        tri = world[tris[start:start + 200000]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        nz, mins, maxs = np.abs(normal[:, 2]) / np.maximum(area, 1e-12), tri.min(axis=1), tri.max(axis=1)
        ilo, ihi = np.floor((mins - origin) / step).astype(np.int32), np.floor((maxs - origin) / step).astype(np.int32)
        inside = np.all(ihi >= 0, axis=1) & np.all(ilo < shape, axis=1)
        ilo, ihi = np.clip(ilo, 0, shape - 1), np.clip(ihi, 0, shape - 1)
        single = inside & np.all(ilo == ihi, axis=1)
        wall = single & (nz < 0.55) & ((maxs[:, 2] - mins[:, 2]) > step * 0.5)
        ground = single & ~wall
        if np.any(wall):
            cell = ilo[wall]
            mask[encode(cell[:, 0], cell[:, 1], cell[:, 2], shape)] = 1
        if np.any(ground):
            cell = ilo[ground]
            mask[encode(cell[:, 0], cell[:, 1], cell[:, 2], shape)] = 1
            flat = cell[:, 0] + int(shape[0]) * cell[:, 1]
            np.minimum.at(floor.ravel(), flat, cell[:, 2])
        multi = np.flatnonzero(inside & np.any(ilo != ihi, axis=1))
        for index in multi:
            vertical, xs, ys, zs = nz[index] < 0.55 and (maxs[index, 2] - mins[index, 2]) > step * 0.5, range(int(ilo[index, 0]), int(ihi[index, 0]) + 1), range(int(ilo[index, 1]), int(ihi[index, 1]) + 1), range(int(ilo[index, 2]), int(ihi[index, 2]) + 1)
            for x in xs:
                for y in ys:
                    for z in zs:
                        mask[encode(x, y, z, shape)] = 1
            if not vertical:
                flat = int(ilo[index, 0]) + int(shape[0]) * int(ilo[index, 1])
                floor.ravel()[flat] = min(int(floor.ravel()[flat]), int(ilo[index, 2]))
    valid = floor < np.iinfo(np.int32).max
    xs, ys = np.nonzero(valid)
    if len(xs):
        tops = floor[xs, ys]
        counts = tops + 1
        total, starts, xrep = int(counts.sum()), np.cumsum(counts) - counts, np.repeat(xs, counts)
        yrep, zrep = np.repeat(ys, counts), np.arange(total) - np.repeat(starts, counts)
        mask[xrep + int(shape[0]) * (yrep + int(shape[1]) * zrep)] = 1
    return mask
PIT = Region("pit", 0, 64, 64, 578, 230, 394, role="basin")
INLET = Region("inlet", -160, 159, 100, 20, 40, 40)
TIP = Region("tip", 60, 159, 100, 20, 40, 40)
FUEL = Region("fuel", 20, 64, 64, 280, 230, 120)
PLUME = Region("plume", 20, 64, 184, 280, 230, 274)
FULL_REGIONS = (PIT, INLET, TIP, FUEL, PLUME)
FULL_ZONE = Zone(20, 120, 64, 140, 120, 120, 1000)
FAN = Box("fan", -240, 119, 60, 80, 120, 120, P_FAN, outlet=(-160, 179, 120), flow_m3_h=10, role="blower")
def tube_box(name, blower, tip, part, fan):
    outlet = fan.outlet
    dx, dy, dz = (b - a for a, b in zip(outlet, tip))
    yaw, tilt = math.atan2(dy, dx) / 2, math.atan2(math.hypot(dx, dy), dz) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = math.cos(tilt), math.sin(tilt)
    outer, length = PARTS[part].outer_mm, math.hypot(dx, dy, dz)
    size = (outer, outer, length)
    corner = tuple((a + b - h) / 2 for a, b, h in zip(outlet, tip, size))
    rotation = (c * u, -s * v, c * v, s * u)
    return Box(name, *corner, *size, part, rotation, blower=blower)
TUYERE = tube_box("tuyere", "fan", (60, 179, 120), P_TUBE, FAN)
E2_HOLE = (Hole("E2", "tuyere", 36),)
def bed_box(zone):
    return Box("bed", 20, 64, 64, 280, 230, 120, P_BED, zones=(zone,), role="rest")
LUMP = Box("lump", 266, 156, 1100, 46, 46, 46, P_LUMP, dynamic=True)
SCENE_FAN = Box("blower", 249, 588, 500, 80, 120, 120, P_FAN, outlet=(289, 588, 560), flow_m3_h=40, role="blower")
SCENE_TUBE = tube_box("feed", "blower", (289, 410.6, 430.3), P_TUBE, SCENE_FAN)
REST = (
    Box("r0", 40, 80, 64, 110, 90, 70, P_BED, role="rest"), Box("r1", 160, 80, 64, 110, 90, 70, P_BED, role="rest"),
    Box("r2", 50, 180, 64, 90, 80, 70, P_BED, role="rest"), Box("r3", 160, 175, 64, 90, 80, 70, P_BED, role="rest"),
    Box("r4", 80, 110, 134, 80, 70, 60, P_BED, role="rest"), Box("r5", 155, 130, 134, 70, 60, 55, P_BED, role="rest"),
    Box("r6", 115, 140, 194, 55, 50, 40, P_BED, zones=(Zone(115, 140, 194, 55, 50, 40, 900),), role="rest"))
PIECES = (
    Box("p0", 70, 100, 520, 80, 80, 80, P_BED, dynamic=True, zones=(Zone(70, 100, 520, 80, 80, 80, 800),), role="fall"),
    Box("p1", 160, 100, 520, 80, 80, 80, P_BED, dynamic=True, role="fall"), Box("p2", 110, 180, 520, 80, 80, 80, P_BED, dynamic=True, role="fall"),
    Box("p3", 100, 130, 600, 80, 80, 80, P_BED, dynamic=True, zones=(Zone(100, 130, 600, 80, 80, 80, 900),), role="fall"),
    Box("p4", 150, 150, 600, 70, 70, 70, P_BED, dynamic=True, role="fall"), Box("p5", 120, 140, 680, 60, 60, 60, P_BED, dynamic=True, role="fall"))
DEMO_WIND = (
    Wind(0, 2.5, (-1, 0, 0)), Wind(2, 3.5, (-0.7, 0.7, 0)),
    Wind(4, 2.0, (0, 1, 0)), Wind(6, 4.0, (0.6, 0.8, 0)),
    Wind(8, 2.5, (-0.2, 1, 0)), Wind(10, 3.0, (0, 1, 0)))
V2 = Build(BRICKS, (PIT,))
FULL = Build(BRICKS + (FAN, TUYERE, bed_box(FULL_ZONE)), FULL_REGIONS, E2_HOLE)
SCENE = Build(BRICKS + (SCENE_FAN, SCENE_TUBE) + REST + PIECES, FULL_REGIONS, (), DEMO_WIND)
DROP = Build(BRICKS + (LUMP,), (PIT,))
BUILDS = {"v2": V2, "full": FULL, "scene": SCENE, "drop": DROP}
FACES = np.array([
    [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], np.float32)
def decode(flat, n):
    nx, ny, flat = int(n[0]), int(n[1]), np.asarray(flat, np.int64)
    return flat % nx, (flat // nx) % ny, flat // (nx * ny)
def encode(x, y, z, n):
    return x + int(n[0]) * (y + int(n[1]) * z)
def flat_index(grid, n):
    return np.ravel_multi_index(np.asarray(grid, np.int64).T[::-1], (int(n[2]), int(n[1]), int(n[0])))
def fill_box(owner, tag, box, pose, lo, dx, n):
    centre, half, axes = np.array(centre_of(box, pose), np.float64), np.array((box.dx, box.dy, box.dz), np.float64) / 2.0, axes_of(pose[3:])
    reach = np.abs(axes).T @ half
    lo_i, hi_i = np.clip(np.floor((centre - reach - lo) / dx).astype(int) - 1, 0, n), np.clip(np.ceil((centre + reach - lo) / dx).astype(int) + 1, 0, n)
    if np.any(lo_i >= hi_i):
        return
    zi, yi, xi = np.mgrid[lo_i[2]:hi_i[2], lo_i[1]:hi_i[1], lo_i[0]:hi_i[0]]
    lo_m, dx_m = (np.asarray(lo, np.float64) / Config.MM).astype(np.float32), np.float32(float(dx) / Config.MM)
    pts = np.stack((
        lo_m[0] + (xi.astype(np.float32) + np.float32(0.5)) * dx_m,
        lo_m[1] + (yi.astype(np.float32) + np.float32(0.5)) * dx_m,
        lo_m[2] + (zi.astype(np.float32) + np.float32(0.5)) * dx_m), -1)
    cen = np.array([
        np.float32((pose[0] + box.dx / 2.0) / Config.MM),
        np.float32((pose[1] + box.dy / 2.0) / Config.MM),
        np.float32((pose[2] + box.dz / 2.0) / Config.MM)], np.float32)
    h = np.array([
        np.float32(box.dx / (2.0 * Config.MM)),
        np.float32(box.dy / (2.0 * Config.MM)),
        np.float32(box.dz / (2.0 * Config.MM))], np.float32)
    local = (pts - cen) @ axes.astype(np.float32).T
    inside = np.all(np.abs(local) < h, axis=-1)
    if not np.any(inside):
        return
    owner[encode(xi[inside], yi[inside], zi[inside], n)] = tag
def tube_cells(owner, inlet, jet, build, poses, lo, dx, n, ul, blower):
    names = {box.name: i for i, box in enumerate(build.boxes)}
    for pipe_i, pipe in enumerate(build.boxes):
        if PARTS[pipe.part].shape != "tube":
            continue
        part, source, pose = PARTS[pipe.part], build.boxes[names[pipe.blower]], poses[pipe_i]
        axis, centre = np.array(rotate(pose[3:], (0.0, 0.0, 1.0)), float), np.array(centre_of(pipe, pose), float)
        start = centre - axis * pipe.dz / 2.0
        end, area, pad = start + axis * pipe.dz, math.pi * (part.inner_mm / 2.0) ** 2, pipe.dx / 2.0 + 2.0 * dx
        lower, upper = np.clip(np.floor((np.minimum(start, end) - pad - lo) / dx).astype(int), 0, n), np.clip(np.ceil((np.maximum(start, end) + pad - lo) / dx).astype(int), 0, n)
        if np.any(lower >= upper):
            continue
        grid = np.indices(tuple(int(v) for v in (upper - lower))).reshape(3, -1).T + lower
        offset = lo + (grid + 0.5) * dx - start
        along = offset @ axis
        radius, inside, ids = np.linalg.norm(offset - np.outer(along, axis), axis=1), (along >= 0.0) & (along < pipe.dz), flat_index(grid, n)
        for hole in build.holes:
            if hole.pipe != pipe.name or hole.host not in names:
                continue
            host = names[hole.host] + 1
            cut = inside & (radius < hole.diameter_mm / 2.0) & (owner[ids] == host)
            owner[ids[cut]] = 0
        dominant = int(np.argmax(np.abs(axis)))
        step = int(np.sign(axis[dominant])) or 1
        layers, inner, rings = np.unique(grid[inside & (radius <= dx), dominant])[::step], part.inner_mm / 2.0, []
        for layer in layers:
            cells = np.flatnonzero(inside & (grid[:, dominant] == layer))
            order = np.argsort(radius[cells])
            chosen = order[radius[cells[order]] <= inner]
            rings.append(cells[chosen] if len(chosen) else cells[order[:1]])
        if not rings:
            continue
        bore = np.concatenate(rings)
        neighbours = grid[bore, None, :] + np.asarray(C)
        flat_n = neighbours.reshape(-1, 3)
        valid = np.all((flat_n >= 0) & (flat_n < np.asarray(n)), axis=1)
        sleeve = np.unique(flat_index(flat_n[valid], n)) if np.any(valid) else np.zeros(0, np.int64)
        wall = inside & ((radius < pipe.dx / 2.0) | np.isin(ids, sleeve))
        owner[ids[wall]] = pipe_i + 1
        owner[ids[bore]] = 0
        flow = source.flow_m3_h / Config.HOUR_S if blower else 0.0
        inlet[ids[rings[0]]] = flow / len(rings[0])
        if area > 0.0 and ul > 0.0:
            jet[ids[rings[0]]] = axis * ((flow * Config.JET_MM / area) / ul)
def raster(build, poses, lo, dx, n, ul, blower):
    owner = np.zeros(int(np.prod(n)), np.int32)
    inlet, jet = np.zeros(owner.shape, np.float32), np.zeros((owner.size, 3), np.float32)
    for i, box in enumerate(build.boxes):
        if box.dynamic or PARTS[box.part].shape == "tube":
            continue
        fill_box(owner, i + 1, box, poses[i], lo, dx, n)
    tube_cells(owner, inlet, jet, build, poses, lo, dx, n, ul, blower)
    for i, box in enumerate(build.boxes):
        if (not box.dynamic) or PARTS[box.part].shape == "tube":
            continue
        fill_box(owner, i + 1, box, poses[i], lo, dx, n)
    return owner, inlet, jet
def index_aabb(ids, lo, dx, n):
    if ids.size == 0:
        return None
    x, y, z = decode(ids, n)
    lo_c, hi_c = lo + np.array((x.min(), y.min(), z.min()), float) * dx, lo + np.array((x.max() + 1, y.max() + 1, z.max() + 1), float) * dx
    return lo_c, hi_c
def skin_of(lo, dx, n, indices):
    indices, empty_v, empty_f, empty_c = np.asarray(indices, np.int64), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.int64)
    if indices.size == 0:
        return empty_v, empty_f, empty_c
    x, y, z = decode(indices, n)
    origin_i = np.array((x.min(), y.min(), z.min()), np.int64)
    dims = np.array((x.max(), y.max(), z.max()), np.int64) - origin_i + 1
    grid = np.zeros((int(dims[2]), int(dims[1]), int(dims[0])), np.uint8)
    grid[z - origin_i[2], y - origin_i[1], x - origin_i[0]] = 1
    origin = lo + origin_i * dx
    chunks, cells = [], []
    nx_g, ny_g = int(dims[0]), int(dims[1])
    for axis in range(3):
        for sign in (1, -1):
            mask = np.zeros(grid.shape, dtype=bool)
            src, dst, edge = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            if sign > 0:
                src[axis], dst[axis], edge[axis] = slice(0, -1), slice(1, None), -1
            else:
                src[axis], dst[axis], edge[axis] = slice(1, None), slice(0, -1), 0
            mask[tuple(src)] = (grid[tuple(src)] > 0) & (grid[tuple(dst)] == 0)
            mask[tuple(edge)] = grid[tuple(edge)] > 0
            zz, yy, xx = np.nonzero(mask)
            if len(xx) == 0:
                continue
            base = np.stack((xx, yy, zz), 1).astype(np.float32)
            corners = base[:, None, :] + FACES[axis * 2 + (0 if sign > 0 else 1)]
            tri = corners[:, (0, 1, 2, 0, 2, 3), :]
            chunks.append(((origin + tri * dx) / Config.MM).reshape(-1, 3))
            wx, wy, wz = xx + origin_i[0], yy + origin_i[1], zz + origin_i[2]
            world = wx + int(n[0]) * (wy + int(n[1]) * wz)
            cells.append(np.repeat(world, 6))
    if not chunks:
        return empty_v, empty_f, empty_c
    verts = np.ascontiguousarray(np.vstack(chunks), np.float32)
    faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
    return verts, faces, np.concatenate(cells)
@wp.func
def feq_in(q: int, uin: wp.vec3, cx: wp.array(dtype=int), cy: wp.array(dtype=int),
           cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = wp.dot(wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])), uin)
    return w[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * wp.dot(uin, uin))
@wp.kernel
def k_step(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int), sfull: wp.array(dtype=float), spres: wp.array(dtype=float), tau0: float, cs: float, uin: wp.vec3, far: int, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3), cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int), uwall: wp.array(dtype=wp.vec3), live_rho: wp.array(dtype=float), T: wp.array(dtype=float), gas: wp.vec4, gravity: float, resistance: wp.array(dtype=wp.vec2), mat: wp.array(dtype=int), porosity: wp.array(dtype=float), inlet: wp.array(dtype=float), to_density: float, meter: wp.array(dtype=int), flux: wp.array(dtype=wp.vec3), oxygen: wp.array(dtype=float), adv: wp.array(dtype=wp.vec4), vent: wp.array(dtype=float), cp: float, jet: wp.array(dtype=wp.vec3), enthalpy: wp.array(dtype=float)):
    i = wp.tid()
    if solid[i] == 1:
        return
    nn = n[0] * n[1] * n[2]
    x = i % n[0]
    y = (i // n[0]) % n[1]
    z = i // (n[0] * n[1])
    fl = wp.vector(dtype=float, length=19)
    fe = wp.vector(dtype=float, length=19)
    rho = float(0.0)
    mom = wp.vec3(0.0, 0.0, 0.0)
    transfer = wp.vec4(0.0)
    for q in range(19):
        a = x - cx[q]
        b = y - cy[q]
        c = z - cz[q]
        v = float(0.0)
        if c < 0:
            v = f[opp[q] * nn + i]
        else:
            ax = wp.abs(uin[0])
            ay = wp.abs(uin[1])
            stride = int(0)
            strength = float(0.0)
            if far == 0 and a < 0 and uin[0] < 0.0 and ax >= ay:
                stride = 1
                strength = ax
            if far == 0 and a >= n[0] and uin[0] > 0.0 and ax >= ay and ax > strength:
                stride = -1
                strength = ax
            if far == 0 and b < 0 and uin[1] < 0.0 and ay > ax:
                stride = n[0]
                strength = ay
            if far == 0 and b >= n[1] and uin[1] > 0.0 and ay > ax and ay > strength:
                stride = -n[0]
                strength = ay
            if strength > 0.0:
                v = f[q * nn + i + stride]
            elif a < 0 or a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
                v = feq_in(q, uin, cx, cy, cz, w)
            else:
                j = a + n[0] * (b + n[1] * c)
                if solid[j] == 1:
                    uw = uwall[j]
                    v = f[opp[q] * nn + i] + 6.0 * w[q] * (
                        float(cx[q]) * uw[0] + float(cy[q]) * uw[1] + float(cz[q]) * uw[2])
                else:
                    v = f[q * nn + j]
        if T and q != 0 and c >= 0:
            net = v - f[opp[q] * nn + i]
            if a < 0 or a >= n[0] or b < 0 or b >= n[1] or c >= n[2]:
                transfer[2] += wp.max(net, 0.0)
                transfer[3] += wp.max(-net, 0.0)
            else:
                neighbour = a + n[0] * (b + n[1] * c)
                if solid[neighbour] == 0:
                    up = wp.where(net > 0.0, neighbour, i)
                    transfer[0] += net * enthalpy[up]
                    if oxygen:
                        transfer[1] += net * oxygen[up]
        fl[q] = v
        rho += v
        mom += wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])) * v
    if T:
        exchange = (sfull[i] + spres[i]) * (1.0 - rho)
        transfer[2] += wp.max(0.0, exchange)
        transfer[3] += wp.max(0.0, -exchange)
        loss = transfer[3] * enthalpy[i]
        transfer[0] -= loss
        vent[i] += loss
        adv[i] = transfer
    u = mom / rho
    usq = wp.dot(u, u)
    pxx = float(0.0)
    pyy = float(0.0)
    pzz = float(0.0)
    pxy = float(0.0)
    pxz = float(0.0)
    pyz = float(0.0)
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        cu = ea * u[0] + eb * u[1] + ec * u[2]
        fe[q] = w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
        d = fl[q] - fe[q]
        pxx += ea * ea * d
        pyy += eb * eb * d
        pzz += ec * ec * d
        pxy += ea * eb * d
        pxz += ea * ec * d
        pyz += eb * ec * d
    pn = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
    local_tau = tau0
    du = wp.vec3(0.0, 0.0, 0.0)
    if T:
        t = T[i]
        ratio = t / gas[1]
        local_tau = 0.5 + gas[3] * ratio * wp.sqrt(ratio) * (gas[1] + gas[2]) / (t + gas[2]) * t / gas[0]
        du[2] = gravity * (1.0 - gas[0] / t)
    if porosity[i] < 1.0:
        drag = resistance[mat[i]]
        visc = (local_tau - 0.5) / (tau0 - 0.5)
        vhalf = u + du * 0.5
        a_drag = 1.0 + 0.5 * drag[0] * visc
        mid = 2.0 * vhalf / (a_drag + wp.sqrt(a_drag * a_drag + 2.0 * drag[1] * wp.length(vhalf)))
        du = 2.0 * (mid - u)
    target = u + du
    tau = 0.5 * (local_tau + wp.sqrt(local_tau * local_tau + 18.0 * wp.sqrt(2.0) * cs * cs * pn / rho))
    om = 1.0 - 1.0 / tau
    sf = sfull[i]
    sp = spres[i]
    for q in range(19):
        ea = float(cx[q])
        eb = float(cy[q])
        ec = float(cz[q])
        f1 = 4.5 * w[q] * (
            (ea * ea - 1.0 / 3.0) * pxx + (eb * eb - 1.0 / 3.0) * pyy + (ec * ec - 1.0 / 3.0) * pzz
            + 2.0 * (ea * eb * pxy + ea * ec * pxz + eb * ec * pyz))
        v2 = fe[q] + om * f1
        if T or porosity[i] < 1.0:
            v2 = rho * feq_in(q, target, cx, cy, cz, w) + om * f1
        v2 += sf * (feq_in(q, uin, cx, cy, cz, w) - v2) + sp * (fe[q] / rho - fe[q])
        cu_jet = ea * jet[i][0] + eb * jet[i][1] + ec * jet[i][2]
        g[q * nn + i] = v2 + w[q] * inlet[i] * to_density * (1.0 + 3.0 * cu_jet)
    u += 0.5 * du
    if avg == 1:
        acc[i] = acc[i] + wp.vec4(rho, rho * u[0], rho * u[1], rho * u[2])
    uu[i] = u
    live_rho[i] = rho
    if meter and meter[i] >= 0:
        flux[meter[i]] += u
@wp.kernel
def k_refill(n: wp.vec3i, freed: wp.array(dtype=int), prev: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), f: wp.array(dtype=float), g: wp.array(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), wgt: wp.array(dtype=float)):
    t = wp.tid()
    i = freed[t]
    nx = n[0]
    ny = n[1]
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    acc = wp.vec3(0.0, 0.0, 0.0)
    m = int(0)
    if x > 0 and prev[i - 1] == 0:
        acc = acc + uu[i - 1]
        m = m + 1
    if x + 1 < nx and prev[i + 1] == 0:
        acc = acc + uu[i + 1]
        m = m + 1
    if y > 0 and prev[i - nx] == 0:
        acc = acc + uu[i - nx]
        m = m + 1
    if y + 1 < ny and prev[i + nx] == 0:
        acc = acc + uu[i + nx]
        m = m + 1
    stride = nx * ny
    if z > 0 and prev[i - stride] == 0:
        acc = acc + uu[i - stride]
        m = m + 1
    if z + 1 < n[2] and prev[i + stride] == 0:
        acc = acc + uu[i + stride]
        m = m + 1
    u = wp.vec3(0.0, 0.0, 0.0)
    if m > 0:
        u = acc / float(m)
    usq = wp.dot(u, u)
    nn = nx * ny * n[2]
    for q in range(19):
        cu = float(cx[q]) * u[0] + float(cy[q]) * u[1] + float(cz[q]) * u[2]
        fe = wgt[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
        f[q * nn + i] = fe
        g[q * nn + i] = fe
@wp.kernel
def properties(eps: wp.array(dtype=float), mat: wp.array(dtype=int), bins: wp.array(dtype=float), table: wp.array2d(dtype=wp.vec2), gas: wp.vec4, ambient: float, E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64), T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float), fire: int, oxygen: wp.array(dtype=wp.float64), O: wp.array(dtype=float), gas_bin: float, gas_temps: wp.array(dtype=float), enthalpy: wp.array(dtype=float)):
    i = wp.tid()
    p = eps[i]
    t = float(0.0)
    k = float(0.0)
    if p > 0.0:
        x = float(E[i]) / (gas_bin * p)
        j = wp.clamp(int(x), 0, gas_temps.shape[0] - 2)
        t = wp.lerp(gas_temps[j], gas_temps[j + 1], x - float(j))
        enthalpy[i] = float(E[i]) / p
        r = t / gas[2]
        k = gas[1] * r * wp.sqrt(r) * (gas[2] + gas[3]) / (t + gas[3])
        if fire:
            O[i] = float(oxygen[i]) / p
    if p < 1.0:
        m = mat[i]
        x = float(H[i]) / ((1.0 - p) * bins[m])
        j = wp.clamp(int(x), 0, table.shape[1] - 2)
        tk = wp.lerp(table[m, j], table[m, j + 1], x - float(j))
        Ts[i] = tk[0]
        Ks[i] = tk[1]
        if p == 0.0:
            t = tk[0]
            k = tk[1]
    else:
        Ts[i] = t
    T[i] = t
    K[i] = k
@wp.func
def face(k: float, l: float):
    return 2.0 * k * l / (k + l)
@wp.kernel
def transport(n: wp.vec3i, dx: float, dt: float, capacity: float, ambient: float, ul: float, u: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), eps: wp.array(dtype=float), T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float), E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64), adv: wp.array(dtype=wp.vec4), fluid: wp.vec4, nu: wp.vec3, bed: wp.array(dtype=wp.vec2), reaction: wp.array(dtype=wp.vec3), fire: int, chem: wp.vec3, inlet: wp.array(dtype=float), oxygen: wp.array(dtype=wp.float64), O: wp.array(dtype=float), totals: wp.array(dtype=wp.vec4), ledger: wp.array(dtype=wp.vec4d)):
    i = wp.tid()
    coords = wp.vec3i(i % n[0], (i // n[0]) % n[1], i // (n[0] * n[1]))
    stride = wp.vec3i(1, n[0], n[0] * n[1])
    p = eps[i]
    q = float(0.0)
    qs = float(0.0)
    flow = float(0.0)
    balance = wp.vec4(0.0)
    for f in range(6):
        a = f // 2
        s = 2 * (f % 2) - 1
        b = coords[a] + s
        if b >= 0 and b < n[a]:
            j = i + s * stride[a]
            r = eps[j]
            if p < 1.0 and r < 1.0:
                qs += (1.0 - wp.max(p, r)) * face(Ks[i], Ks[j]) * (Ts[j] - Ts[i]) / dx
            if p > 0.0 and r > 0.0:
                q += wp.min(p, r) * face(K[i], K[j]) * (T[j] - T[i]) / dx
                if fire:
                    flow += wp.min(p, r) * chem[2] * (O[j] - O[i]) / dx
            elif p > 0.0 or r > 0.0:
                exchange = wp.max(p, r) * face(K[i], K[j]) * (T[j] - T[i]) / dx
                if p == 0.0:
                    qs += exchange
                else:
                    q += exchange
        gas_delta = q * dt / dx + adv[i][0]
    solid_delta = qs * dt / dx
    if p > 0.0 and p < 1.0 and bed[mat[i]][0] > 0.0:
        diameter = bed[mat[i]][0]
        ratio = T[i] / fluid[2]
        mu = fluid[1] * ratio * wp.sqrt(ratio) * (fluid[2] + fluid[3]) / (T[i] + fluid[3])
        re = fluid[0] * ambient / T[i] * wp.length(u[i]) * ul * diameter / mu
        pr = mu * capacity / (K[i] * fluid[0])
        h = (nu[0] + nu[1] * wp.pow(re, nu[2]) * wp.pow(pr, 1.0 / 3.0)) * K[i] / diameter
        transfer = dt * h * (Ts[i] - T[i]) * 6.0 * (1.0 - p) / diameter
        gas_delta += transfer
        solid_delta -= transfer
    if fire and p > 0.0:
        balance[0] = adv[i][2] * chem[0]
        balance[1] = adv[i][3] * O[i]
        balance[3] = chem[0] * dt * inlet[i] / (dx * dx * dx)
        left = oxygen[i] + wp.float64(flow * dt / dx + adv[i][1] + balance[0] - balance[1] + balance[3])
        if p < 1.0 and reaction[mat[i]][2] > 0.0:
            params = reaction[mat[i]]
            rate = params[2] * wp.clamp((Ts[i] - params[0]) / (params[1] - params[0]), 0.0, 1.0)
            available = bed[mat[i]][1] * (1.0 - p) - totals[i][2]
            burned = float(left) * (1.0 - wp.exp(-rate * dt))
            balance[2] = wp.min(wp.max(available, 0.0), burned)
            solid_delta += balance[2] * chem[1]
        oxygen[i] = left - wp.float64(balance[2])
        if wp.dot(balance, balance) > 0.0:
            totals[i] = totals[i] + balance
            ledger[i] = ledger[i] + wp.vec4d(
                wp.float64(balance[0]), wp.float64(balance[1]),
                wp.float64(balance[2]), wp.float64(balance[3]))
    if p > 0.0:
        E[i] = E[i] + wp.float64(gas_delta)
    if p < 1.0:
        H[i] = H[i] + wp.float64(solid_delta)
def enthalpy_table(ambient):
    count, bins = Config.ENTHALPY_BINS, np.ones(len(MATERIALS))
    table = np.zeros((len(MATERIALS), count, 2))
    for mid, item in enumerate(MATERIALS):
        if mid == AIR:
            continue
        cp, k = item.cp_curve or ((ambient, item.cp),), item.k_curve or ((ambient, item.k),)
        end = max(cp[-1][0], k[-1][0]) if len(cp) + len(k) > 2 else ambient + count - 1
        temps = np.linspace(ambient, end, count)
        heat = np.interp(temps, *zip(*cp)) * item.density
        energy = np.r_[0, np.cumsum((heat[1:] + heat[:-1]) * np.diff(temps) * 0.5)]
        bins[mid] = energy[-1] / (count - 1)
        sampled = np.interp(np.linspace(0, energy[-1], count), energy, temps)
        table[mid, :, 0] = sampled + Config.KELVIN
        table[mid, :, 1] = np.interp(sampled, *zip(*k))
    return bins, table
def temperature_color(values, alpha):
    scale, *channels = np.array(Config.TEMP_PALETTE).T
    rgb = [np.interp(values, scale, channel) for channel in channels]
    tone = np.full(len(np.atleast_1d(values)), alpha, np.float32)
    return np.column_stack(rgb + [tone]).astype(np.float32)
def heat_index(celsius, solid, cap):
    score = np.where((~solid) & (celsius > Config.HEAT_MARK_C), celsius, -1.0)
    idx = np.flatnonzero(score >= 0.0)
    if idx.size > cap:
        idx = idx[np.argpartition(score[idx], -cap)[-cap:]]
    return idx
def centres_mm(idx, lo, dx, n):
    x, y, z = decode(idx, n)
    return np.stack((
        lo[0] + (x + 0.5) * dx,
        lo[1] + (y + 0.5) * dx,
        lo[2] + (z + 0.5) * dx), 1)
def store_temperature(celsius, solid):
    small, full = np.asarray(celsius, np.float32).astype(np.float16).astype(np.float32), heat_index(np.asarray(celsius, np.float32).ravel(), np.asarray(solid, bool).ravel(), Config.HEAT_CAP)
    packed = heat_index(small.ravel(), np.asarray(solid, bool).ravel(), Config.HEAT_CAP)
    same = full.shape == packed.shape and np.array_equal(np.sort(full), np.sort(packed))
    if same:
        return np.asarray(celsius, np.float32).astype(np.float16), np.float16
    return np.asarray(celsius, np.float32), np.float32
class Lattice:
    def __init__(self, build, cell_mm, wind, heat, blower, fire, gravity, shell):
        self.fire, self.gravity, self.blower, self.wind = fire, gravity, blower, wind
        self.thermal, self.primed, self.built = None, False, False
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError(Config.WARP_DEVICE)
        self.device = wp.get_device(Config.WARP_DEVICE)
        if not wp.is_device_available(self.device):
            raise RuntimeError(Config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build, self.boxes, self.wind_keys = build, build.boxes, build.wind if wind else ()
        self.swings = bool(self.wind_keys) and swings(self.wind_keys)
        if self.wind_keys:
            self.scale_ms = max(key.speed for key in self.wind_keys)
        else:
            self.scale_ms = Config.REFERENCE_MS
        self._domain(cell_mm)
        self._clock()
        if len(shell) == 0:
            self.scan_mask = np.zeros(0, np.uint8)
        else:
            self.scan_mask = voxel_shell(shell[0], shell[1], self.lo_mm, self.dx_mm, self.n)
        self.raster_s, self.launch_s, self.heat_s = 0.0, 0.0, 0.0
        self.copy_s, self.launched_at, self.done = 0.0, time.perf_counter(), wp.Event()
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid, self.owner, self.mat, mats = wp.zeros(self.cells, dtype=int), wp.zeros(self.cells, dtype=int), wp.zeros(self.cells, dtype=int), [PARTS[box.part].material for box in self.boxes]
        voids = [
            MATERIALS[PARTS[box.part].material].voidage if PARTS[box.part].shape == "porous" else 0.0
            for box in self.boxes]
        if self.scan_mask.size:
            mats.append(SURROUNDINGS)
            voids.append(0.0)
        self.ids, self.entry, self.live_rho = np.array([AIR] + mats, np.int32), np.array([1.0] + voids, np.float32), wp.ones(self.cells, dtype=float)
        self.uwall, self.acc, self.uu = wp.zeros(self.cells, dtype=wp.vec3), wp.zeros(self.cells, dtype=wp.vec4), wp.zeros(self.cells, dtype=wp.vec3)
        self.porosity, self.inlet, self.jet = wp.zeros(self.cells, dtype=float), wp.zeros(self.cells, dtype=float), wp.zeros(self.cells, dtype=wp.vec3)
        self.enthalpy, self.resistance = wp.zeros(self.cells, dtype=float), wp.array(self._drag(), dtype=wp.vec2)
        self._sponges(self.uin)
        self.pose = [rest_pose(box) for box in self.boxes]
        self.old_pose = ()
        self.dynamic = [i for i, box in enumerate(self.boxes) if box.dynamic]
        self.vox_key, self.vlin, self.omg = (), np.zeros((len(self.boxes), 3), np.float32), np.zeros((len(self.boxes), 3), np.float32)
        self.owner_np, self.eps, self.cells_of = np.zeros(self.cells, np.int32), np.ones(self.cells, np.float32), [np.zeros(0, np.int64) for _ in self.boxes]
        self.solid_count, self.steps = 0, 0
        self.set_geometry({})
        cu, speed = np.asarray(C, float) @ np.asarray(self.uin, float), float(np.dot(self.uin, self.uin))
        feq = np.asarray(W, float) * (1 + Config.FEQ1 * cu + Config.FEQ2 * cu ** 2 - Config.FEQ3 * speed)
        field = np.repeat(feq.astype(np.float32), self.cells).reshape(len(C), self.cells)
        field[:, self.solid.numpy() == 1] = 0
        self.f, self.g, self.primed, gas = wp.array(field.ravel(), dtype=float), wp.array(field.ravel(), dtype=float), True, MATERIALS[AIR]
        self.gas = wp.vec4(
            Config.AMBIENT_C + Config.KELVIN, gas.t0_k, gas.s_mu,
            3 * gas.mu0 * self.dt / (gas.density * self.dx ** 2))
        self.temperature, self.matrix_c = np.full(self.cells, Config.AMBIENT_C, np.float32), np.full(self.cells, Config.AMBIENT_C, np.float32)
        if heat:
            self.thermal = Heat(self)
    def _drag(self):
        drag = np.zeros((len(MATERIALS), 2))
        for mid, item in enumerate(MATERIALS):
            if item.drag != "ergun":
                continue
            ratio = (1 - item.voidage) / item.diameter
            drag[mid, 0] = Config.ERGUN_A * Config.NU_AIR * ratio ** 2 * self.dt / item.voidage ** 3
            drag[mid, 1] = Config.ERGUN_B * ratio * self.dx / item.voidage ** 3
        return drag
    def _domain(self, cell_mm):
        static = [box for box in self.boxes if not box.dynamic]
        centres, radii = [], []
        for box in static:
            centre, half = np.array(centre_of(box, rest_pose(box)), float), np.array((box.dx, box.dy, box.dz), float) / 2.0
            radii.append(np.abs(axes_of(box.rotation)).T @ half)
            centres.append(centre)
        centres, radii = np.stack(centres, 0), np.stack(radii, 0)
        self.blo, self.bhi, dx = (centres - radii).min(0), (centres + radii).max(0), float(cell_mm)
        margin, sponge = dict(Config.MARGIN_MM), Config.SPONGE_MM
        if not self.wind:
            margin, sponge, top = dict(Config.CALM_MARGIN_MM), Config.CALM_SPONGE_MM, max(box.z + box.dz for box in self.boxes)
            margin["top"] = max(margin["top"], top - self.bhi[2] + dx)
        if self.swings:
            left, right = np.array([margin["down"], margin["down"], 0.0]), np.array([margin["down"], margin["down"], margin["top"]], float)
        else:
            direction = np.array(Config.WIND_DIRECTION, float)
            left, right = np.where(direction < 0, margin["down"], np.where(direction > 0, margin["up"], margin["side"])), np.where(direction > 0, margin["down"], np.where(direction < 0, margin["up"], margin["side"]))
            right = np.array(right, float)
            right[2] = margin["top"]
        lo = np.floor((self.blo - left - sponge - Config.GRID_PAD_MM) / dx) * dx
        lo[2] = Config.GROUND_Z_MM
        n, self.lo_mm, self.dx_mm = np.ceil((self.bhi + right + sponge + Config.GRID_PAD_MM - lo) / dx).astype(int), lo.astype(float), dx
        self.dx, self.n, self.cells = dx / Config.MM, n, int(n.prod())
    def _clock(self):
        self.dt = Config.U_LB * self.dx / self.scale_ms
        self.ul, self.tau0 = self.dx / self.dt, 0.5 + 3 * Config.NU_AIR * self.dt / self.dx ** 2
        if self.wind_keys:
            self.uin = wind_velocity(self.wind_keys, 0.0) / self.ul
        else:
            speed = Config.WIND_MS / self.ul if self.wind else 0.0
            self.uin = np.array(Config.WIND_DIRECTION, float) * speed
    def _ramp(self, distance, thick):
        return Config.SPONGE_MAX * np.clip(1 - distance / thick, 0, 1) ** 2
    def _sponges(self, uin):
        nx, ny, nz = (int(v) for v in self.n)
        z, y, x = np.meshgrid(*[np.arange(k, dtype=float) for k in (nz, ny, nx)], indexing="ij")
        thick = (Config.SPONGE_MM if self.wind else Config.CALM_SPONGE_MM) / self.dx_mm
        dist = [x, nx - 1 - x, y, ny - 1 - y, nz - 1 - z]
        if not self.wind:
            pressure, full = self._ramp(np.minimum.reduce(dist), thick), np.zeros(self.cells, np.float32)
        elif self.swings:
            edge = self._ramp(np.minimum.reduce(dist), thick)
            pressure, full = edge, edge
        else:
            ux, uy = float(uin[0]), float(uin[1])
            ax, ay = abs(ux), abs(uy)
            leaves = (
                ux < 0.0 and ax >= ay, ux > 0.0 and ax >= ay,
                uy < 0.0 and ay > ax, uy > 0.0 and ay > ax)
            outflow = [dist[i] for i, flag in enumerate(leaves) if flag]
            inflow = [dist[i] for i, flag in enumerate(leaves) if not flag]
            inflow.append(dist[4])
            pressure, full = self._ramp(np.maximum.reduce(outflow), thick), self._ramp(np.minimum.reduce(inflow), thick)
        self.spres, self.sfull = wp.array(np.ascontiguousarray(pressure, np.float32).ravel(), dtype=float), wp.array(np.ascontiguousarray(full, np.float32).ravel(), dtype=float)
    def _walls(self):
        linear, angular = np.zeros((len(self.pose), 3), np.float32), np.zeros((len(self.pose), 3), np.float32)
        if self.old_pose:
            dt = 1.0 / Config.LIVE_FPS
            for index in self.dynamic:
                old, new = self.old_pose[index], self.pose[index]
                linear[index] = (np.asarray(new[:3]) - np.asarray(old[:3])) / dt / Config.MM
                angular[index] = omega(old[3:], new[3:], dt)
        self.old_pose = tuple(self.pose)
        self.vlin, self.omg = linear, angular
    def _push_uwall(self):
        uw = np.zeros((self.cells, 3), np.float32)
        for index in self.dynamic:
            if self.entry[index + 1] != 0.0:
                continue
            ids = np.flatnonzero(self.owner_np == index + 1)
            if ids.size == 0:
                continue
            if float(np.max(np.abs(self.vlin[index]))) <= Config.WALL_EPS and float(np.max(np.abs(self.omg[index]))) <= Config.WALL_EPS:
                continue
            x, y, z = decode(ids, self.n)
            pts = np.stack((
                self.lo_mm[0] + (x + 0.5) * self.dx_mm,
                self.lo_mm[1] + (y + 0.5) * self.dx_mm,
                self.lo_mm[2] + (z + 0.5) * self.dx_mm), 1) / Config.MM
            centre = np.array(centre_of(self.boxes[index], self.pose[index]), float) / Config.MM
            uw[ids] = (self.vlin[index] + np.cross(self.omg[index], pts - centre)) / self.ul
        self.uwall.assign(uw)
    def set_geometry(self, positions):
        for index, box in enumerate(self.boxes):
            if box.name in positions:
                self.pose[index] = positions[box.name]
        self._walls()
        key = pose_key(self.pose[index] for index in self.dynamic)
        if self.built and key == self.vox_key:
            self.vlin[:] = 0.0
            self.omg[:] = 0.0
            self.uwall.zero_()
            return
        mark = time.perf_counter()
        owner, inlet, jet = raster(
            self.build, self.pose, self.lo_mm, self.dx_mm, self.n, self.ul, self.blower)
        self.raster_s = time.perf_counter() - mark
        if self.scan_mask.size == owner.size:
            owner[(owner == 0) & (self.scan_mask > 0)] = len(self.boxes) + 1
        self.owner_np = owner
        self.owner.assign(owner)
        self.mat.assign(self.ids[owner])
        self.inlet.assign(inlet)
        self.jet.assign(jet)
        self._seal()
        self._push_uwall()
        self.cells_of = [np.flatnonzero(owner == i + 1) for i in range(len(self.boxes))]
        self.built, self.vox_key = True, key
    def _seal(self):
        self.eps = self.entry[self.owner_np]
        self.porosity.assign(self.eps)
        new = np.asarray(self.eps == 0.0, dtype=np.int32)
        self.solid.assign(new)
        self.solid_count = int(new.sum())
        if self.primed:
            self._refill(new)
            if self.thermal:
                self.thermal.remap()
        else:
            self.solid_prev = new.copy()
    def _refill(self, new):
        prev = self.solid_prev
        freed, self.solid_prev = np.flatnonzero((prev == 1) & (new == 0)), new.copy()
        if len(freed) == 0:
            return
        wp.launch(k_refill, len(freed), [
            wp.vec3i(*self.n), wp.array(freed, dtype=int), wp.array(prev, dtype=int),
            self.uu, self.f, self.g, self.cx, self.cy, self.cz, self.w])
    def sync_wind(self):
        if not self.wind_keys:
            return
        uin = wind_velocity(self.wind_keys, self.steps * self.dt) / self.ul
        if not np.allclose(uin, self.uin):
            self.uin = uin
            if not self.swings:
                self._sponges(uin)
    def advance(self, steps):
        self.sync_wind()
        if float(np.max(np.abs(self.vlin))) <= Config.WALL_EPS and float(np.max(np.abs(self.omg))) <= Config.WALL_EPS:
            self.uwall.zero_()
        node = wp.vec3i(*[int(v) for v in self.n])
        heat, started, heat_s = self.thermal, time.perf_counter(), 0.0
        for _ in range(steps):
            wp.launch(k_step, self.cells, [
                node, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, Config.CS,
                wp.vec3(*self.uin), int(self.swings), 0,
                self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp, self.uwall,
                self.live_rho, heat.T if heat else None, self.gas,
                (Config.GRAVITY_MS2 if self.gravity else 0.0) * self.dt / self.ul,
                self.resistance, self.mat, self.porosity, self.inlet, self.dt / self.dx ** 3,
                None, None, heat.O if self.fire else None, heat.adv if heat else None,
                heat.outlet if heat else None, heat.gas[0] if heat else 0.0, self.jet, self.enthalpy])
            if heat:
                mark = time.perf_counter()
                heat.step()
                heat_s += time.perf_counter() - mark
            self.f, self.g, self.steps = self.g, self.f, self.steps + 1
        self.heat_s, self.launch_s, self.launched_at = heat_s, time.perf_counter() - started - heat_s, time.perf_counter()
        wp.record_event(self.done)
    def fields(self):
        mark = time.perf_counter()
        nx, ny, nz = (int(v) for v in self.n)
        solid, velocity, rho = self.solid.numpy().reshape(nz, ny, nx).astype(bool), self.uu.numpy().reshape(nz, ny, nx, 3), self.live_rho.numpy().reshape(nz, ny, nx)
        if self.thermal:
            kelvin = np.float32(Config.KELVIN)
            self.temperature, self.matrix_c = self.thermal.T.numpy().reshape(solid.shape) - kelvin, self.thermal.Ts.numpy().reshape(solid.shape) - kelvin
            if not np.isfinite(self.temperature).all() or not np.isfinite(self.matrix_c).all():
                raise FloatingPointError("Nonfinite temperature")
        self.copy_s = time.perf_counter() - mark
        return velocity, solid, rho
    def region_view(self, entry):
        coords = [self.lo_mm[k] + (np.arange(self.n[k]) + 0.5) * self.dx_mm for k in range(3)]
        idx = [
            np.flatnonzero((axis > low) & (axis < low + length))
            for axis, low, length in zip(
                coords, (entry.x, entry.y, entry.z), (entry.dx, entry.dy, entry.dz))]
        return np.ix_(*idx[::-1])
    def measure(self, velocity, solid):
        result, limit = {}, Config.DEAD * Config.REFERENCE_MS
        for region in self.build.regions:
            sl = self.region_view(region)
            sample = velocity[sl][~solid[sl]] * self.ul
            if len(sample) == 0:
                continue
            speed = np.linalg.norm(sample, axis=1)
            result[region.name] = {"still": float((speed < limit).mean()), "speed": float(speed.mean())}
            if self.thermal:
                block = self.eps.reshape(solid.shape)[sl] < 1.0
                if np.any(block):
                    result[region.name]["T"] = float(self.matrix_c[sl][block].mean())
        return result
class Heat:
    def __init__(self, engine):
        gas, self.e, self.t0 = MATERIALS[AIR], engine, Config.AMBIENT_C + Config.KELVIN
        self.rho = gas.pressure / (gas.r * self.t0)
        self.gas, curve = wp.vec4(self.rho * gas.cp, gas.k0, gas.t0_k, gas.s_k), gas.cp_curve or ((Config.AMBIENT_C, gas.cp),)
        temps_c = np.linspace(
            Config.AMBIENT_C, max(curve[-1][0], Config.AMBIENT_C + 1), Config.ENTHALPY_BINS)
        cpv = np.interp(temps_c, *zip(*curve)) * self.rho
        vol = np.r_[0, np.cumsum((cpv[1:] + cpv[:-1]) * np.diff(temps_c) * 0.5)]
        self.gas_bin = float(vol[-1] / (Config.ENTHALPY_BINS - 1))
        self.gas_kelvin = np.interp(
            np.linspace(0, vol[-1], Config.ENTHALPY_BINS), vol, temps_c) + Config.KELVIN
        self.gas_temps = wp.array(self.gas_kelvin.astype(np.float32), dtype=float)
        self.bins_np, self.table_np = enthalpy_table(Config.AMBIENT_C)
        self.bins, self.table, self.owner = wp.array(self.bins_np, dtype=float), wp.array(self.table_np, dtype=wp.vec2), engine.owner.numpy()
        energy, gas_energy, porosity = np.zeros(engine.cells), np.zeros(engine.cells), engine.porosity.numpy()
        for idx, box in enumerate(engine.boxes, 1):
            cells = np.flatnonzero(self.owner == idx)
            for zone in box.zones:
                pos = (np.array(np.unravel_index(cells, engine.n[::-1])).T[:, ::-1] + 0.5)
                pos, low, span = pos * engine.dx_mm + engine.lo_mm, np.array((zone.x, zone.y, zone.z), float), np.array((zone.dx, zone.dy, zone.dz), float)
                mask = cells[np.all((pos >= low) & (pos < low + span), axis=1)]
                self._store(energy, mask, zone.initial_c, PARTS[box.part].material)
                gas_energy[mask] = porosity[mask] * self._gas_joules(zone.initial_c)
        self.E, self.H, self.T = wp.array(gas_energy, dtype=wp.float64), wp.array(energy * (1.0 - porosity), dtype=wp.float64), wp.zeros(engine.cells, dtype=float)
        self.K, self.Ts, self.Ks = wp.zeros(engine.cells, dtype=float), wp.zeros(engine.cells, dtype=float), wp.zeros(engine.cells, dtype=float)
        self.outlet, self.adv, self.fluid = wp.zeros(engine.cells, dtype=float), wp.zeros(engine.cells, dtype=wp.vec4), wp.vec4(self.rho, gas.mu0, gas.t0_k, gas.s_mu)
        self.chem, self.nu, bed, reaction = wp.vec3(self.rho * gas.oxygen, gas.j_kg_o2, gas.diffusivity), wp.vec3(*Config.BED_NU), np.zeros((len(MATERIALS), 2)), np.zeros((len(MATERIALS), 3))
        for mid, item in enumerate(MATERIALS):
            if item.diameter > 0.0:
                bed[mid] = item.diameter, item.density * item.lhv / self.chem[1]
            if item.rate > 0:
                reaction[mid] = item.ignition_c + Config.KELVIN, item.hot_c + Config.KELVIN, item.rate
        self.bed, self.reaction, oxygen = wp.array(bed, dtype=wp.vec2), wp.array(reaction, dtype=wp.vec3), porosity * self.chem[0] if engine.fire else np.empty(0)
        self.oxygen, self.O, self.totals, self.ledger = wp.array(oxygen, dtype=wp.float64), wp.zeros(len(oxygen), dtype=float), wp.zeros(len(oxygen), dtype=wp.vec4), wp.zeros(engine.cells if engine.fire else 1, dtype=wp.vec4d)
        self.initial_O = float(oxygen.sum()) * engine.dx ** 3 if engine.fire else 0.0
        self.remapped_O, self.last_burn, self.last_t, self.power = 0.0, 0.0, 0.0, 0.0
        self.properties()
    def _store(self, energy, cells, celsius, mid):
        temperatures, value = self.table_np[mid, :, 0], celsius + Config.KELVIN
        j = np.clip(np.searchsorted(temperatures, value) - 1, 0, len(temperatures) - 2)
        span = temperatures[j + 1] - temperatures[j]
        frac = (value - temperatures[j]) / span
        energy[cells] = self.bins_np[mid] * (j + frac)
    def _gas_joules(self, celsius):
        value, temps = celsius + Config.KELVIN, self.gas_kelvin
        j = int(np.clip(np.searchsorted(temps, value) - 1, 0, len(temps) - 2))
        span = temps[j + 1] - temps[j]
        frac = 0.0 if span == 0 else (value - temps[j]) / span
        return self.gas_bin * (j + frac)
    def properties(self):
        engine = self.e
        wp.launch(properties, engine.cells, [
            engine.porosity, engine.mat, self.bins, self.table, self.gas, self.t0, self.E, self.H,
            self.T, self.K, self.Ts, self.Ks, int(engine.fire), self.oxygen, self.O,
            self.gas_bin, self.gas_temps, engine.enthalpy])
    def step(self):
        engine = self.e
        wp.launch(transport, engine.cells, [
            wp.vec3i(*[int(v) for v in engine.n]), engine.dx, engine.dt, self.gas[0], self.t0, engine.ul,
            engine.uu, engine.mat, engine.porosity, self.T, self.K, self.Ts, self.Ks, self.E, self.H,
            self.adv, self.fluid, self.nu, self.bed, self.reaction, int(engine.fire), self.chem,
            engine.inlet, self.oxygen, self.O, self.totals, self.ledger])
        self.properties()
    def remap(self):
        engine = self.e
        owner, energy, gas = engine.owner.numpy(), self.H.numpy(), self.E.numpy()
        moved, new = owner != self.owner, energy.copy()
        new[moved] = 0.0
        for idx in np.unique(owner[moved]):
            if idx:
                old = energy[self.owner == idx]
                new[owner == idx] = old.mean() if len(old) else 0.0
        gas[moved] = 0.0
        self.owner = owner
        self.H.assign(new)
        self.E.assign(gas)
        if engine.fire:
            oxygen, fresh = self.oxygen.numpy(), engine.porosity.numpy()[moved] * self.chem[0]
            self.remapped_O += (fresh - oxygen[moved]).sum() * engine.dx ** 3
            oxygen[moved] = fresh
            self.oxygen.assign(oxygen)
        self.properties()
    def report(self):
        engine, vol = self.e, self.e.dx ** 3
        air, vent, used, blower = self.ledger.numpy().sum(axis=0) * vol
        delta = self.oxygen.numpy().sum() * vol - self.initial_O
        err, burn, t = air + blower - vent - used + self.remapped_O - delta, used * self.chem[1], engine.steps * engine.dt
        if t > self.last_t:
            self.power = (burn - self.last_burn) / (t - self.last_t)
            self.last_t, self.last_burn = t, burn
        return {"Q_W": self.power, "O2_burn_kg": used, "O2_error_kg": err}
def rgba_material(name, rgba):
    material, material.diffuse_color, material.use_nodes = bpy.data.materials.new(name), rgba, True
    material.surface_render_method, bsdf = "BLENDED", material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgba[:3], 1.0)
    bsdf.inputs["Alpha"].default_value = rgba[3]
    return material
def skin_material():
    material, material.use_nodes, material.surface_render_method = bpy.data.materials.new("skin"), True, "BLENDED"
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf, color, color.layer_name = nodes["Principled BSDF"], nodes.new("ShaderNodeVertexColor"), "Col"
    links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(color.outputs["Alpha"], bsdf.inputs["Alpha"])
    return material
def grey_colors(indices):
    rgba = np.ones((len(indices), 4), np.float32)
    rgba[:, :3], rgba[:, 3] = Config.SCAN_RGBA[0], 0.08
    return rgba
def fog_material():
    material, material.use_nodes = bpy.data.materials.new("fog"), True
    nt = material.node_tree
    nt.nodes.clear()
    vol, out = nt.nodes.new("ShaderNodeVolumePrincipled"), nt.nodes.new("ShaderNodeOutputMaterial")
    vol.inputs["Density"].default_value, vol.inputs["Density Attribute"].default_value = 20.0, "density"
    vol.inputs["Temperature Attribute"].default_value, vol.inputs["Blackbody Intensity"].default_value = "temperature", 8.0
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return material
def view_window():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
    return window, area, region
def view3d():
    window, area, region = view_window()
    return bpy.context.temp_override(window=window, area=area, region=region)
def dismiss_splash():
    prefs, prefs.view.show_splash, prefs.is_dirty = bpy.context.preferences, False, False
    for window in list(bpy.context.window_manager.windows):
        screen = window.screen
        areas = [area.type for area in screen.areas] if screen else []
        if "VIEW_3D" not in areas and len(bpy.context.window_manager.windows) > 1:
            with bpy.context.temp_override(window=window):
                bpy.ops.wm.window_close()
def world(scene):
    scene.render.engine, sky = "BLENDER_EEVEE", scene.world or bpy.data.worlds.new("World")
    scene.world, sky.use_nodes = sky, True
    nodes, links = sky.node_tree.nodes, sky.node_tree.links
    nodes.clear()
    tex, tex.sky_type, tex.sun_elevation, tex.sun_rotation = nodes.new("ShaderNodeTexSky"), "MULTIPLE_SCATTERING", math.radians(Config.SUN_ELEVATION_DEG), math.radians(Config.SUN_ROTATION_DEG)
    back, out = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeOutputWorld")
    back.inputs["Strength"].default_value = Config.SUN_STRENGTH
    links.new(tex.outputs["Color"], back.inputs["Color"])
    links.new(back.outputs["Background"], out.inputs["Surface"])
def cube_mesh(dx, dy, dz):
    hx, hy, hz = dx / (2.0 * Config.MM), dy / (2.0 * Config.MM), dz / (2.0 * Config.MM)
    verts = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz), (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return verts, faces
def cylinder_mesh(radius_mm, length_mm, segments):
    radius, height = radius_mm / (2.0 * Config.MM), length_mm / (2.0 * Config.MM)
    ring = [(math.cos(math.tau * i / segments) * radius, math.sin(math.tau * i / segments) * radius) for i in range(segments)]
    verts = [(x, y, -height) for x, y in ring] + [(x, y, height) for x, y in ring]
    faces = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i) for i in range(segments)]
    faces.append(tuple(range(segments)))
    faces.append(tuple(range(2 * segments - 1, segments - 1, -1)))
    return verts, faces
class View:
    def __init__(self):
        self.skins, self.tokens, self.corners = {}, {}, {}
        self.focus, self.span, self.lo = (0.0, 0.0, 0.0), 2.0, np.zeros(3)
        self.dx, self.n, self.skin_mat = 1.0, np.ones(3, int), None
        self.gate, self.slices, self.flow, self.arrows, self.scan_mask = (0.0, 0.0), [], [], [], np.zeros(0, np.uint8)
        self.fog_ready, self.fog_pts, self.fog_temps = False, [], []
    def clear(self):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    def prepare(self, build, scan, pose):
        scene, scene.unit_settings.system, scene.unit_settings.length_unit = bpy.context.scene, "METRIC", "MILLIMETERS"
        self.clear()
        self.skin_mat = skin_material()
        rgba_material("grey", Config.SCAN_RGBA)
        static = [box for box in build.boxes if not box.dynamic]
        self._frame(static)
        self._ground(static, scan)
        if scan:
            self.scan(build, pose)
    def _frame(self, boxes):
        los, his = [], []
        for box in boxes:
            lo, hi = aabb_of(box, rest_pose(box))
            los.append(lo)
            his.append(hi)
        lo, hi = np.min(los, 0), np.max(his, 0)
        self.focus, self.span = tuple((lo + hi) / (2.0 * Config.MM)), float(np.max(hi - lo) / Config.MM) * Config.VIEW_SPAN
    def _ground(self, static, hidden):
        pad, thick = Config.GROUND_MARGIN_MM, Config.GROUND_THICK_MM
        x0 = min(box.x for box in static) - pad
        x1 = max(box.x + box.dx for box in static) + pad
        y0 = min(box.y for box in static) - pad
        y1 = max(box.y + box.dy for box in static) + pad
        with view3d():
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=((x0 + x1) / (2 * Config.MM), (y0 + y1) / (2 * Config.MM),
                          (Config.GROUND_Z_MM - thick / 2) / Config.MM))
            ground = bpy.context.active_object
        ground.name, ground.dimensions = "ground", ((x1 - x0) / Config.MM, (y1 - y0) / Config.MM, thick / Config.MM)
        ground.data.materials.append(bpy.data.materials["grey"])
        bpy.context.view_layer.update()
        if hidden:
            ground.hide_set(True)
    def scan(self, build, pose):
        path = os.path.expandvars(Config.SCAN_OBJ)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z", validate_meshes=False)
        objs = list(bpy.context.selected_objects)
        with view3d():
            bpy.context.view_layer.objects.active = objs[0]
            if len(objs) > 1:
                bpy.ops.object.join()
        obj, obj.name = bpy.context.view_layer.objects.active, "scan"
        obj.data.materials.clear()
        obj.data.materials.append(bpy.data.materials["grey"])
        boxes = anchor_boxes(build)
        lo, hi, centre = anchor_span(boxes)
        obj.matrix_world, self.focus, self.span, coords = place_scan(pose[0], pose[1], pose[2], centre), tuple(centre / Config.MM), float(np.max(hi - lo) / Config.MM) * Config.VIEW_SPAN, np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get("co", coords)
        co, mat = coords.reshape(-1, 3), np.array(obj.matrix_world, float)
        world = (co @ mat[:3, :3].T + mat[:3, 3]) * Config.MM
        offset, lo, hi = score_scan(world, boxes)
        loops, step = [], max(len(obj.data.polygons) // 60000, 1)
        for index in range(0, len(obj.data.polygons), step):
            verts = obj.data.polygons[index].vertices
            loops.append((int(verts[0]), int(verts[1]), int(verts[2])))
        yaw = edge_yaw(world, loops, lo, hi)
        self.gate, mesh = (yaw, offset), obj.data
        mesh.calc_loop_triangles()
        flat = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", flat)
        self.scan_world, self.scan_tris = world, flat.reshape(-1, 3)
        obj.hide_set(True)
    def look(self, view):
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != "VIEW_3D":
                    continue
                space, space.overlay.show_overlays, space.show_gizmo = area.spaces.active, False, False
                space.shading.type, space.shading.color_type, space.shading.show_backface_culling = "MATERIAL", "MATERIAL", False
                space.region_3d.view_perspective, space.region_3d.view_location, space.region_3d.view_rotation, space.region_3d.view_distance = "PERSP", view[:3], view[3:7], view[7]
        scene, scene.view_settings.view_transform, scene.view_settings.look = bpy.context.scene, "AgX", "None"
    def bind(self):
        bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_VIEW")
    def sync(self, boxes, cells_of, lo, dx, n, colors):
        self.lo, self.dx, self.n = lo, dx, n
        for i, box in enumerate(boxes):
            token = cells_of[i].tobytes()
            if self.tokens.get(box.name) != token:
                self._rebuild(box.name, cells_of[i], colors)
                self.tokens[box.name] = token
            elif box.name in self.corners and self.corners[box.name].size:
                self._recolor(self.skins[box.name], colors(self.corners[box.name]))
    def _rebuild(self, name, indices, colors):
        verts, faces, corners = skin_of(self.lo, self.dx, self.n, indices)
        self.corners[name] = corners
        mesh = bpy.data.meshes.new(name + ".mesh")
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        mesh.update()
        if corners.size:
            attr, rgba = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER"), colors(corners)
            attr.data.foreach_set("color", np.ascontiguousarray(rgba, np.float32).reshape(-1))
        mesh.materials.append(self.skin_mat)
        if name in self.skins:
            old = self.skins[name].data
            self.skins[name].data = mesh
            bpy.data.meshes.remove(old)
        else:
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.scene.collection.objects.link(obj)
            self.skins[name] = obj
    def _recolor(self, obj, rgba):
        attr = obj.data.color_attributes["Col"]
        attr.data.foreach_set("color", np.ascontiguousarray(rgba, np.float32).reshape(-1))
        obj.data.update()
    def markers(self, velocity_m, solid, celsius, matrix, lo, dx, n, draw_flow):
        self._fog(velocity_m, np.maximum(celsius, matrix), solid, lo, dx, n)
        self._scan_skin(lo, dx, n)
        self.flow, self.arrows = [], []
        if draw_flow:
            self._flow(velocity_m, solid, lo, dx)
        flat_c, flat_solid = np.asarray(celsius, np.float32).ravel(), np.asarray(solid, bool).ravel()
        idx = heat_index(flat_c, flat_solid, Config.HEAT_CAP)
        if idx.size == 0:
            return np.zeros((0, 3), np.float32)
        return centres_mm(idx, lo, dx, n)
    def _fog_build(self, lo, dx, n, res):
        count, pc = res ** 3, bpy.data.pointclouds.new("fogpts")
        pc.resize(count)
        holder = bpy.data.objects.new("fogpts", pc)
        bpy.context.scene.collection.objects.link(holder)
        holder.hide_set(True)
        ii = np.arange(count, dtype=np.int32)
        gx, gy, gz, span = (ii % res).astype(np.float32), ((ii // res) % res).astype(np.float32), (ii // (res * res)).astype(np.float32), self.fog_hi - self.fog_lo
        pts = np.stack((self.fog_lo[0] + (gx + 0.5) / res * span[0], self.fog_lo[1] + (gy + 0.5) / res * span[1], self.fog_lo[2] + (gz + 0.5) / res * span[2]), 1)
        pc.attributes["position"].data.foreach_set("vector", np.ravel(pts / Config.MM))
        self.fog_density, self.fog_temp = pc.attributes.new("density", "FLOAT", "POINT"), pc.attributes.new("temperature", "FLOAT", "POINT")
        self.fog_pc = pc
        fog = bpy.data.objects.new("fog", bpy.data.volumes.new("fog"))
        bpy.context.scene.collection.objects.link(fog)
        tree = bpy.data.node_groups.new("fog", "GeometryNodeTree")
        tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        nodes, links = tree.nodes, tree.links
        gin, gout, topo = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput"), nodes.new("GeometryNodeCubeGridTopology")
        topo.inputs["Bounds Min"].default_value = tuple((self.fog_lo / Config.MM).tolist())
        topo.inputs["Bounds Max"].default_value = tuple((self.fog_hi / Config.MM).tolist())
        topo.inputs["Resolution X"].default_value, topo.inputs["Resolution Y"].default_value, topo.inputs["Resolution Z"].default_value = res, res, res
        voxelize, voxelize.data_type = nodes.new("GeometryNodeGridVoxelize"), "BOOLEAN"
        links.new(topo.outputs["Topology"], voxelize.inputs["Grid"])
        info, vidx = nodes.new("GeometryNodeObjectInfo"), nodes.new("GeometryNodeInputVoxelIndex")
        info.inputs["Object"].default_value = holder
        mul_z, add_y, mul_x, add_x = nodes.new("FunctionNodeIntegerMath"), nodes.new("FunctionNodeIntegerMath"), nodes.new("FunctionNodeIntegerMath"), nodes.new("FunctionNodeIntegerMath")
        mul_z.operation, add_y.operation, mul_x.operation, add_x.operation = "MULTIPLY", "ADD", "MULTIPLY", "ADD"
        mul_z.inputs[1].default_value, mul_x.inputs[1].default_value = res, res
        links.new(vidx.outputs["Z"], mul_z.inputs[0])
        links.new(vidx.outputs["Y"], add_y.inputs[0])
        links.new(mul_z.outputs["Value"], add_y.inputs[1])
        links.new(add_y.outputs["Value"], mul_x.inputs[0])
        links.new(vidx.outputs["X"], add_x.inputs[0])
        links.new(mul_x.outputs["Value"], add_x.inputs[1])
        cube = nodes.new("GeometryNodeVolumeCube")
        cube.inputs["Density"].default_value, cube.inputs["Min"].default_value, cube.inputs["Max"].default_value = 0.0, tuple((self.fog_lo / Config.MM).tolist()), tuple((self.fog_hi / Config.MM).tolist())
        cube.inputs["Resolution X"].default_value, cube.inputs["Resolution Y"].default_value, cube.inputs["Resolution Z"].default_value = res, res, res
        volume = cube.outputs["Volume"]
        for name in ("density", "temperature"):
            named, sample, field, store = nodes.new("GeometryNodeInputNamedAttribute"), nodes.new("GeometryNodeSampleIndex"), nodes.new("GeometryNodeFieldToGrid"), nodes.new("GeometryNodeStoreNamedGrid")
            named.data_type, sample.data_type, sample.domain, store.data_type = "FLOAT", "FLOAT", "POINT", "FLOAT"
            named.inputs["Name"].default_value, store.inputs["Name"].default_value = name, name
            field.grid_items.new("FLOAT", name)
            links.new(info.outputs["Geometry"], sample.inputs["Geometry"])
            links.new(named.outputs["Attribute"], sample.inputs["Value"])
            links.new(add_x.outputs["Value"], sample.inputs["Index"])
            links.new(voxelize.outputs["Grid"], field.inputs["Topology"])
            links.new(sample.outputs["Value"], field.inputs[name])
            links.new(volume, store.inputs["Volume"])
            links.new(field.outputs[name], store.inputs["Grid"])
            volume = store.outputs["Volume"]
        links.new(volume, gout.inputs["Geometry"])
        mod, mod.node_group = fog.modifiers.new("fog", "NODES"), tree
        fog.data.materials.append(fog_material())
        bpy.context.scene.eevee.volumetric_samples, bpy.context.scene.eevee.use_volumetric_shadows, bpy.context.scene.eevee.use_volume_custom_range, bpy.context.scene.eevee.volumetric_start, bpy.context.scene.eevee.volumetric_end = 32, False, True, 0.01, 20.0
    def _fog(self, velocity, celsius, solid, lo, dx, n):
        res = 24
        if not self.fog_ready:
            self._fog_build(lo, dx, n, res)
            self.fog_ready = True
        count = res ** 3
        ii = np.arange(count, dtype=np.int32)
        gx, gy, gz, span = (ii % res).astype(np.float32), ((ii // res) % res).astype(np.float32), (ii // (res * res)).astype(np.float32), self.fog_hi - self.fog_lo
        world = np.stack((self.fog_lo[0] + (gx + 0.5) / res * span[0], self.fog_lo[1] + (gy + 0.5) / res * span[1], self.fog_lo[2] + (gz + 0.5) / res * span[2]), 1)
        ijk = np.floor((world - np.asarray(lo, np.float32)) / np.float32(dx)).astype(np.int32)
        ijk[:, 0] = np.clip(ijk[:, 0], 0, int(n[0]) - 1)
        ijk[:, 1] = np.clip(ijk[:, 1], 0, int(n[1]) - 1)
        ijk[:, 2] = np.clip(ijk[:, 2], 0, int(n[2]) - 1)
        temp, speed, blocked = np.asarray(celsius, np.float32)[ijk[:, 2], ijk[:, 1], ijk[:, 0]], np.linalg.norm(np.asarray(velocity, np.float32)[ijk[:, 2], ijk[:, 1], ijk[:, 0]], axis=1), np.asarray(solid, bool)[ijk[:, 2], ijk[:, 1], ijk[:, 0]]
        rise = np.maximum(temp - Config.AMBIENT_C, 0.0)
        density = np.clip(speed / Config.FOG_SPEED + rise / Config.FOG_RISE, 0.0, 1.0).astype(np.float32)
        density[blocked] = 0.0
        self.fog_density.data.foreach_set("value", density)
        self.fog_temp.data.foreach_set("value", (Config.KELVIN + np.minimum(rise, 220.0) * 4.0).astype(np.float32))
        self.fog_pc.update_tag()
    def _scan_skin(self, lo, dx, n):
        if "scanvox" in self.skins:
            return
        mask = np.asarray(self.scan_mask)
        if int(mask.size) != int(np.prod(n)) or int(mask.sum()) == 0:
            return
        ids = mesh_ids(mask, lo, dx, n, self.scan_world)
        self._rebuild("scanvox", ids[::max(ids.size // 2500, 1)], grey_colors)
    def _flow(self, velocity_m, solid, lo, dx):
        nz, ny, nx = solid.shape
        speed, step = np.linalg.norm(velocity_m, axis=-1), Config.ARROW_STRIDE
        zz, yy, xx = np.mgrid[1:nz - 1:step, 1:ny - 1:step, 1:nx - 1:step]
        z, y, x = zz.ravel(), yy.ravel(), xx.ravel()
        fast = (~solid[z, y, x]) & (speed[z, y, x] > Config.MARKER_MIN_MS)
        z, y, x = z[fast], y[fast], x[fast]
        if z.size > Config.ARROW_CAP:
            stride = max(z.size // Config.ARROW_CAP, 1)
            z, y, x = z[::stride][:Config.ARROW_CAP], y[::stride][:Config.ARROW_CAP], x[::stride][:Config.ARROW_CAP]
        origin, segs = np.asarray(lo, np.float32), []
        for sx, sy, sz in zip(x, y, z):
            vel, mag = velocity_m[sz, sy, sx], float(np.linalg.norm(velocity_m[sz, sy, sx]))
            if mag < Config.MARKER_MIN_MS:
                continue
            base = origin + (np.array((sx, sy, sz), np.float32) + 0.5) * dx
            head = base + Config.FLOW_CELL * dx * np.asarray(vel, np.float32) / mag
            segs.append(np.stack((base, head)) / Config.MM)
            self.arrows.append((base, head, np.asarray(vel, np.float32)))
        self.flow = [(np.concatenate(segs).astype(np.float32), Config.FLOW_COLOR)] if segs else []
    def _draw(self):
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA_PREMULT")
        if len(self.flow) == 0:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", Config.ARROW_PX)
        for points, color in self.flow:
            shader.uniform_float("color", color)
            batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)
        heads = []
        for tail, tip, _vel in self.arrows:
            direction = np.asarray(tip, float) - np.asarray(tail, float)
            length = float(np.linalg.norm(direction))
            if length < 1.0e-8:
                continue
            direction = direction / length
            axis = np.array((0.0, 1.0, 0.0) if abs(float(direction[2])) > 0.9 else (0.0, 0.0, 1.0))
            side = np.cross(direction, axis)
            side = side / np.linalg.norm(side) * length * 0.35
            back = np.asarray(tip, float) - direction * length * 0.45
            heads.extend((np.asarray(tip, float) / Config.MM, (back + side) / Config.MM, (back - side) / Config.MM))
        if heads:
            solid = gpu.shader.from_builtin("UNIFORM_COLOR")
            solid.bind()
            solid.uniform_float("color", (1.0, 1.0, 1.0, 0.9))
            batch_for_shader(solid, "TRIS", {"pos": np.asarray(heads, np.float32)}).draw(solid)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set("NONE")
    def bodies(self, build):
        scene, scene.gravity.z = bpy.context.scene, -Config.GRAVITY_MS2
        with view3d():
            for box in build.boxes:
                part, centre, mesh = PARTS[box.part], np.array(centre_of(box, rest_pose(box)), float) / Config.MM, bpy.data.meshes.new("body." + box.name)
                if part.shape == "tube":
                    verts, faces = cylinder_mesh(box.dx, box.dz, part.segments)
                else:
                    verts, faces = cube_mesh(box.dx, box.dy, box.dz)
                mesh.from_pydata(verts, [], faces)
                obj = bpy.data.objects.new("body." + box.name, mesh)
                bpy.context.scene.collection.objects.link(obj)
                obj.location, obj.rotation_mode, obj.rotation_quaternion = tuple(centre), "QUATERNION", box.rotation
                bpy.context.view_layer.update()
                for other in bpy.context.view_layer.objects:
                    other.select_set(False)
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.rigidbody.object_add(type="ACTIVE" if box.dynamic else "PASSIVE")
                body = obj.rigid_body
                body.collision_shape = "MESH" if part.shape == "tube" else "BOX"
                if part.shape == "tube":
                    body.mesh_source = "BASE"
                body.restitution, body.use_margin, body.collision_margin = Config.RESTITUTION, Config.USE_MARGIN, 0.0
                if box.dynamic:
                    share = 1.0
                    if part.shape == "porous":
                        share = 1.0 - MATERIALS[part.material].voidage
                    body.mass, body.linear_damping, body.angular_damping = MATERIALS[part.material].density * share * box.dx * box.dy * box.dz / Config.MM ** 3, Config.LINEAR_DAMPING, Config.ANGULAR_DAMPING
                    body.use_deactivation, body.use_start_deactivated = Config.USE_DEACTIVATION, Config.USE_START_DEACTIVATED
                obj.hide_set(True)
                obj.hide_render = True
            ground = bpy.data.objects["ground"]
            ground.hide_set(False)
            for other in bpy.context.view_layer.objects:
                other.select_set(False)
            ground.select_set(True)
            bpy.context.view_layer.objects.active = ground
            bpy.ops.rigidbody.object_add(type="PASSIVE")
            ground.rigid_body.collision_shape, ground.rigid_body.restitution, ground.rigid_body.use_margin, ground.rigid_body.collision_margin = "BOX", Config.RESTITUTION, Config.USE_MARGIN, 0.0
            if "scan" in bpy.data.objects:
                ground.hide_set(True)
            cache = scene.rigidbody_world.point_cache
            cache.frame_start, cache.frame_end = scene.frame_start, scene.frame_end
ORTHO = {
    "top": (1.0, 0.0, 0.0, 0.0),
    "end": (0.5, -0.5, -0.5, -0.5),
    "front": (0.7071067811865476, -0.7071067811865476, 0.0, 0.0)}
PROOF = (1, 48, 120)
def by_role(boxes, role):
    return [box for box in boxes if box.role == role]
def fog_window(regions):
    basin, pad = basin_region(regions), Config.FOG_PAD_MM
    return np.array((basin.x - pad, basin.y - pad, basin.z), np.float32), np.array((basin.x + basin.dx + pad, basin.y + basin.dy + pad, basin.z + basin.dz + pad), np.float32)
def basin_region(regions):
    found = [region for region in regions if region.role == "basin"]
    return found[0] if found else regions[0]
def brick_mm(boxes):
    spans = [max(box.dx, box.dy, box.dz) for box in boxes if box.name in set(ANCHOR)]
    return max(spans) if spans else 1.0
def anchor_edge(boxes, axis, sign):
    best, seen = 0.0, False
    for box in boxes:
        if box.name not in set(ANCHOR):
            continue
        corner, size = (box.x, box.y, box.z)[axis], (box.dx, box.dy, box.dz)[axis]
        edge = corner + size if sign > 0.0 else corner
        if (not seen) or (sign > 0.0 and edge > best) or (sign < 0.0 and edge < best):
            best, seen = edge, True
    return best
def far_axis(region, cam):
    centre = np.array((region.x + 0.5 * region.dx, region.y + 0.5 * region.dy, region.z + 0.5 * region.dz))
    aim, axis, sign, score = centre - np.asarray(cam, float), 0, 1.0, -1.0e9
    for slot in range(3):
        for way in (1.0, -1.0):
            normal = np.zeros(3)
            normal[slot] = way
            value = float(np.dot(normal, aim))
            if value > score:
                axis, sign, score = slot, way, value
    return axis, sign, centre
def persp_camera():
    loc, offset = np.array(args.view[:3], float), np.array(rotate(tuple(args.view[3:7]), (0.0, 0.0, float(args.view[7]))))
    return (loc + offset) * Config.MM
def angle_deg(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1.0e-8 or nb < 1.0e-8:
        return 180.0
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cos))
def cell_u(velocity, lo, dx, n, world):
    i, j, k = int(math.floor((float(world[0]) - lo[0]) / dx)), int(math.floor((float(world[1]) - lo[1]) / dx)), int(math.floor((float(world[2]) - lo[2]) / dx))
    if min(i, j, k) < 0 or i >= int(n[0]) or j >= int(n[1]) or k >= int(n[2]):
        return np.zeros(3)
    return np.asarray(velocity[k, j, i], float)
def project_px(region, rv3d, world, scale):
    point = location_3d_to_region_2d(region, rv3d, Vector((world[0] / Config.MM, world[1] / Config.MM, world[2] / Config.MM)))
    if not point:
        return -1.0, -1.0
    return point.x * scale[0], point.y * scale[1]
def hit_px(crop, bg, x, y):
    height, width = crop.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    if ix < 1 or iy < 1 or ix >= width - 1 or iy >= height - 1:
        return 0
    pix = crop[iy, ix]
    delta = abs(int(pix[0]) - int(bg[0])) + abs(int(pix[1]) - int(bg[1])) + abs(int(pix[2]) - int(bg[2]))
    return 1 if delta > 24 else 0
def drawn_frac(crop, region, rv3d, scale, points, bg):
    if not points:
        return 0.0
    hits = 0
    for point in points:
        x, y = project_px(region, rv3d, point, scale)
        hits += hit_px(crop, bg, x, y)
    return hits / float(len(points))
def pose_of(box, poses, boxes):
    for index, item in enumerate(boxes):
        if item.name == box.name:
            return poses[index]
    return rest_pose(box)
def content_width(region):
    scale, pixel = bpy.context.preferences.system.ui_scale, bpy.context.preferences.system.pixel_size
    unit = round(18.0 * scale) + 2.0 * pixel
    tab = (1.4 if bpy.context.preferences.system.show_panel_tabs_compact else 1.0) * unit
    return region.width - tab - 2.0 * (unit * 0.4) - 2.0 * (8.0 * scale)
def clipped_rows(width):
    points = bpy.context.preferences.ui_styles[0].widget.points
    blf.size(0, points * bpy.context.preferences.system.ui_scale)
    return sum(1 for row in STATE["status"].split(" | ") if blf.dimensions(0, row)[0] > width)
def outliner_count():
    return sum(area.type == "OUTLINER" for window in bpy.context.window_manager.windows for area in window.screen.areas)
def mesh_ids(mask, lo, dx, n, verts):
    if int(mask.size) == 0 or len(verts) == 0:
        return np.zeros(0, np.int64)
    use = np.asarray(verts, float)
    ijk = np.floor((use - np.asarray(lo, float)) / float(dx)).astype(np.int64)
    nx, ny, nz = int(n[0]), int(n[1]), int(n[2])
    ok = (ijk[:, 0] >= 0) & (ijk[:, 0] < nx) & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny) & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
    ijk = ijk[ok]
    flat = np.unique(ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2]))
    return flat[np.asarray(mask).ravel()[flat] > 0]
def shell_gap(samples, verts, dx):
    if len(samples) == 0 or len(verts) == 0:
        return 1.0e6
    pick, use = np.asarray(samples[::max(len(samples) // 40, 1)], float), np.asarray(verts, float)
    return float(np.mean([np.linalg.norm(use - point, axis=1).min() for point in pick]))
def mask_points(mask, lo, dx, n, verts, shift):
    ids = mesh_ids(mask, lo, dx, n, verts)
    if ids.size == 0:
        return np.zeros((0, 3))
    x, y, z = decode(ids[::max(ids.size // 60, 1)], n)
    pts = np.stack((lo[0] + (x + 0.5) * dx, lo[1] + (y + 0.5) * dx, lo[2] + (z + 0.5) * dx), 1)
    return pts + np.asarray(shift, float) * float(dx)
def arrow_frac(arrows, region, rv3d, scale, flip, zero):
    if not arrows:
        return 0.0
    good, seen = 0, 0
    for tail, head, vel in arrows:
        start, stop = (head, tail) if flip else (tail, head)
        p0, p1 = project_px(region, rv3d, start, scale), project_px(region, rv3d, stop, scale)
        step = np.zeros(3) if zero else np.asarray(vel, float)
        mag, shaft = float(np.linalg.norm(step)), np.asarray(stop, float) - np.asarray(start, float)
        if mag < 1.0e-8 or p0[0] < 0 or p1[0] < 0 or float(np.linalg.norm(shaft)) < 1.0e-8:
            continue
        ahead = np.asarray(start, float) + step / mag * float(np.linalg.norm(shaft))
        pv = project_px(region, rv3d, ahead, scale)
        if pv[0] < 0:
            continue
        seen += 1
        good += int(angle_deg(np.array(p1) - np.array(p0), np.array(pv) - np.array(p0)) <= Config.GATE_ANGLE)
    return good / float(seen) if seen else 0.0
def fluid_samples(region, lo, dx, n, solid, celsius, velocity):
    lows, highs = (region.x, region.y, region.z), (region.x + region.dx, region.y + region.dy, region.z + region.dz)
    ijk0 = [max(0, int(math.floor((lows[a] - lo[a]) / dx))) for a in range(3)]
    ijk1 = [min(int(n[a]), int(math.ceil((highs[a] - lo[a]) / dx))) for a in range(3)]
    sl = (slice(ijk0[2], ijk1[2]), slice(ijk0[1], ijk1[1]), slice(ijk0[0], ijk1[0]))
    temp = np.asarray(celsius[sl], np.float32)
    kk, jj, ii = np.nonzero(~np.asarray(solid[sl], bool))
    if len(ii) == 0:
        return [], []
    order, stride = np.argsort(temp[kk, jj, ii]), np.arange(0, len(ii), max(len(ii) // 40, 1))
    pick = np.unique(np.concatenate((order[-8:], stride)))[:48]
    pts = [(lo[0] + (int(ii[s]) + ijk0[0] + 0.5) * dx, lo[1] + (int(jj[s]) + ijk0[1] + 0.5) * dx, lo[2] + (int(kk[s]) + ijk0[2] + 0.5) * dx) for s in pick]
    return pts, [float(temp[kk[s], jj[s], ii[s]]) for s in pick]
def fog_pair(crop, region, rv3d, scale, pts, temps, bg):
    warm, used, hits = [], [], 0
    for point, temp in zip(pts, temps):
        x, y = project_px(region, rv3d, point, scale)
        height, width = crop.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        if 1 <= ix < width - 1 and 1 <= iy < height - 1:
            red, blue = int(crop[iy, ix, 0]), int(crop[iy, ix, 2])
            used.append(temp)
            warm.append(red - blue)
            hits += 1 if abs(red - blue) > 28 and hit_px(crop, bg, x, y) else 0
    cover = hits / float(len(pts)) if pts else 0.0
    if len(used) < 3:
        return cover, 0.0
    corr = float(np.corrcoef(np.asarray(used, float), np.asarray(warm, float))[0, 1])
    return cover, 0.0 if corr != corr else corr
def jet_angle(blower, centre, velocity, lo, dx, n):
    outlet = np.asarray(blower.outlet, float)
    aim = centre - outlet
    span = float(np.linalg.norm(aim))
    if span < 1.0e-6:
        return 180.0
    aim = aim / span
    acc = sum((cell_u(velocity, lo, dx, n, outlet + aim * dx * step) for step in (1.0, 2.0, 3.0, 4.0)), np.zeros(3))
    return angle_deg(acc, aim)
def gate_line(app, name, view, frame, value, threshold, passed, control=0):
    flag = "PASS" if passed else "FAIL"
    mark = " control=1" if control else ""
    app.say(f"GATE {name} view={view} frame={frame} value={value:.4f} threshold={threshold:.4f} {flag}{mark}")
def read_crop(window, area, region):
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
    fb = gpu.state.active_framebuffer_get()
    _vx, _vy, vw, vh = (int(v) for v in fb.viewport_get())
    count = vw * vh * 4
    buf = gpu.types.Buffer("UBYTE", count, np.zeros(count, np.uint8))
    fb.read_color(0, 0, vw, vh, 4, 0, "UBYTE", data=buf)
    image = np.array(buf, dtype=np.uint8).reshape(vh, vw, 4)
    sx, sy = vw / float(max(window.width, 1)), vh / float(max(window.height, 1))
    x0, y0 = min(max(int(round(region.x * sx)), 0), vw - 1), min(max(int(round(region.y * sy)), 0), vh - 1)
    cw, ch = min(max(int(round(region.width * sx)), 1), vw - x0), min(max(int(round(region.height * sy)), 1), vh - y0)
    return np.ascontiguousarray(image[y0:y0 + ch, x0:x0 + cw])
def aim_view(app, view):
    window, area, region = view_window()
    rv3d = area.spaces.active.region_3d
    if view == "persp":
        src, rv3d.view_perspective = tuple(args.view), "PERSP"
        rv3d.view_location, rv3d.view_rotation, rv3d.view_distance = Vector(src[:3]), Quaternion(src[3:7]), src[7]
    else:
        rv3d.view_perspective, rv3d.view_location, rv3d.view_distance, rv3d.view_rotation = "ORTHO", Vector(app.viewer.focus), app.viewer.span, Quaternion(ORTHO[view])
    area.tag_redraw()
    return window, area, region, rv3d
def emit(app, view, frame, rows, store):
    for name, value, threshold, passed, control in rows:
        gate_line(app, name, view, frame, value, threshold, passed, control)
        if not control:
            store[f"g_{view}_{name}"] = float(value)
def grade_view(app, view, frame, spec):
    window, area, region, rv3d = aim_view(app, view)
    crop = read_crop(window, area, region)
    scale, bg, digest = (crop.shape[1] / float(max(region.width, 1)), crop.shape[0] / float(max(region.height, 1))), crop[min(2, crop.shape[0] - 1), min(2, crop.shape[1] - 1), :3], hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()[:16]
    app.say(f"PIXEL view={view} frame={frame} mean={float(crop[:, :, :3].mean()):.2f} hash={digest}")
    app.hashes.append(digest)
    boxes, poses, basin = spec["boxes"], spec["poses"], basin_region(spec["regions"])
    brick, cam = brick_mm(boxes), persp_camera()
    axis, sign, centre = far_axis(basin, cam)
    face, blowers = anchor_edge(boxes, axis, sign), by_role(boxes, "blower")
    blower = blowers[0] if blowers else boxes[0]
    corner, size = (blower.x, blower.y, blower.z), (blower.dx, blower.dy, blower.dz)
    gap = (corner[axis] - face) if sign > 0.0 else (face - (corner[axis] + size[axis]))
    side = ((corner[axis] + 0.5 * size[axis]) - face) * sign
    if not blowers:
        gap, side = 0.0, -1.0
    angle = jet_angle(blower, centre, spec["velocity"], spec["lo"], spec["dx"], spec["n"]) if blowers else 180.0
    drawn = drawn_frac(crop, region, rv3d, scale, [centre_of(blower, pose_of(blower, poses, boxes))], bg) if blowers else 0.0
    dist_ok, near = bool(blowers) and gap > 0.0 and abs(gap - brick) <= Config.GATE_GAP_TOL * brick, centre.copy()
    near[axis] = anchor_edge(boxes, axis, -sign) - sign * brick
    rests, falls = by_role(boxes, "rest"), by_role(boxes, "fall")
    upper = [box for box in rests if box.z + 0.5 * box.dz > 0.5 * (max((box.z + box.dz for box in rests), default=0) + min((box.z for box in rests), default=0))]
    lower = [box for box in rests if box not in upper]
    def span(group):
        return 0.0 if not group else max(box.x + box.dx for box in group) - min(box.x for box in group)
    taper = 1.0 if len(rests) < 2 or span(lower) <= 1.0 else span(upper) / span(lower)
    inside = 0
    for box in rests:
        mid = centre_of(box, pose_of(box, poses, boxes))
        inside += int(basin.x <= mid[0] <= basin.x + basin.dx and basin.y <= mid[1] <= basin.y + basin.dy)
    frac = inside / float(len(rests)) if rests else 0.0
    zs = []
    for box in falls:
        if spec["live"] and args.gravity:
            zs.append(float(app.origin_z(box)))
        else:
            zs.append(pose_of(box, poses, boxes)[2] + box.dz * 0.5)
    fall_z = float(np.mean(zs)) if zs else 0.0
    if frame == 1:
        app.fall0 = fall_z
    pit_top = basin.z + basin.dz
    fall_ok = fall_z > pit_top if frame <= 1 else fall_z < app.fall0 - 5.0
    frozen = float(np.mean([box.z + box.dz * 0.5 for box in falls])) if falls else 0.0
    fall_pts = [centre_of(box, pose_of(box, poses, boxes)) for box in falls]
    fall_vis = drawn_frac(crop, region, rv3d, scale, fall_pts, bg)
    pts, temps = fluid_samples(basin, spec["lo"], spec["dx"], spec["n"], spec["solid"], spec["celsius"], spec["velocity"])
    cover, corr = fog_pair(crop, region, rv3d, scale, pts, temps, bg)
    black = np.zeros_like(crop)
    cover_off, _off = fog_pair(black, region, rv3d, scale, pts, temps, black[0, 0, :3])
    flat = 0.0 if len(temps) < 3 else float(np.nan_to_num(np.corrcoef(np.asarray(temps, float), np.ones(len(temps)))[0, 1]))
    slices = float(len(app.viewer.slices))
    match, flipped, zeroed = arrow_frac(app.viewer.arrows, region, rv3d, scale, False, False), arrow_frac(app.viewer.arrows, region, rv3d, scale, True, False), arrow_frac(app.viewer.arrows, region, rv3d, scale, False, True)
    if view == "persp":
        _w, area_ui, _r = view_window()
        ui = next(item for item in area_ui.regions if item.type == "UI")
        ui.active_panel_category = Config.LIVE_TAB
        tab_ok, clips, narrow, outlines = ui.active_panel_category == Config.LIVE_TAB, float(clipped_rows(content_width(ui))), float(clipped_rows(32.0)), float(outliner_count())
        previous, active = ui.active_panel_category, bpy.context.view_layer.objects.active
        if len(bpy.data.objects):
            bpy.context.view_layer.objects.active = bpy.data.objects[0]
        area_ui.tag_redraw()
        with bpy.context.temp_override(window=_w, area=area_ui, region=_r):
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        ui.active_panel_category = "Item"
        xform = ui.active_panel_category == "Item" and bool(bpy.context.view_layer.objects.active)
        ui.active_panel_category, bpy.context.view_layer.objects.active, app.panel = previous, active, (1.0 if tab_ok else 0.0, clips, narrow, outlines, 1.0 if xform else 0.0)
    tab_v, clips, narrow, outlines, xform = app.panel
    drawn_scan = 1.0 if "scanvox" in app.viewer.skins else 0.0
    if app.scan_gap < 0.0:
        app.scan_gap, app.scan_shift = shell_gap(mask_points(spec["mask"], spec["lo"], spec["dx"], spec["n"], spec["verts"], (0, 0, 0)), spec["verts"], spec["dx"]), shell_gap(mask_points(spec["mask"], spec["lo"], spec["dx"], spec["n"], spec["verts"], (3, 3, 3)), spec["verts"], spec["dx"])
    rows = [
        ("blower_dist", gap, brick, dist_ok, 0), ("blower_side", side, 0.0, side > 0.0, 0), ("blower_flow", angle, Config.GATE_ANGLE, angle <= Config.GATE_ANGLE, 0),
        ("blower_drawn", drawn, 0.04, drawn >= 0.04, 0), ("blower_side", (near[axis] - face) * sign, 0.0, (near[axis] - face) * sign > 0.0, 1), ("blower_dist", 0.0, brick, False, 1),
        ("blower_flow", 180.0, Config.GATE_ANGLE, False, 1), ("pile_count", float(len(rests)), Config.GATE_PILE_MIN, len(rests) >= Config.GATE_PILE_MIN, 0), ("pile_taper", taper, Config.GATE_TAPER, taper < Config.GATE_TAPER, 0),
        ("pile_inside", frac, 0.9, frac >= 0.9, 0), ("pile_inside", 0.0, 0.9, False, 1), ("fall_z", fall_z, app.fall0 if frame > 1 else pit_top, fall_ok, 0), ("fall_z", frozen, app.fall0, frozen < app.fall0 - 5.0, 1), ("fall_drawn", fall_vis, 0.04, fall_vis >= 0.04, 0), ("fall_drawn", 0.0, 0.04, False, 1), ("fog_cover", cover if slices == 0.0 else 0.0, Config.GATE_FOG, slices == 0.0 and cover >= Config.GATE_FOG, 0), ("fog_corr", corr, Config.GATE_CORR, corr >= Config.GATE_CORR, 0), ("slice_count", slices, 0.0, slices == 0.0, 0),
        ("fog_cover", cover_off, Config.GATE_FOG, cover_off >= Config.GATE_FOG, 1), ("fog_corr", flat, Config.GATE_CORR, flat >= Config.GATE_CORR, 1), ("arrow_match", match, Config.GATE_ARROW, match >= Config.GATE_ARROW, 0),
        ("arrow_match", flipped, Config.GATE_ARROW, flipped >= Config.GATE_ARROW, 1), ("arrow_match", zeroed, Config.GATE_ARROW, zeroed >= Config.GATE_ARROW, 1), ("panel_tab", tab_v, 1.0, tab_v >= 1.0, 0),
        ("panel_clip", clips, 0.0, clips == 0.0, 0), ("panel_clip", narrow, 0.0, narrow == 0.0, 1), ("panel_list", outlines, 0.0, outlines == 0.0, 0), ("panel_xform", xform, 0.0, xform == 0.0, 1),
        ("scan_drawn", drawn_scan, 1.0, drawn_scan >= 1.0, 0), ("scan_drawn", 0.0, 1.0, False, 1), ("scan_gap", app.scan_gap, spec["dx"], app.scan_gap <= spec["dx"], 0), ("scan_gap", app.scan_shift, spec["dx"], app.scan_shift <= spec["dx"], 1)]
    store = {}
    emit(app, view, frame, rows, store)
    saved, worst, counted = spec["saved"], 0.0, 0
    for name in ("blower_dist", "fall_z", "fog_cover", "slice_count", "arrow_match", "scan_drawn", "scan_gap", "panel_tab", "panel_list"):
        key = f"g_{view}_{name}"
        if key not in saved:
            continue
        tol = Config.GATE_REPLAY_MM if name in ("blower_dist", "fall_z", "scan_gap") else Config.GATE_REPLAY_FRAC
        worst = max(worst, abs(store[key] - saved[key]) / tol)
        counted += 1
    if counted:
        gate_line(app, "replay", view, frame, worst, 1.0, worst <= 1.0)
        bad = abs((fall_z + 100.0) - saved.get(f"g_{view}_fall_z", fall_z)) / Config.GATE_REPLAY_MM
        gate_line(app, "replay", view, frame, bad, 1.0, bad <= 1.0, 1)
    return store

def evaluated_bbox(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    pts = np.array([ev.matrix_world @ Vector(corner) for corner in ev.bound_box], float)
    return pts.min(0) * Config.MM, pts.max(0) * Config.MM
def pair_span(bounds):
    return np.concatenate(bounds)
def mismatch_of(a, b, c):
    spans = [pair_span(item) for item in (a, b, c)]
    return float(max(np.max(np.abs(spans[i] - spans[j])) for i, j in ((0, 1), (0, 2), (1, 2))))
def box_text(bounds):
    return ",".join(f"{v:.3f}" for v in pair_span(bounds))
class Archive:
    def __init__(self, build_name, flags, lattice, pose_rot, pose_shift):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = ROOT / "out" / "runs" / f"{build_name}-{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = np.array([Config.AMBIENT_C, Config.KELVIN, Config.U_LB, Config.NU_AIR, Config.CS, Config.GRAVITY_MS2, Config.REFERENCE_MS, Config.WIND_MS, Config.GROUND_Z_MM, Config.LIVE_FPS, Config.HEAT_MARK_C, Config.ERGUN_A, Config.ERGUN_B, Config.SCAN_SCALE_MM], np.float64)
        if lattice.scan_mask.size == 0:
            mask = np.zeros(1, np.uint8)
        else:
            mask = lattice.scan_mask
        np.savez_compressed(
            self.dir / "run.npz",
            build=np.array(build_name),
            wind=np.float64(flags[0]), blower=np.float64(flags[1]), heat=np.float64(flags[2]),
            fire=np.float64(flags[3]), gravity=np.float64(flags[4]), cell=np.float64(flags[5]),
            lo=np.array(lattice.lo_mm, np.float64), dx=np.float64(lattice.dx_mm),
            shape=np.array(lattice.n, np.int32), cfg=cfg,
            scan_rot=np.array(pose_rot, np.float64),
            scan_shift=np.array(pose_shift, np.float64),
            scan_mask=mask)
    def write(self, frame, lattice, pose, heat_mm, status):
        velocity, solid, _ = lattice.fields()
        celsius, matrix = lattice.temperature, lattice.matrix_c
        t_store, _ = store_temperature(celsius, solid)
        s_store, _ = store_temperature(matrix, solid)
        u_store, por = (velocity * lattice.ul).astype(np.float16), lattice.eps.reshape(solid.shape).astype(np.float16)
        if lattice.fire:
            o2, burn = lattice.thermal.oxygen.numpy().astype(np.float32), lattice.thermal.totals.numpy()[:, 2].astype(np.float32)
        else:
            o2, burn = np.zeros(1, np.float32), np.zeros(1, np.float32)
        keys = np.array(list(status))
        vals = np.array([status[key] for key in status], np.float64)
        path, started = self.dir / f"{frame:04d}.npz", time.perf_counter()
        np.savez_compressed(
            path, T=t_store, Ts=s_store, U=u_store, O2=o2, burn=burn, por=por,
            pose=np.array(pose, np.float64), heat=np.asarray(heat_mm, np.float32),
            stat_key=keys, stat_val=vals)
        return path.stat().st_size / (1024.0 * 1024.0), time.perf_counter() - started
class App:
    def __init__(self):
        (ROOT / "out").mkdir(exist_ok=True)
        self.log, self.replay, self.viewer = (ROOT / "out" / "live.log").open("w", encoding="utf-8"), bool(args.replay), View()
        self.carry, self.pending, self.clocked = 0.0, False, False
        self.t0, self.tick, self.peak, self.fall0, self.scan_gap, self.scan_shift = 0.0, 0.0, 0, 0.0, -1.0, 1.0e6
        self.proof, self.hashes, self.panel = {}, [], (0.0, 1.0, 1.0, 1.0, 1.0)
        if self.replay:
            self._open_replay()
        else:
            self._open_live()
    def say(self, text):
        print(text, flush=True)
        self.log.write(text + "\n")
        self.log.flush()
    def _prove(self, frame, spec):
        self.hashes, self.proof = [], {}
        for view in ("persp", "top", "end", "front"):
            self.proof.update(grade_view(self, view, frame, spec))
        aim_view(self, "persp")
    def _proof_live(self, frame, velocity, solid, celsius):
        lat, verts = self.lattice, self.viewer.scan_world if args.scan else np.zeros((0, 3))
        spec = {"boxes": lat.boxes, "poses": list(lat.pose), "regions": lat.build.regions, "velocity": velocity, "solid": solid, "celsius": celsius, "lo": lat.lo_mm, "dx": lat.dx_mm, "n": lat.n, "mask": lat.scan_mask, "verts": verts, "saved": {}, "live": True}
        self._prove(frame, spec)
    def _proof_replay(self, frame, pack, poses, solid, celsius, saved):
        verts = self.viewer.scan_world if args.scan else np.zeros((0, 3))
        spec = {"boxes": self.build.boxes, "poses": poses, "regions": self.build.regions, "velocity": np.asarray(pack["U"], np.float32), "solid": solid, "celsius": celsius, "lo": self.lo, "dx": self.dx, "n": self.n, "mask": np.asarray(self.scan_mask), "verts": verts, "saved": saved, "live": False}
        self._prove(frame, spec)
    def _check_gate(self):
        if not args.scan:
            return
        yaw, offset = self.viewer.gate
        self.say(f"GATE yaw_deg={yaw:.4f} offset_mm={offset:.4f}")
        if abs(yaw) > Config.GATE_YAW_DEG or offset > Config.GATE_OFFSET_MM:
            self.say("GATE FAIL")
            self.log.close()
            os._exit(1)
    def _open_live(self):
        source, pose = BUILDS[args.build], (Config.SCAN_ROTATION, Config.SCAN_SHIFT_MM, Config.SCAN_SCALE_MM)
        self.viewer.prepare(source, args.scan, pose)
        self._check_gate()
        shell = ()
        if args.scan:
            shell = (self.viewer.scan_world, self.viewer.scan_tris)
        build = source
        self.lattice = Lattice(
            build, args.cell, args.wind, args.heat, args.blower, args.fire, args.gravity, shell)
        self.viewer.scan_mask = self.lattice.scan_mask
        self._paint_live(True)
        self._audit()
        if args.gravity:
            self.viewer.bodies(self.lattice.build)
        flags = (args.wind, args.blower, args.heat, args.fire, args.gravity, args.cell)
        self.archive = Archive(args.build, flags, self.lattice, pose[0], pose[1])
        if self.lattice.scan_mask.size:
            self.say(f"SCAN cells={int(self.lattice.scan_mask.sum())}")
        self.viewer.fog_lo, self.viewer.fog_hi = fog_window(self.lattice.build.regions)
        self.say(f"RUN path={self.archive.dir.as_posix()}")
        self._scene_clock()
        self.viewer.bind()
        self.viewer.look(tuple(args.view))
        world(bpy.context.scene)
        self.say(f"GRID cells={self.lattice.cells} dt={self.lattice.dt:.6e} n={tuple(int(v) for v in self.lattice.n)} solid={self.lattice.solid_count}")
    def _open_replay(self):
        folder = Path(args.replay)
        run = np.load(folder / "run.npz")
        self.build, self.lo, self.dx = BUILDS[str(run["build"].item())], run["lo"].astype(float), float(run["dx"])
        self.n, self.heat_on, self.flow_on = run["shape"].astype(int), float(run["heat"]) > 0.0, float(run["wind"]) > 0.0 or float(run["blower"]) > 0.0
        self.frames, self.frame_i, pose = sorted(folder.glob("[0-9][0-9][0-9][0-9].npz")), 0, (run["scan_rot"], run["scan_shift"], float(run["cfg"][-1]))
        self.viewer.prepare(self.build, args.scan, pose)
        self._check_gate()
        self.scan_mask = np.asarray(run["scan_mask"])
        self.viewer.scan_mask = self.scan_mask
        if args.scan:
            self.say(f"SCAN cells={int(self.scan_mask.sum())}")
        self._scene_clock()
        self.viewer.bind()
        self.viewer.look(tuple(args.view))
        world(bpy.context.scene)
        self.viewer.fog_lo, self.viewer.fog_hi = fog_window(self.build.regions)
        self.say(f"REPLAY path={folder.as_posix()} frames={len(self.frames)}")
    def _scene_clock(self):
        scene, scene.frame_start, scene.frame_end, scene.render.fps = bpy.context.scene, 1, Config.FRAME_END, Config.LIVE_FPS
        scene.frame_set(1)
    def _colors(self, indices):
        lat = self.lattice
        if lat.thermal:
            return temperature_color(lat.matrix_c.ravel()[indices], Config.SKIN_ALPHA)
        rgba = np.empty((len(indices), 4), np.float32)
        rgba[:, :3] = MATERIAL_RGB[lat.ids[lat.owner_np[indices]]]
        rgba[:, 3] = Config.SKIN_ALPHA
        return rgba
    def _paint_live(self, rebuild):
        lat = self.lattice
        if rebuild:
            self.viewer.tokens = {}
        self.viewer.sync(lat.boxes, lat.cells_of, lat.lo_mm, lat.dx_mm, lat.n, self._colors)
    def _audit(self):
        lat = self.lattice
        bpy.context.view_layer.update()
        worst, worst_name = -1.0, ""
        for i, box in enumerate(lat.boxes):
            data, blender_box = aabb_of(box, lat.pose[i]), evaluated_bbox(self.viewer.skins[box.name])
            if lat.cells_of[i].size == 0:
                mis, lattice_text = 1.0e9, "empty"
            else:
                lattice_box = index_aabb(lat.cells_of[i], lat.lo_mm, lat.dx_mm, lat.n)
                mis, lattice_text = mismatch_of(data, lattice_box, blender_box), box_text(lattice_box)
            self.say(f"AUDIT {box.name} data={box_text(data)} lattice={lattice_text} blender={box_text(blender_box)} mismatch_mm={mis:.4f}")
            if mis > worst:
                worst, worst_name = mis, box.name
            span = lat.dx_mm * PARTS[box.part].fit_cells
            if mis > span + Config.AUDIT_SLACK_MM:
                self.say(f"AUDIT FAIL {box.name}")
                self.log.close()
                os._exit(1)
        self.say(f"AUDIT worst_mm={worst:.4f} name={worst_name} cell_mm={lat.dx_mm:.4f}")
    def body_poses(self):
        found = {}
        if not args.gravity:
            return found
        graph = bpy.context.evaluated_depsgraph_get()
        for box in self.lattice.boxes:
            if not box.dynamic:
                continue
            obj = bpy.data.objects["body." + box.name].evaluated_get(graph)
            loc, quat = obj.matrix_world.translation, obj.matrix_world.to_quaternion()
            if quat.w < 0.0:
                quat.negate()
            found[box.name] = (loc.x * Config.MM - box.dx / 2.0, loc.y * Config.MM - box.dy / 2.0, loc.z * Config.MM - box.dz / 2.0, quat.w, quat.x, quat.y, quat.z)
        return found
    def origin_z(self, box):
        return bpy.data.objects["body." + box.name].matrix_world.translation.z * Config.MM
    def update(self):
        if self.replay:
            self._replay_step()
            return
        lat = self.lattice
        if self.pending and not lat.done.is_complete:
            return
        if not self.clocked:
            self.t0, self.clocked = time.perf_counter(), True
        if self.pending:
            self.pending = False
            self.apply()
            if STATE["stop"]:
                return
        if STATE["stop"]:
            return
        if lat.steps:
            scene = bpy.context.scene
            scene.frame_set(scene.frame_current + 1)
        self.carry += 1.0 / Config.LIVE_FPS
        count = int(self.carry / lat.dt)
        self.carry -= count * lat.dt
        self.tick = time.perf_counter()
        lat.set_geometry(self.body_poses())
        lat.advance(count)
        self.pending = True
    def apply(self):
        lat, frame = self.lattice, bpy.context.scene.frame_current
        self.wait_s = time.perf_counter() - lat.launched_at
        velocity, solid, rho = lat.fields()
        drawn = time.perf_counter()
        self._paint_live(False)
        regions, fluid = lat.measure(velocity, solid), rho[~solid]
        nan, low, used = int((~np.isfinite(fluid)).sum()), float(fluid.min()), lat.device.total_memory - lat.device.free_memory
        self.peak, pool, celsius = max(self.peak, used), wp.get_mempool_used_mem_high(lat.device), lat.temperature if lat.thermal else np.full(solid.shape, Config.AMBIENT_C, np.float32)
        heat_mm = self.viewer.markers(
            velocity * lat.ul, solid, celsius, lat.matrix_c if lat.thermal else celsius,
            lat.lo_mm, lat.dx_mm, lat.n, args.wind or args.blower)
        self.draw_s, metrics = time.perf_counter() - drawn, {}
        if lat.thermal:
            metrics["gas_C"] = float(lat.temperature[~solid].max())
            metrics["solid_C"] = float(lat.matrix_c.ravel()[lat.eps < 1.0].max())
        if lat.fire:
            metrics.update(lat.thermal.report())
        if args.wind:
            vel = np.asarray(lat.uin, float) * lat.ul
            metrics["wind_ms"] = float(np.linalg.norm(vel))
            metrics["wind_x"] = float(vel[0])
            metrics["wind_y"] = float(vel[1])
        for i, box in enumerate(lat.boxes):
            if not box.dynamic:
                continue
            cells = lat.cells_of[i]
            metrics[f"{box.name}.cells"] = float(cells.size)
            metrics[f"{box.name}.mean_C"] = float(lat.matrix_c.ravel()[cells].mean()) if cells.size and lat.thermal else Config.AMBIENT_C
            metrics[f"{box.name}.burn_kg"] = float(lat.thermal.totals.numpy()[cells, 2].sum() * lat.dx ** 3) if lat.fire and cells.size else 0.0
            if args.gravity:
                metrics[f"{box.name}.z"] = float(self.origin_z(box))
        sim_t = lat.steps * lat.dt
        gap, still = frame / Config.LIVE_FPS - sim_t, next(iter(regions.values()))["still"]
        line = (
            f"STATUS frame={frame} steps={lat.steps} sim_t={sim_t:.10f} "
            f"gap={gap:.10e} still={still:.9g} solid={lat.solid_count} cells={lat.cells} "
            f"rho_min={low:.7f} nan={nan} pool_MiB={pool / Config.MIB:.2f} "
            f"device_MiB={used / Config.MIB:.2f} elapsed={time.perf_counter() - self.t0:.3f}")
        for name, stats in regions.items():
            line += f" {name}.still={stats['still']:.9g} {name}.speed={stats['speed']:.9g}"
            if "T" in stats:
                line += f" {name}.T={stats['T']:.9g}"
        for key, value in metrics.items():
            line += f" {key}={value:.9g}"
        status = {"frame": frame, "steps": lat.steps, "sim_t": sim_t, "nan": nan, "rho_min": low}
        status.update({key: float(value) for key, value in metrics.items()})
        for name, stats in regions.items():
            status[f"{name}.still"] = stats["still"]
            status[f"{name}.speed"] = stats["speed"]
            if "T" in stats:
                status[f"{name}.T"] = stats["T"]
        self._sidebar(frame, sim_t, regions, metrics)
        if args.scan and frame in PROOF:
            self._proof_live(frame, velocity * lat.ul, solid, celsius)
            status.update(self.proof)
        mb, save_s = self.archive.write(frame, lat, lat.pose, heat_mm, status)
        line += (
            f" save_MB={mb:.4f} save_s={save_s:.4f} launch_s={lat.launch_s:.4f} "
            f"heat_s={lat.heat_s:.4f} raster_s={lat.raster_s:.4f} copy_s={lat.copy_s:.4f} "
            f"draw_s={self.draw_s:.4f} wait_s={self.wait_s:.4f}")
        self.say(line)
        if args.frames:
            self.shoot(Path(args.frames) / f"{frame:04d}.png", False)
        for frame_s, path in args.shot_at:
            if int(frame_s) == frame:
                self.shoot(Path(path), True)
        if nan or low <= 0.0:
            raise FloatingPointError(line)
        if args.stop_at and frame >= args.stop_at:
            STATE["stop"] = True
            STATE["quit"] = True
    def _sidebar(self, frame, sim_t, regions, metrics):
        flags = (("wind", args.wind), ("blower", args.blower), ("heat", args.heat), ("fire", args.fire), ("gravity", args.gravity))
        physics = [name.capitalize() for name, on in flags if on]
        rows = [", ".join(physics) or "Still air", f"Frame {frame}   {sim_t:.4f} s"]
        rows.append(f"{self.lattice.cells:,} cells   {self.lattice.solid_count:,} solid")
        for name, stats in regions.items():
            text = f"{name}  {stats['still']:.1%} still  {stats['speed']:.2f} m/s"
            if "T" in stats:
                text += f"  {stats['T']:.1f} C"
            rows.append(text)
        if "gas_C" in metrics:
            rows.append(f"Gas max {metrics['gas_C']:.1f} C   Solid max {metrics['solid_C']:.1f} C")
        if "Q_W" in metrics:
            rows.append(f"{metrics['Q_W'] / 1000:.3f} kW   O2 {1000 * metrics['O2_burn_kg']:.3f} g")
        for box in self.lattice.boxes:
            if not box.dynamic:
                continue
            rows.append(f"{box.name}  n {metrics[box.name + '.cells']:.0f}  {metrics[box.name + '.mean_C']:.2f} C")
            rows.append(f"burn {1000 * metrics[box.name + '.burn_kg']:.4f} g  z {metrics.get(box.name + '.z', 0.0):.3f} mm")
        self._label(" | ".join(rows))
    def _label(self, text):
        STATE["status"] = text
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                for region in area.regions:
                    region.tag_redraw() if region.type == "UI" else None
    def _replay_step(self):
        if self.frame_i >= len(self.frames):
            STATE["stop"] = True
            STATE["quit"] = True
            return
        pack, frame = np.load(self.frames[self.frame_i]), self.frame_i + 1
        bpy.context.scene.frame_set(frame)
        poses = [tuple(float(v) for v in row) for row in pack["pose"]]
        owner, _, _ = raster(self.build, poses, self.lo, self.dx, self.n, 1.0, False)
        cells_of = [np.flatnonzero(owner == i + 1) for i in range(len(self.build.boxes))]
        por = pack["por"]
        solid, celsius, matrix = np.asarray(por) <= 0.0, np.asarray(pack["T"], np.float32), np.asarray(pack["Ts"], np.float32)
        def colors(indices, matrix=matrix):
            if self.heat_on:
                return temperature_color(matrix.ravel()[indices], Config.SKIN_ALPHA)
            rgba = np.empty((len(indices), 4), np.float32)
            rgba[:, :3] = MATERIAL_RGB[self._replay_ids[owner[indices]]]
            rgba[:, 3] = Config.SKIN_ALPHA
            return rgba
        if self.frame_i == 0:
            self._replay_ids = np.array([AIR] + [PARTS[box.part].material for box in self.build.boxes], np.int32)
        self.viewer.sync(self.build.boxes, cells_of, self.lo, self.dx, self.n, colors)
        if self.frame_i == 0:
            self._audit_replay(poses, cells_of)
        heat_mm = self.viewer.markers(
            np.asarray(pack["U"], np.float32), solid, celsius, matrix,
            self.lo, self.dx, self.n, self.flow_on)
        saved = np.asarray(pack["heat"], np.float32)
        if heat_mm.size == 0 or saved.size == 0:
            gap = 0.0 if heat_mm.size == saved.size else self.dx
        else:
            delta = np.linalg.norm(heat_mm[:, None, :] - saved[None, :, :], axis=2)
            gap = float(max(delta.min(axis=1).max(), delta.min(axis=0).max()))
        self.say(f"REPLAY frame={frame} pose_n={len(poses)} heat_mm={gap:.4f} cells={int(np.prod(self.n))}")
        means = region_means(self.build, self.lo, self.dx, self.n, matrix, por)
        keys = [str(item) for item in pack["stat_key"]]
        saved = {key: float(val) for key, val in zip(keys, pack["stat_val"])}
        worst_t = max((abs(value - saved[name + ".T"]) for name, value in means.items() if name + ".T" in saved), default=0.0)
        worst_z = max((abs(poses[i][2] + box.dz / 2.0 - saved[box.name + ".z"]) for i, box in enumerate(self.build.boxes) if box.name + ".z" in saved), default=0.0)
        heat_n = int(heat_mm.shape[0]) if heat_mm.ndim == 2 else 0
        saved_n = int(pack["heat"].shape[0]) if pack["heat"].ndim == 2 else 0
        self.say(f"CHECK temp_C={worst_t:.4f} z_mm={worst_z:.4f} heat={heat_n}/{saved_n}")
        if worst_t > 1.0 or worst_z > self.dx or heat_n != saved_n:
            self.say("CHECK FAIL")
            self.log.close()
            os._exit(1)
        if args.scan and frame in PROOF:
            self._label(" | ".join(["Wind, Blower, Heat, Fire, Gravity"] * 8))
            self._proof_replay(frame, pack, poses, solid, celsius, saved)
        if args.frames:
            self.shoot(Path(args.frames) / f"{frame:04d}.png", False)
        for frame_s, path in args.shot_at:
            if int(frame_s) == frame:
                self.shoot(Path(path), True)
        self.frame_i += 1
        if args.stop_at and frame >= args.stop_at:
            STATE["stop"] = True
            STATE["quit"] = True
    def _audit_replay(self, poses, cells_of):
        bpy.context.view_layer.update()
        worst = -1.0
        for i, box in enumerate(self.build.boxes):
            data = aabb_of(box, poses[i])
            if cells_of[i].size == 0:
                self.say(f"AUDIT {box.name} data={box_text(data)} lattice=empty blender=empty mismatch_mm=1000000000")
                worst = max(worst, 1.0e9)
                continue
            lattice_box, blender_box = index_aabb(cells_of[i], self.lo, self.dx, self.n), evaluated_bbox(self.viewer.skins[box.name])
            mis = mismatch_of(data, lattice_box, blender_box)
            worst = max(worst, mis)
            self.say(f"AUDIT {box.name} data={box_text(data)} lattice={box_text(lattice_box)} blender={box_text(blender_box)} mismatch_mm={mis:.4f}")
        self.say(f"AUDIT worst_mm={worst:.4f}")
    def shoot(self, path, ortho):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if "scan" in bpy.data.objects:
            bpy.data.objects["scan"].hide_set(True)
        clear_selection()
        self._png(path)
        if ortho:
            self._ortho("top", path.with_name(path.stem + "-top" + path.suffix))
            self._ortho("end", path.with_name(path.stem + "-end" + path.suffix))
            self._ortho("front", path.with_name(path.stem + "-front" + path.suffix))
            self.viewer.look(tuple(args.view))
        self.say(f"SHOT path={path.as_posix()}")
    def _png(self, path):
        bpy.context.view_layer.update()
        with view3d():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            bpy.ops.screen.screenshot(filepath=str(Path(path).resolve()), check_existing=False)
    def _ortho(self, name, path):
        aim_view(self, name)
        self._png(path)
        self.say(f"SHOT path={path.as_posix()}")
def fail(text):
    sys.stderr.write(text)
    if "APP" in globals():
        APP.log.write(text)
        APP.log.flush()
        APP.log.close()
    os._exit(1)
class OpStart(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.live_start", "Start"
    def invoke(self, context, event):
        STATE["stop"] = False
        STATE["quit"] = False
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(Config.LIVE_TIMER_S, window=context.window)
        return {"RUNNING_MODAL"}
    def modal(self, context, event):
        return guard(lambda: self._modal(context, event))
    def _modal(self, context, event):
        if event.type == "ESC":
            STATE["stop"] = True
        if event.type == "TIMER" or (STATE["stop"] and not APP.pending):
            APP.update()
        if STATE["stop"] and not APP.pending:
            context.window_manager.event_timer_remove(self._timer)
            if STATE["quit"]:
                context.area.tag_redraw()
                bpy.app.timers.register(finish, first_interval=Config.SHOT_DELAY_S)
            return {"CANCELLED"}
        return {"PASS_THROUGH"}
class OpStop(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.live_stop", "Stop"
    def execute(self, context):
        STATE["stop"] = True
        return {"FINISHED"}
class Panel(bpy.types.Panel):
    bl_idname, bl_label = "VIEW3D_PT_forgecad_live", "ForgeCAD Live"
    bl_space_type, bl_region_type, bl_category, bl_order = "VIEW_3D", "UI", "ForgeCAD Live", -1
    @classmethod
    def poll(cls, context):
        return True
    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        col, col.scale_y = self.layout.column(align=True), Config.PANEL_SCALE
        for line in STATE["status"].split(" | "):
            col.label(text=line)
def guard(fn):
    try:
        return fn()
    except Exception:
        fail(traceback.format_exc())
def finish():
    def body():
        if args.shot:
            APP.shoot(args.shot, True)
        APP.log.flush()
        APP.log.close()
        bpy.ops.wm.quit_blender()
    guard(body)
def clear_selection():
    window, area, region = view_window()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = None
def begin():
    def body():
        window, area, region = view_window()
        area.spaces.active.show_region_ui = True
        clear_selection()
        for host in list(bpy.context.window_manager.windows):
            for pane in list(host.screen.areas):
                if pane.type != "OUTLINER":
                    continue
                with bpy.context.temp_override(window=host, area=pane):
                    bpy.ops.screen.area_close()
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.forgecad.live_start("INVOKE_DEFAULT")
    guard(body)
parser = argparse.ArgumentParser(prog="ForgeCAD")
parser.add_argument("build", nargs="?", choices=tuple(BUILDS))
for option in ("wind", "blower", "heat", "fire", "gravity", "start", "scan"):
    parser.add_argument("--" + option, action="store_true")
parser.add_argument("--cell", type=float, default=Config.WIND_CELL_MM)
parser.add_argument("--view", type=float, nargs=8, default=Config.LIVE_VIEW)
parser.add_argument("--stop-at", type=int)
parser.add_argument("--shot", type=Path)
parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
parser.add_argument("--replay", type=Path)
parser.add_argument("--frames", type=Path)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
if args.build == "scene" and args.cell == Config.WIND_CELL_MM:
    args.cell = 20.0
if args.stop_at and not args.start and not args.replay:
    sys.stderr.write("--stop-at requires --start\n")
    os._exit(2)
if args.fire and not args.heat and not args.replay:
    sys.stderr.write("--fire requires --heat\n")
    os._exit(2)
if not args.replay and not args.build:
    sys.stderr.write("build required\n")
    os._exit(2)
STATE = {"stop": False, "quit": False, "status": "idle", "drawn": False}
dismiss_splash()
APP = App()
for cls in (OpStart, OpStop, Panel):
    bpy.utils.register_class(cls)
if args.start or args.replay:
    bpy.app.timers.register(begin, first_interval=Config.START_DELAY_S)

