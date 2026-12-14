import argparse
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".warp"))
import bpy
import gpu
import numpy as np
import warp as wp
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector
class Config:
    WARP_DEVICE = "cuda:0"
    WIND_CELL_MM, REFERENCE_MS, WIND_MS = 40.0, 5.0, 5.0
    WIND_DIRECTION = (-1.0, 0.0, 0.0)
    GROUND_Z_MM = 0.0
    FRAME_END, GRAVITY_MS2 = 1_000_000, 9.81
    NU_AIR, U_LB, CS = 1.5e-5, 0.05, 0.14
    MARGIN_MM = {"up": 650.0, "down": 1600.0, "side": 450.0, "top": 550.0}
    SPONGE_MM, SPONGE_MAX = 300.0, 0.3
    DEAD = 0.2
    GROUND_MARGIN_MM, GROUND_THICK_MM, GRID_PAD_MM = 200.0, 100.0, 0.0
    POSE_POS_DIGITS, POSE_ROT_DIGITS, WALL_EPS = 1, 4, 1e-4
    LIVE_FPS, LIVE_TIMER_S, SHOT_DELAY_S, START_DELAY_S = 24, 0.02, 0.4, 3.0
    LIVE_VIEW = (0.256, 0.179, 0.22, 0.87789, 0.43240, 0.09092, 0.18460, 1.72264)
    SUN_ELEVATION_DEG, SUN_ROTATION_DEG, SUN_STRENGTH = 42.0, -35.0, 0.8
    AMBIENT_C, ENTHALPY_BINS = 20.0, 4096
    CALM_MARGIN_MM = {"up": 200.0, "down": 200.0, "side": 200.0, "top": 450.0}
    CALM_SPONGE_MM = 100.0
    ERGUN_A, ERGUN_B = 150.0, 1.75
    BED_NU = (2.0, 1.1, 0.6)
    TEMP_PALETTE = (
        (20, 0.125, 0.164, 0.23), (60, 0.075, 0.31, 0.51),
        (180, 0.04, 0.65, 0.62), (350, 0.95, 0.22, 0.045),
        (650, 1.0, 0.045, 0.005), (1000, 1.6, 0.32, 0.018),
        (1600, 2.0, 1.3, 0.35), (2600, 2.5, 2.4, 1.8))
    PANEL_SCALE, HEAT_MARK_C = 0.74, 350.0
    HEAT_CAP, HEAT_PX, ARROW_PX = 2500, 6.0, 3.0
    ARROW_COLOR = (0.15, 0.45, 0.95, 1.0)
    SKIN_ALPHA = 1.0
    SLICE_ALPHA, SLICE_RES = 0.55, 64
    SLICE_Z_MM = (90.0, 150.0, 240.0)
    FLOW_STEPS, FLOW_CELL = 12, 0.8
    FLOW_SPEED = (0.25, 1.0, 3.0)
    FLOW_COLOR = (
        (0.15, 0.45, 0.95, 0.85), (0.25, 0.75, 0.95, 0.9),
        (0.95, 0.8, 0.25, 1.0), (1.0, 1.0, 1.0, 1.0))
    VIEW_SPAN = 1.8
    ARROW_STRIDE, ARROW_CAP = 4, 200
    ARROW_EPS, AXIS_EPS, QUAT_EPS = 1e-8, 1e-8, 1e-8
    MARKER_MIN_MS = 0.025
    KELVIN, MM, HOUR_S, JET_MM, MIB = 273.15, 1000.0, 3600.0, 1e6, 1048576.0
    RESTITUTION, USE_MARGIN = 0.0, False
    LINEAR_DAMPING, ANGULAR_DAMPING = 0.0, 0.0
    USE_DEACTIVATION, USE_START_DEACTIVATED = False, False
    SCAN_SCALE_MM = 874.4958
    SCAN_RGBA = (0.55, 0.55, 0.55, 1.0)
    SCAN_ROTATION = (
        0.7151590670110168, 0.6976290443002910,
        0.0016108533543516, 0.0431118379574036)
    SCAN_SHIFT_MM = (337.4381072432, 145.5509710861, -124.3386556551)
    GATE_YAW_DEG = 3.0
    GATE_OFFSET_MM = 40.0
    GATE_YAW_BIAS_DEG = 0.0
    DROP_ANCHOR = False
    GATE_EDGE_Z0 = 80.0
    GATE_EDGE_Z1 = 40.0
    GATE_EDGE_PAD = 150.0
    SCAN_OBJ = (
        "%USERPROFILE%/Downloads/forge-videos-to-process/MeshroomCache/"
        "Texturing/c59c0d5ef2260fb2967dcc07691051037baf1420/texturedMesh.obj")
    W_REST, W_FACE, W_DIAG = 1.0 / 3.0, 1.0 / 18.0, 1.0 / 36.0
    FEQ1, FEQ2, FEQ3 = 3.0, 4.5, 1.5
    AUDIT_SLACK_MM = 1e-3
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
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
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
            direction = (1.0 - ease) * unit(earlier.direction) + ease * unit(later.direction)
            speed = (1.0 - ease) * earlier.speed + ease * later.speed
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
    dw = w1 * cw - x1 * cx - y1 * cy - z1 * cz
    dx = w1 * cx + x1 * cw + y1 * cz - z1 * cy
    dy = w1 * cy - x1 * cz + y1 * cw + z1 * cx
    dz = w1 * cz + x1 * cy - y1 * cx + z1 * cw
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
    centre = np.array(centre_of(box, pose), float)
    half = np.array((box.dx, box.dy, box.dz), float) / 2.0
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
@dataclass(frozen=True, slots=True)
class Region:
    name: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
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
    (20, 439.8), (100, 487.6), (200, 529.8), (300, 564.7), (400, 605.9),
    (500, 666.5), (600, 760.2), (650, 813.8), (700, 1008.2), (720, 1388.3),
    (730, 2291.2), (733, 3266.4), (734, 3916.5), (735, 5000), (736, 4109),
    (737, 3515), (740, 2525), (750, 1482.9), (760, 1159.5), (800, 803.3),
    (850, 694.7), (900, 650), (1200, 650))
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
    ("A1", 0, 0, 0, 114, 64, 230), ("B1", 116, 0, 0, 114, 64, 230),
    ("C1", 0, 0, 230, 230, 64, 114), ("D1", 0, 0, 344, 230, 64, 114),
    ("A2", 232, 0, 0, 114, 64, 230), ("B2", 348, 0, 0, 114, 64, 230),
    ("C2", 232, 0, 230, 230, 64, 114), ("D2", 232, 0, 344, 230, 64, 114),
    ("A3", 464, 0, 0, 114, 64, 230), ("A1'", 0, 294, 0, 114, 64, 230),
    ("B1'", 116, 294, 0, 114, 64, 230), ("C1'", 0, 294, 230, 230, 64, 114),
    ("D1'", 0, 294, 344, 230, 64, 114), ("A2'", 232, 294, 0, 114, 64, 230),
    ("B2'", 348, 294, 0, 114, 64, 230), ("C2'", 232, 294, 230, 230, 64, 114),
    ("D2'", 232, 294, 344, 230, 64, 114), ("A3'", 464, 294, 0, 114, 64, 230),
    ("F1", 0, 64, 0, 114, 230, 64), ("F2", 116, 64, 0, 114, 230, 64),
    ("F3", 232, 64, 0, 114, 230, 64), ("F4", 348, 64, 0, 114, 230, 64),
    ("F5", 464, 64, 0, 114, 230, 64), ("E1", -66, 6, 0, 64, 114, 230),
    ("E2", -66, 122, 0, 64, 114, 230), ("E3", -66, 238, 0, 64, 114, 230),
    ("E4", -66, 64, 230, 64, 230, 114), ("E5", -66, 64, 344, 64, 230, 114))
BRICKS = tuple(Box(name, x, y, z, dx, dy, dz, P_BRICK) for name, x, y, z, dx, dy, dz in BRICK_ROWS)
ANCHOR = tuple(row[0] for row in BRICK_ROWS)
def anchor_boxes(build):
    wanted = set(ANCHOR)
    return tuple(box for box in build.boxes if box.name in wanted)
def anchor_span(boxes):
    los = []
    his = []
    centres = []
    for box in boxes:
        lo, hi = aabb_of(box, rest_pose(box))
        los.append(lo)
        his.append(hi)
        centres.append(centre_of(box, rest_pose(box)))
    return np.min(los, 0), np.max(his, 0), np.mean(centres, 0)
def place_scan(rotation, shift_mm, scale_mm, centre_mm):
    quat = Quaternion((rotation[0], rotation[1], rotation[2], rotation[3]))
    shift = Vector((shift_mm[0], shift_mm[1], shift_mm[2])) / Config.MM
    if Config.GATE_YAW_BIAS_DEG != 0.0:
        turn = Quaternion((0.0, 0.0, 1.0), math.radians(Config.GATE_YAW_BIAS_DEG))
        centre = Vector((centre_mm[0], centre_mm[1], centre_mm[2])) / Config.MM
        quat = turn @ quat
        shift = centre + turn @ (shift - centre)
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
    folded = []
    step = max(len(loops) // 60000, 1)
    for index in range(0, len(loops), step):
        tri = loops[index]
        for slot in (0, 1):
            edge = world[tri[slot + 1]] - world[tri[slot]]
            length = float(np.linalg.norm(edge))
            if abs(edge[2]) >= 0.25 * max(length, 1e-6):
                continue
            mid = (world[tri[slot]] + world[tri[slot + 1]]) * 0.5
            if mid[2] <= lo[2] + Config.GATE_EDGE_Z0 or mid[2] >= hi[2] - Config.GATE_EDGE_Z1:
                continue
            if mid[0] < lo[0] - Config.GATE_EDGE_PAD or mid[0] > hi[0] + Config.GATE_EDGE_PAD:
                continue
            if mid[1] < lo[1] - Config.GATE_EDGE_PAD or mid[1] > hi[1] + Config.GATE_EDGE_PAD:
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
    field = np.asarray(matrix, np.float32)
    void = np.asarray(por, np.float32)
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
def solved_build(build, scan):
    if not scan or not Config.DROP_ANCHOR:
        return build
    skip = set(ANCHOR)
    boxes = tuple(box for box in build.boxes if box.name not in skip)
    return Build(boxes, build.regions, build.holes, build.wind)
def voxel_shell(world, tris, lo, dx, n):
    mask = np.zeros(int(np.prod(n)), np.uint8)
    floor = np.full((int(n[0]), int(n[1])), np.iinfo(np.int32).max, np.int32)
    origin = np.asarray(lo, np.float64)
    step = float(dx)
    shape = np.asarray(n, np.int32)
    for start in range(0, len(tris), 200000):
        tri = world[tris[start:start + 200000]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        nz = np.abs(normal[:, 2]) / np.maximum(area, 1e-12)
        mins = tri.min(axis=1)
        maxs = tri.max(axis=1)
        ilo = np.floor((mins - origin) / step).astype(np.int32)
        ihi = np.floor((maxs - origin) / step).astype(np.int32)
        inside = np.all(ihi >= 0, axis=1) & np.all(ilo < shape, axis=1)
        ilo = np.clip(ilo, 0, shape - 1)
        ihi = np.clip(ihi, 0, shape - 1)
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
            vertical = nz[index] < 0.55 and (maxs[index, 2] - mins[index, 2]) > step * 0.5
            xs = range(int(ilo[index, 0]), int(ihi[index, 0]) + 1)
            ys = range(int(ilo[index, 1]), int(ihi[index, 1]) + 1)
            zs = range(int(ilo[index, 2]), int(ihi[index, 2]) + 1)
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
        total = int(counts.sum())
        starts = np.cumsum(counts) - counts
        xrep = np.repeat(xs, counts)
        yrep = np.repeat(ys, counts)
        zrep = np.arange(total) - np.repeat(starts, counts)
        mask[xrep + int(shape[0]) * (yrep + int(shape[1]) * zrep)] = 1
    return mask
PIT = Region("pit", 0, 64, 64, 578, 230, 394)
INLET = Region("inlet", -160, 159, 100, 20, 40, 40)
TIP = Region("tip", 60, 159, 100, 20, 40, 40)
FUEL = Region("fuel", 20, 64, 64, 280, 230, 120)
PLUME = Region("plume", 20, 64, 184, 280, 230, 274)
FULL_REGIONS = (PIT, INLET, TIP, FUEL, PLUME)
FULL_ZONE = Zone(20, 120, 64, 140, 120, 120, 1000)
DEMO_ZONE = Zone(20, 64, 64, 280, 230, 120, 1000)
FAN = Box("fan", -240, 119, 60, 80, 120, 120, P_FAN, outlet=(-160, 179, 120), flow_m3_h=10)
def tube_box(name, blower, tip, part, fan):
    outlet = fan.outlet
    dx, dy, dz = (b - a for a, b in zip(outlet, tip))
    yaw = math.atan2(dy, dx) / 2
    tilt = math.atan2(math.hypot(dx, dy), dz) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = math.cos(tilt), math.sin(tilt)
    outer = PARTS[part].outer_mm
    length = math.hypot(dx, dy, dz)
    size = (outer, outer, length)
    corner = tuple((a + b - h) / 2 for a, b, h in zip(outlet, tip, size))
    rotation = (c * u, -s * v, c * v, s * u)
    return Box(name, *corner, *size, part, rotation, blower=blower)
TUYERE = tube_box("tuyere", "fan", (60, 179, 120), P_TUBE, FAN)
E2_HOLE = (Hole("E2", "tuyere", 36),)
def bed_box(zone):
    return Box("bed", 20, 64, 64, 280, 230, 120, P_BED, zones=(zone,))
LUMP = Box("lump", 266, 156, 1100, 46, 46, 46, P_LUMP, dynamic=True)
PIECES = (
    Box("p0", 80, 70, 620, 96, 96, 96, P_BED, dynamic=True, zones=(Zone(80, 70, 620, 96, 96, 96, 800),)),
    Box("p1", 180, 70, 820, 96, 96, 96, P_BED, dynamic=True),
    Box("p2", 80, 180, 980, 96, 96, 96, P_BED, dynamic=True),
    Box("p3", 200, 160, 700, 96, 96, 96, P_BED, dynamic=True, zones=(Zone(200, 160, 700, 96, 96, 96, 900),)),
    Box("p4", 100, 180, 1100, 96, 96, 96, P_BED, dynamic=True),
    Box("p5", 220, 80, 900, 96, 96, 96, P_BED, dynamic=True))
DEMO_WIND = (
    Wind(0, 2.5, (-1, 0, 0)), Wind(2, 3.5, (-0.7, 0.7, 0)),
    Wind(4, 2.0, (0, 1, 0)), Wind(6, 4.0, (0.6, 0.8, 0)),
    Wind(8, 2.5, (-0.2, 1, 0)), Wind(10, 3.0, (0, 1, 0)))
V2 = Build(BRICKS, (PIT,))
FULL = Build(BRICKS + (FAN, TUYERE, bed_box(FULL_ZONE)), FULL_REGIONS, E2_HOLE)
SCENE = Build(
    BRICKS + (FAN, TUYERE, bed_box(DEMO_ZONE)) + PIECES, FULL_REGIONS, E2_HOLE, DEMO_WIND)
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
    nx, ny = int(n[0]), int(n[1])
    flat = np.asarray(flat, np.int64)
    return flat % nx, (flat // nx) % ny, flat // (nx * ny)
def encode(x, y, z, n):
    return x + int(n[0]) * (y + int(n[1]) * z)
def flat_index(grid, n):
    return np.ravel_multi_index(np.asarray(grid, np.int64).T[::-1], (int(n[2]), int(n[1]), int(n[0])))
def fill_box(owner, tag, box, pose, lo, dx, n):
    centre = np.array(centre_of(box, pose), np.float64)
    half = np.array((box.dx, box.dy, box.dz), np.float64) / 2.0
    axes = axes_of(pose[3:])
    reach = np.abs(axes).T @ half
    lo_i = np.clip(np.floor((centre - reach - lo) / dx).astype(int) - 1, 0, n)
    hi_i = np.clip(np.ceil((centre + reach - lo) / dx).astype(int) + 1, 0, n)
    if np.any(lo_i >= hi_i):
        return
    zi, yi, xi = np.mgrid[lo_i[2]:hi_i[2], lo_i[1]:hi_i[1], lo_i[0]:hi_i[0]]
    lo_m = (np.asarray(lo, np.float64) / Config.MM).astype(np.float32)
    dx_m = np.float32(float(dx) / Config.MM)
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
        part = PARTS[pipe.part]
        source = build.boxes[names[pipe.blower]]
        pose = poses[pipe_i]
        axis = np.array(rotate(pose[3:], (0.0, 0.0, 1.0)), float)
        centre = np.array(centre_of(pipe, pose), float)
        start = centre - axis * pipe.dz / 2.0
        end = start + axis * pipe.dz
        area = math.pi * (part.inner_mm / 2.0) ** 2
        pad = pipe.dx / 2.0 + 2.0 * dx
        lower = np.clip(np.floor((np.minimum(start, end) - pad - lo) / dx).astype(int), 0, n)
        upper = np.clip(np.ceil((np.maximum(start, end) + pad - lo) / dx).astype(int), 0, n)
        if np.any(lower >= upper):
            continue
        grid = np.indices(tuple(int(v) for v in (upper - lower))).reshape(3, -1).T + lower
        offset = lo + (grid + 0.5) * dx - start
        along = offset @ axis
        radius = np.linalg.norm(offset - np.outer(along, axis), axis=1)
        inside = (along >= 0.0) & (along < pipe.dz)
        ids = flat_index(grid, n)
        for hole in build.holes:
            if hole.pipe != pipe.name or hole.host not in names:
                continue
            host = names[hole.host] + 1
            cut = inside & (radius < hole.diameter_mm / 2.0) & (owner[ids] == host)
            owner[ids[cut]] = 0
        dominant = int(np.argmax(np.abs(axis)))
        step = int(np.sign(axis[dominant])) or 1
        layers = np.unique(grid[inside & (radius <= dx), dominant])[::step]
        inner = part.inner_mm / 2.0
        rings = []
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
    inlet = np.zeros(owner.shape, np.float32)
    jet = np.zeros((owner.size, 3), np.float32)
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
    lo_c = lo + np.array((x.min(), y.min(), z.min()), float) * dx
    hi_c = lo + np.array((x.max() + 1, y.max() + 1, z.max() + 1), float) * dx
    return lo_c, hi_c
def skin_of(lo, dx, n, indices):
    indices = np.asarray(indices, np.int64)
    empty_v = np.zeros((0, 3), np.float32)
    empty_f = np.zeros((0, 3), np.int32)
    empty_c = np.zeros(0, np.int64)
    if indices.size == 0:
        return empty_v, empty_f, empty_c
    x, y, z = decode(indices, n)
    origin_i = np.array((x.min(), y.min(), z.min()), np.int64)
    dims = np.array((x.max(), y.max(), z.max()), np.int64) - origin_i + 1
    grid = np.zeros((int(dims[2]), int(dims[1]), int(dims[0])), np.uint8)
    grid[z - origin_i[2], y - origin_i[1], x - origin_i[0]] = 1
    origin = lo + origin_i * dx
    chunks, cells = [], []
    nx_g = int(dims[0])
    ny_g = int(dims[1])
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
            wx = xx + origin_i[0]
            wy = yy + origin_i[1]
            wz = zz + origin_i[2]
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
def k_step(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int),
           sfull: wp.array(dtype=float), spres: wp.array(dtype=float), tau0: float, cs: float,
           uin: wp.vec3, far: int, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int),
           w: wp.array(dtype=float), opp: wp.array(dtype=int), uwall: wp.array(dtype=wp.vec3),
           live_rho: wp.array(dtype=float), T: wp.array(dtype=float), gas: wp.vec4, gravity: float,
           resistance: wp.array(dtype=wp.vec2), mat: wp.array(dtype=int), porosity: wp.array(dtype=float),
           inlet: wp.array(dtype=float), to_density: float, meter: wp.array(dtype=int),
           flux: wp.array(dtype=wp.vec3), oxygen: wp.array(dtype=float), adv: wp.array(dtype=wp.vec4),
           vent: wp.array(dtype=float), cp: float, jet: wp.array(dtype=wp.vec3),
           enthalpy: wp.array(dtype=float)):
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
def k_refill(n: wp.vec3i, freed: wp.array(dtype=int), prev: wp.array(dtype=int),
             uu: wp.array(dtype=wp.vec3), f: wp.array(dtype=float), g: wp.array(dtype=float),
             cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int),
             wgt: wp.array(dtype=float)):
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
def properties(eps: wp.array(dtype=float), mat: wp.array(dtype=int), bins: wp.array(dtype=float),
               table: wp.array2d(dtype=wp.vec2), gas: wp.vec4, ambient: float,
               E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64),
               T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float),
               Ks: wp.array(dtype=float), fire: int, oxygen: wp.array(dtype=wp.float64),
               O: wp.array(dtype=float), gas_bin: float, gas_temps: wp.array(dtype=float),
               enthalpy: wp.array(dtype=float)):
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
def transport(n: wp.vec3i, dx: float, dt: float, capacity: float, ambient: float, ul: float,
              u: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), eps: wp.array(dtype=float),
              T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float),
              Ks: wp.array(dtype=float), E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64),
              adv: wp.array(dtype=wp.vec4), fluid: wp.vec4, nu: wp.vec3, bed: wp.array(dtype=wp.vec2),
              reaction: wp.array(dtype=wp.vec3), fire: int, chem: wp.vec3, inlet: wp.array(dtype=float),
              oxygen: wp.array(dtype=wp.float64), O: wp.array(dtype=float), totals: wp.array(dtype=wp.vec4),
              ledger: wp.array(dtype=wp.vec4d)):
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
    count = Config.ENTHALPY_BINS
    bins = np.ones(len(MATERIALS))
    table = np.zeros((len(MATERIALS), count, 2))
    for mid, item in enumerate(MATERIALS):
        if mid == AIR:
            continue
        cp = item.cp_curve or ((ambient, item.cp),)
        k = item.k_curve or ((ambient, item.k),)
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
    small = np.asarray(celsius, np.float32).astype(np.float16).astype(np.float32)
    full = heat_index(np.asarray(celsius, np.float32).ravel(), np.asarray(solid, bool).ravel(), Config.HEAT_CAP)
    packed = heat_index(small.ravel(), np.asarray(solid, bool).ravel(), Config.HEAT_CAP)
    same = full.shape == packed.shape and np.array_equal(np.sort(full), np.sort(packed))
    if same:
        return np.asarray(celsius, np.float32).astype(np.float16), np.float16
    return np.asarray(celsius, np.float32), np.float32
class Lattice:
    def __init__(self, build, cell_mm, wind, heat, blower, fire, gravity, shell):
        self.fire, self.gravity, self.blower, self.wind = fire, gravity, blower, wind
        self.thermal = None
        self.primed = False
        self.built = False
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError(Config.WARP_DEVICE)
        self.device = wp.get_device(Config.WARP_DEVICE)
        if not wp.is_device_available(self.device):
            raise RuntimeError(Config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build = build
        self.boxes = build.boxes
        self.wind_keys = build.wind if wind else ()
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
        self.raster_s = 0.0
        self.launch_s = 0.0
        self.heat_s = 0.0
        self.copy_s = 0.0
        self.launched_at = time.perf_counter()
        self.done = wp.Event()
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid = wp.zeros(self.cells, dtype=int)
        self.owner = wp.zeros(self.cells, dtype=int)
        self.mat = wp.zeros(self.cells, dtype=int)
        mats = [PARTS[box.part].material for box in self.boxes]
        voids = [
            MATERIALS[PARTS[box.part].material].voidage if PARTS[box.part].shape == "porous" else 0.0
            for box in self.boxes]
        if self.scan_mask.size:
            mats.append(SURROUNDINGS)
            voids.append(0.0)
        self.ids = np.array([AIR] + mats, np.int32)
        self.entry = np.array([1.0] + voids, np.float32)
        self.live_rho = wp.ones(self.cells, dtype=float)
        self.uwall = wp.zeros(self.cells, dtype=wp.vec3)
        self.acc = wp.zeros(self.cells, dtype=wp.vec4)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
        self.porosity = wp.zeros(self.cells, dtype=float)
        self.inlet = wp.zeros(self.cells, dtype=float)
        self.jet = wp.zeros(self.cells, dtype=wp.vec3)
        self.enthalpy = wp.zeros(self.cells, dtype=float)
        self.resistance = wp.array(self._drag(), dtype=wp.vec2)
        self._sponges(self.uin)
        self.pose = [rest_pose(box) for box in self.boxes]
        self.old_pose = ()
        self.dynamic = [i for i, box in enumerate(self.boxes) if box.dynamic]
        self.vox_key = ()
        self.vlin = np.zeros((len(self.boxes), 3), np.float32)
        self.omg = np.zeros((len(self.boxes), 3), np.float32)
        self.owner_np = np.zeros(self.cells, np.int32)
        self.eps = np.ones(self.cells, np.float32)
        self.cells_of = [np.zeros(0, np.int64) for _ in self.boxes]
        self.solid_count = 0
        self.steps = 0
        self.set_geometry({})
        cu = np.asarray(C, float) @ np.asarray(self.uin, float)
        speed = float(np.dot(self.uin, self.uin))
        feq = np.asarray(W, float) * (1 + Config.FEQ1 * cu + Config.FEQ2 * cu ** 2 - Config.FEQ3 * speed)
        field = np.repeat(feq.astype(np.float32), self.cells).reshape(len(C), self.cells)
        field[:, self.solid.numpy() == 1] = 0
        self.f = wp.array(field.ravel(), dtype=float)
        self.g = wp.array(field.ravel(), dtype=float)
        self.primed = True
        gas = MATERIALS[AIR]
        self.gas = wp.vec4(
            Config.AMBIENT_C + Config.KELVIN, gas.t0_k, gas.s_mu,
            3 * gas.mu0 * self.dt / (gas.density * self.dx ** 2))
        self.temperature = np.full(self.cells, Config.AMBIENT_C, np.float32)
        self.matrix_c = np.full(self.cells, Config.AMBIENT_C, np.float32)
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
            centre = np.array(centre_of(box, rest_pose(box)), float)
            half = np.array((box.dx, box.dy, box.dz), float) / 2.0
            radii.append(np.abs(axes_of(box.rotation)).T @ half)
            centres.append(centre)
        centres = np.stack(centres, 0)
        radii = np.stack(radii, 0)
        self.blo = (centres - radii).min(0)
        self.bhi = (centres + radii).max(0)
        dx = float(cell_mm)
        margin, sponge = dict(Config.MARGIN_MM), Config.SPONGE_MM
        if not self.wind:
            margin, sponge = dict(Config.CALM_MARGIN_MM), Config.CALM_SPONGE_MM
            top = max(box.z + box.dz for box in self.boxes)
            margin["top"] = max(margin["top"], top - self.bhi[2] + dx)
        if self.swings:
            left = np.array([margin["down"], margin["down"], 0.0])
            right = np.array([margin["down"], margin["down"], margin["top"]], float)
        else:
            direction = np.array(Config.WIND_DIRECTION, float)
            left = np.where(direction < 0, margin["down"], np.where(direction > 0, margin["up"], margin["side"]))
            right = np.where(direction > 0, margin["down"], np.where(direction < 0, margin["up"], margin["side"]))
            right = np.array(right, float)
            right[2] = margin["top"]
        lo = np.floor((self.blo - left - sponge - Config.GRID_PAD_MM) / dx) * dx
        lo[2] = Config.GROUND_Z_MM
        n = np.ceil((self.bhi + right + sponge + Config.GRID_PAD_MM - lo) / dx).astype(int)
        self.lo_mm = lo.astype(float)
        self.dx_mm = dx
        self.dx = dx / Config.MM
        self.n = n
        self.cells = int(n.prod())
    def _clock(self):
        self.dt = Config.U_LB * self.dx / self.scale_ms
        self.ul = self.dx / self.dt
        self.tau0 = 0.5 + 3 * Config.NU_AIR * self.dt / self.dx ** 2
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
            pressure = self._ramp(np.maximum.reduce(outflow), thick)
            full = self._ramp(np.minimum.reduce(inflow), thick)
        self.spres = wp.array(np.ascontiguousarray(pressure, np.float32).ravel(), dtype=float)
        self.sfull = wp.array(np.ascontiguousarray(full, np.float32).ravel(), dtype=float)
    def _walls(self):
        linear = np.zeros((len(self.pose), 3), np.float32)
        angular = np.zeros((len(self.pose), 3), np.float32)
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
        self.built = True
        self.vox_key = key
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
        freed = np.flatnonzero((prev == 1) & (new == 0))
        self.solid_prev = new.copy()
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
        heat = self.thermal
        started = time.perf_counter()
        heat_s = 0.0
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
        self.heat_s = heat_s
        self.launch_s = time.perf_counter() - started - heat_s
        self.launched_at = time.perf_counter()
        wp.record_event(self.done)
    def fields(self):
        mark = time.perf_counter()
        nx, ny, nz = (int(v) for v in self.n)
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        velocity = self.uu.numpy().reshape(nz, ny, nx, 3)
        rho = self.live_rho.numpy().reshape(nz, ny, nx)
        if self.thermal:
            kelvin = np.float32(Config.KELVIN)
            self.temperature = self.thermal.T.numpy().reshape(solid.shape) - kelvin
            self.matrix_c = self.thermal.Ts.numpy().reshape(solid.shape) - kelvin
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
        result = {}
        limit = Config.DEAD * Config.REFERENCE_MS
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
        gas = MATERIALS[AIR]
        self.e = engine
        self.t0 = Config.AMBIENT_C + Config.KELVIN
        self.rho = gas.pressure / (gas.r * self.t0)
        self.gas = wp.vec4(self.rho * gas.cp, gas.k0, gas.t0_k, gas.s_k)
        curve = gas.cp_curve or ((Config.AMBIENT_C, gas.cp),)
        temps_c = np.linspace(
            Config.AMBIENT_C, max(curve[-1][0], Config.AMBIENT_C + 1), Config.ENTHALPY_BINS)
        cpv = np.interp(temps_c, *zip(*curve)) * self.rho
        vol = np.r_[0, np.cumsum((cpv[1:] + cpv[:-1]) * np.diff(temps_c) * 0.5)]
        self.gas_bin = float(vol[-1] / (Config.ENTHALPY_BINS - 1))
        self.gas_kelvin = np.interp(
            np.linspace(0, vol[-1], Config.ENTHALPY_BINS), vol, temps_c) + Config.KELVIN
        self.gas_temps = wp.array(self.gas_kelvin.astype(np.float32), dtype=float)
        self.bins_np, self.table_np = enthalpy_table(Config.AMBIENT_C)
        self.bins = wp.array(self.bins_np, dtype=float)
        self.table = wp.array(self.table_np, dtype=wp.vec2)
        self.owner = engine.owner.numpy()
        energy = np.zeros(engine.cells)
        gas_energy = np.zeros(engine.cells)
        porosity = engine.porosity.numpy()
        for idx, box in enumerate(engine.boxes, 1):
            cells = np.flatnonzero(self.owner == idx)
            for zone in box.zones:
                pos = (np.array(np.unravel_index(cells, engine.n[::-1])).T[:, ::-1] + 0.5)
                pos = pos * engine.dx_mm + engine.lo_mm
                low = np.array((zone.x, zone.y, zone.z), float)
                span = np.array((zone.dx, zone.dy, zone.dz), float)
                mask = cells[np.all((pos >= low) & (pos < low + span), axis=1)]
                self._store(energy, mask, zone.initial_c, PARTS[box.part].material)
                gas_energy[mask] = porosity[mask] * self._gas_joules(zone.initial_c)
        self.E = wp.array(gas_energy, dtype=wp.float64)
        self.H = wp.array(energy * (1.0 - porosity), dtype=wp.float64)
        self.T = wp.zeros(engine.cells, dtype=float)
        self.K = wp.zeros(engine.cells, dtype=float)
        self.Ts = wp.zeros(engine.cells, dtype=float)
        self.Ks = wp.zeros(engine.cells, dtype=float)
        self.outlet = wp.zeros(engine.cells, dtype=float)
        self.adv = wp.zeros(engine.cells, dtype=wp.vec4)
        self.fluid = wp.vec4(self.rho, gas.mu0, gas.t0_k, gas.s_mu)
        self.chem = wp.vec3(self.rho * gas.oxygen, gas.j_kg_o2, gas.diffusivity)
        self.nu = wp.vec3(*Config.BED_NU)
        bed = np.zeros((len(MATERIALS), 2))
        reaction = np.zeros((len(MATERIALS), 3))
        for mid, item in enumerate(MATERIALS):
            if item.diameter > 0.0:
                bed[mid] = item.diameter, item.density * item.lhv / self.chem[1]
            if item.rate > 0:
                reaction[mid] = item.ignition_c + Config.KELVIN, item.hot_c + Config.KELVIN, item.rate
        self.bed = wp.array(bed, dtype=wp.vec2)
        self.reaction = wp.array(reaction, dtype=wp.vec3)
        oxygen = porosity * self.chem[0] if engine.fire else np.empty(0)
        self.oxygen = wp.array(oxygen, dtype=wp.float64)
        self.O = wp.zeros(len(oxygen), dtype=float)
        self.totals = wp.zeros(len(oxygen), dtype=wp.vec4)
        self.ledger = wp.zeros(engine.cells if engine.fire else 1, dtype=wp.vec4d)
        self.initial_O = float(oxygen.sum()) * engine.dx ** 3 if engine.fire else 0.0
        self.remapped_O = 0.0
        self.last_burn = 0.0
        self.last_t = 0.0
        self.power = 0.0
        self.properties()
    def _store(self, energy, cells, celsius, mid):
        temperatures = self.table_np[mid, :, 0]
        value = celsius + Config.KELVIN
        j = np.clip(np.searchsorted(temperatures, value) - 1, 0, len(temperatures) - 2)
        span = temperatures[j + 1] - temperatures[j]
        frac = (value - temperatures[j]) / span
        energy[cells] = self.bins_np[mid] * (j + frac)
    def _gas_joules(self, celsius):
        value = celsius + Config.KELVIN
        temps = self.gas_kelvin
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
        owner = engine.owner.numpy()
        energy = self.H.numpy()
        gas = self.E.numpy()
        moved = owner != self.owner
        new = energy.copy()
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
            oxygen = self.oxygen.numpy()
            fresh = engine.porosity.numpy()[moved] * self.chem[0]
            self.remapped_O += (fresh - oxygen[moved]).sum() * engine.dx ** 3
            oxygen[moved] = fresh
            self.oxygen.assign(oxygen)
        self.properties()
    def report(self):
        engine, vol = self.e, self.e.dx ** 3
        air, vent, used, blower = self.ledger.numpy().sum(axis=0) * vol
        delta = self.oxygen.numpy().sum() * vol - self.initial_O
        err = air + blower - vent - used + self.remapped_O - delta
        burn = used * self.chem[1]
        t = engine.steps * engine.dt
        if t > self.last_t:
            self.power = (burn - self.last_burn) / (t - self.last_t)
            self.last_t, self.last_burn = t, burn
        return {"Q_W": self.power, "O2_burn_kg": used, "O2_error_kg": err}
def rgba_material(name, rgba):
    material = bpy.data.materials.new(name)
    material.diffuse_color = rgba
    material.use_nodes = True
    material.surface_render_method = "BLENDED"
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgba[:3], 1.0)
    bsdf.inputs["Alpha"].default_value = rgba[3]
    return material
def skin_material():
    material = bpy.data.materials.new("skin")
    material.use_nodes = True
    material.surface_render_method = "BLENDED"
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes["Principled BSDF"]
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Col"
    links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(color.outputs["Alpha"], bsdf.inputs["Alpha"])
    return material
def slice_material(image):
    material = bpy.data.materials.new(image.name)
    material.use_nodes = True
    material.surface_render_method = "BLENDED"
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes["Principled BSDF"]
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Emission Strength"].default_value = Config.SLICE_ALPHA
    return material
def fluid_color(values):
    span = max(Config.HEAT_MARK_C * 2.0 - Config.AMBIENT_C, 1.0)
    tone = np.clip((np.asarray(values, np.float32) - Config.AMBIENT_C) / span, 0.0, 1.0)
    blue = np.array(Config.FLOW_COLOR[0][:3], np.float32)
    white = np.ones(3, np.float32)
    rgb = blue + (white - blue) * tone[..., None]
    alpha = np.full(tone.shape + (1,), Config.SLICE_ALPHA, np.float32)
    return np.concatenate((rgb, alpha), axis=-1).astype(np.float32)
def view_window():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
    return window, area, region
def view3d():
    window, area, region = view_window()
    return bpy.context.temp_override(window=window, area=area, region=region)
def dismiss_splash():
    prefs = bpy.context.preferences
    prefs.view.show_splash = False
    if prefs.is_dirty:
        prefs.is_dirty = False
    for window in list(bpy.context.window_manager.windows):
        screen = window.screen
        areas = [area.type for area in screen.areas] if screen else []
        if "VIEW_3D" not in areas and len(bpy.context.window_manager.windows) > 1:
            with bpy.context.temp_override(window=window):
                bpy.ops.wm.window_close()
def world(scene):
    scene.render.engine = "BLENDER_EEVEE"
    sky = scene.world or bpy.data.worlds.new("World")
    scene.world = sky
    sky.use_nodes = True
    nodes, links = sky.node_tree.nodes, sky.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexSky")
    tex.sky_type = "MULTIPLE_SCATTERING"
    tex.sun_elevation = math.radians(Config.SUN_ELEVATION_DEG)
    tex.sun_rotation = math.radians(Config.SUN_ROTATION_DEG)
    back, out = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeOutputWorld")
    back.inputs["Strength"].default_value = Config.SUN_STRENGTH
    links.new(tex.outputs["Color"], back.inputs["Color"])
    links.new(back.outputs["Background"], out.inputs["Surface"])
def cube_mesh(dx, dy, dz):
    hx, hy, hz = dx / (2.0 * Config.MM), dy / (2.0 * Config.MM), dz / (2.0 * Config.MM)
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return verts, faces
def cylinder_mesh(radius_mm, length_mm, segments):
    radius = radius_mm / (2.0 * Config.MM)
    height = length_mm / (2.0 * Config.MM)
    ring = [
        (math.cos(math.tau * i / segments) * radius, math.sin(math.tau * i / segments) * radius)
        for i in range(segments)]
    verts = [(x, y, -height) for x, y in ring] + [(x, y, height) for x, y in ring]
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j, segments + i))
    faces.append(tuple(range(segments)))
    faces.append(tuple(range(2 * segments - 1, segments - 1, -1)))
    return verts, faces
class View:
    def __init__(self):
        self.skins = {}
        self.tokens = {}
        self.corners = {}
        self.arrow_pos = np.zeros((0, 3), np.float32)
        self.heat_pos = np.zeros((0, 3), np.float32)
        self.heat_color = np.zeros((0, 4), np.float32)
        self.focus = (0.0, 0.0, 0.0)
        self.span = 2.0
        self.lo = np.zeros(3)
        self.dx = 1.0
        self.n = np.ones(3, int)
        self.skin_mat = None
        self.gate = (0.0, 0.0)
        self.slices = []
        self.flow = []
    def clear(self):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    def prepare(self, build, scan, pose):
        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.length_unit = "MILLIMETERS"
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
        lo = np.min(los, 0)
        hi = np.max(his, 0)
        self.focus = tuple((lo + hi) / (2.0 * Config.MM))
        self.span = float(np.max(hi - lo) / Config.MM) * Config.VIEW_SPAN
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
        ground.name = "ground"
        ground.dimensions = ((x1 - x0) / Config.MM, (y1 - y0) / Config.MM, thick / Config.MM)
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
        obj = bpy.context.view_layer.objects.active
        obj.name = "scan"
        obj.data.materials.clear()
        obj.data.materials.append(bpy.data.materials["grey"])
        boxes = anchor_boxes(build)
        lo, hi, centre = anchor_span(boxes)
        obj.matrix_world = place_scan(pose[0], pose[1], pose[2], centre)
        self.focus = tuple(centre / Config.MM)
        self.span = float(np.max(hi - lo) / Config.MM) * Config.VIEW_SPAN
        coords = np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get("co", coords)
        co = coords.reshape(-1, 3)
        mat = np.array(obj.matrix_world, float)
        world = (co @ mat[:3, :3].T + mat[:3, 3]) * Config.MM
        offset, lo, hi = score_scan(world, boxes)
        loops = []
        step = max(len(obj.data.polygons) // 60000, 1)
        for index in range(0, len(obj.data.polygons), step):
            verts = obj.data.polygons[index].vertices
            loops.append((int(verts[0]), int(verts[1]), int(verts[2])))
        yaw = edge_yaw(world, loops, lo, hi)
        self.gate = (yaw, offset)
        mesh = obj.data
        mesh.calc_loop_triangles()
        flat = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", flat)
        self.scan_world = world
        self.scan_tris = flat.reshape(-1, 3)
    def look(self, view):
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != "VIEW_3D":
                    continue
                space = area.spaces.active
                space.overlay.show_overlays = False
                space.show_gizmo = False
                space.shading.type = "MATERIAL"
                space.shading.color_type = "MATERIAL"
                space.shading.show_backface_culling = False
                space.region_3d.view_perspective = "PERSP"
                space.region_3d.view_location = view[:3]
                space.region_3d.view_rotation = view[3:7]
                space.region_3d.view_distance = view[7]
        scene = bpy.context.scene
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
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
            attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
            rgba = colors(corners)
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
        self._slices(np.maximum(celsius, matrix), lo, dx, n)
        self.flow = []
        if draw_flow:
            self._flow(velocity_m, solid, lo, dx)
        flat_c = np.asarray(celsius, np.float32).ravel()
        flat_solid = np.asarray(solid, bool).ravel()
        idx = heat_index(flat_c, flat_solid, Config.HEAT_CAP)
        if idx.size == 0:
            return np.zeros((0, 3), np.float32)
        return centres_mm(idx, lo, dx, n)
    def _slices(self, celsius, lo, dx, n):
        if len(self.slices) == 0:
            self._make_slices(lo, dx, n)
        field = np.asarray(celsius, np.float32)
        for image, k, width, height in self.slices:
            plane = field[k]
            ys = np.linspace(0, plane.shape[0] - 1, height).astype(int)
            xs = np.linspace(0, plane.shape[1] - 1, width).astype(int)
            sample = plane[ys][:, xs][::-1]
            image.pixels.foreach_set(fluid_color(sample).ravel())
            image.update()
    def _make_slices(self, lo, dx, n):
        res = Config.SLICE_RES
        for index, height_mm in enumerate(Config.SLICE_Z_MM):
            image = bpy.data.images.new(f"slice{index}", res, res, alpha=True, float_buffer=True)
            mesh = bpy.data.meshes.new(f"slice{index}")
            k = int(round((height_mm - lo[2]) / dx))
            k = min(max(k, 0), int(n[2]) - 1)
            z = (lo[2] + (k + 0.5) * dx) / Config.MM
            x0, x1 = lo[0] / Config.MM, (lo[0] + n[0] * dx) / Config.MM
            y0, y1 = lo[1] / Config.MM, (lo[1] + n[1] * dx) / Config.MM
            mesh.from_pydata(
                [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
            mesh.materials.append(slice_material(image))
            obj = bpy.data.objects.new(f"slice{index}", mesh)
            bpy.context.scene.collection.objects.link(obj)
            self.slices.append((image, k, res, res))
    def _flow(self, velocity_m, solid, lo, dx):
        nz, ny, nx = solid.shape
        speed = np.linalg.norm(velocity_m, axis=-1)
        step = Config.ARROW_STRIDE
        zz, yy, xx = np.mgrid[1:nz - 1:step, 1:ny - 1:step, 1:nx - 1:step]
        z, y, x = zz.ravel(), yy.ravel(), xx.ravel()
        fast = (~solid[z, y, x]) & (speed[z, y, x] > Config.MARKER_MIN_MS)
        z, y, x = z[fast], y[fast], x[fast]
        if z.size > Config.ARROW_CAP:
            stride = max(z.size // Config.ARROW_CAP, 1)
            z, y, x = z[::stride][:Config.ARROW_CAP], y[::stride][:Config.ARROW_CAP], x[::stride][:Config.ARROW_CAP]
        bands = [[] for _ in range(len(Config.FLOW_COLOR))]
        for seed in zip(x, y, z):
            pos = np.array(seed, float)
            pts = [pos.copy()]
            peak = 0.0
            for _ in range(Config.FLOW_STEPS):
                ix, iy, iz = int(round(pos[0])), int(round(pos[1])), int(round(pos[2]))
                if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
                    break
                if solid[iz, iy, ix]:
                    break
                vel = velocity_m[iz, iy, ix]
                mag = float(np.linalg.norm(vel))
                peak = max(peak, mag)
                if mag < Config.MARKER_MIN_MS:
                    break
                pos = pos + Config.FLOW_CELL * vel / mag
                pts.append(pos.copy())
            if len(pts) < 2:
                continue
            band = 0
            for limit in Config.FLOW_SPEED:
                if peak < limit:
                    break
                band += 1
            arr = np.asarray(pts, np.float32)
            xyz = (np.asarray(lo, np.float32) + (arr + 0.5) * dx) / Config.MM
            seg = np.empty(((len(pts) - 1) * 2, 3), np.float32)
            seg[0::2] = xyz[:-1]
            seg[1::2] = xyz[1:]
            bands[band].append(seg)
        self.flow = []
        for band, lines in enumerate(bands):
            if lines:
                self.flow.append((np.concatenate(lines), Config.FLOW_COLOR[band]))
    def _draw(self):
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("ALPHA")
        if len(self.flow) == 0:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", Config.ARROW_PX)
        for points, color in self.flow:
            shader.uniform_float("color", color)
            batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)
    def bodies(self, build):
        scene = bpy.context.scene
        scene.gravity.z = -Config.GRAVITY_MS2
        with view3d():
            for box in build.boxes:
                part = PARTS[box.part]
                centre = np.array(centre_of(box, rest_pose(box)), float) / Config.MM
                if part.shape == "tube":
                    mesh = bpy.data.meshes.new("body." + box.name)
                    verts, faces = cylinder_mesh(box.dx, box.dz, part.segments)
                    mesh.from_pydata(verts, [], faces)
                    obj = bpy.data.objects.new("body." + box.name, mesh)
                    bpy.context.scene.collection.objects.link(obj)
                    obj.location = tuple(centre)
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = box.rotation
                else:
                    mesh = bpy.data.meshes.new("body." + box.name)
                    verts, faces = cube_mesh(box.dx, box.dy, box.dz)
                    mesh.from_pydata(verts, [], faces)
                    obj = bpy.data.objects.new("body." + box.name, mesh)
                    bpy.context.scene.collection.objects.link(obj)
                    obj.location = tuple(centre)
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = box.rotation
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
                body.restitution = Config.RESTITUTION
                body.use_margin = Config.USE_MARGIN
                body.collision_margin = 0.0
                if box.dynamic:
                    share = 1.0
                    if part.shape == "porous":
                        share = 1.0 - MATERIALS[part.material].voidage
                    body.mass = MATERIALS[part.material].density * share * box.dx * box.dy * box.dz / Config.MM ** 3
                    body.linear_damping = Config.LINEAR_DAMPING
                    body.angular_damping = Config.ANGULAR_DAMPING
                    body.use_deactivation = Config.USE_DEACTIVATION
                    body.use_start_deactivated = Config.USE_START_DEACTIVATED
                obj.hide_set(True)
                obj.hide_render = True
            ground = bpy.data.objects["ground"]
            ground.hide_set(False)
            for other in bpy.context.view_layer.objects:
                other.select_set(False)
            ground.select_set(True)
            bpy.context.view_layer.objects.active = ground
            bpy.ops.rigidbody.object_add(type="PASSIVE")
            ground.rigid_body.collision_shape = "BOX"
            ground.rigid_body.restitution = Config.RESTITUTION
            ground.rigid_body.use_margin = Config.USE_MARGIN
            ground.rigid_body.collision_margin = 0.0
            if "scan" in bpy.data.objects:
                ground.hide_set(True)
            cache = scene.rigidbody_world.point_cache
            cache.frame_start, cache.frame_end = scene.frame_start, scene.frame_end
def evaluated_bbox(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    pts = np.array([ev.matrix_world @ Vector(corner) for corner in ev.bound_box], float)
    return pts.min(0) * Config.MM, pts.max(0) * Config.MM
def pair_span(bounds):
    return np.concatenate(bounds)
def mismatch_of(a, b, c):
    return float(max(
        np.max(np.abs(pair_span(a) - pair_span(b))),
        np.max(np.abs(pair_span(a) - pair_span(c))),
        np.max(np.abs(pair_span(b) - pair_span(c)))))
def box_text(bounds):
    return ",".join(f"{v:.3f}" for v in pair_span(bounds))
class Archive:
    def __init__(self, build_name, flags, lattice, pose_rot, pose_shift):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = ROOT / "out" / "runs" / f"{build_name}-{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = np.array([
            Config.AMBIENT_C, Config.KELVIN, Config.U_LB, Config.NU_AIR, Config.CS,
            Config.GRAVITY_MS2, Config.REFERENCE_MS, Config.WIND_MS, Config.GROUND_Z_MM,
            Config.LIVE_FPS, Config.HEAT_MARK_C, Config.ERGUN_A, Config.ERGUN_B,
            Config.SCAN_SCALE_MM], np.float64)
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
        celsius = lattice.temperature
        matrix = lattice.matrix_c
        t_store, _ = store_temperature(celsius, solid)
        s_store, _ = store_temperature(matrix, solid)
        u_store = (velocity * lattice.ul).astype(np.float16)
        por = lattice.eps.reshape(solid.shape).astype(np.float16)
        if lattice.fire:
            o2 = lattice.thermal.oxygen.numpy().astype(np.float32)
            burn = lattice.thermal.totals.numpy()[:, 2].astype(np.float32)
        else:
            o2 = np.zeros(1, np.float32)
            burn = np.zeros(1, np.float32)
        keys = np.array(list(status))
        vals = np.array([status[key] for key in status], np.float64)
        path = self.dir / f"{frame:04d}.npz"
        started = time.perf_counter()
        np.savez_compressed(
            path, T=t_store, Ts=s_store, U=u_store, O2=o2, burn=burn, por=por,
            pose=np.array(pose, np.float64), heat=np.asarray(heat_mm, np.float32),
            stat_key=keys, stat_val=vals)
        return path.stat().st_size / (1024.0 * 1024.0), time.perf_counter() - started
class App:
    def __init__(self):
        (ROOT / "out").mkdir(exist_ok=True)
        self.log = (ROOT / "out" / "live.log").open("w", encoding="utf-8")
        self.replay = bool(args.replay)
        self.viewer = View()
        self.carry = 0.0
        self.pending = False
        self.clocked = False
        self.t0 = 0.0
        self.tick = 0.0
        self.peak = 0
        if self.replay:
            self._open_replay()
        else:
            self._open_live()
    def say(self, text):
        print(text, flush=True)
        self.log.write(text + "\n")
        self.log.flush()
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
        source = BUILDS[args.build]
        pose = (Config.SCAN_ROTATION, Config.SCAN_SHIFT_MM, Config.SCAN_SCALE_MM)
        self.viewer.prepare(source, args.scan, pose)
        self._check_gate()
        shell = ()
        if args.scan:
            shell = (self.viewer.scan_world, self.viewer.scan_tris)
        build = solved_build(source, args.scan)
        self.lattice = Lattice(
            build, args.cell, args.wind, args.heat, args.blower, args.fire, args.gravity, shell)
        self._paint_live(True)
        self._audit()
        if args.gravity:
            self.viewer.bodies(self.lattice.build)
        flags = (args.wind, args.blower, args.heat, args.fire, args.gravity, args.cell)
        self.archive = Archive(args.build, flags, self.lattice, pose[0], pose[1])
        if self.lattice.scan_mask.size:
            self.say(f"SCAN cells={int(self.lattice.scan_mask.sum())}")
        self.say(f"RUN path={self.archive.dir.as_posix()}")
        self._scene_clock()
        self.viewer.bind()
        self.viewer.look(tuple(args.view))
        world(bpy.context.scene)
        self.say(
            f"GRID cells={self.lattice.cells} dt={self.lattice.dt:.6e} "
            f"n={tuple(int(v) for v in self.lattice.n)} solid={self.lattice.solid_count}")
    def _open_replay(self):
        folder = Path(args.replay)
        run = np.load(folder / "run.npz")
        self.build = BUILDS[str(run["build"].item())]
        self.lo = run["lo"].astype(float)
        self.dx = float(run["dx"])
        self.n = run["shape"].astype(int)
        self.heat_on = float(run["heat"]) > 0.0
        self.flow_on = float(run["wind"]) > 0.0 or float(run["blower"]) > 0.0
        self.frames = sorted(folder.glob("[0-9][0-9][0-9][0-9].npz"))
        self.frame_i = 0
        pose = (run["scan_rot"], run["scan_shift"], float(run["cfg"][-1]))
        self.viewer.prepare(self.build, args.scan, pose)
        self._check_gate()
        if args.scan:
            self.say(f"SCAN cells={int(run['scan_mask'].sum())}")
        self._scene_clock()
        self.viewer.bind()
        self.viewer.look(tuple(args.view))
        world(bpy.context.scene)
        self.say(f"REPLAY path={folder.as_posix()} frames={len(self.frames)}")
    def _scene_clock(self):
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = Config.FRAME_END
        scene.render.fps = Config.LIVE_FPS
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
            data = aabb_of(box, lat.pose[i])
            blender_box = evaluated_bbox(self.viewer.skins[box.name])
            if lat.cells_of[i].size == 0:
                mis = 1.0e9
                lattice_text = "empty"
            else:
                lattice_box = index_aabb(lat.cells_of[i], lat.lo_mm, lat.dx_mm, lat.n)
                mis = mismatch_of(data, lattice_box, blender_box)
                lattice_text = box_text(lattice_box)
            self.say(
                f"AUDIT {box.name} data={box_text(data)} lattice={lattice_text} "
                f"blender={box_text(blender_box)} mismatch_mm={mis:.4f}")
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
            found[box.name] = (
                loc.x * Config.MM - box.dx / 2.0,
                loc.y * Config.MM - box.dy / 2.0,
                loc.z * Config.MM - box.dz / 2.0,
                quat.w, quat.x, quat.y, quat.z)
        return found
    def origin_z(self, box):
        obj = bpy.data.objects["body." + box.name]
        return obj.matrix_world.translation.z * Config.MM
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
        lat = self.lattice
        frame = bpy.context.scene.frame_current
        self.wait_s = time.perf_counter() - lat.launched_at
        velocity, solid, rho = lat.fields()
        drawn = time.perf_counter()
        self._paint_live(False)
        regions = lat.measure(velocity, solid)
        fluid = rho[~solid]
        nan = int((~np.isfinite(fluid)).sum())
        low = float(fluid.min())
        used = lat.device.total_memory - lat.device.free_memory
        self.peak = max(self.peak, used)
        pool = wp.get_mempool_used_mem_high(lat.device)
        celsius = lat.temperature if lat.thermal else np.full(solid.shape, Config.AMBIENT_C, np.float32)
        heat_mm = self.viewer.markers(
            velocity * lat.ul, solid, celsius, lat.matrix_c if lat.thermal else celsius,
            lat.lo_mm, lat.dx_mm, lat.n, args.wind or args.blower)
        self.draw_s = time.perf_counter() - drawn
        metrics = {}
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
            if cells.size and lat.thermal:
                metrics[f"{box.name}.mean_C"] = float(lat.matrix_c.ravel()[cells].mean())
            else:
                metrics[f"{box.name}.mean_C"] = Config.AMBIENT_C
            if lat.fire and cells.size:
                metrics[f"{box.name}.burn_kg"] = float(lat.thermal.totals.numpy()[cells, 2].sum() * lat.dx ** 3)
            else:
                metrics[f"{box.name}.burn_kg"] = 0.0
            if args.gravity:
                metrics[f"{box.name}.z"] = float(self.origin_z(box))
        sim_t = lat.steps * lat.dt
        gap = frame / Config.LIVE_FPS - sim_t
        still = next(iter(regions.values()))["still"]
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
        mb, save_s = self.archive.write(frame, lat, lat.pose, heat_mm, status)
        line += (
            f" save_MB={mb:.4f} save_s={save_s:.4f} launch_s={lat.launch_s:.4f} "
            f"heat_s={lat.heat_s:.4f} raster_s={lat.raster_s:.4f} copy_s={lat.copy_s:.4f} "
            f"draw_s={self.draw_s:.4f} wait_s={self.wait_s:.4f}")
        self._sidebar(frame, sim_t, regions, metrics)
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
        flags = (
            ("wind", args.wind), ("blower", args.blower), ("heat", args.heat),
            ("fire", args.fire), ("gravity", args.gravity))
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
            rows.append(
                f"{box.name}  n {metrics[box.name + '.cells']:.0f}  "
                f"{metrics[box.name + '.mean_C']:.2f} C")
            rows.append(
                f"burn {1000 * metrics[box.name + '.burn_kg']:.4f} g  "
                f"z {metrics.get(box.name + '.z', 0.0):.3f} mm")
        self._label(" | ".join(rows))
    def _label(self, text):
        STATE["status"] = text
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                for region in area.regions:
                    if region.type == "UI":
                        region.tag_redraw()
    def _replay_step(self):
        if self.frame_i >= len(self.frames):
            STATE["stop"] = True
            STATE["quit"] = True
            return
        pack = np.load(self.frames[self.frame_i])
        frame = self.frame_i + 1
        bpy.context.scene.frame_set(frame)
        poses = [tuple(float(v) for v in row) for row in pack["pose"]]
        owner, _, _ = raster(self.build, poses, self.lo, self.dx, self.n, 1.0, False)
        cells_of = [np.flatnonzero(owner == i + 1) for i in range(len(self.build.boxes))]
        por = pack["por"]
        solid = np.asarray(por) <= 0.0
        celsius = np.asarray(pack["T"], np.float32)
        matrix = np.asarray(pack["Ts"], np.float32)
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
        if heat_mm.size == 0 and saved.size == 0:
            gap = 0.0
        elif heat_mm.size == 0 or saved.size == 0:
            gap = self.dx
        else:
            delta = np.linalg.norm(heat_mm[:, None, :] - saved[None, :, :], axis=2)
            gap = float(max(delta.min(axis=1).max(), delta.min(axis=0).max()))
        self.say(f"REPLAY frame={frame} pose_n={len(poses)} heat_mm={gap:.4f} cells={int(np.prod(self.n))}")
        means = region_means(self.build, self.lo, self.dx, self.n, matrix, por)
        keys = [str(item) for item in pack["stat_key"]]
        saved = {key: float(val) for key, val in zip(keys, pack["stat_val"])}
        worst_t = 0.0
        for name, value in means.items():
            key = name + ".T"
            if key in saved:
                worst_t = max(worst_t, abs(value - saved[key]))
        worst_z = 0.0
        for i, box in enumerate(self.build.boxes):
            key = box.name + ".z"
            if key in saved:
                worst_z = max(worst_z, abs(poses[i][2] + box.dz / 2.0 - saved[key]))
        heat_n = int(heat_mm.shape[0]) if heat_mm.ndim == 2 else 0
        saved_n = int(pack["heat"].shape[0]) if pack["heat"].ndim == 2 else 0
        self.say(f"CHECK temp_C={worst_t:.4f} z_mm={worst_z:.4f} heat={heat_n}/{saved_n}")
        if worst_t > 1.0 or worst_z > self.dx or heat_n != saved_n:
            self.say("CHECK FAIL")
            self.log.close()
            os._exit(1)
        if args.frames:
            self.shoot(Path(args.frames) / f"{frame:04d}.png", False)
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
            lattice_box = index_aabb(cells_of[i], self.lo, self.dx, self.n)
            blender_box = evaluated_bbox(self.viewer.skins[box.name])
            mis = mismatch_of(data, lattice_box, blender_box)
            worst = max(worst, mis)
            self.say(f"AUDIT {box.name} data={box_text(data)} lattice={box_text(lattice_box)} blender={box_text(blender_box)} mismatch_mm={mis:.4f}")
        self.say(f"AUDIT worst_mm={worst:.4f}")
    def shoot(self, path, ortho):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if "scan" in bpy.data.objects:
            bpy.data.objects["scan"].hide_set(False)
        self._png(path)
        if ortho:
            self._ortho("TOP", path.with_name(path.stem + "-top" + path.suffix))
            self._ortho("RIGHT", path.with_name(path.stem + "-end" + path.suffix))
            self.viewer.look(tuple(args.view))
        self.say(f"SHOT path={path.as_posix()}")
    def _png(self, path):
        bpy.context.view_layer.update()
        with view3d():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            bpy.ops.screen.screenshot(filepath=str(Path(path).resolve()), check_existing=False)
    def _ortho(self, axis, path):
        window, area, region = view_window()
        space = area.spaces.active
        with bpy.context.temp_override(window=window, area=area, region=region):
            space.region_3d.view_perspective = "ORTHO"
            bpy.ops.view3d.view_axis(type=axis)
        space.region_3d.view_location = Vector(self.viewer.focus)
        space.region_3d.view_distance = self.viewer.span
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
    bl_idname = "VIEW3D_PT_forgecad_live"
    bl_label = "ForgeCAD Live"
    bl_space_type, bl_region_type, bl_category, bl_order = "VIEW_3D", "UI", "Item", -1
    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        col = self.layout.column(align=True)
        col.scale_y = Config.PANEL_SCALE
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
def panel_value(cls, key):
    for base in cls.__mro__:
        if key in base.__dict__:
            return base.__dict__[key]
    return ""
def panel_tree(cls):
    found = []
    for child in cls.__subclasses__():
        found.append(child)
        found.extend(panel_tree(child))
    return found
def hide_item_panels():
    for cls in panel_tree(bpy.types.Panel):
        if not cls.__name__.startswith("OBJECT_PT_"):
            continue
        if cls.__name__ == "OBJECT_PT_context_object":
            continue
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    for cls in panel_tree(bpy.types.Panel):
        if panel_value(cls, "bl_space_type") != "VIEW_3D":
            continue
        if panel_value(cls, "bl_region_type") != "UI":
            continue
        if panel_value(cls, "bl_category") != "Item":
            continue
        if panel_value(cls, "bl_idname") == "VIEW3D_PT_forgecad_live":
            continue
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
def begin():
    def body():
        window, area, region = view_window()
        area.spaces.active.show_region_ui = True
        hide_item_panels()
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
if args.stop_at and not args.start and not args.replay:
    sys.stderr.write("--stop-at requires --start\n")
    os._exit(2)
if args.fire and not args.heat and not args.replay:
    sys.stderr.write("--fire requires --heat\n")
    os._exit(2)
if not args.replay and not args.build:
    sys.stderr.write("build required\n")
    os._exit(2)
STATE = {"stop": False, "quit": False, "status": "idle"}
dismiss_splash()
APP = App()
for cls in (OpStart, OpStop, Panel):
    bpy.utils.register_class(cls)
if args.start or args.replay:
    bpy.app.timers.register(begin, first_interval=Config.START_DELAY_S)

