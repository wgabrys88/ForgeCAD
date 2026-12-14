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
from bpy_extras.view3d_utils import region_2d_to_location_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector
class Config:
    WARP_DEVICE = "cuda:0"
    WIND_CELL_MM, REFERENCE_MS, WIND_MS = 40.0, 5.0, 5.0
    WIND_DIRECTION = (-1, 0, 0)
    GROUND_Z_MM = 0.0
    FRAME_END, GRAVITY_MS2 = 1_000_000, 9.81
    NU_AIR, U_LB, CS = 1.5e-5, 0.05, 0.14
    MARGIN_MM = {"up": 650, "down": 1600, "side": 450, "top": 550}
    SPONGE_MM, SPONGE_MAX, SPIN_FT, DEAD = 300, 0.3, 5, 0.2
    GROUND_MARGIN_MM, GROUND_THICK_MM, GRID_PAD_MM, CUT_PAD_MM = 200.0, 100.0, 0.0, 4.0
    POSE_POS_DIGITS, POSE_ROT_DIGITS, WALL_EPS = 1, 4, 1e-4
    LIVE_FPS, LIVE_TIMER_S, SHOT_DELAY_S, START_DELAY_S = 24, 0.02, 0.4, 3.0
    MARKER_MIN_MS = 0.025
    LIVE_VIEW = (0.256, 0.179, 0.22, 0.87789, 0.43240, 0.09092, 0.18460, 1.72264)
    ORBIT_VIEW = (0.256, 0.179, 0.22, 0.55386, 0.27280, 0.34759, 0.70569, 1.72264)
    SUN_ELEVATION_DEG, SUN_ROTATION_DEG, SUN_STRENGTH = 42.0, -35.0, 0.8
    AMBIENT_C, ENTHALPY_BINS = 20.0, 4096
    CALM_MARGIN_MM = {"up": 200, "down": 200, "side": 200, "top": 450}
    CALM_SPONGE_MM = 100
    ERGUN_A, ERGUN_B = 150.0, 1.75
    BED_NU = (2.0, 1.1, 0.6)
    TEMP_PALETTE = (
        (20, 0.125, 0.164, 0.23), (60, 0.075, 0.31, 0.51),
        (180, 0.04, 0.65, 0.62), (350, 0.95, 0.22, 0.045),
        (650, 1.0, 0.045, 0.005), (1000, 1.6, 0.32, 0.018),
        (1600, 2.0, 1.3, 0.35), (2600, 2.5, 2.4, 1.8))
    PANEL_SCALE, HEAT_MARK_C = 0.74, 350.0
    HEAT_CAP, HEAT_PX, ARROW_PX = 2500, 8.0, 3.0
    ARROW_COLOR = (0.15, 0.45, 0.95, 1.0)
    BRICK_ALPHA, FLOOR_ALPHA = 0.35, 1.0
    ARROW_STRIDE, ARROW_SEC, ARROW_MAX_M, ARROW_CAP = 4, 0.07, 0.35, 200
    ARROW_HEAD, ARROW_WING, ARROW_ALIGN = 0.3, 0.5, 0.9
    ARROW_EPS, AXIS_EPS, QUAT_EPS = 1e-8, 1e-8, 1e-8
    ARROW_REF, ARROW_ALT = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
    EDGE_NARROW_PX, EDGE_RATIO, EDGE_LEVEL = 3.0, 2, 8
    DASH_ON, DASH_OFF, INK_OPACITY = 12, 3, 1.0
    INK_RGBA = (0.0, 0.0, 0.0, 1.0)
    KELVIN, MM, BYTE = 273.15, 1000.0, 255
    HOUR_S, JET_MM, MIB = 3600, 1e6, 1048576
    RESTITUTION, USE_MARGIN = 0.0, False
    LINEAR_DAMPING, ANGULAR_DAMPING = 0.0, 0.0
    USE_DEACTIVATION, USE_START_DEACTIVATED = False, False
    SCAN_DECIMATE = 0.15
    SCAN_SCALE_MM = 874.4958
    SCAN_RGBA = (0.5, 0.5, 0.5, 1.0)
    SCAN_ROTATION = (
        0.6934789814559664, 0.6639824296004927,
        -0.21404721787889094, -0.17999451096888658)
    SCAN_SHIFT_MM = (208.0483628879366, 246.6577087803841, -124.33865565511977)
    SCAN_OBJ = (
        "%USERPROFILE%/Downloads/forge-videos-to-process/MeshroomCache/"
        "Texturing/c59c0d5ef2260fb2967dcc07691051037baf1420/texturedMesh.obj")
    W_REST, W_FACE, W_DIAG = 1.0 / 3.0, 1.0 / 18.0, 1.0 / 36.0
    FEQ1, FEQ2, FEQ3 = 3.0, 4.5, 1.5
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
OPP = [C.index(tuple(-v for v in offset)) for offset in C]
AIR, FIREBRICK, STEEL, COKE, SOIL = range(5)
P_BRICK, P_FAN, P_TUBE, P_BED, P_LUMP, P_MOUND = range(6)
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
def centre_of(box):
    return (box.x + box.dx / 2, box.y + box.dy / 2, box.z + box.dz / 2)
def rgb_of(text):
    return tuple(int(text[i:i + 2], 16) / Config.BYTE for i in (1, 3, 5))
@dataclass(frozen=True, slots=True)
class Mat:
    density: float
    k: float
    cp: float
    color: str
    emissivity: float | None = None
    max_c: int | None = None
    cp_curve: tuple = ()
    k_curve: tuple = ()
    pressure: int = 0
    r: float = 0.0
    t0_k: int = 0
    mu0: float = 0.0
    s_mu: int = 0
    k0: float = 0.0
    s_k: int = 0
    oxygen: float = 0.0
    j_kg_o2: int = 0
    diffusivity: float = 0.0
    diameter: float = 0.0
    drag: str = ""
    voidage: float = 0.0
    lhv: int = 0
    ignition_c: int = 0
    hot_c: int = 0
    rate: int = 0
@dataclass(frozen=True, slots=True)
class Part:
    shape: str
    material: int
    size: tuple = ()
    outer_mm: float = 0.0
    inner_mm: float = 0.0
    segments: int = 0
@dataclass(frozen=True, slots=True)
class Zone:
    x: int
    y: int
    z: int
    dx: int
    dy: int
    dz: int
    initial_c: int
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
    tip: tuple = ()
    outlet: tuple = ()
    flow_m3_h: int = 0
    clear: tuple = ()
    top_ratio: float = 0.0
@dataclass(frozen=True, slots=True)
class Region:
    name: str
    x: int
    y: int
    z: int
    dx: int
    dy: int
    dz: int
@dataclass(frozen=True, slots=True)
class Hole:
    host: str
    pipe: str
    diameter_mm: int
@dataclass(frozen=True, slots=True)
class Wind:
    t: int
    speed: int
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
    Mat(2085.7170099160945, 1.04, 962, "#e9b48a", emissivity=0.78, max_c=1430),
    Mat(7850, 53.334, 439.8, "#7a8a99", emissivity=0.7, cp_curve=STEEL_CP, k_curve=STEEL_K),
    Mat(980, 1.7, 850, "#302b28", emissivity=0.8, diameter=0.015, drag="ergun",
        voidage=0.45, lhv=28200000, ignition_c=650, hot_c=1000, rate=100),
    Mat(1650, 0.264, 795, "#6e5b45", emissivity=0.92))
MATERIAL_RGB = np.array([rgb_of(item.color) for item in MATERIALS], np.float32)
PARTS = (
    Part("box", FIREBRICK, (230, 114, 64)),
    Part("box", STEEL, (80, 120, 120)),
    Part("tube", STEEL, outer_mm=33.7, inner_mm=27.3, segments=48),
    Part("porous", COKE),
    Part("box", COKE, (46, 46, 46)),
    Part("cone", SOIL, segments=48))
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
    return Box(name, *corner, *size, part, rotation, blower=blower, tip=tip)
TUYERE = tube_box("tuyere", "fan", (60, 179, 120), P_TUBE, FAN)
E2_HOLE = (Hole("E2", "tuyere", 36),)
def coke_bed(zone):
    return Box("bed", 20, 64, 64, 280, 230, 120, P_BED, zones=(zone,))
LUMP = Box("lump", 266, 156, 1100, 46, 46, 46, P_LUMP, dynamic=True)
MOUND = Box("mound", -740, -500, 0, 1820, 1360, 360, P_MOUND, clear=("pit",))
DEMO_WIND = (
    Wind(0, 10, (-1, 0, 0)), Wind(3, 10, (-1, 0, 0)),
    Wind(5, 10, (0, 1, 0)), Wind(10, 10, (0, 1, 0)))
V2 = Build(BRICKS, (PIT,))
FULL = Build(BRICKS + (FAN, TUYERE, coke_bed(FULL_ZONE)), FULL_REGIONS, E2_HOLE)
SCENE = Build(
    BRICKS + (FAN, TUYERE, coke_bed(DEMO_ZONE), MOUND), FULL_REGIONS, E2_HOLE, DEMO_WIND)
DROP = Build(BRICKS + (LUMP,), (PIT,))
BUILDS = {"v2": V2, "full": FULL, "scene": SCENE, "drop": DROP}
FACES = np.array([
    [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], np.float32)
@wp.func
def feq_in(q: int, uin: wp.vec3, cx: wp.array(dtype=int), cy: wp.array(dtype=int),
           cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = wp.dot(wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])), uin)
    return w[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * wp.dot(uin, uin))
@wp.kernel
def k_voxel(n: wp.vec3i, lo: wp.vec3, dx: float, ne: int, cen: wp.array(dtype=wp.vec3),
            r0: wp.array(dtype=wp.vec3), r1: wp.array(dtype=wp.vec3), r2: wp.array(dtype=wp.vec3),
            half: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int), vlin: wp.array(dtype=wp.vec3),
            omg: wp.array(dtype=wp.vec3), ul: float, uwall: wp.array(dtype=wp.vec3),
            ids: wp.array(dtype=int), owner: wp.array(dtype=int), mat: wp.array(dtype=int)):
    i = wp.tid()
    p = lo + wp.vec3(
        (float(i % n[0]) + 0.5) * dx,
        (float((i // n[0]) % n[1]) + 0.5) * dx,
        (float(i // (n[0] * n[1])) + 0.5) * dx)
    s = int(0)
    body = int(0)
    uw = wp.vec3(0.0, 0.0, 0.0)
    for e in range(ne):
        d = p - cen[e]
        h = half[e]
        if wp.abs(wp.dot(d, r0[e])) < h[0] and wp.abs(wp.dot(d, r1[e])) < h[1] and wp.abs(wp.dot(d, r2[e])) < h[2]:
            s = 1
            body = e + 1
            uw = (vlin[e] + wp.cross(omg[e], d)) / ul
    solid[i] = s
    owner[i] = body
    mat[i] = ids[body]
    uwall[i] = uw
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
def exposed_mesh(origin, pitch, grid):
    nz, ny, nx = grid.shape
    chunks, cells = [], []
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
            chunks.append(((origin + tri * pitch) / Config.MM).reshape(-1, 3))
            cells.append(np.repeat(xx + nx * (yy + ny * zz), 6))
    if not chunks:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int64)
    return np.ascontiguousarray(np.vstack(chunks), np.float32), np.concatenate(cells)
def temperature_color(values, alpha):
    scale, *channels = np.array(Config.TEMP_PALETTE).T
    rgb = [np.interp(values, scale, channel) for channel in channels]
    tone = np.full(len(np.atleast_1d(values)), alpha, np.float32)
    return np.column_stack(rgb + [tone]).astype(np.float32)
class Solver:
    def __init__(self, build, cell_mm, wind, heat, blower, fire, gravity):
        self.fire, self.gravity, self.blower, self.wind = fire, gravity, blower, wind
        self.thermal = None
        self.primed = False
        self.built = False
        if fire and not heat:
            raise ValueError("--fire requires --heat")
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
        self.open_clock()
        self.done = wp.Event()
        self._sponges(self.uin)
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid = wp.zeros(self.cells, dtype=int)
        self.owner = wp.zeros(self.cells, dtype=int)
        self.mat = wp.zeros(self.cells, dtype=int)
        self.ids = wp.array([AIR] + [PARTS[box.part].material for box in self.boxes], dtype=int)
        self.live_rho = wp.ones(self.cells, dtype=float)
        self.uwall = wp.zeros(self.cells, dtype=wp.vec3)
        self.acc = wp.zeros(self.cells, dtype=wp.vec4)
        self.uu = wp.zeros(self.cells, dtype=wp.vec3)
        self.pose = [(box.x, box.y, box.z, *box.rotation) for box in self.boxes]
        self.old_pose = ()
        self.dynamic = [i for i, box in enumerate(self.boxes) if box.dynamic]
        self.vox_key = ()
        self.vlin = np.zeros((len(self.boxes), 3), np.float32)
        self.omg = np.zeros((len(self.boxes), 3), np.float32)
        self.porosity = wp.zeros(self.cells, dtype=float)
        self.entry_void = np.array([1.0] + [self._void(box) for box in self.boxes], np.float32)
        self.resistance = wp.array(self._drag(), dtype=wp.vec2)
        self.inlet = wp.zeros(self.cells, dtype=float)
        self.jet = wp.zeros(self.cells, dtype=wp.vec3)
        self.enthalpy = wp.zeros(self.cells, dtype=float)
        self.region_of = {region.name: region for region in build.regions}
        if self.dynamic:
            self.solid_s = wp.zeros(self.cells, dtype=int)
            self.owner_s = wp.zeros(self.cells, dtype=int)
            self.mat_s = wp.zeros(self.cells, dtype=int)
            self.uwall_s = wp.zeros(self.cells, dtype=wp.vec3)
        self.set_geometry({})
        cu = np.asarray(C) @ self.uin
        speed = float(np.dot(self.uin, self.uin))
        feq = np.array(W) * (1 + Config.FEQ1 * cu + Config.FEQ2 * cu ** 2 - Config.FEQ3 * speed)
        field = np.repeat(feq.astype(np.float32), self.cells).reshape(len(C), self.cells)
        field[:, self.solid.numpy() == 1] = 0
        self.f = wp.array(field.ravel(), dtype=float)
        self.g = wp.array(field.ravel(), dtype=float)
        self.steps = 0
        self.primed = True
        gas = MATERIALS[AIR]
        self.gas = wp.vec4(
            Config.AMBIENT_C + Config.KELVIN, gas.t0_k, gas.s_mu,
            3 * gas.mu0 * self.dt / (gas.density * self.dx ** 2))
        if heat:
            self.thermal = Heat(self)
    def _void(self, box):
        part = PARTS[box.part]
        if part.shape == "porous":
            return MATERIALS[part.material].voidage
        return 0.0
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
        centres = np.array([centre_of(box) for box in static])
        radii = []
        for box in static:
            turned = np.abs([rotate(box.rotation, row) for row in np.eye(3)]).T
            radii.append(turned @ [box.dx / 2, box.dy / 2, box.dz / 2])
        self.blo = (centres - radii).min(0)
        self.bhi = (centres + radii).max(0)
        dx = cell_mm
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
            right[2] = margin["top"]
        lo = np.floor((self.blo - left - sponge - Config.GRID_PAD_MM) / dx) * dx
        lo[2] = Config.GROUND_Z_MM
        self.n = np.ceil((self.bhi + right + sponge + Config.GRID_PAD_MM - lo) / dx).astype(int)
        self.lo_mm, self.dx_mm, self.dx = lo, dx, dx / Config.MM
        self.cells = int(self.n.prod())
    def open_clock(self):
        self.dt = Config.U_LB * self.dx / self.scale_ms
        self.ul = self.dx / self.dt
        self.tau0 = 0.5 + 3 * Config.NU_AIR * self.dt / self.dx ** 2
        if self.wind_keys:
            self.uin = wind_velocity(self.wind_keys, 0.0) / self.ul
        else:
            speed = Config.WIND_MS / self.ul if self.wind else 0.0
            self.uin = np.array(Config.WIND_DIRECTION, float) * speed
        self.spin = int(Config.SPIN_FT * int(self.n[0] / Config.U_LB))
    def sync_wind(self):
        if not self.wind_keys:
            return
        uin = wind_velocity(self.wind_keys, self.steps * self.dt) / self.ul
        if not np.allclose(uin, self.uin):
            self.uin = uin
            if not self.swings:
                self._sponges(uin)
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
    def _centre(self, index):
        box = self.boxes[index]
        x, y, z = self.pose[index][:3]
        return (x + box.dx / 2, y + box.dy / 2, z + box.dz / 2)
    def _axes(self, index):
        quat = self.pose[index][3:]
        return [rotate(quat, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)]
    def _half(self, index, live):
        box = self.boxes[index]
        shape = PARTS[box.part].shape
        if shape in ("tube", "cone", "cylinder") or box.dynamic != live:
            return (0.0, 0.0, 0.0)
        return (box.dx / (2 * Config.MM), box.dy / (2 * Config.MM), box.dz / (2 * Config.MM))
    def _vec(self, rows):
        return wp.array(rows, dtype=wp.vec3)
    def _launch(self, halves, solid, owner, mat, uwall):
        count = len(self.boxes)
        axes = [self._axes(i) for i in range(count)]
        centres = [tuple(c / Config.MM for c in self._centre(i)) for i in range(count)]
        wp.launch(k_voxel, self.cells, [
            wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / Config.MM)), self.dx, count,
            self._vec(centres), self._vec([row[0] for row in axes]),
            self._vec([row[1] for row in axes]), self._vec([row[2] for row in axes]),
            self._vec(halves), solid, self._vec(self.vlin), self._vec(self.omg),
            self.ul, uwall, self.ids, owner, mat])
    def _shapes(self):
        chosen = [i for i, box in enumerate(self.boxes) if PARTS[box.part].shape in ("cone", "cylinder")]
        if not chosen:
            return
        owner = self.owner.numpy()
        nx, ny, nz = (int(v) for v in self.n)
        for index in chosen:
            box = self.boxes[index]
            centre = np.array(self._centre(index))
            axes = [np.array(row) for row in self._axes(index)]
            half = np.array((box.dx, box.dy, box.dz)) / 2
            lo = np.clip(np.floor((centre - half - self.lo_mm) / self.dx_mm).astype(int), 0, self.n)
            hi = np.clip(np.ceil((centre + half - self.lo_mm) / self.dx_mm).astype(int), 0, self.n)
            if np.any(lo >= hi):
                continue
            xi, yi, zi = np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), np.arange(lo[2], hi[2])
            zz, yy, xx = np.meshgrid(zi, yi, xi, indexing="ij")
            pts = np.stack((
                self.lo_mm[0] + (xx + 0.5) * self.dx_mm,
                self.lo_mm[1] + (yy + 0.5) * self.dx_mm,
                self.lo_mm[2] + (zz + 0.5) * self.dx_mm), axis=-1)
            delta = pts - centre
            local = [delta @ axis for axis in axes]
            inside = (np.abs(local[0]) <= half[0]) & (np.abs(local[1]) <= half[1])
            inside &= np.abs(local[2]) <= half[2]
            if PARTS[box.part].shape == "cylinder":
                radius = 1.0
            else:
                height = (local[2] + half[2]) / (2 * half[2])
                radius = 1 + (box.top_ratio - 1) * height
            inside &= (local[0] / half[0]) ** 2 + (local[1] / half[1]) ** 2 <= radius ** 2
            for name in box.clear:
                region = self.region_of[name]
                span = (region.dx, region.dy, region.dz)
                low = (region.x, region.y, region.z)
                covered = np.ones(xx.shape, dtype=bool)
                for axis in range(3):
                    covered &= (pts[..., axis] > low[axis]) & (pts[..., axis] < low[axis] + span[axis])
                inside &= ~covered
            flat = (xx + nx * (yy + ny * zz))[inside]
            owner[flat[owner[flat] == 0]] = index + 1
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])
    def _channels(self):
        tubes = [i for i, box in enumerate(self.boxes) if PARTS[box.part].shape == "tube"]
        if not tubes:
            return
        owner = self.owner.numpy()
        inlet = np.zeros(self.cells, np.float32)
        jet = np.zeros((self.cells, 3), np.float32)
        names = {box.name: i for i, box in enumerate(self.boxes)}
        dx = self.dx_mm
        for pipe_i in tubes:
            pipe = self.boxes[pipe_i]
            part = PARTS[pipe.part]
            fan = self.boxes[names[pipe.blower]]
            axis = np.array(rotate(self.pose[pipe_i][3:], (0.0, 0.0, 1.0)))
            centre = np.array(self._centre(pipe_i))
            start = centre - axis * pipe.dz / 2
            end = start + axis * pipe.dz
            area = math.pi * (part.inner_mm / 2) ** 2
            pad = pipe.dx / 2 + 2 * dx
            lower = np.floor((np.minimum(start, end) - pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            upper = np.ceil((np.maximum(start, end) + pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            grid = np.indices(upper - lower).reshape(3, -1).T + lower
            offset = self.lo_mm + (grid + 0.5) * dx - start
            along = offset @ axis
            radius = np.linalg.norm(offset - np.outer(along, axis), axis=1)
            inside = (along >= 0) & (along < pipe.dz)
            ids = np.ravel_multi_index(grid.T[::-1], self.n[::-1])
            for hole in self.build.holes:
                if hole.pipe != pipe.name:
                    continue
                host = names[hole.host] + 1
                cut = inside & (radius < hole.diameter_mm / 2) & (owner[ids] == host)
                owner[ids[cut]] = 0
            dominant = abs(axis).argmax()
            step = int(np.sign(axis[dominant]))
            layers = np.unique(grid[inside & (radius <= dx), dominant])[::step]
            inner = part.inner_mm / 2
            rings = []
            for layer in layers:
                cells = np.flatnonzero(inside & (grid[:, dominant] == layer))
                order = np.argsort(radius[cells])
                chosen = order[radius[cells[order]] <= inner]
                rings.append(cells[chosen] if len(chosen) else cells[order[:1]])
            bore = np.concatenate(rings)
            neighbours = grid[bore, None, :] + np.asarray(C)
            sleeve = np.unique(np.ravel_multi_index(neighbours.reshape(-1, 3).T[::-1], self.n[::-1]))
            wall = inside & ((radius < pipe.dx / 2) | np.isin(ids, sleeve))
            owner[ids[wall]] = pipe_i + 1
            owner[ids[bore]] = 0
            flow = fan.flow_m3_h / Config.HOUR_S if self.blower else 0.0
            inlet[ids[rings[0]]] = flow / len(rings[0])
            if area > 0.0:
                jet[ids[rings[0]]] = axis * ((flow * Config.JET_MM / area) / self.ul)
        self.inlet.assign(inlet)
        self.jet.assign(jet)
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])
    def _static(self):
        halves = [self._half(i, False) for i in range(len(self.boxes))]
        self._launch(halves, self.solid, self.owner, self.mat, self.uwall)
        self._shapes()
        self._channels()
        self.snap_owner = self.owner.numpy().copy()
        self.snap_mat = self.mat.numpy().copy()
        self.snap_inlet = self.inlet.numpy().copy()
        self.snap_jet = self.jet.numpy().copy()
    def _copy_snap(self):
        self.owner.assign(self.snap_owner)
        self.mat.assign(self.snap_mat)
        self.inlet.assign(self.snap_inlet)
        self.jet.assign(self.snap_jet)
        self.uwall.zero_()
    def _composite(self):
        owner = self.snap_owner.copy()
        mat = self.snap_mat.copy()
        extra = self.owner_s.numpy()
        hit = extra > 0
        owner[hit] = extra[hit]
        mat[hit] = self.mat_s.numpy()[hit]
        uwall = np.zeros((self.cells, 3), np.float32)
        uwall[hit] = self.uwall_s.numpy()[hit]
        self.owner.assign(owner)
        self.mat.assign(mat)
        self.uwall.assign(uwall)
    def _seal(self):
        owner = self.owner.numpy()
        self.eps = self.entry_void[owner]
        self.porosity.assign(self.eps)
        new = np.asarray(self.eps == 0, dtype=np.int32)
        self.solid.assign(new)
        self.solid_cells = int(new.sum())
        if self.primed:
            self._refill(new)
            if self.thermal:
                self.thermal.remap()
        else:
            self.solid_prev = new.copy()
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
        if not self.built:
            self._static()
            self.built = True
        self._copy_snap()
        if self.dynamic:
            halves = [self._half(i, True) for i in range(len(self.boxes))]
            self._launch(halves, self.solid_s, self.owner_s, self.mat_s, self.uwall_s)
            self._composite()
        self._seal()
        self.vox_key = key
    def _refill(self, new):
        prev = self.solid_prev
        freed = np.flatnonzero((prev == 1) & (new == 0))
        self.solid_prev = new.copy()
        if len(freed) == 0:
            return
        wp.launch(k_refill, len(freed), [
            wp.vec3i(*self.n), wp.array(freed, dtype=int), wp.array(prev, dtype=int),
            self.uu, self.f, self.g, self.cx, self.cy, self.cz, self.w])
    def advance(self, steps):
        self.sync_wind()
        if float(np.max(np.abs(self.vlin))) <= Config.WALL_EPS and float(np.max(np.abs(self.omg))) <= Config.WALL_EPS:
            self.uwall.zero_()
        node = wp.vec3i(*self.n)
        heat = self.thermal
        for _ in range(steps):
            wp.launch(k_step, self.cells, [
                node, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, Config.CS,
                wp.vec3(*self.uin), int(self.swings), int(self.wind and self.steps >= self.spin),
                self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp, self.uwall,
                self.live_rho, heat.T if heat else None, self.gas,
                (Config.GRAVITY_MS2 if self.gravity else 0.0) * self.dt / self.ul,
                self.resistance, self.mat, self.porosity, self.inlet, self.dt / self.dx ** 3,
                None, None, heat.O if self.fire else None, heat.adv if heat else None,
                heat.outlet if heat else None, heat.gas[0] if heat else 0.0, self.jet, self.enthalpy])
            if heat:
                heat.step()
            self.f, self.g, self.steps = self.g, self.f, self.steps + 1
        wp.record_event(self.done)
    def field(self):
        nx, ny, nz = (int(v) for v in self.n)
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        if self.wind and self.steps > self.spin:
            acc = self.acc.numpy().reshape(nz, ny, nx, 4)
            rho = acc[..., 0]
            velocity = acc[..., 1:] / np.where(solid | (rho == 0), 1, rho)[..., None]
            return velocity, solid, rho / (self.steps - self.spin)
        return self.uu.numpy().reshape(nz, ny, nx, 3), solid, self.live_rho.numpy().reshape(nz, ny, nx)
    def region(self, entry):
        coords = [self.lo_mm[k] + (np.arange(self.n[k]) + 0.5) * self.dx_mm for k in range(3)]
        idx = [
            np.flatnonzero((axis > low) & (axis < low + length))
            for axis, low, length in zip(coords, (entry.x, entry.y, entry.z), (entry.dx, entry.dy, entry.dz))]
        return np.ix_(*idx[::-1])
    def measure(self, velocity, solid):
        result = {}
        if self.thermal:
            kelvin = np.float32(Config.KELVIN)
            self.temperature = self.thermal.T.numpy().reshape(solid.shape) - kelvin
            self.matrix_c = self.thermal.Ts.numpy().reshape(solid.shape) - kelvin
            if not np.isfinite(self.temperature).all() or not np.isfinite(self.matrix_c).all():
                raise FloatingPointError("Nonfinite temperature")
        limit = Config.DEAD * Config.REFERENCE_MS
        for region in self.build.regions:
            sl = self.region(region)
            sample = velocity[sl][~solid[sl]] * self.ul
            if len(sample) == 0:
                continue
            speed = np.linalg.norm(sample, axis=1)
            result[region.name] = {"still": float((speed < limit).mean()), "speed": float(speed.mean())}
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
                low = np.array((zone.x, zone.y, zone.z))
                span = np.array((zone.dx, zone.dy, zone.dz))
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
            wp.vec3i(*engine.n), engine.dx, engine.dt, self.gas[0], self.t0, engine.ul, engine.uu,
            engine.mat, engine.porosity, self.T, self.K, self.Ts, self.Ks, self.E, self.H, self.adv,
            self.fluid, self.nu, self.bed, self.reaction, int(engine.fire), self.chem, engine.inlet,
            self.oxygen, self.O, self.totals, self.ledger])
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
def prism(dx, dy, dz, segments, rings):
    count = segments if rings else 4
    height = dz / (2.0 * Config.MM)
    if rings:
        circle = [(math.cos(math.tau * i / count), math.sin(math.tau * i / count)) for i in range(count)]
        verts = [
            (x * diameter / (2.0 * Config.MM), y * diameter / (2.0 * Config.MM), k * height)
            for diameter, k in rings for x, y in circle]
    else:
        verts = [
            (x * dx / (2.0 * Config.MM), y * dy / (2.0 * Config.MM), k * height)
            for k in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = []
    capped = len(verts) == 2 * count
    for start in range(0, count if capped else len(verts), count):
        nxt = (start + count) % len(verts)
        for i in range(count):
            j = (i + 1) % count
            faces.append((start + i, start + j, nxt + j, nxt + i))
    if capped:
        faces.append(tuple(reversed(range(count))))
        faces.append(tuple(range(count, 2 * count)))
    return verts, faces
def placed(verts, box):
    centre = tuple(c / Config.MM for c in centre_of(box))
    world = []
    for vert in verts:
        spun = rotate(box.rotation, vert)
        world.append(tuple(centre[k] + spun[k] for k in range(3)))
    return world
def extent(verts):
    cols = list(zip(*verts))
    return tuple(v for pair in zip(map(min, cols), map(max, cols)) for v in pair)
def separated(a, b):
    return (
        a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
        or a[5] <= b[4] or b[5] <= a[4])
def cone_mesh(dx, dy, dz, segments, top_ratio):
    count = segments
    z0, z1 = -dz / (2.0 * Config.MM), dz / (2.0 * Config.MM)
    rx, ry = dx / (2.0 * Config.MM), dy / (2.0 * Config.MM)
    ring = [
        (math.cos(math.tau * i / count) * rx, math.sin(math.tau * i / count) * ry)
        for i in range(count)]
    base = [(x, y, z0) for x, y in ring]
    if top_ratio <= 0.0:
        verts = base + [(0.0, 0.0, z1)]
        faces = [(i, (i + 1) % count, count) for i in range(count)]
        faces.append(tuple(reversed(range(count))))
        return verts, faces
    top = [(x * top_ratio, y * top_ratio, z1) for x, y in ring]
    verts = base + top
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.append((i, j, count + j, count + i))
    faces.append(tuple(reversed(range(count))))
    faces.append(tuple(range(count, 2 * count)))
    return verts, faces
def rgba_material(name, rgba):
    material = bpy.data.materials.new(name)
    material.diffuse_color = rgba
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgba[:3], 1.0)
    bsdf.inputs["Alpha"].default_value = rgba[3]
    return material
def view3d():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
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
class Viewer:
    def __init__(self):
        self.block_pos = np.zeros((0, 3), np.float32)
        self.block_color = np.zeros((0, 4), np.float32)
        self.face_cells = np.zeros(0, np.int64)
        self.face_key = ()
        self.faces_ready = False
        self.mesh_new = False
        self.color_new = False
        self.block_vbo = None
        self.arrow_pos = np.zeros((0, 3), np.float32)
        self.heat_pos = np.zeros((0, 3), np.float32)
        self.heat_color = np.zeros((0, 4), np.float32)
    def clear(self):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    def add_mesh(self, name, verts, faces, shaded=False):
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, [], faces)
        data.update()
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        if shaded:
            obj.data.materials.append(bpy.data.materials["soil"])
        else:
            obj.display_type = "BOUNDS"
        return obj
    def build(self, build):
        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.length_unit = "MILLIMETERS"
        rgba_material("soil", (*MATERIAL_RGB[SOIL], 1.0))
        solids = bpy.data.collections.new("solids")
        scene.collection.children.link(solids)
        named = {box.name: box for box in build.boxes}
        for box in build.boxes:
            part = PARTS[box.part]
            if part.shape == "cone":
                obj = self.add_mesh(
                    box.name, *cone_mesh(box.dx, box.dy, box.dz, part.segments, box.top_ratio),
                    shaded=True)
                obj.location = tuple(c / Config.MM for c in centre_of(box))
                obj.rotation_mode = "QUATERNION"
                obj.rotation_quaternion = box.rotation
                obj.lineart.usage = "OCCLUSION_ONLY"
                self._cut(box, build)
                continue
            if part.shape not in ("box", "tube"):
                continue
            rings = ()
            if part.shape == "tube":
                rings = ((box.dx, -1), (box.dx, 1), (part.inner_mm, 1), (part.inner_mm, -1))
            obj = self.add_mesh(box.name, *prism(box.dx, box.dy, box.dz, part.segments, rings))
            obj.location = tuple(c / Config.MM for c in centre_of(box))
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = box.rotation
            if part.shape in ("box", "tube"):
                solids.objects.link(obj)
                obj.lineart.usage = "INCLUDE"
        for hole in build.holes:
            pipe = named[hole.pipe]
            verts, faces = prism(
                pipe.dx, pipe.dy, pipe.dz, PARTS[pipe.part].segments,
                ((hole.diameter_mm, -1), (hole.diameter_mm, 1)))
            cutter = self.add_mesh(hole.pipe + "_cut", verts, faces)
            cutter.parent = bpy.data.objects[hole.pipe]
            cutter.hide_render = True
            cutter.hide_set(True)
            mod = bpy.data.objects[hole.host].modifiers.new("Opening", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.solver = "EXACT"
            mod.object = cutter
        self.line_art(solids)
    def _cut(self, mound, build):
        pad = Config.CUT_PAD_MM
        limit = extent(placed(prism(mound.dx, mound.dy, mound.dz, 0, ())[0], mound))
        parts = []
        for box in build.boxes:
            if box is mound or PARTS[box.part].shape not in ("box", "tube"):
                continue
            probe = prism(box.dx, box.dy, box.dz, 0, ())
            if separated(extent(placed(probe[0], box)), limit):
                continue
            grown = prism(box.dx + 2 * pad, box.dy + 2 * pad, box.dz + 2 * pad, 0, ())
            parts.append((placed(grown[0], box), grown[1]))
        for name in mound.clear:
            region = next(item for item in build.regions if item.name == name)
            grown = prism(
                region.dx + 2 * pad, region.dy + 2 * pad, region.dz + 2 * pad, 0, ())
            centre = (
                (region.x + region.dx / 2) / Config.MM,
                (region.y + region.dy / 2) / Config.MM,
                (region.z + region.dz / 2) / Config.MM)
            parts.append((
                [tuple(centre[k] + vert[k] for k in range(3)) for vert in grown[0]], grown[1]))
        if not parts:
            return
        verts, faces = [], []
        for chunk, chunk_faces in parts:
            base = len(verts)
            verts.extend(chunk)
            faces.extend(tuple(index + base for index in face) for face in chunk_faces)
        cutter = self.add_mesh(mound.name + "_cut", verts, faces)
        cutter.hide_render = True
        cutter.hide_set(True)
        mod = bpy.data.objects[mound.name].modifiers.new("Clear", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "FLOAT"
        mod.object = cutter
    def line_art(self, solids):
        ink = bpy.data.materials.new("ink")
        bpy.data.materials.create_gpencil_data(ink)
        ink.grease_pencil.color = Config.INK_RGBA
        def strokes(name, level, dashed):
            data = bpy.data.grease_pencils.new(name)
            obj = bpy.data.objects.new(name, data)
            bpy.context.scene.collection.objects.link(obj)
            obj.show_in_front = True
            layer = data.layers.new("ink")
            layer.opacity = Config.INK_OPACITY
            layer.frames.new(1)
            data.materials.append(ink)
            art = obj.modifiers.new("Line", "LINEART")
            art.source_type = "COLLECTION"
            art.source_collection = solids
            art.target_layer = "ink"
            art.target_material = ink
            art.level_start, art.level_end = level
            art.use_multiple_levels = True
            art.use_contour = True
            art.use_crease = True
            if dashed:
                sample = obj.modifiers.new("Sample", "GREASE_PENCIL_SIMPLIFY")
                sample.mode = "SAMPLE"
                dash = obj.modifiers.new("Dash", "GREASE_PENCIL_DASH")
                dash.segments[0].dash = Config.DASH_ON
                dash.segments[0].gap = Config.DASH_OFF
            return obj
        strokes("visible", (0, 0), False)
        strokes("hidden", (1, Config.EDGE_LEVEL), True)
    def scan(self):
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
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = Config.SCAN_DECIMATE
        with view3d():
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.data.materials.clear()
        obj.data.materials.append(rgba_material("scan", Config.SCAN_RGBA))
        scale = Config.SCAN_SCALE_MM / Config.MM
        obj.matrix_world = Matrix.LocRotScale(
            Vector(Config.SCAN_SHIFT_MM) / Config.MM,
            Quaternion(Config.SCAN_ROTATION),
            Vector((scale, scale, scale)))
        obj.hide_set(True)
    def look(self, view):
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != "VIEW_3D":
                    continue
                space = area.spaces.active
                space.overlay.show_overlays = False
                space.show_gizmo = False
                space.shading.type = "SOLID"
                space.shading.color_type = "MATERIAL"
                space.shading.show_backface_culling = False
                space.region_3d.view_perspective = "PERSP"
                space.region_3d.view_location = view[:3]
                space.region_3d.view_rotation = view[3:7]
                space.region_3d.view_distance = view[7]
                region = next(item for item in area.regions if item.type == "WINDOW")
                self._sync_line(space, region)
        scene = bpy.context.scene
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
    def sync_line(self):
        window = bpy.context.window_manager.windows[0]
        area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
        region = next(item for item in area.regions if item.type == "WINDOW")
        self._sync_line(area.spaces.active, region)
    def _sync_line(self, space, region):
        view = space.region_3d
        self._line_camera(view.view_matrix.inverted())
        cam = bpy.data.objects["line"].data
        cam.lens = space.lens
        cam.clip_start = space.clip_start
        cam.clip_end = space.clip_end
        mid = region.height * 0.5
        pivot = view.view_location
        span = region_2d_to_location_3d(region, view, (1.0, mid), pivot)
        span -= region_2d_to_location_3d(region, view, (0.0, mid), pivot)
        narrow = Config.EDGE_NARROW_PX * span.length * 0.5
        bpy.data.objects["visible"].modifiers["Line"].radius = narrow * Config.EDGE_RATIO
        hidden = bpy.data.objects["hidden"]
        hidden.modifiers["Line"].radius = narrow
        hidden.modifiers["Sample"].length = narrow * 2
    def _line_camera(self, matrix):
        if "line" in bpy.data.objects:
            cam = bpy.data.objects["line"]
        else:
            data = bpy.data.cameras.new("line")
            cam = bpy.data.objects.new("line", data)
            bpy.context.scene.collection.objects.link(cam)
        cam.matrix_world = matrix
        bpy.context.scene.camera = cam
    def bind(self, lattice):
        bpy.types.SpaceView3D.draw_handler_add(self._draw_gpu, (), "WINDOW", "POST_VIEW")
    def show(self, lattice, velocity, solid):
        self._blocks(lattice)
        self._arrows(lattice, velocity, solid)
        self._heat(lattice, solid)
    def _blocks(self, lattice):
        if self.face_key != lattice.vox_key or not self.faces_ready:
            grid = lattice.owner.numpy().reshape(tuple(int(v) for v in lattice.n[::-1]))
            grid[lattice.mat.numpy().reshape(grid.shape) == SOIL] = 0
            self.block_pos, self.face_cells = exposed_mesh(lattice.lo_mm, lattice.dx_mm, grid)
            self.face_key = lattice.vox_key
            self.faces_ready = True
            self.mesh_new = True
        if len(self.face_cells) == 0:
            return
        if lattice.thermal:
            self.block_color = temperature_color(lattice.matrix_c.ravel()[self.face_cells], Config.BRICK_ALPHA)
            self.color_new = True
        elif self.mesh_new:
            rgb = MATERIAL_RGB[lattice.mat.numpy()[self.face_cells]]
            alpha = np.full((len(self.face_cells), 1), Config.BRICK_ALPHA, np.float32)
            self.block_color = np.ascontiguousarray(np.hstack((rgb, alpha)), np.float32)
    def _centres(self, lattice, idx, shape):
        zz, yy, xx = np.unravel_index(idx, shape)
        return np.stack((
            (xx + 0.5) * lattice.dx_mm + lattice.lo_mm[0],
            (yy + 0.5) * lattice.dx_mm + lattice.lo_mm[1],
            (zz + 0.5) * lattice.dx_mm + lattice.lo_mm[2]), 1) / Config.MM
    def _pick(self, score, cap):
        flat = np.asarray(score).ravel()
        idx = np.flatnonzero(flat >= 0)
        if len(idx) > cap:
            idx = idx[np.argpartition(flat[idx], -cap)[-cap:]]
        return idx
    def _arrows(self, lattice, velocity, solid):
        self.arrow_pos = np.zeros((0, 3), np.float32)
        if not (args.wind or args.blower):
            return
        speed = np.linalg.norm(velocity, axis=-1)
        nz, ny, nx = solid.shape
        step = Config.ARROW_STRIDE
        zz, yy, xx = np.mgrid[0:nz:step, 0:ny:step, 0:nx:step]
        idx = (zz * ny * nx + yy * nx + xx).ravel()
        fast = (~solid.ravel()[idx]) & (speed.ravel()[idx] * lattice.ul > Config.MARKER_MIN_MS)
        idx = idx[fast]
        if len(idx) == 0:
            return
        if len(idx) > Config.ARROW_CAP:
            idx = idx[::len(idx) // Config.ARROW_CAP][:Config.ARROW_CAP]
        origin = self._centres(lattice, idx, solid.shape)
        vel = velocity.reshape(-1, 3)[idx] * lattice.ul
        mag = np.linalg.norm(vel, axis=1)
        length = np.minimum(mag * Config.ARROW_SEC, Config.ARROW_MAX_M)
        dire = vel / (mag[:, None] + Config.ARROW_EPS)
        tip = origin + dire * length[:, None]
        head = length * Config.ARROW_HEAD
        back = tip - dire * head[:, None]
        up = np.tile(np.array(Config.ARROW_REF, np.float32), (len(idx), 1))
        up[np.abs(np.sum(dire * up, axis=1)) > Config.ARROW_ALIGN] = Config.ARROW_ALT
        side = np.cross(dire, up)
        side /= np.linalg.norm(side, axis=1)[:, None]
        wing = side * (head * Config.ARROW_WING)[:, None]
        shaft = np.empty((len(idx) * 6, 3), np.float32)
        shaft[0::6], shaft[1::6] = origin, tip
        shaft[2::6], shaft[3::6] = tip, back + wing
        shaft[4::6], shaft[5::6] = tip, back - wing
        self.arrow_pos = shaft
    def _heat(self, lattice, solid):
        self.heat_pos = np.zeros((0, 3), np.float32)
        if not lattice.thermal:
            return
        show = (~solid) & (lattice.temperature > Config.HEAT_MARK_C)
        idx = self._pick(np.where(show, lattice.temperature, -1.0), Config.HEAT_CAP)
        if len(idx) == 0:
            return
        self.heat_pos = self._centres(lattice, idx, solid.shape).astype(np.float32)
        self.heat_color = temperature_color(lattice.temperature.ravel()[idx], Config.FLOOR_ALPHA)
    def _draw_gpu(self):
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA")
        gpu.state.face_culling_set("NONE")
        self._draw_blocks()
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
        self._draw_arrows()
        self._draw_heat()
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
    def _draw_blocks(self):
        if len(self.block_pos) == 0:
            return
        if self.mesh_new or self.color_new:
            fmt = gpu.types.GPUVertFormat()
            fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
            fmt.attr_add(id="color", comp_type="F32", len=4, fetch_mode="FLOAT")
            self.block_vbo = gpu.types.GPUVertBuf(fmt, len(self.block_pos))
            self.block_vbo.attr_fill("pos", self.block_pos)
            self.block_vbo.attr_fill("color", self.block_color)
            self.block_batch = gpu.types.GPUBatch(type="TRIS", buf=self.block_vbo)
            self.mesh_new = False
            self.color_new = False
        self.block_batch.draw(gpu.shader.from_builtin("SMOOTH_COLOR"))
    def _draw_arrows(self):
        if len(self.arrow_pos) == 0:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": self.arrow_pos})
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", Config.ARROW_PX)
        shader.uniform_float("color", Config.ARROW_COLOR)
        batch.draw(shader)
    def _draw_heat(self):
        if len(self.heat_pos) == 0:
            return
        gpu.state.point_size_set(Config.HEAT_PX)
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        batch = batch_for_shader(shader, "POINTS", {"pos": self.heat_pos, "color": self.heat_color})
        batch.draw(shader)
class App:
    def __init__(self):
        flags = (
            ("wind", args.wind), ("blower", args.blower), ("heat", args.heat),
            ("fire", args.fire), ("gravity", args.gravity))
        self.physics = [name.capitalize() for name, on in flags if on]
        self.lattice = Solver(
            BUILDS[args.build], args.cell, args.wind, args.heat, args.blower, args.fire, args.gravity)
        self.viewer = Viewer()
        self.viewer.clear()
        self.viewer.build(self.lattice.build)
        if args.scan:
            self.viewer.scan()
        self.viewer.bind(self.lattice)
        bpy.context.view_layer.objects.active = bpy.data.objects[self.lattice.boxes[0].name]
        blend = bpy.context.scene
        blend.frame_start, blend.frame_end, blend.render.fps = 1, Config.FRAME_END, Config.LIVE_FPS
        blend.frame_set(1)
        if args.gravity:
            self.bodies()
        self.carry, self.pending, self.wall = 0.0, False, 0.0
        self.t0, self.peak, self.clocked = 0.0, 0, False
        (ROOT / "out").mkdir(exist_ok=True)
        self.log = (ROOT / "out" / "live.log").open("w", encoding="utf-8")
        self.set_label(f"ForgeCAD: press Start | GPU {self.lattice.device.name}")
        self.viewer.look(args.view)
        world(blend)
    def set_label(self, text):
        STATE["status"] = text
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                for region in area.regions:
                    if region.type == "UI":
                        region.tag_redraw()
    def geometry(self):
        pos = {}
        graph = bpy.context.evaluated_depsgraph_get()
        for box in self.lattice.boxes:
            if not box.dynamic:
                continue
            obj = bpy.data.objects[box.name].evaluated_get(graph)
            loc, quat = obj.matrix_world.translation, obj.matrix_world.to_quaternion()
            if quat.w < 0:
                quat.negate()
            pos[box.name] = (
                loc.x * Config.MM - box.dx / 2, loc.y * Config.MM - box.dy / 2,
                loc.z * Config.MM - box.dz / 2, quat.w, quat.x, quat.y, quat.z)
        return pos
    def update(self):
        lattice = self.lattice
        if self.pending and not lattice.done.is_complete:
            return
        if not self.clocked:
            self.t0, self.clocked = time.perf_counter(), True
        if self.pending:
            self.pending, self.wall = False, time.perf_counter() - self.tick
            self.apply()
            if STATE["stop"]:
                return
        if STATE["stop"]:
            return
        if lattice.steps:
            self.viewer.sync_line()
            scene = bpy.context.scene
            scene.frame_set(scene.frame_current + 1)
        self.carry += 1.0 / Config.LIVE_FPS
        count = int(self.carry / lattice.dt)
        self.carry -= count * lattice.dt
        self.tick = time.perf_counter()
        lattice.set_geometry(self.geometry())
        lattice.advance(count)
        self.pending = True
    def apply(self):
        lattice = self.lattice
        frame = bpy.context.scene.frame_current
        velocity, solid, _ = lattice.field()
        if frame == 1:
            bpy.context.view_layer.objects.active = None
        self.regions = lattice.measure(velocity, solid)
        rho = lattice.live_rho.numpy()[~solid.ravel()]
        nan, low = int((~np.isfinite(rho)).sum()), float(rho.min())
        self.peak = max(self.peak, lattice.device.total_memory - lattice.device.free_memory)
        pool = wp.get_mempool_used_mem_high(lattice.device)
        self.viewer.show(lattice, velocity, solid)
        self.metrics = {}
        if lattice.thermal:
            self.metrics["gas_C"] = float(lattice.temperature[~solid].max())
            self.metrics["solid_C"] = float(lattice.matrix_c.ravel()[lattice.eps < 1].max())
        if lattice.fire:
            self.metrics.update(lattice.thermal.report())
        if args.wind:
            vel = np.asarray(lattice.uin, float) * lattice.ul
            self.metrics["wind_ms"] = float(np.linalg.norm(vel))
            self.metrics["wind_x"] = float(vel[0])
            self.metrics["wind_y"] = float(vel[1])
        sim_t = lattice.steps * lattice.dt
        gap = frame / Config.LIVE_FPS - sim_t
        still = next(iter(self.regions.values()))["still"]
        line = (
            f"STATUS frame={frame} steps={lattice.steps} sim_t={sim_t:.10f} "
            f"gap={gap:.10e} still={still:.9g} solid={lattice.solid_cells} cells={lattice.cells} "
            f"rho_min={low:.7f} nan={nan} pool_MiB={pool / Config.MIB:.2f} "
            f"device_MiB={self.peak / Config.MIB:.2f} elapsed={time.perf_counter() - self.t0:.3f}")
        for name, stats in self.regions.items():
            line += f" {name}.still={stats['still']:.9g} {name}.speed={stats['speed']:.9g}"
        for key, value in self.metrics.items():
            line += f" {key}={value:.9g}"
        sidebar = [", ".join(self.physics) or "Still air", f"Frame {frame}   {sim_t:.4f} s"]
        sidebar.append(f"{lattice.cells:,} cells   {lattice.solid_cells:,} solid")
        for name, stats in self.regions.items():
            sidebar.append(f"{name}  {stats['still']:.1%} still  {stats['speed']:.2f} m/s")
        if lattice.thermal:
            sidebar.append(f"Gas {self.metrics['gas_C']:.1f} C   Solid {self.metrics['solid_C']:.1f} C")
        if lattice.fire:
            sidebar.append(
                f"{self.metrics['Q_W'] / 1000:.3f} kW   O2 {1000 * self.metrics['O2_burn_kg']:.3f} g")
        if args.wind:
            sidebar.append(f"wind {self.metrics['wind_ms']:.2f} m/s")
        if args.gravity:
            for box in lattice.boxes:
                if box.dynamic:
                    height = bpy.data.objects[box.name].matrix_world.translation.z * Config.MM
                    sidebar.append(f"{box.name} z {height:.3f} mm")
        self.set_label(" | ".join(sidebar))
        print(line, flush=True)
        self.log.write(line + "\n")
        if nan or low <= 0:
            raise FloatingPointError(line)
        if args.stop_at and frame >= args.stop_at:
            STATE["stop"] = True
            STATE["quit"] = True
        self.shots(frame)
        self.log.flush()
    def shots(self, frame):
        due = [Path(path) for frame_s, path in args.shot_at if int(frame_s) == frame]
        if not due:
            return
        self.viewer.sync_line()
        bpy.context.view_layer.update()
        if args.scan and "scan" in bpy.data.objects:
            bpy.data.objects["scan"].hide_set(False)
        with view3d():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            for path in due:
                path.parent.mkdir(parents=True, exist_ok=True)
                bpy.ops.screen.screenshot(filepath=str(path.resolve()), check_existing=False)
                print(f"SHOT frame={frame} path={path.as_posix()}", flush=True)
    def bodies(self):
        scene = bpy.context.scene
        scene.gravity.z = -Config.GRAVITY_MS2
        hosts = {hole.host for hole in self.lattice.build.holes}
        with view3d():
            for box in self.lattice.boxes:
                shape = PARTS[box.part].shape
                if shape not in ("box", "tube", "cone"):
                    continue
                for other in bpy.context.view_layer.objects:
                    other.select_set(False)
                obj = bpy.data.objects[box.name]
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.rigidbody.object_add(type="ACTIVE" if box.dynamic else "PASSIVE")
                body = obj.rigid_body
                mesh = shape in ("cone", "tube") or box.name in hosts
                body.collision_shape = "MESH" if mesh else "BOX"
                if mesh:
                    body.mesh_source = "FINAL"
                body.restitution = Config.RESTITUTION
                body.use_margin = Config.USE_MARGIN
                volume = box.dx * box.dy * box.dz
                if shape == "cone":
                    volume = math.pi * volume / 12.0
                if box.dynamic or shape == "cone":
                    body.mass = MATERIALS[PARTS[box.part].material].density * volume
                    body.mass /= Config.MM ** 3
                if box.dynamic:
                    body.linear_damping = Config.LINEAR_DAMPING
                    body.angular_damping = Config.ANGULAR_DAMPING
                    body.use_deactivation = Config.USE_DEACTIVATION
                    body.use_start_deactivated = Config.USE_START_DEACTIVATED
            static = [
                box for box in self.lattice.boxes
                if not box.dynamic and PARTS[box.part].shape != "cone"]
            pad, thick = Config.GROUND_MARGIN_MM, Config.GROUND_THICK_MM
            x0, x1 = min(box.x for box in static) - pad, max(box.x + box.dx for box in static) + pad
            y0, y1 = min(box.y for box in static) - pad, max(box.y + box.dy for box in static) + pad
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=((x0 + x1) / (2 * Config.MM), (y0 + y1) / (2 * Config.MM),
                          (Config.GROUND_Z_MM - thick / 2) / Config.MM))
            ground = bpy.context.active_object
            ground.name = "ground"
            ground.dimensions = ((x1 - x0) / Config.MM, (y1 - y0) / Config.MM, thick / Config.MM)
            bpy.context.view_layer.update()
            bpy.ops.rigidbody.object_add(type="PASSIVE")
            ground.rigid_body.collision_shape = "BOX"
            ground.rigid_body.restitution = Config.RESTITUTION
            ground.rigid_body.use_margin = Config.USE_MARGIN
            ground.data.materials.append(bpy.data.materials["soil"])
            if any(PARTS[box.part].shape == "cone" for box in self.lattice.boxes):
                ground.hide_set(True)
            cache = scene.rigidbody_world.point_cache
            cache.frame_start, cache.frame_end = scene.frame_start, scene.frame_end
def _die():
    text = traceback.format_exc()
    sys.stderr.write(text)
    APP.log.write(text)
    APP.log.flush()
    APP.log.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
def guard(fn):
    def wrapped(*inner, **kwargs):
        try:
            return fn(*inner, **kwargs)
        except Exception:
            _die()
    return wrapped
def _finish():
    dismiss_splash()
    if args.shot:
        APP.viewer.sync_line()
        bpy.context.view_layer.update()
        if args.scan and "scan" in bpy.data.objects:
            bpy.data.objects["scan"].hide_set(False)
        with view3d():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            args.shot.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.screen.screenshot(filepath=str(args.shot.resolve()), check_existing=False)
    bpy.ops.wm.quit_blender()
def finish():
    guard(_finish)()
class OpStart(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.live_start", "Start"
    def invoke(self, context, event):
        STATE["stop"] = False
        STATE["quit"] = False
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(Config.LIVE_TIMER_S, window=context.window)
        APP.set_label("running: GPU compiling kernels, first frame soon")
        return {"RUNNING_MODAL"}
    def modal(self, context, event):
        return guard(self._modal)(context, event)
    def _modal(self, context, event):
        if event.type == "ESC":
            STATE["stop"] = True
        if event.type == "TIMER" or (STATE["stop"] and not APP.pending):
            APP.update()
        if STATE["stop"] and not APP.pending:
            context.window_manager.event_timer_remove(self._timer)
            APP.set_label("stopped | " + STATE["status"])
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
class OpScan(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_scan", "Scan"
    def execute(self, context):
        obj = bpy.data.objects["scan"]
        obj.hide_set(not obj.hide_get())
        return {"FINISHED"}
class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_forgecad_live"
    bl_label = "ForgeCAD Live"
    bl_space_type, bl_region_type, bl_category, bl_order = "VIEW_3D", "UI", "Item", -1
    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        if "scan" in bpy.data.objects:
            self.layout.operator("forgecad.toggle_scan", text="Scan")
        col = self.layout.column(align=True)
        col.scale_y = Config.PANEL_SCALE
        for line in STATE["status"].split(" | "):
            col.label(text=line)
def _start():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
    area.spaces.active.show_region_ui = True
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.forgecad.live_start("INVOKE_DEFAULT")
parser = argparse.ArgumentParser(prog="ForgeCAD")
parser.add_argument("build", choices=tuple(BUILDS))
for option in ("wind", "blower", "heat", "fire", "gravity", "start", "scan"):
    parser.add_argument("--" + option, action="store_true")
parser.add_argument("--cell", type=float, default=Config.WIND_CELL_MM)
parser.add_argument("--view", type=float, nargs=8, default=Config.LIVE_VIEW)
parser.add_argument("--stop-at", type=int)
parser.add_argument("--shot", type=Path)
parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
STATE = {"stop": False, "quit": False, "status": "idle"}
dismiss_splash()
APP = App()
for cls in (OpStart, OpStop, OpScan, Panel):
    bpy.utils.register_class(cls)
if args.start:
    bpy.app.timers.register(guard(_start), first_interval=Config.START_DELAY_S)
