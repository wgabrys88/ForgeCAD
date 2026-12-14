import argparse, json, math, os, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".warp"))
import bpy, bmesh
import numpy as np
import warp as wp
from mathutils import Matrix, Quaternion, Vector
class Config:
    WARP_DEVICE, WIND_CELL_MM, REFERENCE_MS, WIND_MS = "cuda:0", 40.0, 5.0, 5.0
    WIND_DIRECTION, GROUND_Z_MM, SIZE_TOL_MM = (-1, 0, 0), 0.0, 0.01
    DEFAULT_COLOR, GROUND_RGBA = "#e9b48a", (0.22, 0.22, 0.22, 1.0)
    BODY_SETTINGS = dict(restitution=0.0, use_margin=False)
    ACTIVE_SETTINGS = dict(linear_damping=0.0, angular_damping=0.0, use_deactivation=False, use_start_deactivated=False)
    FRAME_END, GRAVITY_MS2, RNG_SEED = 1_000_000, 9.81, 7
    NU_AIR, U_LB, CS = 1.5e-5, 0.05, 0.14
    MARGIN_MM = {"up": 650, "down": 1600, "side": 450, "top": 550}
    SPONGE_MM, SPONGE_MAX, SPIN_FT, DEAD = 300, 0.3, 5, 0.2
    CMAP_DARK_G, CMAP_LO, CMAP_HI = 0.12, (0.15, 0.45, 0.0), (0.85, 0.55, 0.05)
    GROUND_MARGIN_MM, GROUND_THICK_MM, GRID_PAD_MM = 200.0, 100.0, 0.0
    POSE_POS_DIGITS, POSE_ROT_DIGITS, WALL_EPS = 1, 4, 1e-4
    LIVE_FPS, LIVE_TIMER_S, SHOT_DELAY_S, START_DELAY_S = 24, 0.02, 0.4, 3.0
    FIELD_CAP, FIELD_HALF, MARKER_MIN_MS = 4000, 0.22, 0.025
    LIVE_VIEW = (0.256, 0.179, 0.22, 0.87789, 0.43240, 0.09092, 0.18460, 1.72264)
    LIVE_VIEWS = (LIVE_VIEW, (0.256, 0.179, 0.2, 0.59042, 0.46484, -0.40814, -0.51841, 1.19306))
    SUN_ELEVATION_DEG, SUN_ROTATION_DEG, SUN_STRENGTH, STILL_SAMPLES = 42.0, -35.0, 0.8, 32
    AMBIENT_C, ENTHALPY_BINS = 20.0, 4096
    CALM_MARGIN_MM, CALM_SPONGE_MM = dict(up=200, down=200, side=200, top=450), 100
    ERGUN_A, ERGUN_B = 150.0, 1.75
    # McCaffrey centreline speed, NBSIR 79-1910. Breaks in z/Q^0.4, then k for flame, intermittent, plume. Q in kW, z in m.
    MCCAFFREY, BED_NU = (0.08, 0.20, 6.84, 1.93, 1.12), (2.0, 1.1, 0.6)
    TEMP_PALETTE = (
        (20, 0.125, 0.164, 0.23), (60, 0.075, 0.31, 0.51), (180, 0.04, 0.65, 0.62), (350, 0.95, 0.22, 0.045),
        (650, 1.0, 0.045, 0.005), (1000, 1.6, 0.32, 0.018), (1600, 2.0, 1.3, 0.35), (2600, 2.5, 2.4, 1.8))
    PANEL_SCALE, HEAT_MARK_C, BED_SURFACE_CUTS, SCAN_DECIMATE = 0.74, 350.0, 13, 0.15
    SCAN_COARSE_RING, SCAN_REPORT_MM, SCAN_ICP_ITERS = 1.5, 10.0, 12
    SCAN_INLIER_MM, SCAN_GROUND_MM, SCAN_TALL_MM, SCAN_BIN_MM = 50.0, 40.0, 150.0, 20.0
    SCAN_INLIER_FRAC, SCAN_COVERAGE, SCAN_RMS_MAX_MM = 0.5, 0.8, 40.0
    SCAN_RANSAC, SCAN_SAMPLES, SCAN_MARGIN_MM = 40, 6000, 400.0
    YARD_PITCH_MM, GROUND_QUANTILE, GROUND_CAP_MM = 40.0, 0.2, 150.0
    SMOOTH_PASSES, SPIKE_MM, HOLE_NEIGHBORS = 2, 80.0, 5
    CANOPY_CLEAR_MM, CANOPY_MIN_MM, CANOPY_SUPPORT = 220.0, 40.0, 3
    WALL_CLEAR_MM, WALL_COUNT = 60.0, 12
    YARD_MARGIN_MM = {"up": 300, "down": 300, "side": 300, "top": 550}
    ARROW_CAP, HEAT_CAP, ARROW_M, ARROW_PX, HEAT_PX = 2500, 2500, 0.35, 3.0, 8.0
    ARROW_COLOR, BRICK_ALPHA = (0.15, 0.45, 0.95, 1.0), 0.35
    EDGE_NARROW, EDGE_WIDE = 0.012, 0.024
IDENTITY = (1.0, 0.0, 0.0, 0.0)
C = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
     (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [C.index(tuple(-v for v in c)) for c in C]
def as_unit(q):
    values = tuple(float(c) for c in q)
    if len(values) != 4:
        raise ValueError(f"rotation must be [w, x, y, z], got {q!r}")
    norm = math.sqrt(sum(c * c for c in values))
    if abs(norm - 1.0) > 1e-6:
        raise ValueError(f"rotation is not a unit quaternion: {q!r}")
    if abs(norm - 1.0) > 1e-15:
        return tuple(c / norm for c in values)
    return values
def rotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))
def turn(quat, points):
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    if single:
        points = points.reshape(1, 3)
    w, x, y, z = quat
    axis = np.array([x, y, z])
    tangent = 2.0 * np.cross(axis, points)
    out = points + w * tangent + np.cross(axis, tangent)
    return out[0] if single else out
def unit(direction):
    vector = np.asarray(direction, float)
    return vector / np.linalg.norm(vector)
def wind_velocity(keys, t):
    if t <= keys[0]["t"]:
        return keys[0]["speed"] * unit(keys[0]["direction"])
    if t >= keys[-1]["t"]:
        return keys[-1]["speed"] * unit(keys[-1]["direction"])
    for earlier, later in zip(keys, keys[1:]):
        if t <= later["t"]:
            span = later["t"] - earlier["t"]
            blend = 0.0 if span == 0.0 else (t - earlier["t"]) / span
            ease = 0.5 - 0.5 * math.cos(math.pi * blend)
            direction = (1.0 - ease) * unit(earlier["direction"]) + ease * unit(later["direction"])
            return ((1.0 - ease) * earlier["speed"] + ease * later["speed"]) * direction / np.linalg.norm(direction)
def swings(keys):
    axes = []
    for key in keys:
        direction = np.asarray(key["direction"], float)
        horizontal = np.abs(direction[:2])
        if horizontal[0] > 1e-8 and horizontal[1] > 1e-8:
            return True
        axes.append((horizontal[0] > 1e-8, horizontal[1] > 1e-8, np.sign(direction[0]), np.sign(direction[1])))
    return len(set(axes)) > 1
def pose_key(poses):
    pd, rd = Config.POSE_POS_DIGITS, Config.POSE_ROT_DIGITS
    return tuple(tuple(round(float(v), pd) for v in p[:3]) + tuple(round(float(v), rd) for v in p[3:]) for p in poses)
def omega(q0, q1, dt):
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    cw, cx, cy, cz = w0, -x0, -y0, -z0
    dw, dx = w1 * cw - x1 * cx - y1 * cy - z1 * cz, w1 * cx + x1 * cw + y1 * cz - z1 * cy
    dy, dz = w1 * cy - x1 * cz + y1 * cw + z1 * cx, w1 * cz + x1 * cy - y1 * cx + z1 * cw
    if dw < 0.0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    s = math.sqrt(dx * dx + dy * dy + dz * dz)
    if s < 1e-8:
        return (0.0, 0.0, 0.0)
    ang = 2.0 * math.atan2(s, dw) / dt
    return (dx / s * ang, dy / s * ang, dz / s * ang)
@wp.func
def feq_in(q: int, uin: wp.vec3, cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float)):
    cu = wp.dot(wp.vec3(float(cx[q]), float(cy[q]), float(cz[q])), uin)
    return w[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * wp.dot(uin, uin))
@wp.kernel
def k_voxel(n: wp.vec3i, lo: wp.vec3, dx: float, ne: int, cen: wp.array(dtype=wp.vec3), r0: wp.array(dtype=wp.vec3), r1: wp.array(dtype=wp.vec3),
            r2: wp.array(dtype=wp.vec3), half: wp.array(dtype=wp.vec3), solid: wp.array(dtype=int), vlin: wp.array(dtype=wp.vec3),
            omg: wp.array(dtype=wp.vec3), ul: float, uwall: wp.array(dtype=wp.vec3),
            ids: wp.array(dtype=int), owner: wp.array(dtype=int), mat: wp.array(dtype=int)):
    i = wp.tid()
    p = lo + wp.vec3((float(i % n[0]) + 0.5) * dx, (float((i // n[0]) % n[1]) + 0.5) * dx, (float(i // (n[0] * n[1])) + 0.5) * dx)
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
def k_step(n: wp.vec3i, f: wp.array(dtype=float), g: wp.array(dtype=float), solid: wp.array(dtype=int), sfull: wp.array(dtype=float),
           spres: wp.array(dtype=float), tau0: float, cs: float, uin: wp.vec3, far: int, avg: int, acc: wp.array(dtype=wp.vec4), uu: wp.array(dtype=wp.vec3),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int),
           uwall: wp.array(dtype=wp.vec3), live_rho: wp.array(dtype=float), T: wp.array(dtype=float), gas: wp.vec4, gravity: float,
           resistance: wp.array(dtype=wp.vec2), mat: wp.array(dtype=int), porosity: wp.array(dtype=float),
           inlet: wp.array(dtype=float), to_density: float, meter: wp.array(dtype=int), flux: wp.array(dtype=wp.vec3),
           oxygen: wp.array(dtype=float), adv: wp.array(dtype=wp.vec4), vent: wp.array(dtype=float), cp: float,
           jet: wp.array(dtype=wp.vec3), enthalpy: wp.array(dtype=float)):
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
            # A fixed cardinal wind keeps one outlet face. A schedule that swings uses equilibrium
            # on every open face, because moving that outlet made the run NaN as the old downstream face closed.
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
                    v = f[opp[q] * nn + i] + 6.0 * w[q] * (float(cx[q]) * uw[0] + float(cy[q]) * uw[1] + float(cz[q]) * uw[2])
                else:
                    v = f[q * nn + j]
        # Net populations crossing a link conserve mass even beside cutouts and moving walls.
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
        # Both sponge terms restore density to unity. Account for their exchanged air
        # at ambient conditions on entry and local conditions on exit.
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
    # Ergun drag in superficial velocity. Solve the nonlinear half-step analytically.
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
        f1 = 4.5 * w[q] * ((ea * ea - 1.0 / 3.0) * pxx + (eb * eb - 1.0 / 3.0) * pyy + (ec * ec - 1.0 / 3.0) * pzz + 2.0 * (ea * eb * pxy + ea * ec * pxz + eb * ec * pyz))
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
def k_refill(n: wp.vec3i, freed: wp.array(dtype=int), prev: wp.array(dtype=int), uu: wp.array(dtype=wp.vec3), f: wp.array(dtype=float),
             g: wp.array(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int), cz: wp.array(dtype=int), wgt: wp.array(dtype=float)):
    """Equilibrium at rho = 1 and the mean velocity of neighbours that were already fluid."""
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
class Material:
    def __init__(self, id, name, raw):
        self.id, self.name, self.raw = id, name, raw
    @property
    def density(self):
        return self.raw["density"]
class Part:
    def __init__(self, path, name, shape, material, raw):
        self.path, self.name, self.shape, self.material, self.raw = path, name, shape, material, raw
class Entry:
    def __init__(self, name, x, y, z, dx, dy, dz, raw, part=None, group="", rotation=IDENTITY, color=None, dynamic=False, initial_C=None):
        self.name, self.x, self.y, self.z, self.dx, self.dy, self.dz = name, x, y, z, dx, dy, dz
        self.raw, self.part, self.group, self.rotation = raw, part, group, rotation
        self.color, self.dynamic, self.initial_C, self.holes = color, dynamic, initial_C, ()
    @property
    def centre(self):
        return self.x + self.dx / 2, self.y + self.dy / 2, self.z + self.dz / 2
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def tube_entry(raw, part, outlet):
    tip = raw["tip_mm"]
    x, y, z = (b - a for a, b in zip(outlet, tip))
    yaw, tilt = math.atan2(y, x) / 2, math.atan2(math.hypot(x, y), z) / 2
    c, s, u, v = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    d = part.raw["outer_mm"]
    size = d, d, math.hypot(x, y, z)
    corner = [(a + b - h) / 2 for a, b, h in zip(outlet, tip, size)]
    return Entry(raw["name"], *corner, *size, raw, part, raw.get("group", ""), (c * u, -s * v, c * v, s * u), raw.get("color"), initial_C=raw.get("initial_C"))
def crosses(pipe, box):
    axes = np.array([rotate(box.rotation, axis) for axis in np.eye(3)])
    p = axes @ (np.array(pipe.centre) - box.centre)
    v = axes @ rotate(pipe.rotation, (0, 0, 1))
    h = np.array([box.dx, box.dy, box.dz]) / 2
    r = pipe.dz / 2
    if abs(p @ v) >= h @ abs(v) + r:
        return False
    cuts = sorted([-r, r] + [t for a, b, d in zip(p, v, h) if b for t in ((d - a) / b, (-d - a) / b) if -r < t < r])
    for lo, hi in zip(cuts, cuts[1:]):
        mid = p + v * ((lo + hi) / 2)
        w = v * (abs(mid) > h)
        t = np.clip((np.clip(mid, -h, h) - p) @ w / (w @ w), lo, hi) if w.any() else lo
        if np.linalg.norm(np.maximum(abs(p + v * t) - h, 0)) < pipe.dx / 2:
            return True
    return False
def box_entry(raw, part):
    size = tuple(raw[k] for k in ("dx", "dy", "dz"))
    name = raw["name"]
    if min(size) <= 0:
        raise ValueError(f"{name} needs positive dimensions")
    if part and "size" in part.raw:
        spec = part.raw["size"]
        if any(abs(a - b) > Config.SIZE_TOL_MM for a, b in zip(sorted(size), sorted(spec), strict=True)):
            raise ValueError(f"{name} dimensions {size} do not match {part.name} {spec} mm")
    return Entry(name, raw["x"], raw["y"], raw["z"], *size, raw, part, raw.get("group", ""), as_unit(raw.get("rotation", IDENTITY)), raw.get("color"), raw.get("dynamic", False), raw.get("initial_C"))
class Build:
    def __init__(self, path):
        self.path, self.raw = path, read_json(path)
        layers = [(path.parent, self.raw)]
        while "include" in layers[0][1]:
            base, raw = layers[0]
            src = base / raw["include"]
            layers.insert(0, (src.parent, read_json(src)))
        parts, groups, entries, self.scan = {}, {}, {}, None
        for base, data in layers:
            if "materials" in data:
                catalog = read_json(base / data["materials"])
                self.materials = {key: Material(i, key, props) for i, (key, props) in enumerate(catalog.items())}
            if "gas" in data:
                gas = data["gas"]
            if "scan" in data:
                self.scan = data["scan"]
            groups.update(data.get("groups", {}))
            for name, changes in data.get("overrides", {}).items():
                raw, source = entries[name]
                raw.update(changes)
                if "part" in changes and source != "":
                    entries[name] = raw, base / changes["part"]
            for collection in ("boxes", "regions"):
                for raw in data.get(collection, []):
                    name = raw["name"]
                    if name in entries:
                        raise ValueError(f"duplicate entry {name}")
                    source = base / (raw["part"] if "part" in raw else data["part"]) if collection == "boxes" else ""
                    entries[name] = raw.copy(), source
        self.gas, self.groups = self.materials[gas], groups
        self.boxes, self.regions = [], []
        for raw, source in entries.values():
            if source == "":
                self.regions.append(box_entry(raw, None))
                continue
            if source not in parts:
                p = read_json(source)
                parts[source] = Part(source, p["name"], p["shape"], self.materials[p["material"]], p)
            part = parts[source]
            made = tube_entry(raw, part, entries[raw["blower"]][0]["outlet_mm"]) if part.shape == "tube" else box_entry(raw, part)
            self.boxes.append(made)
        by_name = {e.name: e for e in self.boxes}
        for _, layer in layers:
            for h in layer.get("holes", []):
                host, pipe = by_name[h["host"]], by_name[h["pipe"]]
                if h["diameter_mm"] < pipe.dx:
                    raise ValueError(f"{host.name} opening is smaller than {pipe.name}")
                host.holes += ((pipe, h["diameter_mm"]),)
        for pipe in (e for e in self.boxes if e.part.shape == "tube"):
            for wall in self.boxes:
                if wall.part.shape == "box" and not wall.dynamic and wall.name != pipe.raw["blower"]:
                    if all(p is not pipe for p, _ in wall.holes) and crosses(pipe, wall):
                        raise ValueError(f"{pipe.name} needs an opening in {wall.name}")
class Cells:
    def set_geometry(self, positions):
        for e in self.build.boxes:
            if e.name in positions:
                p = positions[e.name]
                e.x, e.y, e.z, e.rotation = p[0], p[1], p[2], tuple(p[3:])
        poses = [(e.x, e.y, e.z, *e.rotation) for e in self.build.boxes]
        key = pose_key(poses)
        held = key == self.vox_key
        self._walls(self.poses, poses)
        self.poses = poses
        if held:
            self.vlin.fill(0.0)
            self.omg.fill(0.0)
            self.uwall.zero_()
            return
        self.vox_key = key
        b = self.build.boxes
        axes = [[rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)] for e in b]
        v3 = lambda rows: wp.array(rows, dtype=wp.vec3)
        wp.launch(k_voxel, self.cells, [wp.vec3i(*self.n), wp.vec3(*(self.lo_mm / 1000)), self.dx, len(b),
            v3([[c / 1000 for c in e.centre] for e in b]), v3([a[0] for a in axes]), v3([a[1] for a in axes]), v3([a[2] for a in axes]),
            v3([[e.dx / 2000, e.dy / 2000, e.dz / 2000] if e.part.shape not in ("tube", "heightmap", "interval") else [0, 0, 0] for e in b]),
            self.solid, v3(self.vlin), v3(self.omg), self.ul, self.uwall, self.ids, self.owner, self.mat])
        new = self.solid.numpy()
        if self.tubes:
            self._channels()
        self._heightmaps()
        self.eps = self.void[self.owner.numpy()]
        self.porosity.assign(self.eps)
        new[:] = self.eps == 0
        self.solid.assign(new)
        self.solid_cells = int(new.sum())
        if not self.primed:
            self.solid_prev = new.copy()
        else:
            self._refill(new)
            if self.thermal:
                self.thermal.remap()
    def _channels(self):
        owner, inlet = self.owner.numpy(), np.zeros(self.cells, np.float32)
        jet, self.ports, by_name, dx = np.zeros((self.cells, 3), np.float32), {}, {e.name: e for e in self.build.boxes}, self.dx_mm
        for pipe in self.tubes:
            fan = by_name[pipe.raw["blower"]]
            axis = np.array(rotate(pipe.rotation, (0, 0, 1)))
            start = np.array(pipe.centre) - axis * pipe.dz / 2
            end = start + axis * pipe.dz
            area = math.pi * (pipe.part.raw["inner_mm"] / 2) ** 2
            pad = pipe.dx / 2 + 2 * dx
            lower = np.floor((np.minimum(start, end) - pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            upper = np.ceil((np.maximum(start, end) + pad - self.lo_mm) / dx).astype(int).clip(0, self.n)
            grid = np.indices(upper - lower).reshape(3, -1).T + lower
            offset = self.lo_mm + (grid + 0.5) * dx - start
            along = offset @ axis
            radius = np.linalg.norm(offset - np.outer(along, axis), axis=1)
            inside = (along >= 0) & (along < pipe.dz)
            ids = np.ravel_multi_index(grid.T[::-1], self.n[::-1])
            for h, obj in enumerate(self.build.boxes, 1):
                for tube, diameter in obj.holes:
                    if tube is pipe:
                        owner[ids[inside & (radius < diameter / 2) & (owner[ids] == h)]] = 0
            a = abs(axis).argmax()
            layers = np.unique(grid[inside & (radius <= dx), a])[::int(np.sign(axis[a]))]
            inner = pipe.part.raw["inner_mm"] / 2
            rings = []
            for layer in layers:
                cells = np.flatnonzero(inside & (grid[:, a] == layer))
                order = np.argsort(radius[cells])
                chosen = order[radius[cells[order]] <= inner]
                rings.append(cells[chosen] if len(chosen) else cells[order[:1]])
            bore = np.concatenate(rings)
            neighbours = grid[bore, None, :] + np.asarray(C)
            sleeve = np.unique(np.ravel_multi_index(neighbours.reshape(-1, 3).T[::-1], self.n[::-1]))
            wall = inside & ((radius < pipe.dx / 2) | np.isin(ids, sleeve))
            owner[ids[wall]] = self.build.boxes.index(pipe) + 1
            owner[ids[bore]] = 0
            flow = fan.raw["flow_m3_h"] / 3600 if self.blower else 0.0
            inlet[ids[rings[0]]] = flow / len(rings[0])
            if area > 0.0:
                jet[ids[rings[0]]] = axis * ((flow * 1e6 / area) / self.ul)
            self.ports[pipe.name] = (ids[rings[-1]], axis, area, flow)
        tips = np.concatenate([port[0] for port in self.ports.values()])
        lookup = np.full(self.cells, -1, np.int32)
        lookup[tips] = np.arange(len(tips))
        self.meter, self.flux = wp.array(lookup, dtype=int), wp.zeros(len(tips), dtype=wp.vec3)
        self.inlet.assign(inlet)
        self.jet.assign(jet)
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])
    def _heightmaps(self):
        maps = [(i, e) for i, e in enumerate(self.build.boxes, 1) if e.part.shape in ("heightmap", "interval")]
        if not maps:
            return
        owner = self.owner.numpy()
        nx, ny, nz = (int(v) for v in self.n)
        cx = self.lo_mm[0] + (np.arange(nx) + 0.5) * self.dx_mm
        cy = self.lo_mm[1] + (np.arange(ny) + 0.5) * self.dx_mm
        cz = self.lo_mm[2] + (np.arange(nz) + 0.5) * self.dx_mm
        for index, entry in maps:
            pitch = float(entry.part.raw["pitch_mm"])
            field = np.asarray(entry.part.raw["heights_mm"], np.float32)
            rows, cols = field.shape
            fx, fy = (cx - entry.x) / pitch - 0.5, (cy - entry.y) / pitch - 0.5
            i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
            valid_x, valid_y = (i0 >= 0) & (i0 < cols - 1), (j0 >= 0) & (j0 < rows - 1)
            if not valid_x.any() or not valid_y.any():
                continue
            tx, ty = fx[valid_x] - i0[valid_x], fy[valid_y] - j0[valid_y]
            ii, jj = i0[valid_x], j0[valid_y]
            h00, h10 = field[np.ix_(jj, ii)], field[np.ix_(jj, ii + 1)]
            h01, h11 = field[np.ix_(jj + 1, ii)], field[np.ix_(jj + 1, ii + 1)]
            height = ((1 - ty)[:, None] * ((1 - tx) * h00 + tx * h10) + ty[:, None] * ((1 - tx) * h01 + tx * h11))
            floor = np.zeros_like(height)
            if entry.part.shape == "interval":
                base = np.asarray(entry.part.raw["base_mm"], np.float32)
                b00, b10 = base[np.ix_(jj, ii)], base[np.ix_(jj, ii + 1)]
                b01, b11 = base[np.ix_(jj + 1, ii)], base[np.ix_(jj + 1, ii + 1)]
                floor = ((1 - ty)[:, None] * ((1 - tx) * b00 + tx * b10) + ty[:, None] * ((1 - tx) * b01 + tx * b11))
            xs, ys = np.flatnonzero(valid_x), np.flatnonzero(valid_y)
            for ky, y in enumerate(ys):
                for kx, x in enumerate(xs):
                    lo, top = entry.z + float(floor[ky, kx]), entry.z + float(height[ky, kx])
                    for z, centre in enumerate(cz):
                        if centre < lo:
                            continue
                        if centre >= top:
                            break
                        flat = x + nx * (y + ny * z)
                        if owner[flat] == 0:
                            owner[flat] = index
        self.owner.assign(owner)
        self.mat.assign(self.ids.numpy()[owner])
    def _walls(self, old, poses):
        v, w = np.zeros((len(poses), 3), np.float32), np.zeros((len(poses), 3), np.float32)
        if old:
            dt = 1.0 / Config.LIVE_FPS
            for i, (a, b) in enumerate(zip(old, poses)):
                v[i] = (np.asarray(b[:3]) - np.asarray(a[:3])) / dt / 1000.0
                w[i] = omega(a[3:], b[3:], dt)
        self.vlin, self.omg = v, w
    def _refill(self, new):
        prev = self.solid_prev
        freed = np.flatnonzero((prev == 1) & (new == 0))
        self.solid_prev = new.copy()
        if len(freed) == 0:
            return
        wp.launch(k_refill, len(freed), [wp.vec3i(*self.n), wp.array(freed, dtype=int), wp.array(prev, dtype=int), self.uu, self.f, self.g, self.cx, self.cy, self.cz, self.w])
    def _sponges(self, uin):
        nx, ny, nz = (int(v) for v in self.n)
        z, y, x = np.meshgrid(*[np.arange(k, dtype=float) for k in (nz, ny, nx)], indexing="ij")
        thickness = (Config.SPONGE_MM if self.wind else Config.CALM_SPONGE_MM) / self.dx_mm
        ramp = lambda d: Config.SPONGE_MAX * np.clip(1 - d / thickness, 0, 1) ** 2
        dist = [x, nx - 1 - x, y, ny - 1 - y, nz - 1 - z]
        if not self.wind:
            pressure, full = ramp(np.minimum.reduce(dist)), np.zeros(self.cells, np.float32)
        elif self.swings:
            edge = ramp(np.minimum.reduce(dist))
            pressure, full = edge, edge
        else:
            ux, uy = float(uin[0]), float(uin[1])
            ax, ay = abs(ux), abs(uy)
            leaves = (ux < 0.0 and ax >= ay, ux > 0.0 and ax >= ay, uy < 0.0 and ay > ax, uy > 0.0 and ay > ax)
            outflow = [dist[i] for i, flag in enumerate(leaves) if flag]
            inflow = [dist[i] for i, flag in enumerate(leaves) if not flag]
            inflow.append(dist[4])
            pressure, full = ramp(np.maximum.reduce(outflow)), ramp(np.minimum.reduce(inflow))
        self.spres = wp.array(np.ascontiguousarray(pressure, np.float32).ravel(), dtype=float)
        self.sfull = wp.array(np.ascontiguousarray(full, np.float32).ravel(), dtype=float)
class Clock:
    def open_clock(self):
        self.dt = Config.U_LB * self.dx / self.scale_ms
        self.ul = self.dx / self.dt
        self.tau0 = 0.5 + 3 * Config.NU_AIR * self.dt / self.dx ** 2
        if self.wind_keys:
            self.uin = wind_velocity(self.wind_keys, 0.0) / self.ul
        else:
            self.uin = np.array(Config.WIND_DIRECTION, float) * (Config.WIND_MS / self.ul if self.wind else 0.0)
        self.spin = int(Config.SPIN_FT * int(self.n[0] / Config.U_LB))
    def sync_wind(self):
        if self.wind_keys:
            uin = wind_velocity(self.wind_keys, self.steps * self.dt) / self.ul
            if not np.allclose(uin, self.uin):
                self.uin = uin
                if not self.swings:
                    self._sponges(uin)
class Lattice(Cells, Clock):
    def __init__(self, build_path, cell_mm, wind, heat, blower, fire, gravity):
        self.fire, self.gravity, self.blower, self.wind, self.thermal = fire, gravity, blower, wind, None
        if fire and not heat:
            raise ValueError("--fire requires --heat")
        wp.init()
        self.device = wp.get_device(Config.WARP_DEVICE)
        wp.set_device(self.device)
        self.build = Build(Path(build_path))
        spec = self.build.raw.get("wind") if wind else None
        self.wind_keys = spec["keyframes"] if spec else None
        self.swings = bool(self.wind_keys) and swings(self.wind_keys)
        self.scale_ms = max(float(key["speed"]) for key in self.wind_keys) if self.wind_keys else Config.REFERENCE_MS
        b = [e for e in self.build.boxes if not e.dynamic]
        centres = np.array([e.centre for e in b])
        radii = [np.abs([rotate(e.rotation, row) for row in np.eye(3)]).T @ [e.dx / 2, e.dy / 2, e.dz / 2] for e in b]
        self.blo, self.bhi = (centres - radii).min(0), (centres + radii).max(0)
        m, s, dx = Config.MARGIN_MM, Config.SPONGE_MM, cell_mm
        if spec and "margin_mm" in spec:
            m = spec["margin_mm"]
        if not wind:
            m, s = Config.CALM_MARGIN_MM.copy(), Config.CALM_SPONGE_MM
            top = max(e.z + e.dz for e in self.build.boxes)
            m["top"] = max(m["top"], top - self.bhi[2] + dx)
        if self.swings:
            left, right = np.array([m["down"], m["down"], 0.0]), np.array([m["down"], m["down"], m["top"]], float)
        else:
            direction = np.array(Config.WIND_DIRECTION, float)
            left = np.where(direction < 0, m["down"], np.where(direction > 0, m["up"], m["side"]))
            right = np.where(direction > 0, m["down"], np.where(direction < 0, m["up"], m["side"]))
            right[2] = m["top"]
        lo = np.floor((self.blo - left - s - Config.GRID_PAD_MM) / dx) * dx
        lo[2] = Config.GROUND_Z_MM
        self.n = np.ceil((self.bhi + right + s + Config.GRID_PAD_MM - lo) / dx).astype(int)
        self.lo_mm, self.dx_mm, self.dx, self.cells = lo, dx, dx / 1000, int(self.n.prod())
        self.open_clock()
        self.done = wp.Event()
        self._sponges(self.uin)
        self.cx, self.cy, self.cz = (wp.array([c[k] for c in C], dtype=int) for k in range(3))
        self.w, self.opp = wp.array(W, dtype=float), wp.array(OPP, dtype=int)
        self.solid, self.owner, self.mat = wp.zeros(self.cells, dtype=int), wp.zeros(self.cells, dtype=int), wp.zeros(self.cells, dtype=int)
        self.ids = wp.array([self.build.gas.id] + [e.part.material.id for e in self.build.boxes], dtype=int)
        self.live_rho, self.uwall = wp.ones(self.cells, dtype=float), wp.zeros(self.cells, dtype=wp.vec3)
        self.vlin, self.omg = np.zeros((len(self.build.boxes), 3), np.float32), np.zeros((len(self.build.boxes), 3), np.float32)
        self.acc, self.uu = wp.zeros(self.cells, dtype=wp.vec4), wp.zeros(self.cells, dtype=wp.vec3)
        self.f = self.poses = self.vox_key = None
        self.primed = False
        self.porosity = wp.zeros(self.cells, dtype=float)
        self.void = np.array([1.0] + [e.part.material.raw["voidage"] if e.part.shape in ("porous", "interval") else 0.0 for e in self.build.boxes], np.float32)
        drag = np.zeros((len(self.build.materials), 2))
        for item in self.build.materials.values():
            raw = item.raw
            if "voidage" not in raw:
                continue
            if "drag" in raw and raw["drag"] == "canopy":
                drag[item.id] = (0.0, raw["cd"] * raw["leaf_area"] * self.dx)
            else:
                eps, diam = raw["voidage"], raw["diameter"]
                ratio = (1 - eps) / diam
                drag[item.id] = (Config.ERGUN_A * Config.NU_AIR * ratio ** 2 * self.dt / eps ** 3, Config.ERGUN_B * ratio * self.dx / eps ** 3)
        self.resistance = wp.array(drag, dtype=wp.vec2)
        self.inlet, self.meter, self.flux = wp.zeros(self.cells, dtype=float), None, None
        self.tubes = [e for e in self.build.boxes if e.part.shape == "tube"]
        self.ports, self.jet = {}, wp.zeros(self.cells, dtype=wp.vec3)
        self.enthalpy = wp.zeros(self.cells, dtype=float)
        self.set_geometry({})
        cu = np.asarray(C) @ self.uin
        feq = (np.array(W) * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * self.uin.dot(self.uin))).astype(np.float32)
        f = np.repeat(feq, self.cells).reshape(19, self.cells)
        f[:, self.solid.numpy() == 1] = 0
        self.f, self.g, self.steps, self.primed = wp.array(f.ravel(), dtype=float), wp.array(f.ravel(), dtype=float), 0, True
        g = self.build.gas.raw
        if heat:
            self.thermal = Heat(self)
        self.gas = wp.vec4(Config.AMBIENT_C + 273.15, g["T0_K"], g["S_mu"], 3 * g["mu0"] * self.dt / (g["density"] * self.dx ** 2))
    def advance(self, steps):
        self.sync_wind()
        if float(np.max(np.abs(self.vlin))) <= Config.WALL_EPS and float(np.max(np.abs(self.omg))) <= Config.WALL_EPS:
            self.uwall.zero_()
        n = wp.vec3i(*self.n)
        if self.tubes:
            self.frame_steps = steps
            self.flux.zero_()
        for step in range(steps):
            wp.launch(k_step, self.cells, [n, self.f, self.g, self.solid, self.sfull, self.spres, self.tau0, Config.CS, wp.vec3(*self.uin), int(self.swings),
                int(self.wind and self.steps >= self.spin), self.acc, self.uu, self.cx, self.cy, self.cz, self.w, self.opp, self.uwall, self.live_rho,
                self.thermal.T if self.thermal else None, self.gas, (Config.GRAVITY_MS2 if self.gravity else 0.0) * self.dt / self.ul,
                self.resistance, self.mat, self.porosity, self.inlet, self.dt / self.dx ** 3, self.meter, self.flux,
                self.thermal.O if self.fire else None, self.thermal.adv if self.thermal else None,
                self.thermal.outlet if self.thermal else None, self.thermal.gas[0] if self.thermal else 0.0, self.jet, self.enthalpy])
            if self.thermal:
                self.thermal.step()
            self.f, self.g, self.steps = self.g, self.f, self.steps + 1
        wp.record_event(self.done)
    def port_metrics(self):
        metrics = {}
        if self.tubes:
            u, frame, offset = self.uu.numpy() * self.ul, self.flux.numpy() * (self.ul / self.frame_steps), 0
            for name, (idx, axis, area, flow) in self.ports.items():
                a = abs(axis).argmax()
                meshed = len(idx) * self.dx_mm ** 2
                instant = np.sign(axis[a]) * u[idx, a].sum() * self.dx ** 2
                volume = np.sign(axis[a]) * frame[offset:offset + len(idx), a].sum() * self.dx ** 2
                offset += len(idx)
                ratio = (volume * 1e6 / meshed) ** 2 * meshed / ((flow * 1e6 / area) ** 2 * area) if flow else 0.0
                metrics.update({f"{name}.{k}": v for k, v in dict(area_mm2=area, grid_mm2=meshed, inlet_ms=flow * 1e6 / area,
                    grid_ms=volume * 1e6 / meshed, tip_ms=volume * 1e6 / area, m3_h=volume * 3600, instant_m3_h=instant * 3600, momentum_ratio=ratio).items()})
        return metrics
    def _field(self):
        nx, ny, nz = (int(v) for v in self.n)
        solid = self.solid.numpy().reshape(nz, ny, nx).astype(bool)
        if self.wind and self.steps > self.spin:
            a = self.acc.numpy().reshape(nz, ny, nx, 4)
            u = a[..., 1:] / np.where(solid | (a[..., 0] == 0), 1, a[..., 0])[..., None]
            return u, solid, a[..., 0] / (self.steps - self.spin)
        return self.uu.numpy().reshape(nz, ny, nx, 3), solid, self.live_rho.numpy().reshape(nz, ny, nx)
    def region(self, entry):
        c = [self.lo_mm[k] + (np.arange(self.n[k]) + 0.5) * self.dx_mm for k in range(3)]
        idx = [np.flatnonzero((a > low) & (a < low + length)) for a, low, length in zip(c, (entry.x, entry.y, entry.z), (entry.dx, entry.dy, entry.dz))]
        return np.ix_(*idx[::-1])
    def measure(self, u, solid):
        result = {}
        if self.thermal:
            self.temperature = self.thermal.T.numpy().reshape(solid.shape) - np.float32(273.15)
            self.matrix_C = self.thermal.Ts.numpy().reshape(solid.shape) - np.float32(273.15)
            if not np.isfinite(self.temperature).all() or not np.isfinite(self.matrix_C).all():
                raise FloatingPointError("Nonfinite temperature")
        pressure = (self.live_rho.numpy().reshape(solid.shape) - 1) * (self.ul ** 2 * self.build.gas.density / 3)
        for region in self.build.regions:
            sl = self.region(region)
            v = u[sl][~solid[sl]] * self.ul
            if len(v):
                result[region.name] = dict(still=float((np.linalg.norm(v, axis=1) < Config.DEAD * Config.REFERENCE_MS).mean()),
                    vz=float(v[:, 2].mean()), vz_max=float(v[:, 2].max()), pressure_Pa=float(pressure[sl][~solid[sl]].mean()))
                result[region.name]["speed"] = float(np.linalg.norm(v, axis=1).mean())
                if self.thermal:
                    t = self.temperature[sl][~solid[sl]]
                    result[region.name].update(mean_C=float(t.mean()), max_C=float(t.max()))
                    material = self.matrix_C[sl][self.eps.reshape(solid.shape)[sl] < 1]
                    if material.size:
                        result[region.name].update(solid_mean_C=float(material.mean()), solid_max_C=float(material.max()))
        return result
    def flow(self):
        u, solid, rho = self._field()
        return u, rho, solid
    def save(self, path):
        u, rho, solid = self.flow()
        path = Path(path)
        path.parent.mkdir(exist_ok=True)
        extra = {"temperature_C": self.temperature} if self.thermal else {}
        if self.thermal:
            extra.update(solid_C=self.matrix_C, porosity=self.eps.reshape(solid.shape))
        if self.fire:
            extra["oxygen_kg_m3"] = self.thermal.O.numpy().reshape(solid.shape)
        np.savez_compressed(path, **extra, velocity=np.ascontiguousarray(u, dtype=np.float32), density=np.ascontiguousarray(rho, dtype=np.float32),
            owner=self.owner.numpy().reshape(solid.shape), material=self.mat.numpy().reshape(solid.shape), solid=solid.astype(np.uint8),
            origin_mm=np.asarray(self.lo_mm, dtype=np.float64), cell_mm=np.float64(self.dx_mm), steps=np.int32(self.steps), sim_t=np.float64(self.steps * self.dt))
@wp.kernel
def properties(eps: wp.array(dtype=float), mat: wp.array(dtype=int), bins: wp.array(dtype=float), table: wp.array2d(dtype=wp.vec2),
               gas: wp.vec4, ambient: float, E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64),
               T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float),
               fire: int, oxygen: wp.array(dtype=wp.float64), O: wp.array(dtype=float),
               gas_bin: float, gas_temps: wp.array(dtype=float), enthalpy: wp.array(dtype=float)):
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
              T: wp.array(dtype=float), K: wp.array(dtype=float), Ts: wp.array(dtype=float), Ks: wp.array(dtype=float),
              E: wp.array(dtype=wp.float64), H: wp.array(dtype=wp.float64), adv: wp.array(dtype=wp.vec4),
              fluid: wp.vec4, nu: wp.vec3, bed: wp.array(dtype=wp.vec2), reaction: wp.array(dtype=wp.vec3),
              fire: int, chem: wp.vec3, inlet: wp.array(dtype=float), oxygen: wp.array(dtype=wp.float64),
              O: wp.array(dtype=float), totals: wp.array(dtype=wp.vec4)):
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
        # Wakao packed-bed heat transfer, particle area per bulk volume = 6(1-epsilon)/diameter.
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
            balance[2] = wp.min(wp.max(available, 0.0), float(left) * (1.0 - wp.exp(-rate * dt)))
            solid_delta += balance[2] * chem[1]
        oxygen[i] = left - wp.float64(balance[2])
        if wp.dot(balance, balance) > 0.0:
            totals[i] = totals[i] + balance
    if p > 0.0:
        E[i] = E[i] + wp.float64(gas_delta)
    if p < 1.0:
        H[i] = H[i] + wp.float64(solid_delta)
def enthalpy_table(build, ambient):
    count = Config.ENTHALPY_BINS
    bins, table = np.ones(len(build.materials)), np.zeros((len(build.materials), count, 2))
    for m in build.materials.values():
        if m is build.gas:
            continue
        d = m.raw
        cp, k = (d.get(key + "_curve", [[ambient, d[key]]]) for key in ("cp", "k"))
        end = max(cp[-1][0], k[-1][0]) if len(cp) + len(k) > 2 else ambient + count - 1
        t = np.linspace(ambient, end, count)
        c = np.interp(t, *zip(*cp)) * m.density
        energy = np.r_[0, np.cumsum((c[1:] + c[:-1]) * np.diff(t) * 0.5)]
        bins[m.id] = energy[-1] / (count - 1)
        temps = np.interp(np.linspace(0, energy[-1], count), energy, t)
        table[m.id, :, 0], table[m.id, :, 1] = temps + 273.15, np.interp(temps, *zip(*k))
    return bins, table
class Heat:
    def __init__(self, engine):
        e, self.e, g = engine, engine, engine.build.gas.raw
        self.t0 = Config.AMBIENT_C + 273.15
        self.rho = g["pressure"] / (g["R"] * self.t0)
        self.gas = wp.vec4(self.rho * g["cp"], g["k0"], g["T0_K"], g["S_k"])
        curve = g.get("cp_curve", [[Config.AMBIENT_C, g["cp"]]])
        temps_c = np.linspace(Config.AMBIENT_C, max(curve[-1][0], Config.AMBIENT_C + 1), Config.ENTHALPY_BINS)
        cpv = np.interp(temps_c, *zip(*curve)) * self.rho
        vol = np.r_[0, np.cumsum((cpv[1:] + cpv[:-1]) * np.diff(temps_c) * 0.5)]
        self.gas_bin = float(vol[-1] / (Config.ENTHALPY_BINS - 1))
        self.gas_kelvin = np.interp(np.linspace(0, vol[-1], Config.ENTHALPY_BINS), vol, temps_c) + 273.15
        self.gas_temps = wp.array(self.gas_kelvin.astype(np.float32), dtype=float)
        bins, table = enthalpy_table(e.build, Config.AMBIENT_C)
        self.bins, self.table = wp.array(bins, dtype=float), wp.array(table, dtype=wp.vec2)
        self.owner = e.owner.numpy()
        energy, gas_energy, porosity = np.zeros(e.cells), np.zeros(e.cells), e.porosity.numpy()
        for idx, obj in enumerate(e.build.boxes, 1):
            m = obj.part.material.id
            def initialize(cells, celsius):
                temperatures = table[m, :, 0]
                value = celsius + 273.15
                j = np.clip(np.searchsorted(temperatures, value) - 1, 0, len(temperatures) - 2)
                energy[cells] = bins[m] * (j + (value - temperatures[j]) / (temperatures[j + 1] - temperatures[j]))
            cells = np.flatnonzero(self.owner == idx)
            if obj.initial_C is not None:
                initialize(cells, obj.initial_C)
            for zone in obj.raw.get("zones", []):
                pos = (np.array(np.unravel_index(cells, e.n[::-1])).T[:, ::-1] + 0.5) * e.dx_mm + e.lo_mm
                low, span = (np.array([zone[p + a] for a in "xyz"]) for p in ("", "d"))
                mask = cells[np.all((pos >= low) & (pos < low + span), axis=1)]
                initialize(mask, zone["initial_C"])
                gas_energy[mask] = porosity[mask] * self._gas_joules(zone["initial_C"])
        self.E, self.H = wp.array(gas_energy, dtype=wp.float64), wp.array(energy * (1.0 - e.porosity.numpy()), dtype=wp.float64)
        self.T, self.K, self.Ts, self.Ks, self.outlet = (wp.zeros(e.cells, dtype=float) for _ in range(5))
        self.adv = wp.zeros(e.cells, dtype=wp.vec4)
        self.fluid = wp.vec4(self.rho, g["mu0"], g["T0_K"], g["S_mu"])
        self.chem, self.nu = wp.vec3(self.rho * g["oxygen"], g["J_kg_O2"], g["diffusivity"]), wp.vec3(*Config.BED_NU)
        bed, reaction = np.zeros((len(bins), 2)), np.zeros((len(bins), 3))
        for m in e.build.materials.values():
            d = m.raw
            if "diameter" in d:
                bed[m.id] = d["diameter"], m.density * d.get("LHV", 0) / self.chem[1]
            if "rate" in d:
                reaction[m.id] = d["ignition_C"] + 273.15, d["hot_C"] + 273.15, d["rate"]
        self.bed, self.reaction = wp.array(bed, dtype=wp.vec2), wp.array(reaction, dtype=wp.vec3)
        self.fuel = np.divide([m.density for m in e.build.materials.values()], bed[:, 1], out=np.zeros(len(bins)), where=bed[:, 1] > 0)
        oxygen = e.porosity.numpy() * self.chem[0] if e.fire else np.empty(0)
        self.oxygen, self.O, self.totals = wp.array(oxygen, dtype=wp.float64), wp.zeros(len(oxygen), dtype=float), wp.zeros(len(oxygen), dtype=wp.vec4)
        self.initial_O, self.initial, self.initial_E = oxygen.sum(dtype=float) * e.dx ** 3, self.H.numpy().sum() * e.dx ** 3, float(gas_energy.sum()) * e.dx ** 3
        self.remapped = self.remapped_O = self.last_burn = self.last_fuel = self.last_t = self.power = self.use = 0.0
        self.properties()
    def _gas_joules(self, celsius):
        value, temps = celsius + 273.15, self.gas_kelvin
        j = int(np.clip(np.searchsorted(temps, value) - 1, 0, len(temps) - 2))
        span = temps[j + 1] - temps[j]
        frac = 0.0 if span == 0 else (value - temps[j]) / span
        return self.gas_bin * (j + frac)
    def properties(self):
        e = self.e
        wp.launch(properties, e.cells, [e.porosity, e.mat, self.bins, self.table, self.gas, self.t0, self.E, self.H, self.T, self.K, self.Ts, self.Ks,
            int(e.fire), self.oxygen, self.O, self.gas_bin, self.gas_temps, e.enthalpy])
    def step(self):
        e = self.e
        wp.launch(transport, e.cells, [wp.vec3i(*e.n), e.dx, e.dt, self.gas[0], self.t0, e.ul, e.uu, e.mat, e.porosity, self.T, self.K, self.Ts, self.Ks,
            self.E, self.H, self.adv, self.fluid, self.nu, self.bed, self.reaction, int(e.fire), self.chem, e.inlet, self.oxygen, self.O, self.totals])
        self.properties()
    def remap(self):
        e, owner, energy, gas = self.e, self.e.owner.numpy(), self.H.numpy(), self.E.numpy()
        moved, new = owner != self.owner, energy.copy()
        new[moved] = 0.0
        for idx in np.unique(owner[moved]):
            if idx:
                old = energy[self.owner == idx]
                new[owner == idx] = old.mean() if len(old) else 0.0
        self.remapped += ((new - energy).sum() - gas[moved].sum()) * e.dx ** 3
        gas[moved], self.owner = 0.0, owner
        self.H.assign(new)
        self.E.assign(gas)
        if e.fire:
            oxygen, fresh = self.oxygen.numpy(), e.porosity.numpy()[moved] * self.chem[0]
            self.remapped_O += (fresh - oxygen[moved]).sum() * e.dx ** 3
            oxygen[moved] = fresh
            self.oxygen.assign(oxygen)
        self.properties()
    def report(self):
        e, vol = self.e, self.e.dx ** 3
        gas, solid = self.E.numpy().sum() * vol - self.initial_E, self.H.numpy().sum() * vol - self.initial
        out = self.outlet.numpy().sum(dtype=float) * vol
        report, burn = dict(gas_J=gas, solid_J=solid, out_J=out, remap_J=self.remapped, initial_J=self.initial), 0.0
        if e.fire:
            balance = self.totals.numpy()
            air, vent, used, blower = balance.sum(axis=0, dtype=float) * vol
            delta = self.oxygen.numpy().sum() * vol - self.initial_O
            err, burn = air + blower - vent - used + self.remapped_O - delta, used * self.chem[1]
            fuel = np.dot(np.bincount(e.mat.numpy(), weights=balance[:, 2], minlength=len(self.fuel)), self.fuel) * vol
            t = e.steps * e.dt
            if t > self.last_t:
                self.power, self.use = (burn - self.last_burn) / (t - self.last_t), (fuel - self.last_fuel) * 3600 / (t - self.last_t)
                self.last_t, self.last_burn, self.last_fuel = t, burn, fuel
            report.update(Q_W=self.power, fuel_kg_h=self.use, burn_J=burn, fuel_kg=fuel, O2_burn_kg=used, ambient_O2_kg=air, blower_O2_kg=blower,
                O2_in_kg=air + blower, O2_out_kg=vent, O2_delta_kg=delta, O2_error_kg=err, O2_pct=100 * abs(err) / used if used else 0.0)
        error = gas + solid + out - self.remapped - burn
        return dict(report, error_J=error, energy_pct=100 * abs(error) / burn if burn else 0.0)
class Scene:
    def clear(self):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    def mesh(self, entry, rings):
        n = entry.part.raw["segments"] if entry.part.shape == "tube" else 4
        z = entry.dz / 2000
        if rings:
            xy = [(math.cos(math.tau * i / n), math.sin(math.tau * i / n)) for i in range(n)]
            verts = [(x * d / 2000, y * d / 2000, k * z) for d, k in rings for x, y in xy]
        else:
            verts = [(x * entry.dx / 2000, y * entry.dy / 2000, k * z) for k in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces, capped = [], len(verts) == 2 * n
        for a in range(0, n if capped else len(verts), n):
            b = (a + n) % len(verts)
            for i in range(n):
                j = (i + 1) % n
                faces.append((a + i, a + j, b + j, b + i))
        if capped:
            faces.extend([list(reversed(range(n))), list(range(n, 2 * n))])
        data = bpy.data.meshes.new(entry.name)
        data.from_pydata(verts, [], faces)
        data.update()
        obj = bpy.data.objects.new(entry.name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj
    def material(self, entry, color):
        material = bpy.data.materials.new(entry.name)
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        bsdf, raw = nodes["Principled BSDF"], entry.part.material.raw
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = raw.get("roughness", 0.8)
        bsdf.inputs["Metallic"].default_value = raw.get("metallic", 0.0)
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_name, attr.attribute_type = "celsius", "GEOMETRY"
        add = nodes.new("ShaderNodeMath")
        add.operation, add.inputs[1].default_value = "ADD", 273.15
        body, span = nodes.new("ShaderNodeBlackbody"), nodes.new("ShaderNodeMapRange")
        span.inputs["From Min"].default_value, span.inputs["From Max"].default_value = 150.0, 1200.0
        span.inputs["To Min"].default_value = 0.0
        span.inputs["To Max"].default_value = 8.0 * (raw.get("emissivity") or 0.0)
        emit, mix, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeAddShader"), nodes["Material Output"]
        L = links.new
        L(attr.outputs["Fac"], add.inputs[0]); L(add.outputs["Value"], body.inputs["Temperature"]); L(body.outputs["Color"], emit.inputs["Color"])
        L(attr.outputs["Fac"], span.inputs["Value"]); L(span.outputs["Result"], emit.inputs["Strength"]); L(bsdf.outputs["BSDF"], mix.inputs[0])
        L(emit.outputs["Emission"], mix.inputs[1]); L(mix.outputs["Shader"], out.inputs["Surface"])
        if entry.part.shape == "box":
            material.surface_render_method = "BLENDED"
            material.use_transparency_overlap = True
            bsdf.inputs["Alpha"].default_value = Config.BRICK_ALPHA
        return material
    def height_mesh(self, entry):
        pitch, rows = entry.part.raw["pitch_mm"] / 1000.0, entry.part.raw["heights_mm"]
        width = len(rows[0])
        cx, cy, cz = entry.dx / 2000.0, entry.dy / 2000.0, entry.dz / 2000.0
        verts = [((i + 0.5) * pitch - cx, (j + 0.5) * pitch - cy, h / 1000.0 - cz) for j, row in enumerate(rows) for i, h in enumerate(row)]
        faces = [(a, a + 1, a + width + 1, a + width) for j in range(len(rows) - 1) for i in range(width - 1) for a in (j * width + i,)]
        data = bpy.data.meshes.new(entry.name)
        data.from_pydata(verts, [], faces)
        for poly in data.polygons: poly.use_smooth = False
        data.update()
        obj = bpy.data.objects.new(entry.name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj
    def build(self, build):
        scene = bpy.context.scene
        scene.unit_settings.system, scene.unit_settings.length_unit = "METRIC", "MILLIMETERS"
        solids = bpy.data.collections.new("solids")
        scene.collection.children.link(solids)
        for entry in build.boxes:
            if entry.part.shape in ("heightmap", "interval"):
                obj = self.height_mesh(entry)
            else:
                rings = ()
                if entry.part.shape == "tube":
                    d, inner = entry.dx, entry.part.raw["inner_mm"]
                    rings = ((d, -1), (d, 1), (inner, 1), (inner, -1))
                obj = self.mesh(entry, rings)
                if entry.part.shape == "porous":
                    mesh = bmesh.new()
                    mesh.from_mesh(obj.data)
                    bmesh.ops.subdivide_edges(mesh, edges=list(mesh.edges), cuts=Config.BED_SURFACE_CUTS, use_grid_fill=True)
                    mesh.to_mesh(obj.data)
                    mesh.free()
            obj.location = tuple(c / 1000 for c in entry.centre)
            obj.rotation_mode, obj.rotation_quaternion = "QUATERNION", entry.rotation
            style = build.groups.get(entry.group)
            color = (entry.color or (style["color"] if style else Config.DEFAULT_COLOR)).lstrip("#")
            obj.color = (*(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)), 1.0)
            attr = obj.data.color_attributes.new("surface", type="FLOAT_COLOR", domain="POINT")
            obj.data.color_attributes.active_color = attr
            attr.data.foreach_set("color", list(obj.color) * len(attr.data))
            hot = obj.data.attributes.new("celsius", "FLOAT", "POINT")
            hot.data.foreach_set("value", [Config.AMBIENT_C] * len(hot.data))
            obj.data.materials.append(self.material(entry, obj.color))
            if entry.part.shape == "box":
                solids.objects.link(obj)
        for entry in build.boxes:
            for pipe, diameter in entry.holes:
                cutter = self.mesh(pipe, ((diameter, -1), (diameter, 1)))
                cutter.parent = bpy.data.objects[pipe.name]
                cutter.hide_render = True
                cutter.hide_set(True)
                mod = bpy.data.objects[entry.name].modifiers.new("Opening", "BOOLEAN")
                mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", cutter
def line_art():
    # ISO 128-2:2022 type 02.1 is dash 12d gap 3d; wide is twice narrow. Type 05.1 is the scan skin, not per-triangle ink.
    solids = bpy.data.collections.get("solids")
    def strokes(name, level, radius, dashed):
        data = bpy.data.grease_pencils.new(name)
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        data.layers.new("ink").frames.new(1)
        art = obj.modifiers.new("Line", "LINEART")
        art.source_type, art.source_collection = "COLLECTION", solids
        art.level_start, art.level_end = level
        art.use_contour = art.use_crease = True
        art.radius = radius
        if dashed:
            dash = obj.modifiers.new("Dash", "GREASE_PENCIL_DASH")
            dash.segments[0].dash = 12
            dash.segments[0].gap = 3
        return obj
    strokes("visible", (0, 0), Config.EDGE_WIDE, False)
    strokes("hidden", (1, 8), Config.EDGE_NARROW, True)
def view3d():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)
def cache_path(mesh_path, tag):
    stat = mesh_path.stat()
    key = f"{stat.st_size}_{stat.st_mtime_ns}_{Config.SCAN_DECIMATE}_{tag}"
    return Path(os.path.expandvars("%LOCALAPPDATA%")) / "ForgeCAD" / "scan-cache" / key / "cropped.obj"
def import_obj(path):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z", validate_meshes=False)
    objs = list(bpy.context.selected_objects)
    with view3d():
        bpy.context.view_layer.objects.active = objs[0]
        if len(objs) > 1:
            bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "scan"
    return obj
def coords(obj):
    flat = np.empty(len(obj.data.vertices) * 3, np.float64)
    obj.data.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3)
def bounds(build):
    lows, highs = [], []
    for entry in build.boxes:
        if entry.dynamic:
            continue
        corners = np.array([[x, y, z] for x in (0, entry.dx) for y in (0, entry.dy) for z in (0, entry.dz)])
        world = np.array([rotate(entry.rotation, row) for row in corners - np.array([entry.dx, entry.dy, entry.dz]) / 2])
        world += np.array(entry.centre)
        lows.append(world.min(0))
        highs.append(world.max(0))
    return np.vstack(lows).min(0), np.vstack(highs).max(0)
def inside_box(raw, transform, limits):
    moved = transform["scale_mm"] * turn(tuple(transform["rotation"]), raw) + np.array(transform["translation_mm"])
    low, high = limits
    pad = Config.SCAN_MARGIN_MM
    return np.all((moved >= low - pad) & (moved <= high + pad), axis=1)
def crop_keep(obj, keep):
    mesh = obj.data
    select = np.ones(len(mesh.vertices), dtype=bool)
    select[keep] = False
    mesh.vertices.foreach_set("select", select)
    with view3d():
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="VERT")
        bpy.ops.object.mode_set(mode="OBJECT")
def decimate(obj):
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type, mod.ratio = "COLLAPSE", Config.SCAN_DECIMATE
    with view3d():
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
def export_obj(obj, cache, source):
    cache.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(filepath=str(cache), export_selected_objects=True, forward_axis="Y", up_axis="Z", export_uv=True, export_normals=True, export_materials=True)
    mtl = cache.with_suffix(".mtl")
    if mtl.exists():
        lines = []
        for line in mtl.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("map_kd"):
                leaf = "texture_1002.exr" if "1002" in line else "texture_1001.exr"
                line = "map_Kd " + str((source / leaf).resolve())
            lines.append(line)
        mtl.write_text("\n".join(lines) + "\n", encoding="utf-8")
def relink(obj, source):
    for material in obj.data.materials:
        if not material or not material.node_tree:
            continue
        nodes, links = material.node_tree.nodes, material.node_tree.links
        leaf = "texture_1002.exr" if "1002" in material.name else "texture_1001.exr"
        path = source / leaf
        if not path.exists():
            continue
        image = bpy.data.images.load(str(path), check_existing=True)
        image.colorspace_settings.name = "Linear Rec.709"
        images = [item for item in nodes if item.type == "TEX_IMAGE"]
        if images:
            node = images[0]
        else:
            node = nodes.new("ShaderNodeTexImage")
            principled = next(item for item in nodes if item.type == "BSDF_PRINCIPLED")
            links.new(node.outputs["Color"], principled.inputs["Base Color"])
        node.image = image
        principled = next((item for item in nodes if item.type == "BSDF_PRINCIPLED"), None)
        if principled:
            principled.inputs["Roughness"].default_value = 0.9
        if "1002" in material.name:
            mapping, texcoord = nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexCoord")
            mapping.inputs["Location"].default_value[0] = -1.0
            links.new(texcoord.outputs["UV"], mapping.inputs["Vector"])
            links.new(mapping.outputs["Vector"], node.inputs["Vector"])
def place(obj, transform):
    scale = transform["scale_mm"] / 1000.0
    obj.matrix_world = Matrix.LocRotScale(Vector(transform["translation_mm"]) / 1000.0, Quaternion(transform["rotation"]), Vector((scale, scale, scale)))
def scan_num(value):
    return f"{float(value):.6g}" if type(value) in (int, float) else "nan"
def scan_report(transform, mode, load_s=None, tris=None):
    load_s, tris = transform.get("load_s", load_s), transform.get("tris", tris)
    quat, shift = transform["rotation"], transform["translation_mm"]
    print("SCAN mode=%s scale_hist_mm=%s scale_icp_mm=%s scale_kept=%s edge_spread_mm=%s rms_mm=%s inlier_frac=%s coverage_x=%s coverage_y=%s qw=%s qx=%s qy=%s qz=%s tx=%s ty=%s tz=%s tris=%s load_s=%.3f" % (
        mode, scan_num(transform.get("scale_hist_mm", transform["scale_mm"])), scan_num(transform.get("scale_icp_mm", transform["scale_mm"])),
        transform.get("scale_kept", "stored"), scan_num(transform.get("edge_spread_mm")), scan_num(transform.get("rms_mm")),
        scan_num(transform.get("inlier_frac")), scan_num(transform.get("coverage_x")), scan_num(transform.get("coverage_y")),
        quat[0], quat[1], quat[2], quat[3], shift[0], shift[1], shift[2], tris, load_s or 0.0), flush=True)
def attach(build):
    spec = build.scan
    if not spec:
        return None
    started, mesh_path = time.perf_counter(), Path(os.path.expandvars(spec["mesh"]))
    stored = spec.get("transform") or {}
    if float(stored.get("scale_mm") or 0.0) <= 0.0:
        return None
    low, high = bounds(build)
    cache = cache_path(mesh_path, f"{low[0]:.0f}_{low[1]:.0f}_{high[0]:.0f}_{high[1]:.0f}")
    if cache.exists():
        obj = import_obj(cache)
        relink(obj, mesh_path.parent)
    else:
        obj = import_obj(mesh_path)
        crop_keep(obj, inside_box(coords(obj), stored, bounds(build)))
        decimate(obj)
        export_obj(obj, cache, mesh_path.parent)
    place(obj, stored)
    scan_report(stored, mode="apply", load_s=time.perf_counter() - started, tris=len(obj.data.polygons))
    return obj
def temperature_color(t):
    scale, *rgb = np.array(Config.TEMP_PALETTE).T
    return np.column_stack([np.interp(t, scale, c) for c in rgb] + [np.ones(len(t))]).astype(np.float32)
def cmap(s):
    s = np.asarray(s, dtype=np.float64)
    dark = s < Config.DEAD
    td = np.divide(s, Config.DEAD, out=np.zeros_like(s), where=dark)
    tb = np.minimum(1.0, np.maximum(0.0, s - Config.DEAD))
    lo, hi, g0 = Config.CMAP_LO, Config.CMAP_HI, Config.CMAP_DARK_G
    return np.stack((np.where(dark, 0.0, lo[0] + hi[0] * tb), np.where(dark, g0 * td, lo[1] + hi[1] * tb), np.where(dark, 0.0, lo[2] + hi[2] * tb), np.ones_like(s)), 1).astype(np.float32)
def dismiss_splash():
    prefs = bpy.context.preferences
    prefs.view.show_splash = False
    if prefs.is_dirty: prefs.is_dirty = False
    for window in list(bpy.context.window_manager.windows):
        screen = window.screen
        areas = [area.type for area in screen.areas] if screen else []
        if "VIEW_3D" not in areas and len(bpy.context.window_manager.windows) > 1:
            with bpy.context.temp_override(window=window): bpy.ops.wm.window_close()
def world(scene):
    scene.render.engine = "BLENDER_EEVEE"
    sky_world = scene.world or bpy.data.worlds.new("World")
    scene.world = sky_world
    sky_world.use_nodes = True
    nodes, links = sky_world.node_tree.nodes, sky_world.node_tree.links
    nodes.clear()
    sky = nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation = math.radians(Config.SUN_ELEVATION_DEG), math.radians(Config.SUN_ROTATION_DEG)
    back, out = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeOutputWorld")
    back.inputs["Strength"].default_value = Config.SUN_STRENGTH
    links.new(sky.outputs["Color"], back.inputs["Color"]); links.new(back.outputs["Background"], out.inputs["Surface"])
class Viewer:
    def __init__(self):
        self.surface_key, self.surfaces = None, []
        self.field_max_C = self.field_count = self.field_ms = 0.0
    def look(self, view):
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != "VIEW_3D":
                    continue
                sp = area.spaces.active
                sp.overlay.show_overlays, sp.show_gizmo = False, False
                sp.shading.type = "MATERIAL" if bpy.data.objects.get("scan") else "SOLID"
                sp.shading.color_type, sp.shading.show_backface_culling = "VERTEX", False
                sp.region_3d.view_perspective = "PERSP"
                sp.region_3d.view_location, sp.region_3d.view_rotation, sp.region_3d.view_distance = view[:3], view[3:7], view[7]
        scene = bpy.context.scene
        scene.view_settings.view_transform, scene.view_settings.look = "AgX", "None"
    def make_field(self):
        import gpu
        from gpu_extras.batch import batch_for_shader
        self.gpu, self.batch_for = gpu, batch_for_shader
        self.arrows, self.heat, self.heat_color, self.arrow_log = [], [], [], ""
        bpy.types.SpaceView3D.draw_handler_add(self._draw_gpu, (), "WINDOW", "POST_VIEW")
    def _draw_gpu(self):
        gpu, batch_for = self.gpu, self.batch_for
        gpu.state.depth_test_set("LESS_EQUAL")
        if self.arrows:
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            batch = batch_for(shader, "LINES", {"pos": self.arrows})
            shader.bind()
            shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            shader.uniform_float("lineWidth", Config.ARROW_PX)
            shader.uniform_float("color", Config.ARROW_COLOR)
            batch.draw(shader)
        if self.heat:
            shader = gpu.shader.from_builtin("SMOOTH_COLOR")
            batch = batch_for(shader, "POINTS", {"pos": self.heat, "color": self.heat_color})
            gpu.state.point_size_set(Config.HEAT_PX)
            batch.draw(shader)
        gpu.state.depth_test_set("NONE")
    def _pick(self, score, cap):
        flat = np.asarray(score).ravel()
        idx = np.flatnonzero(flat >= 0)
        if len(idx) > cap:
            idx = idx[np.argpartition(flat[idx], -cap)[-cap:]]
        return idx
    def _centres(self, w, idx, shape):
        zz, yy, xx = np.unravel_index(idx, shape)
        return np.stack(((xx + 0.5) * w.dx_mm + w.lo_mm[0], (yy + 0.5) * w.dx_mm + w.lo_mm[1], (zz + 0.5) * w.dx_mm + w.lo_mm[2]), 1) / 1000.0
    def draw_field(self, w, u, solid):
        started, speed = time.perf_counter(), np.linalg.norm(u, axis=-1)
        self.arrows, self.heat, self.heat_color, self.arrow_log = [], [], [], ""
        if args.wind or args.blower:
            show = (~solid) & (speed * w.ul > Config.MARKER_MIN_MS)
            idx = self._pick(np.where(show, speed, -1.0), Config.ARROW_CAP)
            if len(idx):
                origin = self._centres(w, idx, solid.shape)
                vel = u.reshape(-1, 3)[idx] * w.ul
                length = np.linalg.norm(vel, axis=1)
                step = vel / (length[:, None] + 1e-8) * Config.ARROW_M
                pairs = np.empty((len(idx) * 2, 3), np.float32)
                pairs[0::2], pairs[1::2] = origin, origin + step
                self.arrows = pairs.reshape(-1, 3).tolist()
                best = int(np.argmax(length))
                self.arrow_log = f"ARROW cell={int(idx[best])} u_ms={vel[best][0]:.4f},{vel[best][1]:.4f},{vel[best][2]:.4f}"
        if w.thermal and (args.heat or args.fire):
            show = (~solid) & (w.temperature > Config.HEAT_MARK_C)
            idx = self._pick(np.where(show, w.temperature, -1.0), Config.HEAT_CAP)
            if len(idx):
                self.heat = self._centres(w, idx, solid.shape).tolist()
                self.heat_color = temperature_color(w.temperature.ravel()[idx]).tolist()
                self.field_max_C = float(w.temperature.ravel()[idx].max())
        self.field_count = len(self.arrows) // 2 + len(self.heat)
        self.field_ms = (time.perf_counter() - started) * 1000
    def paint(self, w, u, solid):
        if w.thermal:
            if self.surface_key != w.vox_key:
                self.surface_key, self.surfaces = w.vox_key, []
                owner = w.owner.numpy()
                for i, e in enumerate(w.build.boxes, 1):
                    obj = bpy.data.objects[e.name]
                    cells = np.flatnonzero(owner == i)
                    if len(cells):
                        centres = np.stack(np.unravel_index(cells, w.n[::-1])[::-1], 1)
                        centres = (centres + 0.5) * w.dx_mm + w.lo_mm
                        points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices]) * 1000
                        near = [cells[np.argmin(np.sum((centres - p) ** 2, axis=1))] for p in points]
                        self.surfaces.append((obj.data, near))
            for mesh, near in self.surfaces:
                celsius = w.matrix_C.ravel()[near]
                mesh.color_attributes["surface"].data.foreach_set("color", temperature_color(celsius).ravel())
                mesh.attributes["celsius"].data.foreach_set("value", celsius.astype(np.float32))
                mesh.update()
        self.draw_field(w, u, solid)
class App:
    def __init__(self):
        self.physics = [name.capitalize() for name, on in (("wind", args.wind), ("blower", args.blower), ("heat", args.heat), ("fire", args.fire), ("gravity", args.gravity)) if on]
        self.lattice = Lattice(args.build.resolve(), args.cell, args.wind, args.heat, args.blower, args.fire, args.gravity)
        self.viewer = Viewer()
        scene = Scene(); scene.clear(); scene.build(self.lattice.build); line_art(); attach(self.lattice.build)
        bpy.context.view_layer.objects.active = bpy.data.objects[self.lattice.build.boxes[0].name]
        blend = bpy.context.scene
        blend.frame_start, blend.frame_end, blend.render.fps = 1, Config.FRAME_END, Config.LIVE_FPS
        blend.frame_set(1)
        self.dyn = {e.name: e.centre[2] for e in self.lattice.build.boxes if e.dynamic}
        if args.gravity: self.bodies()
        self.carry, self.pending, self.wall, self.t0, self.peak, self.clocked = 0.0, False, 0.0, 0.0, 0, False
        self.viewer.make_field()
        (ROOT / "out").mkdir(exist_ok=True)
        self.log = (ROOT / "out" / "live.log").open("w", encoding="utf-8")
        self.set_label(f"ForgeCAD: press Start | GPU {self.lattice.device.name}")
        self.viewer.look(args.view)
        world(blend)
    def set_label(self, text):
        STATE["status"] = text
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type == "UI":
                            region.tag_redraw()
    def geometry(self):
        pos, graph = {}, bpy.context.evaluated_depsgraph_get()
        for e in self.lattice.build.boxes:
            m = bpy.data.objects[e.name].evaluated_get(graph).matrix_world
            t, q = m.translation, m.to_quaternion()
            if q.w < 0: q.negate()
            pos[e.name] = (t.x * 1000 - e.dx / 2, t.y * 1000 - e.dy / 2, t.z * 1000 - e.dz / 2, *q)
        return pos
    def update(self):
        w = self.lattice
        if self.pending and not w.done.is_complete: return
        if not self.clocked: self.t0, self.clocked = time.perf_counter(), True
        if self.pending:
            self.pending, self.wall = False, time.perf_counter() - self.tick
            self.apply()
            if STATE["stop"]: self.save(); return
        if STATE["stop"]: return
        if w.steps: bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        self.carry += 1.0 / Config.LIVE_FPS
        n = int(self.carry / w.dt)
        self.carry -= n * w.dt
        self.tick = time.perf_counter()
        w.set_geometry(self.geometry())
        w.advance(n)
        self.pending = True
    def apply(self):
        w, frame, started = self.lattice, bpy.context.scene.frame_current, time.perf_counter()
        u, solid, _ = w._field()
        if frame == 1: bpy.context.view_layer.objects.active = None
        self.regions = w.measure(u, solid)
        still = next(iter(self.regions.values()))["still"] if self.regions else None
        rho = w.live_rho.numpy()[~solid.ravel()]
        nan, low = int((~np.isfinite(rho)).sum()), float(rho.min())
        self.peak = max(self.peak, w.device.total_memory - w.device.free_memory)
        pool = wp.get_mempool_used_mem_high(w.device)
        self.viewer.paint(w, u, solid)
        ms, sim_t, blender_t = (time.perf_counter() - started) * 1000, w.steps * w.dt, frame / Config.LIVE_FPS
        status = [", ".join(self.physics) or "Still air", f"Frame {frame}   {sim_t:.4f} s", f"{w.steps} steps   {self.wall:.3f} s/frame",
            f"{w.cells:,} cells   {w.dx_mm:g} mm", f"{w.solid_cells:,} solid   {self.viewer.field_count} field", f"{pool / 2**20:.1f} MiB Warp", w.device.name]
        if w.thermal: status.append("Region    Still    Mean / peak C")
        for name, d in self.regions.items():
            label = f"{name}  {d['still']:.1%} still"
            if w.thermal: label += f"  {d['mean_C']:.0f} / {d['max_C']:.0f} C"
            status.append(label)
        self.metrics = w.thermal.report() if w.thermal else {}
        if w.thermal:
            self.metrics.update(gas_C=w.temperature[~solid].max(), solid_C=w.matrix_C.ravel()[w.eps < 1].max(),
                max_ms=np.linalg.norm(u, axis=-1).max() * w.ul, field_max_C=self.viewer.field_max_C or 0.0)
            status.append(f"Gas {self.metrics['gas_C']:.1f} C   Solid {self.metrics['solid_C']:.1f} C")
        if w.fire:
            power = self.metrics.get("Q_W", 0.0) / 1000.0
            break_z, break_high, flame, intermittent, plume = Config.MCCAFFREY
            for region in w.build.regions:
                height = (region.z + region.dz / 2) / 1000.0
                if power <= 0.0 or height <= 0.0 or region.name not in self.regions:
                    continue
                place = height / power ** 0.4
                speed = flame * height ** 0.5 if place < break_z else intermittent * power ** 0.2 if place < break_high else plume * (power / height) ** (1.0 / 3.0)
                peak = self.regions[region.name]["vz_max"]
                self.metrics[f"{region.name}.mccaffrey_ms"] = speed
                self.metrics[f"{region.name}.plume_ratio"] = peak / speed if speed else 0.0
            oxygen = w.thermal.O.numpy()
            if not np.isfinite(oxygen).all() or oxygen.min() < 0:
                raise FloatingPointError("Invalid oxygen inventory")
            m = self.metrics
            status += [f"{m['Q_W'] / 1000:.3f} kW   {m['fuel_kg_h']:.3f} kg/h", f"O2 consumed {1000 * m['O2_burn_kg']:.3f} g", f"Energy error {m['energy_pct']:.4f}%"]
        self.metrics.update(w.port_metrics())
        for name in w.ports:
            status.append(f"{name} {self.metrics[name + '.m3_h']:.2f} m3/h   {self.metrics[name + '.tip_ms']:.2f} m/s")
        if args.gravity:
            for name in self.dyn:
                status.append(f"{name}   z {bpy.data.objects[name].matrix_world.translation.z * 1000:.3f} mm")
        if args.wind:
            vel = np.asarray(w.uin, float) * w.ul
            self.metrics["wind_ms"], self.metrics["wind_x"], self.metrics["wind_y"] = float(np.linalg.norm(vel)), float(vel[0]), float(vel[1])
            status.append(f"wind {self.metrics['wind_ms']:.2f} m/s  ({vel[0]:+.2f}, {vel[1]:+.2f})")
        self.set_label(" | ".join(status))
        line = (f"STATUS frame={frame} steps={w.steps} sim_t={sim_t:.10f} gap={blender_t - sim_t:.10e} "
            f"still={still} solid={w.solid_cells} cells={w.cells} rho_min={low:.7f} nan={nan} "
            f"pool_MiB={pool / 2**20:.2f} device_MiB={self.peak / 2**20:.2f} elapsed={time.perf_counter() - self.t0:.3f}")
        self.metrics.update({f"{name}.{key}": val for name, stats in self.regions.items() for key, val in stats.items()})
        line += "".join(f" {k}={v:.9g}" for k, v in self.metrics.items())
        map_line = f"MAP ms={ms:.3f} wall={self.wall:.4f} field_ms={self.viewer.field_ms:.3f}"
        print(line, flush=True); print(map_line, flush=True)
        self.log.write(line + "\n" + map_line + "\n")
        if self.viewer.arrow_log:
            print(self.viewer.arrow_log, flush=True)
            self.log.write(self.viewer.arrow_log + "\n")
        if args.gravity and self.dyn:
            scene, sub = bpy.context.scene, bpy.context.scene.rigidbody_world.substeps_per_frame
            g, dtb, nsub = abs(scene.gravity.z) * 1000.0, 1.0 / (scene.render.fps * sub), (frame - 1) * sub
            for name, z0 in self.dyn.items():
                z_mm = bpy.data.objects[name].matrix_world.translation.z * 1000.0
                euler = z0 - g * dtb * dtb * nsub * (nsub + 1) / 2.0
                half = z0 - 0.5 * g * ((frame - 1) / scene.render.fps) ** 2
                body = f"BODY name={name} frame={frame} z_mm={z_mm:.4f} euler_mm={euler:.4f} half_mm={half:.4f}"
                print(body, flush=True)
                self.log.write(body + "\n")
        if nan or low <= 0: raise FloatingPointError(line)
        if args.stop_at and frame >= args.stop_at: STATE["stop"] = STATE["quit"] = True
        self.shots(frame)
        self.log.flush()
    def shots(self, frame):
        due = [Path(path) for frame_s, path in args.shot_at if int(frame_s) == frame]
        if not due: return
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            for path in due:
                path.parent.mkdir(parents=True, exist_ok=True)
                bpy.ops.screen.screenshot(filepath=str(path.resolve()), check_existing=False)
                print(f"SHOT frame={frame} path={path.as_posix()}", flush=True)
    def bodies(self):
        scene = bpy.context.scene
        scene.gravity.z = -Config.GRAVITY_MS2
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=win, area=area, region=region):
            for e in self.lattice.build.boxes:
                if e.part.shape in ("porous", "heightmap", "interval"):
                    continue
                obj = bpy.data.objects[e.name]
                for other in bpy.context.view_layer.objects:
                    other.select_set(False)
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.rigidbody.object_add(type="ACTIVE" if e.dynamic else "PASSIVE")
                rb = obj.rigid_body
                rb.collision_shape = "MESH" if e.holes or e.part.shape == "tube" else "BOX"
                if rb.collision_shape == "MESH":
                    rb.mesh_source = "FINAL"
                for key, value in Config.BODY_SETTINGS.items():
                    setattr(rb, key, value)
                if e.dynamic:
                    rb.mass = e.part.material.density * e.dx * e.dy * e.dz * 1e-9
                    for key, value in Config.ACTIVE_SETTINGS.items():
                        setattr(rb, key, value)
            static = [e for e in self.lattice.build.boxes if not e.dynamic]
            pad, thick = Config.GROUND_MARGIN_MM, Config.GROUND_THICK_MM
            x0, x1 = min(e.x for e in static) - pad, max(e.x + e.dx for e in static) + pad
            y0, y1 = min(e.y for e in static) - pad, max(e.y + e.dy for e in static) + pad
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=((x0 + x1) / 2000.0, (y0 + y1) / 2000.0, (Config.GROUND_Z_MM - thick / 2) / 1000.0))
            ground = bpy.context.active_object
            ground.name, ground.dimensions = "ground", ((x1 - x0) / 1000.0, (y1 - y0) / 1000.0, thick / 1000.0)
            bpy.context.view_layer.update()
            mat = bpy.data.materials.new("ground")
            mat.diffuse_color = Config.GROUND_RGBA
            ground.data.materials.append(mat)
            ground.color = mat.diffuse_color
            bpy.ops.rigidbody.object_add(type="PASSIVE")
            ground.rigid_body.collision_shape = "BOX"
            for key, value in Config.BODY_SETTINGS.items():
                setattr(ground.rigid_body, key, value)
            pc = scene.rigidbody_world.point_cache
            pc.frame_start, pc.frame_end = scene.frame_start, scene.frame_end
            print(f"CACHE {pc.frame_start} {pc.frame_end}", flush=True)
    def save(self):
        self.lattice.save(ROOT / "out" / "air.npz")
def _die():
    text = traceback.format_exc()
    sys.stderr.write(text); APP.log.write(text); APP.log.flush(); APP.log.close()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
def finish():
    try:
        dismiss_splash()
        if args.shot:
            args.shot.parent.mkdir(parents=True, exist_ok=True); bpy.ops.screen.screenshot(filepath=str(args.shot.resolve()), check_existing=False)
        bpy.ops.wm.quit_blender()
    except Exception:
        _die()
class OpStart(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.live_start", "Start"
    def invoke(self, context, event):
        STATE["stop"] = STATE["quit"] = False
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(Config.LIVE_TIMER_S, window=context.window)
        APP.set_label("running: GPU compiling kernels, first frame soon")
        return {"RUNNING_MODAL"}
    def modal(self, context, event):
        try:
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
        except Exception:
            _die()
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
        row = self.layout.row(); row.operator("forgecad.live_start", icon="PLAY"); row.operator("forgecad.live_stop", icon="PAUSE")
        col = self.layout.column(align=True)
        col.scale_y = Config.PANEL_SCALE
        for line in STATE["status"].split(" | "):
            col.label(text=line)
def _start():
    try:
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        area.spaces.active.show_region_ui = True
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.forgecad.live_start("INVOKE_DEFAULT")
    except Exception:
        _die()
def obj_vertices(path):
    vs = []
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
    return np.asarray(vs, np.float64)
def column_quantile(col, z, n, q):
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    cuts = np.flatnonzero(np.diff(col)) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, col.size]
    out = np.zeros(n, np.float32)
    out[col[starts]] = z[starts + ((ends - starts - 1) * q).astype(int)]
    return out
def blur(field, passes):
    acc, h, w = field.copy(), *field.shape
    for _ in range(passes):
        pad = np.pad(acc, 1, mode="edge")
        acc = sum(pad[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0
    return acc
def ground_field(field):
    field = np.minimum(blur(field, Config.SMOOTH_PASSES), Config.GROUND_CAP_MM)
    near = blur(field, 1)
    field = field.copy()
    hot = field - near > Config.SPIKE_MM
    field[hot] = near[hot]
    hole, h, w = field == 0, *field.shape
    pad = np.pad(field, 1, mode="edge")
    total = sum(pad[i:i + h, j:j + w] for i in range(3) for j in range(3))
    count = sum((pad[i:i + h, j:j + w] > 0) for i in range(3) for j in range(3))
    take = hole & (count >= Config.HOLE_NEIGHBORS)
    field[take] = total[take] / count[take]
    return field
def zero_static(field, origin, pitch, build):
    for entry in build.boxes:
        if entry.dynamic or entry.part.shape in ("heightmap", "interval"):
            continue
        x0, y0 = int((entry.x - origin[0]) / pitch), int((entry.y - origin[1]) / pitch)
        x1 = int(np.ceil((entry.x + entry.dx - origin[0]) / pitch))
        y1 = int(np.ceil((entry.y + entry.dy - origin[1]) / pitch))
        field[max(y0, 0):y1, max(x0, 0):x1] = 0
    return field
def crown(col, z, ground, n, ny, nx):
    keep = z > ground[col] + Config.CANOPY_CLEAR_MM
    base, top = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if keep.any():
        base[:] = np.inf
        np.minimum.at(base, col[keep], z[keep])
        np.maximum.at(top, col[keep], z[keep])
        base[~np.isfinite(base)] = 0
    thin = (top - base) < Config.CANOPY_MIN_MM
    base[thin], top[thin] = 0, 0
    mask = (top > base).reshape(ny, nx)
    pad = np.pad(mask, 1)
    near = sum(pad[i:i + ny, j:j + nx] for i in range(3) for j in range(3))
    drop = ~(mask & (near >= Config.CANOPY_SUPPORT)).ravel()
    base[drop], top[drop] = 0, 0
    return base.reshape(ny, nx), top.reshape(ny, nx)
def wall_field(col, z, ground, n, ny, nx):
    band = (z > ground[col] + Config.WALL_CLEAR_MM) & (z < ground[col] + Config.CANOPY_CLEAR_MM)
    count, height = np.bincount(col[band], minlength=n), np.zeros(n, np.float32)
    if band.any():
        np.maximum.at(height, col[band], z[band])
    height[count < Config.WALL_COUNT] = 0
    return height.reshape(ny, nx)
def dump_part(path, name, shape, material, pitch, heights, base):
    raw = {"name": name, "shape": shape, "material": material, "pitch_mm": pitch, "heights_mm": np.round(heights, 1).tolist()}
    if base.size:
        raw["base_mm"] = np.round(base, 1).tolist()
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
def write_yard(path):
    build = Build(Path(path))
    scan, mesh = build.scan, Path(os.path.expandvars(build.scan["mesh"]))
    quat = tuple(scan["transform"]["rotation"])
    pts = scan["transform"]["scale_mm"] * turn(quat, obj_vertices(mesh)) + np.array(scan["transform"]["translation_mm"])
    pitch = Config.YARD_PITCH_MM
    lo2, hi2 = np.floor(pts[:, :2].min(0) / pitch) * pitch, np.ceil(pts[:, :2].max(0) / pitch) * pitch
    nx, ny = int((hi2[0] - lo2[0]) / pitch), int((hi2[1] - lo2[1]) / pitch)
    ix = np.clip(((pts[:, 0] - lo2[0]) / pitch).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - lo2[1]) / pitch).astype(int), 0, ny - 1)
    col, z, n = iy * nx + ix, pts[:, 2], nx * ny
    ground = zero_static(ground_field(column_quantile(col, z, n, Config.GROUND_QUANTILE).reshape(ny, nx)), lo2, pitch, build)
    base, top = crown(col, z, ground.ravel(), n, ny, nx)
    walls = wall_field(col, z, ground.ravel(), n, ny, nx)
    parts = Path(path).resolve().parent.parent / "parts"
    dump_part(parts / "yard_ground.json", "yard_ground", "heightmap", "soil", pitch, ground, np.zeros(0))
    dump_part(parts / "yard_canopy.json", "yard_canopy", "interval", "canopy", pitch, top, base)
    dump_part(parts / "yard_walls.json", "yard_walls", "heightmap", "masonry", pitch, walls, np.zeros(0))
    wind = read_json(Path(path).resolve().parent / "forge_demo.json")["wind"]
    wind["margin_mm"] = Config.YARD_MARGIN_MM
    box = {"x": float(lo2[0]), "y": float(lo2[1]), "z": 0.0, "dx": float(nx * pitch), "dy": float(ny * pitch)}
    data = {"include": "forge_demo.json", "wind": wind, "overrides": {"ground": {"part": "../parts/yard_ground.json", **box, "dz": float(max(ground.max(), pitch))}},
            "boxes": [{"name": "canopy", "part": "../parts/yard_canopy.json", **box, "dz": float(max(top.max(), pitch))},
                      {"name": "walls", "part": "../parts/yard_walls.json", **box, "dz": float(max(walls.max(), pitch))}]}
    out = Path(path).resolve().parent / "forge_yard.json"
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"YARD nx={nx} ny={ny} ground_mm={float(ground.max()):.1f} wall_mm={float(walls.max()):.1f} canopy_mm={float(top.max()):.1f} path={out.name}", flush=True)
parser = argparse.ArgumentParser(prog="ForgeCAD")
parser.add_argument("build", type=Path)
for option in ("wind", "blower", "heat", "fire", "gravity", "start"):
    parser.add_argument("--" + option, action="store_true")
parser.add_argument("--cell", type=float, default=Config.WIND_CELL_MM)
parser.add_argument("--view", type=float, nargs=8, default=Config.LIVE_VIEW)
parser.add_argument("--stop-at", type=int)
parser.add_argument("--shot", type=Path)
parser.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
parser.add_argument("--yard", action="store_true")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
STATE = {"stop": False, "quit": False, "status": "idle"}
if args.yard:
    write_yard(args.build)
    bpy.ops.wm.quit_blender()
else:
    dismiss_splash()
    APP = App()
    for cls in (OpStart, OpStop, Panel):
        bpy.utils.register_class(cls)
    if args.start:
        bpy.app.timers.register(_start, first_interval=Config.START_DELAY_S)
