"""One imported mesh is the object. The field and the viewport use that mesh."""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "runs"

# Wolfram Alpha, 16 Dec 2026. Emissivity was not returned and is not stored.
# Viewport colour, roughness, and grain are display only.
AIR, CONCRETE, WOOD, CHARCOAL, GROUND = 0, 1, 2, 3, 4
G = 9.81
SIGMA = 5.6703744e-8
AMBIENT_C = 14.0
GROUND_C = 22.0
OBJECT_C = 18.0
AMBIENT_K = AMBIENT_C + 273.15
GROUND_K = GROUND_C + 273.15
OBJECT_K = OBJECT_C + 273.15
AIR_DENSITY = 1.2041183
AIR_CP = 1006.0
AIR_K = 0.0241 * (AMBIENT_K / 273.0) ** 1.5 * 467.0 / (AMBIENT_K + 194.0)
VAPOR_GROUND = 0.016
OXYGEN_FRACTION = 0.2314
O2_AIR = OXYGEN_FRACTION * AIR_DENSITY
STOICH = 32.0 / 12.0
GROUND_DEPTH = 2.0
PAD = 0.8
CELL = 0.1
# (time in seconds, speed in m/s, azimuth in degrees). The schedule is the atmosphere.
WIND = ((0.0, 2.6, 30.0), (8.0, 3.4, 55.0), (16.0, 2.2, 18.0), (24.0, 2.6, 30.0))
SUN = (38.0, 196.0, 5.0)
CHANNELS = 9


@dataclass(frozen=True)
class Material:
    name: str
    kind: int
    density: float
    conductivity: float
    specific_heat: float
    heating: float | None
    color: tuple[float, float, float]
    roughness: float
    grain: float


MATERIALS = {
    "concrete": Material("concrete", CONCRETE, 2370.0, 0.4, 1000.0, None, (0.64, 0.64, 0.61), 0.86, 14.0),
    "wood": Material("wood", WOOD, 630.0, 0.14, 390.0, None, (0.52, 0.30, 0.13), 0.72, 7.0),
    "charcoal": Material("charcoal", CHARCOAL, 305.0, 0.2, 1000.0, 26.4e6, (0.06, 0.055, 0.05), 0.90, 22.0),
}


def packs():
    rho = np.zeros(4, np.float32)
    cp = np.zeros(4, np.float32)
    conduct = np.zeros(4, np.float32)
    heating = np.full(4, -1.0, np.float32)
    for item in MATERIALS.values():
        rho[item.kind] = item.density
        cp[item.kind] = item.specific_heat
        conduct[item.kind] = item.conductivity
        if item.heating is not None:
            heating[item.kind] = item.heating
    return rho, cp, conduct, heating


CONST = {
    "g": G,
    "sigma": SIGMA,
    "air_density": AIR_DENSITY,
    "air_cp": AIR_CP,
    "air_k": AIR_K,
    "ambient_k": AMBIENT_K,
    "ground_k": GROUND_K,
    "vapor_ground": VAPOR_GROUND,
    "oxygen": O2_AIR,
    "stoich": STOICH,
}


def resolve(path: Path) -> Path:
    found = path if path.is_absolute() else ROOT / path
    if not found.is_file():
        raise FileNotFoundError(found)
    return found


def choose_material(path: Path, requested: str | None) -> Material:
    if requested:
        return MATERIALS[requested]
    stem = path.stem.lower()
    if "charcoal" in stem:
        return MATERIALS["charcoal"]
    if "concrete" in stem or "table" in stem:
        return MATERIALS["concrete"]
    if "wood" in stem or "tree" in stem:
        return MATERIALS["wood"]
    raise RuntimeError(f"{path.name} has no material. Use concrete, wood, or charcoal.")


def load_obj(path: Path):
    verts, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            idx = []
            for part in line.split()[1:]:
                raw = int(part.split("/")[0])
                idx.append(raw - 1 if raw > 0 else len(verts) + raw)
            for i in range(1, len(idx) - 1):
                faces.append((idx[0], idx[i], idx[i + 1]))
    if not verts or not faces:
        raise RuntimeError(f"{path.name} has no mesh")
    vert = np.array(verts, np.float64)
    face = np.array(faces, np.int32)
    if face.min() < 0 or face.max() >= len(vert):
        raise RuntimeError(f"{path.name} has a face index outside the vertex list")
    return vert, face


def seat(verts: np.ndarray) -> np.ndarray:
    out = verts.copy()
    centre = (out.min(0) + out.max(0)) * 0.5
    out[:, 0] -= centre[0]
    out[:, 1] -= centre[1]
    out[:, 2] -= out[:, 2].min()
    return out


def wind_at(seconds: float) -> np.ndarray:
    span = WIND[-1][0]
    t = seconds % span
    for a, b in zip(WIND, WIND[1:]):
        if t <= b[0]:
            f = 0.5 - 0.5 * math.cos(math.pi * (t - a[0]) / (b[0] - a[0]))
            speed = a[1] + f * (b[1] - a[1])
            turn = (b[2] - a[2] + 180.0) % 360.0 - 180.0
            angle = math.radians(a[2] + f * turn)
            return np.array((speed * math.cos(angle), speed * math.sin(angle), 0.0), np.float32)
    raise RuntimeError("Wind keys do not cover the schedule")


def domain_of(verts: np.ndarray, cell: float):
    lo = np.array((verts[:, 0].min() - PAD, verts[:, 1].min() - PAD, -GROUND_DEPTH))
    hi = verts.max(0) + PAD
    hi[2] = verts[:, 2].max() + PAD
    origin = np.floor(lo / cell) * cell
    shape = np.ceil((hi - origin) / cell).astype(np.int32)
    return origin, shape


def centres_of(origin, shape, cell):
    nx, ny, nz = map(int, shape)
    index = np.arange(nx * ny * nz)
    x = index % nx
    y = (index // nx) % ny
    z = index // (nx * ny)
    return np.column_stack((
        origin[0] + (x + 0.5) * cell,
        origin[1] + (y + 0.5) * cell,
        origin[2] + (z + 0.5) * cell,
    )).astype(np.float32)


def cover(verts, faces, origin, shape, cell) -> np.ndarray:
    nx, ny, nz = map(int, shape)
    solid = np.zeros(nx * ny * nz, np.uint8)
    step = cell / 3.0
    for tri in verts[faces]:
        a, b, c = tri
        e1, e2 = b - a, c - a
        longest = max(float(np.linalg.norm(e1)), float(np.linalg.norm(e2)), float(np.linalg.norm(e1 - e2)), step)
        n = int(longest / step) + 1
        grid = np.linspace(0.0, 1.0, n)
        uu, vv = np.meshgrid(grid, grid, indexing="ij")
        sel = (uu + vv) <= 1.0
        pts = a + uu[sel, None] * e1 + vv[sel, None] * e2
        ijk = np.floor((pts - origin) / cell).astype(np.int32)
        x, y, z = ijk[:, 0], ijk[:, 1], ijk[:, 2]
        ok = (x >= 0) & (y >= 0) & (z >= 0) & (x < nx) & (y < ny) & (z < nz)
        solid[x[ok] + nx * (y[ok] + ny * z[ok])] = 1
    vol = solid.reshape(nz, ny, nx)
    ys, xs = np.nonzero(vol.any(axis=0))
    for y, x in zip(ys.tolist(), xs.tolist()):
        col = vol[:, y, x]
        zs = np.flatnonzero(col)
        if zs.size < 2:
            continue
        gaps = np.flatnonzero(np.diff(zs) > 1)
        starts = np.concatenate(([zs[0]], zs[gaps + 1]))
        ends = np.concatenate((zs[gaps], [zs[-1]]))
        mids = (starts.astype(np.float64) + ends) * 0.5
        for lo, hi in zip(mids[0::2], mids[1::2]):
            z0, z1 = int(math.ceil(lo)), int(math.floor(hi))
            if z1 >= z0:
                col[z0:z1 + 1] = 1
    return solid.astype(bool)


def air_touching(kind, shape):
    nx, ny, nz = map(int, shape)
    vol = kind.reshape(nz, ny, nx)
    blocked = vol != 0
    near = np.zeros_like(blocked, dtype=bool)
    near[:, :, 1:] |= blocked[:, :, :-1]
    near[:, :, :-1] |= blocked[:, :, 1:]
    near[:, 1:] |= blocked[:, :-1]
    near[:, :-1] |= blocked[:, 1:]
    near[1:] |= blocked[:-1]
    near[:-1] |= blocked[1:]
    return (near & (vol == 0)).reshape(-1)


def initial_state(kind, wind, material):
    state = np.zeros((kind.size, CHANNELS), np.float32)
    air = kind < 0.5
    ground = kind > 3.5
    solid = ~(air | ground)
    state[air, 0:3] = wind
    state[air, 3:5] = AMBIENT_K
    state[air, 8] = O2_AIR
    state[solid, 3:5] = OBJECT_K
    if material.heating is not None:
        state[solid, 7] = material.density
    state[ground, 3:5] = GROUND_K
    state[ground, 5] = VAPOR_GROUND
    return state


def radiation_of(kind, state):
    body = np.where(kind < 0.5, state[:, 3], state[:, 4])
    body = np.where(kind > 3.5, GROUND_K, body)
    return (SIGMA * (body ** 4 - AMBIENT_K ** 4)).astype(np.float32)


@dataclass
class Prepared:
    path: Path
    material: Material
    verts: np.ndarray
    faces: np.ndarray
    origin: np.ndarray
    shape: np.ndarray
    cell: float
    centres: np.ndarray
    kind: np.ndarray
    state: np.ndarray
    near: np.ndarray
    air: np.ndarray
    solid: np.ndarray


def prepare(path: Path, material: Material, cell: float) -> Prepared:
    if cell <= 0 or cell >= 0.4:
        raise RuntimeError(f"Cell {cell * 1000:.0f} mm is not finer than 400 mm")
    verts, faces = load_obj(path)
    verts = seat(verts)
    origin, shape = domain_of(verts, cell)
    centres = centres_of(origin, shape, cell)
    kind = np.zeros(centres.shape[0], np.float32)
    kind[centres[:, 2] < 0.0] = GROUND
    covered = cover(verts, faces, origin, shape, cell)
    kind[covered] = material.kind
    if not np.any(kind == material.kind):
        raise RuntimeError(f"{path.name} does not occupy any cell")
    if not np.any(kind == GROUND):
        raise RuntimeError("The ground occupies no cell")
    near = air_touching(kind, shape)
    if not np.any(near):
        raise RuntimeError("No air cell touches the ground or the object")
    wind = wind_at(0.0)
    state = initial_state(kind, wind, material)
    print(
        f"Grid {int(shape[0])}x{int(shape[1])}x{int(shape[2])} at {cell * 1000:.0f} mm  "
        f"object {int(np.sum(kind == material.kind))}  ground {int(np.sum(kind == GROUND))}",
        flush=True)
    return Prepared(path, material, verts, faces, origin, shape, cell, centres, kind, state,
                    near, kind < 0.5, kind == material.kind)


class Tape:
    def __init__(self, folder: Path, steps: int, count: int, meta: dict):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "grid.json").write_text(json.dumps(meta, indent=2))
        self.fields = np.lib.format.open_memmap(
            folder / "fields.npy", mode="w+", dtype=np.float32, shape=(steps + 1, count, CHANNELS + 1))
        self.wind = np.lib.format.open_memmap(
            folder / "wind.npy", mode="w+", dtype=np.float32, shape=(steps + 1, 3))
        self.folder = folder

    def write(self, index: int, state, radiation, wind):
        if index >= self.fields.shape[0]:
            raise RuntimeError(f"Tape frame {index} is outside {self.fields.shape[0]}")
        self.fields[index, :, :CHANNELS] = state
        self.fields[index, :, CHANNELS] = radiation
        self.wind[index] = wind

    def close(self):
        self.fields.flush()
        self.wind.flush()


def wind_line(wind) -> str:
    speed = float(np.linalg.norm(wind))
    bearing = math.degrees(math.atan2(float(wind[1]), float(wind[0])))
    return f"Wind {speed:.2f} m/s  {bearing:.0f}°"


def link(name, data):
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def shade(name, color, roughness, grain):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    coord = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = grain
    noise.inputs["Detail"].default_value = 4.0
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*(min(1.0, c * 0.55) for c in color), 1.0)
    ramp.color_ramp.elements[1].color = (*(min(1.0, c * 1.35) for c in color), 1.0)
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    tree.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material


def add_mesh(name, verts, faces, material, smooth):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    return link(name, mesh)


def box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return verts, faces


def light(scene):
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.use_shadows = True
    scene.eevee.shadow_ray_count = 4
    scene.eevee.shadow_resolution_scale = 1.0
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    scene.gravity = (0.0, 0.0, -G)
    world = bpy.data.worlds.new("Atmosphere")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    altitude, azimuth, power = SUN
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = power
    sun.angle = math.radians(0.53)
    sun.use_shadow = True
    lamp = link("Sun", sun)
    lamp.rotation_euler = (math.radians(90.0 - altitude), 0.0, math.radians(azimuth))
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(altitude)
    sky.sun_rotation = math.radians(azimuth)
    sky.sun_disc = False
    seen = nodes.new("ShaderNodeBackground")
    seen.inputs["Strength"].default_value = 0.85
    bounce = nodes.new("ShaderNodeBackground")
    bounce.inputs["Strength"].default_value = 0.12
    path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(sky.outputs["Color"], seen.inputs["Color"])
    links.new(sky.outputs["Color"], bounce.inputs["Color"])
    links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(bounce.outputs["Background"], mix.inputs[1])
    links.new(seen.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])


class View:
    def __init__(self, prepared: Prepared):
        window = bpy.context.window_manager.windows[0]
        areas = [area for area in window.screen.areas if area.type == "VIEW_3D"]
        if not areas:
            raise RuntimeError("The 3D view is missing")
        self.area = areas[0]
        self.region = next(region for region in self.area.regions if region.type == "WINDOW")
        self.ui = next(region for region in self.area.regions if region.type == "UI")
        self.space = self.area.spaces.active
        self.prepared = prepared
        self.arrows = np.zeros((0, 3), np.float32)
        self.vapor = np.zeros((0, 3), np.float32)
        self._draw = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_VIEW")
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        light(bpy.context.scene)
        ground = shade("Ground", (0.34, 0.22, 0.11), 0.95, 3.0)
        body = shade(prepared.material.name, prepared.material.color, prepared.material.roughness, prepared.material.grain)
        origin, shape, cell = prepared.origin, prepared.shape, prepared.cell
        lo = (float(origin[0]), float(origin[1]), float(origin[2]))
        hi = (float(origin[0] + shape[0] * cell), float(origin[1] + shape[1] * cell), 0.0)
        add_mesh("Ground", *box(lo, hi), ground, False)
        add_mesh(prepared.path.stem, prepared.verts.tolist(), prepared.faces.tolist(), body, True)
        self.frame()

    def context(self):
        return bpy.context.temp_override(window=bpy.context.window, area=self.area, region=self.region)

    def frame(self):
        verts = self.prepared.verts
        lo, hi = verts.min(0), verts.max(0)
        centre = (lo + hi) * 0.5
        centre[2] = lo[2] + (hi[2] - lo[2]) * 0.4
        span = float(np.max(hi - lo))
        space = self.space
        space.lens = 50
        space.clip_start = 0.01
        space.clip_end = 1000.0
        space.shading.type = "RENDERED"
        space.shading.use_scene_lights = True
        space.shading.use_scene_world = True
        space.shading.use_scene_lights_render = True
        space.shading.use_scene_world_render = True
        space.overlay.show_overlays = False
        space.show_gizmo = False
        space.show_region_ui = True
        region = space.region_3d
        region.view_perspective = "PERSP"
        region.view_location = Vector(centre.tolist())
        region.view_distance = max(2.5, span * 1.8)
        region.view_rotation = Euler((math.radians(64.0), 0.0, math.radians(-36.0)), "XYZ").to_quaternion()
        self.area.tag_redraw()

    def show(self, state):
        vel = state[:, 0:3]
        speed = np.linalg.norm(vel, axis=1)
        air = np.flatnonzero(self.prepared.air & (speed > 0.05))
        if air.size:
            take = air[::max(1, air.size // 64)][:64]
            direction = vel[take] / speed[take, None]
            self.arrows = arrow_lines(self.prepared.centres[take], direction, np.clip(speed[take] * 0.12, 0.05, 0.45))
        else:
            self.arrows = np.zeros((0, 3), np.float32)
        vapor = state[:, 5]
        moist = np.flatnonzero(self.prepared.air & (vapor > 0.0))
        if moist.size:
            rank = moist[np.argpartition(vapor[moist], -min(400, moist.size))[-min(400, moist.size):]]
            peak = float(vapor[rank].max())
            height = 0.04 + 0.35 * vapor[rank] / peak
            base = self.prepared.centres[rank]
            top = base.copy()
            top[:, 2] += height
            self.vapor = np.ascontiguousarray(np.stack((base, top), 1).reshape(-1, 3), np.float32)
        else:
            self.vapor = np.zeros((0, 3), np.float32)
        self.area.tag_redraw()

    def draw(self):
        depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("ALPHA")
        stroke(self.arrows, 2.6, (1.0, 0.86, 0.18, 0.95))
        stroke(self.vapor, 1.5, (0.86, 0.92, 0.96, 0.55))
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)

    def shot(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        bpy.ops.screen.screenshot(filepath=str(path), check_existing=False)


def stroke(verts, width, color):
    if len(verts) == 0:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINES", {"pos": verts})
    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch.draw(shader)


def arrow_lines(base, direction, length):
    tip = base + direction * length[:, None]
    side = np.cross(direction, np.array((0.0, 0.0, 1.0)))
    weak = np.linalg.norm(side, axis=1) < 0.2
    if np.any(weak):
        side[weak] = np.cross(direction[weak], np.array((1.0, 0.0, 0.0)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    left = tip - direction * (0.28 * length[:, None]) + side * (0.14 * length[:, None])
    right = tip - direction * (0.28 * length[:, None]) - side * (0.14 * length[:, None])
    pairs = np.empty((base.shape[0], 3, 2, 3), np.float32)
    pairs[:, 0, 0], pairs[:, 0, 1] = base, tip
    pairs[:, 1, 0], pairs[:, 1, 1] = tip, left
    pairs[:, 2, 0], pairs[:, 2, 1] = tip, right
    return np.ascontiguousarray(pairs.reshape(-1, 3))


def rows_for(prepared: Prepared, state, wind, elapsed: float):
    air_t = float(state[prepared.near, 3].mean()) - 273.15
    body_t = float(state[prepared.solid, 4].mean()) - 273.15
    vapor = float(state[prepared.air, 5].max()) * 1000.0
    motion = float(np.linalg.norm(state[prepared.air, 0:3], axis=1).max())
    return [
        prepared.path.stem,
        prepared.material.name,
        f"{prepared.cell * 1000:.0f} mm",
        wind_line(wind),
        f"Air {air_t:.3f} °C",
        f"{prepared.material.name} {body_t:.3f} °C",
        f"Ground {GROUND_C:.1f} °C",
        f"Vapor {vapor:.2f} g/m³",
        f"Motion {motion:.2f} m/s",
        f"{elapsed:.1f} s",
    ]


class App:
    def __init__(self, args, device):
        self.args = args
        self.rows = []
        self.done = False
        path = resolve(args.obj)
        material = choose_material(path, args.material)
        self.prepared = prepare(path, material, args.cell)
        self.dt = 0.1 * args.cell
        self.total = math.ceil(args.seconds / self.dt)
        self.step = 0
        self.wind0 = wind_at(0.0)
        self.t0 = float(self.prepared.state[self.prepared.near, 3].mean())
        count = self.prepared.kind.size
        folder = OUT / path.stem
        self.tape = Tape(folder, self.total, count, {
            "obj": str(path.relative_to(ROOT)),
            "material": material.name,
            "origin": self.prepared.origin.tolist(),
            "shape": [int(v) for v in self.prepared.shape],
            "cell": args.cell,
            "dt": self.dt,
            "steps": self.total,
            "seconds": args.seconds,
            "emissivity": None,
            "heating_j_per_kg": material.heating,
        })
        rho, cp, conduct, heating = packs()
        self.field = device.Field(
            self.prepared.shape, args.cell, self.dt, self.prepared.state, self.prepared.kind,
            CONST, rho, cp, conduct, heating)
        self.view = View(self.prepared)
        radiation = radiation_of(self.prepared.kind, self.prepared.state)
        self.latest = (self.prepared.state, radiation, self.wind0)
        self.tape.write(0, *self.latest)
        self.wall = time.perf_counter()
        print(f"Recording {folder}", flush=True)

    def show_panel(self):
        self.view.space.show_region_ui = True
        self.view.ui.active_panel_category = "Field"
        self.view.area.tag_redraw()

    def present(self):
        state, _radiation, wind = self.latest
        self.rows = rows_for(self.prepared, state, wind, self.step * self.dt)
        self.view.show(state)
        print(" | ".join(self.rows), flush=True)

    def advance(self):
        self.step += 1
        wind = wind_at(self.step * self.dt)
        self.field.step(wind)
        state, radiation = self.field.read()
        if not np.isfinite(state).all():
            raise RuntimeError(f"The field left the finite range at step {self.step}")
        self.latest = (state, radiation, wind)
        self.tape.write(self.step, state, radiation, wind)

    def finish(self):
        if self.done:
            return
        self.done = True
        self.tape.close()
        self.present()
        self.show_panel()
        for _ in range(3):
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        if self.args.shot:
            shot = self.args.shot if self.args.shot.is_absolute() else ROOT / self.args.shot
            self.view.shot(shot)
            print(f"Shot {shot}", flush=True)
        print("SIDEBAR", flush=True)
        for line in self.rows:
            print(line, flush=True)
        state, _radiation, wind = self.latest
        air = float(state[self.prepared.near, 3].mean())
        vapor = float(state[self.prepared.air, 5].max())
        motion = state[self.prepared.air, 0:3].mean(0)
        speed = float(np.linalg.norm(state[self.prepared.air, 0:3], axis=1).max())
        changed = air > self.t0 + 1.0e-3 and float(np.linalg.norm(wind - self.wind0)) > 1.0e-3 and vapor > 1.0e-8 and 0.4 < speed < 12.0
        text = (
            f"air_c {self.t0 - 273.15:.4f} {air - 273.15:.4f}\n"
            f"wind {self.wind0.tolist()} {wind.tolist()}\n"
            f"vapor_g_m3 {vapor * 1000:.4f}\n"
            f"motion {speed:.4f}\n"
            f"mean_velocity {motion.tolist()}\n"
            f"steps {self.step}\n"
            f"cell_mm {self.prepared.cell * 1000:.0f}\n"
            f"sidebar {' | '.join(self.rows)}\n"
        )
        proof = ROOT / "proof"
        proof.mkdir(parents=True, exist_ok=True)
        (proof / "result.txt").write_text(("PASS\n" if changed else "FAIL\n") + text, encoding="utf-8")
        print(("PROOF PASS " if changed else "PROOF FAIL ") + text.replace("\n", " | "), flush=True)
        print(f"Elapsed {time.perf_counter() - self.wall:.1f} s", flush=True)
        bpy.context.preferences.view.use_save_prompt = False
        bpy.ops.wm.quit_blender()

    def tick(self):
        if self.done:
            return None
        with self.view.context():
            for _ in range(40):
                if self.step >= self.total:
                    break
                self.advance()
            self.present()
            self.show_panel()
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            if self.step >= self.total:
                self.finish()
                return None
        return 0.01

    def start(self):
        with self.view.context():
            self.show_panel()
            self.present()
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        bpy.app.timers.register(self.tick, first_interval=0.05)
        return None


class Replay:
    def __init__(self, folder: Path):
        folder = resolve(folder)
        meta = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
        self.fields = np.load(folder / "fields.npy", mmap_mode="r")
        self.wind = np.load(folder / "wind.npy", mmap_mode="r")
        material = MATERIALS[meta["material"]]
        self.prepared = prepare(resolve(Path(meta["obj"])), material, float(meta["cell"]))
        if [int(v) for v in self.prepared.shape] != meta["shape"]:
            raise RuntimeError("The mesh no longer matches the recording grid")
        if self.fields.shape[1] != self.prepared.kind.size:
            raise RuntimeError(f"Recording has {self.fields.shape[1]} cells, the mesh has {self.prepared.kind.size}")
        self.view = View(self.prepared)
        self.rows = []
        self.index = 0
        self.last = int(meta["steps"])
        self.dt = float(meta["dt"])

    def tick(self):
        frame = self.fields[self.index]
        wind = self.wind[self.index]
        state = np.array(frame[:, :CHANNELS], np.float32)
        self.rows = rows_for(self.prepared, state, wind, self.index * self.dt)
        with self.view.context():
            self.view.space.show_region_ui = True
            self.view.ui.active_panel_category = "Field"
            self.view.show(state)
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        print(" | ".join(self.rows), flush=True)
        self.index += 1
        if self.index > self.last:
            return None
        return 1.0 / 24.0


class Sidebar(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_field"
    bl_label = "Field"
    bl_category = "Field"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, _context):
        column = self.layout.column(align=True)
        for line in APP.rows:
            column.label(text=line)


def arguments():
    parser = argparse.ArgumentParser(prog="field")
    parser.add_argument("obj", nargs="?", type=Path)
    parser.add_argument("--material", choices=tuple(MATERIALS))
    parser.add_argument("--cell", type=float, default=CELL)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--shot", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if (args.obj is None) == (args.replay is None):
        parser.error("Pass an OBJ file or --replay")
    if args.cell <= 0 or args.cell >= 0.4:
        parser.error("Cell size must be finer than 400 mm")
    return args


def main(device):
    global APP
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.view.use_save_prompt = False
    args = arguments()
    if args.replay:
        APP = Replay(args.replay)
    else:
        APP = App(args, device)
    bpy.utils.register_class(Sidebar)
    bpy.app.timers.register(APP.start if isinstance(APP, App) else APP.tick, first_interval=0.3)
