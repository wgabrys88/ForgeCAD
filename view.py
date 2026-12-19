import atexit
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import bpy
import numpy as np
import warp as wp
from mathutils import Euler, Quaternion, Vector
from physics import CORNERS, FACES, FPS, K, OXYGEN, Box, Level, State, center, corner_weight, inside, linear, pack, velocity, xyz

wp.set_module_options({"enable_backward": False})


@wp.func
def cell(b: Box, x: wp.vec3):
    p = (x - b.lo) / b.h
    return wp.vec3i(int(wp.floor(p[0])), int(wp.floor(p[1])), int(wp.floor(p[2])))


@wp.func
def local(b: Box, x: wp.vec3):
    return inside(cell(b, x) - wp.vec3i(1), b.n - wp.vec3i(2))


@wp.func
def stencil(b: Box, x: wp.vec3):
    p = (x - b.lo) / b.h - wp.vec3(0.5)
    for k in range(3):
        p[k] = wp.clamp(p[k], 0.0, float(b.n[k]) - 1.0001)
    base = wp.vec3i(int(p[0]), int(p[1]), int(p[2]))
    return linear(base, b.n), p - wp.vec3(base)


@wp.func
def sample_velocity(d: Level, a: State, x: wp.vec3):
    p = cell(d.box, x)
    if not inside(p, d.box.n) or d.porosity[linear(p, d.box.n)] == 0.0:
        return wp.vec3(0.0)
    base, frac = stencil(d.box, x)
    u = wp.vec3(0.0)
    for k in range(8):
        offset = wp.static(CORNERS[k])
        j = base + linear(offset, d.box.n)
        u += velocity(a.flow[j]) * corner_weight(frac, offset)
    return u * (d.box.h / d.dt)


@wp.func
def sample_flow(c: Level, a: State, f: Level, b: State, x: wp.vec3):
    if local(f.box, x):
        return sample_velocity(f, b, x)
    return sample_velocity(c, a, x)


@wp.func
def smooth(x: float):
    v = wp.clamp(x, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


@wp.func
def ramp(value: float, stops: wp.array(dtype=float), colors: wp.array(dtype=wp.vec3)):
    n = stops.shape[0]
    for k in range(1, n):
        if value <= stops[k]:
            return wp.lerp(colors[k - 1], colors[k], wp.max(0.0, (value - stops[k - 1]) / (stops[k] - stops[k - 1])))
    return colors[n - 1]


@wp.func
def scalar(b: Box, x: wp.vec3, values: wp.array(dtype=float)):
    if not inside(cell(b, x), b.n):
        return 0.0
    base, frac = stencil(b, x)
    value = float(0.0)
    for k in range(8):
        delta = wp.static(CORNERS[k])
        value += corner_weight(frac, delta) * values[base + linear(delta, b.n)]
    return value


@wp.struct
class Fog:
    box: Box
    velocity: wp.array(dtype=wp.vec3)
    emit: wp.array(dtype=float)
    mist: wp.array(dtype=wp.vec4)
    glow: wp.array(dtype=wp.vec3)
    heat: wp.array(dtype=float)
    colors: wp.array(dtype=wp.vec3)
    wind: wp.vec3
    transverse: wp.vec3
    width: wp.vec4
    ambient: float
    opacity: float
    rgb: wp.vec3
    floor: wp.vec2
    liquid: int
    phi: wp.array(dtype=float)
    phi_fine: wp.array(dtype=float)
    water_rgb: wp.vec3
    water_wet: float
    water_gain: float
    water_amount: float


@wp.func
def signals(d: Level, a: State, x: wp.vec3, ambient: float):
    base, frac = stencil(d.box, x)
    signal = wp.vec4(0.0)
    species = float(0.0)
    flame = float(0.0)
    tracer = float(0.0)
    for k in range(8):
        off = wp.static(CORNERS[k])
        j = base + linear(off, d.box.n)
        w = corner_weight(frac, off)
        if d.thermal != 0:
            g = a.gas[j]
            signal += wp.vec4(a.air[j][0] - ambient, 1.0 - g[1] / OXYGEN, g[2], g[3]) * w
            flame += d.power[j][1] * w
        for s in range(d.species):
            species += a.dye[s, j] * w
        idx = d.source[j]
        if idx >= 0:
            tracer += d.forcing[idx, 0][3] * w
    return signal, species, flame, tracer


@wp.kernel
def fill_fog(c: Level, a: State, f: Level, b: State, fog: Fog, src: wp.array(dtype=float)):
    i = wp.tid()
    x = center(fog.box, i)
    fine = local(f.box, x)
    if fine:
        p = f.porosity[linear(cell(f.box, x), f.box.n)]
        sig, dye, flame, jet = signals(f, b, x, fog.ambient)
    else:
        p = c.porosity[linear(cell(c.box, x), c.box.n)]
        sig, dye, flame, jet = signals(c, a, x, fog.ambient)
    fog.velocity[i] = sample_flow(c, a, f, b, x)
    if p == 0.0:
        fog.emit[i] = -1.0
        src[i] = 0.0
        fog.mist[i] = wp.vec4(0.0)
        fog.glow[i] = wp.vec3(0.0)
        return
    h = wp.max(0.0, sig[0])
    draft = 1.0 - wp.exp(-h / 22.0)
    spent = 6.5 * (1.0 - wp.exp(-wp.max(0.0, sig[1]) / 0.12))
    vapor = 0.85 * (1.0 - wp.exp(-sig[3] / 0.02))
    fuel = 1.6 * (1.0 - wp.exp(-sig[2] / 0.004))
    plume = 2.2 * (1.0 - wp.exp(-dye * 2.5))
    fire = 1.0 - wp.exp(-flame / 18000.0)
    hot = smooth((h - fog.heat[0]) / (fog.heat[fog.heat.shape[0] - 1] - fog.heat[0]))
    warmth = 0.38 * draft + 0.65 * wp.max(hot, fire)
    color = wp.vec3(0.09, 0.09, 0.1) * spent + wp.vec3(0.92, 0.94, 0.96) * vapor
    color += wp.vec3(0.26, 0.20, 0.14) * fuel + wp.vec3(0.12, 0.92, 0.52) * plume
    color += wp.vec3(1.0, 0.55, 0.18) * warmth
    amount = spent + vapor + fuel + warmth + plume
    fog.mist[i] = pack(color, amount)
    fog.glow[i] = ramp(h, fog.heat, fog.colors) * (45.0 * hot * hot) + wp.vec3(1.0, 0.76, 0.28) * (28.0 * fire)
    emitter = wp.max(jet, wp.max(draft, fire))
    if wp.dot(fog.wind, fog.wind) > 0.0:
        width = fog.width
        dist = (wp.dot(x, fog.wind) - width[0]) / wp.max(0.14, 3.0 * fog.box.h)
        lateral = smooth(3.0 * (1.0 - wp.abs(wp.dot(x, fog.transverse) - width[1]) / width[2]))
        height = smooth(4.0 * (1.0 - x[2] / width[3])) * smooth(x[2] / 0.12)
        emitter = wp.max(emitter, wp.exp(-0.5 * dist * dist) * lateral * height)
    fog.emit[i] = emitter
    src[i] = wp.max(src[i], emitter)


@wp.kernel
def advect(fog: Fog, dt: float, src: wp.array(dtype=float), predicted: wp.array(dtype=float), correct: int):
    i = wp.tid()
    x = center(fog.box, i)
    if correct == 0:
        predicted[i] = scalar(fog.box, x - fog.velocity[i] * dt, src)
    elif fog.emit[i] >= 0.0:
        reverse = scalar(fog.box, x + fog.velocity[i] * dt, predicted)
        src[i] = wp.max(fog.emit[i], wp.clamp(predicted[i] + 0.45 * (src[i] - reverse), 0.0, 1.0) * 0.997)


@wp.kernel
def compose(fog: Fog, src: wp.array(dtype=float), pad: int, reach: int,
            density: wp.array(dtype=float), color: wp.array(dtype=wp.vec3), glow: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = fog.box.n
    x = xyz(i, n)
    mist = fog.mist[i]
    light = fog.glow[i]
    tracer = 2.0 * src[i]
    weight = float(2.0)
    count = float(0.0)
    for k in range(6):
        step = wp.static(FACES[k])
        for r in range(1, reach + 2):
            y = x + step * r
            if not inside(y, n):
                break
            j = linear(y, n)
            if fog.emit[j] >= 0.0:
                tracer += src[j]
                weight += 1.0
                if fog.emit[i] < 0.0 and r <= reach:
                    mist += fog.mist[j]
                    light += fog.glow[j]
                    count += 1.0
                break
            if fog.emit[i] >= 0.0:
                break
    mist /= wp.max(count, 1.0)
    light /= wp.max(count, 1.0)
    smoke = 1.1 * fog.opacity * smooth((tracer / weight - fog.floor[0]) / 0.55)
    total = mist[3] + smoke
    env = float(1.0)
    for axis in range(3):
        t = (float(x[axis]) + 0.5) / float(n[axis])
        env *= smooth(9.0 * t) * smooth(9.0 * (1.0 - t))
    j = ((x[0] + pad) * (n[1] + 2 * pad) + x[1] + pad) * (n[2] + 2 * pad) + x[2] + pad
    if total * env >= fog.floor[1]:
        density[j] = total * env
        color[j] = (velocity(mist) + fog.rgb * smoke) / total
        glow[j] = light * env
    else:
        density[j] = 0.0
        color[j] = wp.vec3(0.0)
        glow[j] = wp.vec3(0.0)


@wp.kernel
def integrate(c: Level, a: State, f: Level, b: State, seeds: wp.array(dtype=wp.vec4),
              wind: wp.vec3, limit: int, threshold: float, points: wp.array(dtype=wp.vec4), lengths: wp.array(dtype=int)):
    i = wp.tid()
    seed = seeds[i]
    x = velocity(seed)
    direction = seed[3]
    length = int(0)
    slope = wind
    outside = int(0)
    for k in range(limit):
        v = sample_flow(c, a, f, b, x)
        speed = wp.length(v)
        ds = 0.45 * (f.box.h if local(f.box, x) else c.box.h)
        if not inside(cell(c.box, x), c.box.n):
            if wp.length(wind) == 0.0 or outside >= 14:
                break
            outside += 1
            ds = 2.0 * c.box.h * wp.pow(1.43, float(outside))
            slope = wp.lerp(slope, wind, 1.0 - wp.exp(-ds))
            speed = wp.length(slope)
        elif speed > threshold:
            mid = x + v * (0.5 * ds * direction / speed)
            slope = sample_flow(c, a, f, b, mid)
            if not inside(cell(c.box, mid), c.box.n):
                slope = v
        else:
            break
        if wp.length(slope) < threshold:
            break
        points[i * limit + k] = pack(x, speed)
        length += 1
        x += wp.normalize(slope) * (ds * direction)
    lengths[i] = length


@wp.kernel
def tubes(points: wp.array(dtype=wp.vec4), lengths: wp.array(dtype=int), limit: int, rings: int,
          radius: float, reference: float, stops: wp.array(dtype=float), colors: wp.array(dtype=wp.vec3),
          vertices: wp.array(dtype=wp.vec3), rgba: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    line = i // rings
    k = i % rings
    length = lengths[line]
    base = line * limit
    j = base + wp.max(0, k * (length - 1) // (rings - 1))
    v = points[j]
    tangent = velocity(points[wp.max(base, wp.min(j + 1, base + length - 1))]) - velocity(points[wp.max(j - 1, base)])
    ref = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(tangent[2]) > 0.9 * wp.length(tangent):
        ref = wp.vec3(0.0, 1.0, 0.0)
    normal = wp.normalize(wp.cross(tangent, ref))
    side = wp.cross(wp.normalize(tangent), normal)
    width = radius * smooth(float(rings - k - 1) / 5.0) if length > 2 else 0.0
    color = ramp(v[3] / reference, stops, colors)
    for s in range(5):
        angle = float(s) * 1.25663706
        vertices[i * 5 + s] = velocity(v) + (normal * wp.cos(angle) + side * wp.sin(angle)) * width
        rgba[i * 5 + s] = pack(color, 1.0)


def link(name, data):
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return link(name, mesh)


def node(tree, kind, *args, **kw):
    n = tree.nodes.new("ShaderNode" + kind)
    for name, value in [*enumerate(args), *kw.items()]:
        if value is None:
            continue
        socket = n.inputs[name.replace("_", " ") if isinstance(name, str) else name]
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value
    return n


def attribute(tree, name, output="Color"):
    attr = node(tree, "Attribute")
    attr.attribute_name = name
    return attr.outputs[output]


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree


def add_glow(m, emissivity, vis):
    tree = m.node_tree
    output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    surface = output.inputs["Surface"]
    prior = surface.links[0].from_socket
    temp = attribute(tree, "kelvin", "Fac")
    color = node(tree, "Blackbody", temp)
    strength = temp
    for op, inputs in (("DIVIDE", [vis["planck_slope"], temp]), ("EXPONENT", [None]),
                       ("MULTIPLY", [None, emissivity * vis["incandescent_gain"]])):
        math_node = node(tree, "Math")
        math_node.operation = op
        for k, v in enumerate(inputs):
            value = strength if v is None else v
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, math_node.inputs[k])
            else:
                math_node.inputs[k].default_value = value
        strength = math_node.outputs[0]
    light = node(tree, "Emission", color.outputs[0], strength)
    tree.links.new(node(tree, "AddShader", prior, light.outputs[0]).outputs[0], surface)


def attach_fea(mat):
    tree = mat.node_tree
    if not tree or tree.nodes.get("FeaMix"):
        return
    principled = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if principled is not None:
        sock = principled.inputs["Base Color"]
        src = sock.links[0].from_socket if sock.links else tuple(sock.default_value)
        mix = node(tree, "MixRGB", 0.0, src, attribute(tree, "fea"))
        mix.name = "FeaMix"
        tree.links.new(mix.outputs[0], sock)
        return
    output = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if output is None or not output.inputs["Surface"].links:
        return
    src = output.inputs["Surface"].links[0].from_socket
    mix = node(tree, "MixShader", 0.0, src, node(tree, "Emission", attribute(tree, "fea"), 1.0).outputs[0])
    mix.name = "FeaMix"
    tree.links.new(mix.outputs[0], output.inputs["Surface"])


def surface(m, vis, radius=0.0):
    mat, tree = material(m["name"])
    color = (*m["color"], 1.0)
    if m.get("finish") == "fluid":
        shader = node(tree, "BsdfPrincipled", Base_Color=color, Roughness=m.get("roughness", 0.05), Alpha=0.22)
        mat.surface_render_method = "BLENDED"
        node(tree, "OutputMaterial", Surface=shader.outputs[0])
        return mat
    shader = node(tree, "BsdfPrincipled", Base_Color=color, Roughness=m["roughness"], Metallic=m.get("metallic", 0.0))
    if radius:
        dist = node(tree, "VectorMath", node(tree, "TexCoord").outputs["Object"])
        dist.operation = "LENGTH"
        fade = node(tree, "MapRange", Value=dist.outputs["Value"], From_Min=radius * 0.55, From_Max=radius, To_Min=1.0, To_Max=0.0)
        tree.links.new(fade.outputs[0], shader.inputs["Alpha"])
        mat.surface_render_method = "BLENDED"
    node(tree, "OutputMaterial", Surface=shader.outputs[0])
    add_glow(mat, m.get("emissivity", 0.9), vis)
    if not radius:
        attach_fea(mat)
    return mat


def light_scene(w):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    ee = scene.eevee
    ee.use_taa_reprojection = False
    ee.use_volumetric_shadows = True
    ee.volumetric_tile_size = "4"
    ee.volumetric_samples = 48
    ee.volumetric_end = 80.0
    ee.use_raytracing = False
    if not scene.world:
        scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    tree.nodes.clear()
    alt, az, power = w["sun"]
    sky = node(tree, "TexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation, sky.sun_disc = math.radians(alt), math.radians(az), False
    sky_light = node(tree, "Background", sky.outputs[0], w["sky_light"])
    z = node(tree, "SeparateXYZ", node(tree, "NewGeometry").outputs["Incoming"]).outputs["Z"]
    elevation = node(tree, "MapRange", Value=z, From_Min=-0.55, From_Max=0.25)
    gradient = node(tree, "MixRGB", elevation.outputs[0], (0.34, 0.43, 0.56, 1.0), (0.13, 0.15, 0.19, 1.0))
    background = node(tree, "Background", gradient.outputs[0])
    mix = node(tree, "MixShader", node(tree, "LightPath").outputs["Is Camera Ray"], sky_light.outputs[0], background.outputs[0])
    node(tree, "OutputWorld", Surface=mix.outputs[0])
    sun = link("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = power
    sun.rotation_euler = (math.radians(90 - alt), 0.0, math.radians(az))


def layers(solver):
    c, f = solver.grid, solver.levels[-1]
    return [c.d, solver.state(c), f.d, solver.state(f)]


def basis(wind, bounds):
    speed = np.linalg.norm(wind)
    along = wind / speed if speed else np.zeros(3)
    across = np.array([-along[1], along[0], 0.0])
    corners = np.array(list(product(*zip(*bounds))))
    return along, across, corners @ along, corners @ across


class Volume:
    def __init__(self, solver, vis):
        import openvdb
        self.vdb, self.vis = openvdb, vis
        self.folder = TemporaryDirectory(dir=bpy.app.tempdir, ignore_cleanup_errors=True)
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.job = self.obj = None
        self.paths, self.serial, self.last = [], 0, 0
        bpy.context.preferences.system.memory_cache_limit = int(vis["air_cache_mb"])
        c = solver.grid
        factor = max(1, min(round(1000 * c.h / vis["air_voxel_mm"]), int((2_400_000 / c.count) ** (1 / 3))))
        shape = c.shape * factor
        self.pad = int(vis["air_pad"])
        self.shape = tuple(map(int, shape + 2 * self.pad))
        self.n = n = int(shape.prod())
        fog = self.fog = Fog()
        fog.box.lo, fog.box.h, fog.box.n = c.d.box.lo, c.h / factor, wp.vec3i(*shape.tolist())
        fog.colors = wp.array(vis["heat_colors"], dtype=wp.vec3)
        fog.heat = wp.array(vis["heat_stops"], dtype=float)
        fog.ambient = solver.materials.ambient + K
        fog.floor = wp.vec2(vis["tracer_floor"], vis["air_floor"])
        fog.emit, fog.velocity = wp.empty(n, dtype=float), wp.empty(n, dtype=wp.vec3)
        fog.mist, fog.glow = wp.empty(n, dtype=wp.vec4), wp.empty(n, dtype=wp.vec3)
        self.one = wp.zeros(1, dtype=float)
        fog.liquid, fog.phi, fog.phi_fine, fog.water_rgb = 0, self.one, self.one, wp.vec3(0.08, 0.32, 0.58)
        fog.water_wet = float(self.vis["water_wet"])
        fog.water_gain = float(self.vis["water_gain"])
        fog.water_amount = float(self.vis["water_amount"])
        self.src, self.tmp = wp.zeros(n, dtype=float), wp.empty(n, dtype=float)
        self.out = [wp.zeros(math.prod(self.shape), dtype=t) for t in (float, wp.vec3, wp.vec3)]
        self.location = c.lo + (0.5 - self.pad) * fog.box.h
        atexit.register(self.close)

    def write(self, path, arrays, h):
        start = perf_counter()
        grids = []
        for name, values in zip(("density", "color", "glow"), arrays):
            grid = self.vdb.FloatGrid() if name == "density" else self.vdb.Vec3SGrid()
            grid.copyFromArray(values)
            grid.name = name
            grid.transform = self.vdb.createLinearTransform(voxelSize=h)
            grids.append(grid)
        self.vdb.write(str(path), grids=grids)
        return path, perf_counter() - start

    def flush(self):
        if not self.job:
            return
        path, elapsed = self.job.result()
        self.job = None
        if self.obj is None:
            mat, tree = material("Air volume")
            shader = node(tree, "VolumePrincipled", Anisotropy=0.3, Density=attribute(tree, "density", "Fac"),
                          Color=attribute(tree, "color"), Emission_Strength=1.0, Emission_Color=attribute(tree, "glow"))
            node(tree, "OutputMaterial", Volume=shader.outputs[0])
            data = bpy.data.volumes.new("Air")
            data.materials.append(mat)
            self.obj = link("Air", data)
            self.obj.location = self.location
            self.obj.hide_select = True
        self.obj.data.filepath = str(path)
        self.obj.hide_render = self.obj.hide_viewport = False
        self.paths.append(path)
        if len(self.paths) > self.vis["air_files"]:
            stale = self.paths.pop(0)
            if stale.exists():
                stale.unlink()
        print(f"Air volume {self.shape} written in {elapsed:.3f} s", flush=True)

    def close(self):
        atexit.unregister(self.close)
        self.writer.shutdown()
        self.folder.cleanup()

    def update(self, solver, bounds, frame, smoke, rgb, opacity):
        if self.job is not None and not self.job.done():
            return
        self.flush()
        fog = self.fog
        h = fog.box.h
        wind, transverse, u, v = basis(solver.wind, bounds)
        fog.wind, fog.transverse = wp.vec3(*wind), wp.vec3(*transverse)
        fog.width = wp.vec4(u.min() - max(0.25, 3 * h), v.mean(), max(0.22, np.ptp(v) * 0.75), max(0.22, bounds[1][2] * 1.25))
        fog.rgb, fog.opacity = wp.vec3(*rgb), opacity if smoke else 0.0
        fog.liquid = int(solver.water_on)
        fog.phi = solver.grid.phi[solver.slot] if solver.water_on else self.one
        fine = solver.levels[-1]
        fog.phi_fine = fine.phi[0 if fine.fine else solver.slot] if solver.water_on else self.one
        fog.water_rgb = wp.vec3(*solver.water_rgb)
        wp.launch(fill_fog, self.n, [*layers(solver), fog, self.src])
        if smoke and frame != self.last:
            ref = max([0.5, np.linalg.norm(solver.wind)] + [s.a for s in solver.sources if s.kind == "jet"])
            duration = (frame - self.last) / FPS if self.last else min(4.2, np.linalg.norm(solver.grid.high - solver.grid.lo) / ref)
            limit = 8 if not bpy.app.background else 24
            steps = max(1, min(limit, math.ceil(1.6 * ref * duration / h)))
            for _ in range(steps):
                for correct in (0, 1):
                    wp.launch(advect, self.n, [fog, duration / steps, self.src, self.tmp, correct])
            self.last = frame
        wp.launch(compose, self.n, [fog, self.src, self.pad, int(self.vis["air_reach"]), *self.out])
        arrays = [self.out[0].numpy().reshape(self.shape)]
        if arrays[0].any():
            arrays.extend(v.numpy().reshape(*self.shape, 3) for v in self.out[1:3 if solver.thermal or solver.water_on else 2])
            self.serial += 1
            path = Path(self.folder.name) / f"{self.serial}.vdb"
            self.job = self.writer.submit(self.write, path, arrays, h)
        elif self.obj:
            self.obj.hide_render = self.obj.hide_viewport = True


class Lines:
    def __init__(self, vis):
        self.obj = None
        self.stops = wp.array(vis["stream_stops"], dtype=float)
        self.colors = wp.array(vis["stream_rgb"], dtype=wp.vec3)
        self.revision = -1
        self.capacity = 0

    def seeds(self, solver, data, bounds):
        c, f = solver.grid, solver.levels[-1]
        wind, transverse, u, v = basis(solver.wind, (c.lo, c.high))
        calm = not np.any(wind)
        seeds = []
        if not calm:
            z0, z1 = bounds[0][2], bounds[1][2]
            width = np.ptp(v)
            for z in np.linspace(z0 + 0.65 * c.h, min(z1 + 0.35 * max(z1 - z0, 0.3), c.high[2] - c.h), 5):
                for offset in np.linspace(v.min() - 0.16 * width, v.max() + 0.16 * width, 25):
                    x = transverse * offset + wind * u.min() + [0, 0, z]
                    enter = max((side - x[k]) / wind[k] for k in range(2) if abs(wind[k]) > 1e-8
                                for side in [c.lo[k] if wind[k] > 0 else c.high[k]])
                    x += (enter + c.h) * wind
                    seeds.extend([(*x, 1.0), (*x, -1.0)])
        for s in solver.sources:
            if s.kind in ("jet", "outlet"):
                for angle in np.linspace(0, 2 * math.pi, 8 if calm else 16, endpoint=False):
                    x = s.pos + s.rot @ np.array([0.58 * s.size[0] * math.cos(angle), 0.58 * s.size[0] * math.sin(angle), 0.5 * f.h])
                    seeds.append((*x, 1.0))
                seeds.append((*s.pos, 1.0))
        if self.revision != solver.revision:
            self.revision = solver.revision
            solid = (f.p == 0).reshape(f.vol)
            cavity = np.zeros_like(solid)
            for axis in (1, 2):
                front = np.maximum.accumulate(solid, axis=axis)
                back = np.flip(np.maximum.accumulate(np.flip(solid, axis), axis=axis), axis)
                cavity |= front & back
            ids = np.flatnonzero(cavity & ~solid)
            cap = 12 if calm else 65
            self.cavity = f.centers(ids[::max(1, math.ceil(len(ids) / cap))]) if len(ids) else np.empty((0, 3), np.float32)
        local_seeds = [self.cavity]
        if solver.thermal or calm:
            heat = np.maximum(data["temperature"] - solver.materials.db.ambient, 0.0)
            speed = np.linalg.norm(data["velocity"], axis=1)
            mask = (c.p > 0) & (speed > 0.0001)
            if not calm:
                mask &= heat > max(0.01, heat.max() * 0.025)
            else:
                mask &= (speed > speed.max() * 0.08) | (heat > max(0.01, heat.max() * 0.025))
            ids = np.flatnonzero(mask)
            cap = 12 if calm else 80
            if len(ids):
                local_seeds.append(c.centers(ids[::max(1, math.ceil(len(ids) / cap))]))
        if local_seeds:
            block = np.concatenate([a for a in local_seeds if len(a)]) if any(len(a) for a in local_seeds) else np.empty((0, 3))
            for x in block:
                seeds.extend([(*x, 1.0), (*x, -1.0)])
        return np.asarray(seeds, np.float32) if seeds else np.empty((0, 4), np.float32)

    def update(self, solver, data, bounds):
        seeds = self.seeds(solver, data, bounds)
        n, limit, rings = len(seeds), 720, 88
        if not n:
            if self.obj:
                self.obj.hide_render = self.obj.hide_viewport = True
            return
        if n > self.capacity:
            self.capacity = (n + 31) // 32 * 32
            self.points = wp.zeros(self.capacity * limit, dtype=wp.vec4)
            self.lengths = wp.zeros(self.capacity, dtype=int)
            self.verts = wp.empty(self.capacity * rings * 5, dtype=wp.vec3)
            self.rgba = wp.empty(self.capacity * rings * 5, dtype=wp.vec4)
            if self.obj:
                mesh = self.obj.data
                bpy.data.objects.remove(self.obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)
                self.obj = None
        self.lengths.zero_()
        ref = np.linalg.norm(solver.wind)
        threshold = 0.005 if ref else 0.0001
        if not ref:
            ref = max(0.002, np.linalg.norm(data["velocity"], axis=1).max() * 0.65)
        wp.launch(integrate, n, [*layers(solver), wp.array(seeds, dtype=wp.vec4), wp.vec3(*solver.wind),
                                 limit, threshold, self.points, self.lengths])
        radius = max(0.0015 if not np.any(solver.wind) else 0.0024, (0.04 if not np.any(solver.wind) else 0.068) * solver.grid.h)
        wp.launch(tubes, self.capacity * rings, [self.points, self.lengths, limit, rings, radius, float(ref),
                                                 self.stops, self.colors, self.verts, self.rgba])
        vertices, rgba = self.verts.numpy(), self.rgba.numpy()
        if self.obj is None:
            base = np.arange(len(vertices), dtype=np.int32).reshape(-1, rings, 5)[:, :-1]
            nxt = np.roll(base, -1, axis=2)
            faces = np.stack((base, nxt, nxt + 5, base + 5), axis=-1).reshape(-1, 4)
            self.obj = mesh_object("Wind streamlines", vertices.tolist(), faces.tolist())
            self.obj.hide_select = True
            mesh = self.obj.data
            mesh.color_attributes.new("speed", "FLOAT_COLOR", "POINT")
            mat, tree = material("Streamlines")
            color = attribute(tree, "speed")
            shader = node(tree, "BsdfPrincipled", Base_Color=color, Emission_Color=color, Emission_Strength=0.35)
            node(tree, "OutputMaterial", Surface=shader.outputs[0])
            mesh.materials.append(mat)
        mesh = self.obj.data
        mesh.vertices.foreach_set("co", vertices.ravel())
        mesh.color_attributes["speed"].data.foreach_set("color", rgba.ravel())
        mesh.update()
        self.obj.hide_render = self.obj.hide_viewport = False


class Pool:
    def __init__(self, solver, vis):
        self.vis = vis
        self.obj = None
        mat, tree = material("Water pool")
        color = (*solver.water_rgb, 1.0)
        shader = node(tree, "BsdfPrincipled", Base_Color=color, Roughness=0.04, Alpha=float(vis["water_alpha"]))
        mat.surface_render_method = "BLENDED"
        node(tree, "OutputMaterial", Surface=shader.outputs[0])
        self.mat = mat

    def update(self, solver):
        c = solver.grid
        if solver.fine is None:
            g = c
            phi = c.phi[solver.slot].numpy().reshape(c.vol).astype(np.float32)
            solid = (c.p <= 0.0).reshape(c.vol)
        else:
            f = solver.fine
            h = f.h
            shape = np.maximum(np.ceil((c.high - c.lo) / h).astype(int), 1)
            nx, ny, nz = (int(v) for v in shape)
            zz, yy, xx = np.indices((nz, ny, nx))
            pts = c.lo + (np.stack((xx, yy, zz), -1) + 0.5) * h
            coarse = np.clip(c.phi[solver.slot].numpy().reshape(c.vol).astype(np.float32), 0.0, 1.0)
            cp = c.p.reshape(c.vol)
            src = (pts - c.lo) / c.h - 0.5
            base = np.floor(src).astype(int)
            frac = (src - base).astype(np.float32)
            phi = np.zeros(pts.shape[:3], np.float32)
            solid_w = np.zeros(pts.shape[:3], np.float32)
            for dz, dy, dx in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
                zz = np.clip(base[..., 2] + dz, 0, c.shape[2] - 1)
                yy = np.clip(base[..., 1] + dy, 0, c.shape[1] - 1)
                xx = np.clip(base[..., 0] + dx, 0, c.shape[0] - 1)
                w = ((frac[..., 2] if dz else 1.0 - frac[..., 2])
                     * (frac[..., 1] if dy else 1.0 - frac[..., 1])
                     * (frac[..., 0] if dx else 1.0 - frac[..., 0]))
                phi += w * coarse[zz, yy, xx]
                solid_w += w * (cp[zz, yy, xx] <= 0.0)
            solid = solid_w >= 0.5
            inside = np.all((pts >= f.lo) & (pts < f.high), axis=-1)
            fid = np.clip(np.floor((pts - f.lo) / f.h).astype(int), 0, f.shape - 1)
            fine = f.phi[0].numpy().reshape(f.vol).astype(np.float32)
            fp = f.p.reshape(f.vol)
            phi = np.where(inside, fine[fid[..., 2], fid[..., 1], fid[..., 0]], phi)
            solid = np.where(inside, fp[fid[..., 2], fid[..., 1], fid[..., 0]] <= 0.0, solid)
            g = type("Vis", (), {"vol": (nz, ny, nx), "lo": c.lo, "h": h})()
        phi = np.clip(np.where(solid, 0.0, phi), 0.0, 1.0)
        for _ in range(2):
            acc = phi.copy()
            acc[1:] += phi[:-1]
            acc[:-1] += phi[1:]
            acc[:, 1:] += phi[:, :-1]
            acc[:, :-1] += phi[:, 1:]
            acc[:, :, 1:] += phi[:, :, :-1]
            acc[:, :, :-1] += phi[:, :, 1:]
            phi = acc / 7.0
            phi[solid] = 0.0
        iso = float(self.vis["water_iso"])
        nz, ny, nx = g.vol
        wet = phi >= iso
        if not np.any(wet):
            if self.obj:
                self.obj.hide_viewport = self.obj.hide_render = True
            return
        top = np.where(wet, np.arange(nz)[:, None, None], -1).max(0)
        roof = np.where(solid, np.arange(nz)[:, None, None], -1).max(0)
        roof_d = roof.copy()
        roof_d[:, 1:] = np.maximum(roof_d[:, 1:], roof[:, :-1])
        roof_d[:, :-1] = np.maximum(roof_d[:, :-1], roof[:, 1:])
        roof_d[1:] = np.maximum(roof_d[1:], roof[:-1])
        roof_d[:-1] = np.maximum(roof_d[:-1], roof[1:])
        live0 = top >= 0
        waterline = float(np.median(top[live0])) if np.any(live0) else -1.0
        ground = int(np.median(roof))
        body = roof > ground
        covered = body & ((top < 0) | (top <= roof_d))
        shore = covered.copy()
        shore[:, 1:] |= covered[:, :-1]
        shore[:, :-1] |= covered[:, 1:]
        shore[1:] |= covered[:-1]
        shore[:-1] |= covered[1:]
        covered = covered | (shore & (top < 0) & body)
        if waterline >= 0.0:
            top = np.where(covered, int(round(waterline)), top)
        else:
            top = np.where(covered, -1, top)
        height = np.full((ny, nx), np.nan, np.float32)
        live = top >= 0
        pool = np.ones((ny, nx), bool)
        if solver.water_boxes:
            yy, xx = np.indices((ny, nx))
            px = g.lo[0] + (xx + 0.5) * g.h
            py = g.lo[1] + (yy + 0.5) * g.h
            pool = np.zeros((ny, nx), bool)
            for lo, hi in solver.water_boxes:
                pool |= ((px >= lo[0] - g.h) & (px <= hi[0] + g.h)
                         & (py >= lo[1] - g.h) & (py <= hi[1] + g.h))
        for _ in range(max(ny, nx)):
            near = live.copy()
            near[:, 1:] |= live[:, :-1]
            near[:, :-1] |= live[:, 1:]
            near[1:] |= live[:-1]
            near[:-1] |= live[1:]
            fill = near & ~live & pool
            if not np.any(fill):
                break
            acc = np.zeros_like(top)
            cnt = np.zeros_like(top)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                src = np.roll(np.roll(top, dy, 0), dx, 1)
                ok = np.roll(np.roll(live, dy, 0), dx, 1)
                acc += np.where(ok, src, 0)
                cnt += ok
            top = np.where(fill & (cnt > 0), acc // np.maximum(cnt, 1), top)
            live = top >= 0
        z0 = np.clip(top, 0, nz - 1)
        yy, xx = np.indices((ny, nx))
        below = phi[z0, yy, xx]
        above = np.where(z0 + 1 < nz, phi[np.clip(z0 + 1, 0, nz - 1), yy, xx], 0.0)
        frac = np.clip((below - iso) / np.maximum(below - above, 1.0e-6), 0.0, 1.0)
        height[live] = g.lo[2] + (z0[live] + 0.5 + frac[live]) * g.h
        splash = live & (top > int(round(waterline)) + 1) if waterline >= 0.0 else np.zeros_like(live)
        for _ in range(4):
            acc = np.nan_to_num(height, nan=0.0)
            cnt = live.astype(np.float32)
            acc[:, 1:] += np.nan_to_num(height[:, :-1], nan=0.0)
            cnt[:, 1:] += live[:, :-1]
            acc[:, :-1] += np.nan_to_num(height[:, 1:], nan=0.0)
            cnt[:, :-1] += live[:, 1:]
            acc[1:] += np.nan_to_num(height[:-1], nan=0.0)
            cnt[1:] += live[:-1]
            acc[:-1] += np.nan_to_num(height[1:], nan=0.0)
            cnt[:-1] += live[1:]
            height[live] = acc[live] / np.maximum(cnt[live], 1.0)
        if waterline >= 0.0:
            cap = g.lo[2] + (waterline + 1.5) * g.h
            height[live & ~splash] = np.minimum(height[live & ~splash], cap)
        index = -np.ones((ny, nx), np.int32)
        ys, xs = np.nonzero(live)
        verts = np.column_stack((g.lo[0] + (xs + 0.5) * g.h, g.lo[1] + (ys + 0.5) * g.h, height[ys, xs])).astype(np.float32)
        index[ys, xs] = np.arange(len(verts), dtype=np.int32)
        faces = []
        for y in range(ny - 1):
            for x in range(nx - 1):
                ids = (index[y, x], index[y, x + 1], index[y + 1, x + 1], index[y + 1, x])
                live_ids = [i for i in ids if i >= 0]
                if len(live_ids) < 3:
                    continue
                corners = ((y, x), (y, x + 1), (y + 1, x + 1), (y + 1, x))
                zs = [height[yy, xx] for (yy, xx), idx in zip(corners, ids) if idx >= 0]
                if max(zs) - min(zs) > 3.5 * g.h:
                    continue
                if len(live_ids) == 4:
                    faces.append(ids)
                else:
                    faces.append(tuple(live_ids))
        if not faces:
            if self.obj:
                self.obj.hide_viewport = self.obj.hide_render = True
            return
        if self.obj is None:
            self.obj = mesh_object("Water surface", verts.tolist(), faces)
            self.obj.data.materials.append(self.mat)
            self.obj.hide_select = True
        else:
            mesh = self.obj.data
            mesh.clear_geometry()
            mesh.from_pydata(verts.tolist(), [], faces)
            mesh.update()
        mesh = self.obj.data
        mesh.shade_smooth()
        self.obj.hide_viewport = self.obj.hide_render = False


class View:
    def __init__(self, args, cfg, bodies, bounds, ground):
        self.args, self.vis, self.bodies, self.bounds = args, cfg["visuals"], bodies, bounds
        self.volume = self.lines = self.pool = self.area = self.camera = None
        self.samples, self.revision, self._fea = [], -1, None
        self.ground = ground
        self.orbit = cfg["world"]["orbit_deg_s"] if args.orbit is None else args.orbit
        self.running_orbit = bool(self.orbit)
        self.last = perf_counter()
        self.fog_at = self.line_at = 0.0
        light_scene(cfg["world"])
        self.rotation = Euler((math.radians(args.view_elevation), 0.0, math.radians(args.view_azimuth))).to_quaternion()
        lo, hi = bounds
        self.aim = Vector((lo + hi) / 2)
        top = hi + [0, 0, 0.22 * max((hi - lo)[:2])]
        box = np.array(list(product(*zip(lo, top)))) - np.asarray(self.aim)
        rel = box @ np.asarray(self.rotation.to_matrix())
        aspect = 16.0 / 9.0
        self.distance = max(0.25, np.max(np.maximum(np.abs(rel[:, 0]) / aspect, np.abs(rel[:, 1])) / 0.36 + rel[:, 2])) * args.view_distance_scale
        if not bpy.app.background:
            self.window = bpy.context.window_manager.windows[0]
            self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
            space = self.area.spaces.active
            space.clip_start, space.clip_end, space.lens = 0.01, 1000.0, 50.0
            with bpy.context.temp_override(window=self.window, screen=self.window.screen, area=self.area):
                space.show_region_toolbar = False
                space.show_region_tool_header = False
                space.show_region_ui = args.panel
            space.shading.type = "MATERIAL"
            space.shading.use_scene_lights = space.shading.use_scene_world = True
            self.region = space.region_3d
            self.region.view_perspective, self.region.view_location = "PERSP", self.aim
            self.region.view_rotation, self.region.view_distance = self.rotation, self.distance
            space.overlay.show_floor = space.overlay.show_axis_x = space.overlay.show_axis_y = False
            self.area.tag_redraw()

    def rotate(self, dt=None):
        now = perf_counter()
        elapsed = now - self.last if dt is None else dt
        self.last = now
        if self.area and abs(self.rotation.dot(self.region.view_rotation)) < 0.99999:
            self.running_orbit = False
            self.rotation = self.region.view_rotation.copy()
        if self.running_orbit:
            turn = Quaternion((0, 0, 1), math.radians(self.orbit * elapsed))
            self.rotation = (turn @ self.rotation).normalized()
            if self.area:
                self.region.view_rotation = self.rotation

    def due(self, solver, ui, force):
        now = perf_counter()
        want = ui.smoke or solver.thermal or solver.water_on or solver.grid.d.species
        fog = want and (force or self.fog_at == 0.0 or now - self.fog_at >= float(self.vis["fog_interval_s"]))
        lines = ui.lines and (force or self.line_at == 0.0 or now - self.line_at >= float(self.vis["line_interval_s"]))
        return fog, lines

    def surfaces(self, solver):
        if self.revision != solver.revision:
            self.revision, self.samples = solver.revision, []
            for k, ob in enumerate([*self.bodies, self.ground]):
                if ob is None or ob.mode == "EDIT":
                    continue
                mesh = ob.data
                co = np.empty((len(mesh.vertices), 3), np.float32)
                mesh.vertices.foreach_get("co", co.ravel())
                matrix = np.asarray(ob.matrix_world, np.float32)
                co = co @ matrix[:3, :3].T + matrix[:3, 3]
                if ob == self.ground:
                    co[:, 2] -= 0.5 * solver.grid.h
                    k = -1
                temp = np.full(len(co), ob["initial_c"] + K, np.float32)
                maps = []
                for g in solver.levels:
                    ids = g.indices(co)
                    ok = (g.owner[ids] == k) & np.all((co >= g.lo) & (co < g.high), axis=1)
                    if g.fine:
                        ok &= ~g.shell.ravel()[ids]
                    maps.append((np.flatnonzero(ok), ids[ok]))
                self.samples.append((ob, maps, temp, solver.grid.indices(co)))
        if not solver.thermal:
            return
        fields = [solver.state(g).solid.numpy()[:, 0] for g in solver.levels]
        for ob, maps, temp, _ids in self.samples:
            if ob.mode != "EDIT":
                for arr, (verts, ids) in zip(fields, maps):
                    temp[verts] = arr[ids]
                mesh = ob.data
                attr = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
                attr.data.foreach_set("value", temp)
                mesh.update()

    def overlay(self, solver):
        if solver.u_latest is None:
            return
        if not self.samples:
            self.surfaces(solver)
        vm = solver.grid.vm.numpy()
        g = solver.grid
        solid = g.p < 1.0
        live = vm[solid]
        print(f"FEA von Mises Pa min {float(live.min()) if live.size else 0:.3e} "
              f"p50 {float(np.percentile(live, 50)) if live.size else 0:.3e} "
              f"p95 {float(np.percentile(live, 95)) if live.size else 0:.3e} "
              f"max {float(live.max()) if live.size else 0:.3e}", flush=True)
        painted = []
        samples = []
        for ob in self.bodies:
            if ob.mode == "EDIT" or ob["fluid"]:
                continue
            mesh = ob.data
            co = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", co.ravel())
            matrix = np.asarray(ob.matrix_world, np.float32)
            co = co @ matrix[:3, :3].T + matrix[:3, 3]
            ijk = np.clip(np.floor((co - g.lo) / g.h).astype(int), 1, g.shape - 2)
            acc = np.zeros(len(co), np.float32)
            cnt = np.zeros(len(co), np.float32)
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ids = g.indices(g.lo + (ijk + (dx, dy, dz) + 0.5) * g.h)
                        hit = solid[ids]
                        acc += np.where(hit, vm[ids], 0.0)
                        cnt += hit
            sample = np.divide(acc, np.maximum(cnt, 1.0))
            painted.append((mesh, sample))
            samples.append(sample)
        scale = np.concatenate(samples) if samples else np.zeros(1, np.float32)
        hot = scale[scale > 0.0]
        use = hot if hot.size else scale
        lo = float(np.percentile(use, 5)) if use.size else 0.0
        hi = float(np.percentile(use, 95)) if use.size else 1.0
        span = max(hi - lo, 1.0)
        print(f"FEA surface Pa p5 {lo:.3e} p95 {hi:.3e}", flush=True)
        for mesh, sample in painted:
            t = np.clip((sample - lo) / span, 0.0, 1.0)
            rgb = np.stack((t, 0.15 + 0.7 * (1.0 - np.abs(2.0 * t - 1.0)), 1.0 - t), axis=1)
            rgba = np.concatenate((rgb, np.ones((len(rgb), 1), np.float32)), axis=1).astype(np.float32)
            color = mesh.color_attributes.get("fea") or mesh.color_attributes.new("fea", "FLOAT_COLOR", "POINT")
            color.data.foreach_set("color", rgba.ravel())
            mesh.update()

    def fea_factor(self, value):
        if value == self._fea:
            return
        self._fea = value
        for mat in bpy.data.materials:
            tree = mat.node_tree
            if not tree:
                continue
            mix = tree.nodes.get("FeaMix")
            if mix:
                photo = any(n.type == "TEX_IMAGE" for n in tree.nodes)
                mix.inputs[0].default_value = value * (0.22 if photo else 1.0)

    def present(self, solver, data, frame, ui, fog_due, line_due, wait=False):
        if fog_due or (ui.fea and wait):
            self.surfaces(solver)
        if ui.fea and (fog_due or wait):
            solver.solve_fea()
            self.overlay(solver)
            self.fea_factor(0.72)
        elif not ui.fea:
            self.fea_factor(0.0)
        want = ui.smoke or solver.thermal or solver.water_on or solver.grid.d.species
        if want:
            if self.volume is None:
                self.volume = Volume(solver, self.vis)
            if fog_due:
                if wait and self.volume.job is not None:
                    self.volume.flush()
                self.volume.update(solver, self.bounds, frame, ui.smoke, ui.rgb, ui.opacity)
                self.fog_at = perf_counter()
            if solver.water_on and fog_due:
                if self.pool is None:
                    self.pool = Pool(solver, self.vis)
                self.pool.update(solver)
            elif self.pool and self.pool.obj:
                self.pool.obj.hide_viewport = self.pool.obj.hide_render = True
        elif self.volume and self.volume.obj:
            self.volume.obj.hide_viewport = self.volume.obj.hide_render = True
        if ui.lines and data is not None and line_due:
            if self.lines is None:
                self.lines = Lines(self.vis)
            self.lines.update(solver, data, self.bounds)
            self.line_at = perf_counter()
        elif self.lines and self.lines.obj and not ui.lines:
            self.lines.obj.hide_viewport = self.lines.obj.hide_render = True
        if self.area and (fog_due or line_due or wait):
            self.area.tag_redraw()

    def shot(self, path):
        if self.volume:
            self.volume.flush()
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.area:
            with bpy.context.temp_override(window=self.window, area=self.area):
                end = perf_counter() + 4.0
                while perf_counter() < end:
                    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
                bpy.ops.screen.screenshot(filepath=str(path), check_existing=False)
            return
        scene = bpy.context.scene
        if self.camera is None:
            self.camera = link("Camera", bpy.data.cameras.new("Camera"))
            self.camera.data.lens, self.camera.data.sensor_fit, self.camera.data.sensor_height = 26.0, "VERTICAL", 24.0
            self.camera.data.clip_start, self.camera.data.clip_end = 0.01, 1000.0
            self.camera.rotation_mode = "QUATERNION"
        self.camera.location = self.aim + self.rotation @ Vector((0, 0, self.distance))
        self.camera.rotation_quaternion = self.rotation
        scene.camera = self.camera
        r = scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = 1600, 900, 100
        r.image_settings.file_format, r.filepath = "PNG", str(path)
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
