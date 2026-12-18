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
from lattice import (Box, CORNERS, FACES, FPS, K, OXYGEN, Level, State, center, corner_weight,
                     inside, linear, pack, velocity, xyz)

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
    if not inside(p, d.box.n):
        return wp.vec3(0.0)
    if d.porosity[linear(p, d.box.n)] == 0.0:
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
    vapor = 2.6 * (1.0 - wp.exp(-sig[3] / 0.004))
    fuel = 1.6 * (1.0 - wp.exp(-sig[2] / 0.004))
    plume = 2.2 * (1.0 - wp.exp(-dye * 2.5))
    fire = 1.0 - wp.exp(-flame / 18000.0)
    hot = smooth((h - fog.heat[0]) / (fog.heat[fog.heat.shape[0] - 1] - fog.heat[0]))
    warmth = 0.38 * draft + 0.65 * wp.max(hot, fire)
    color = wp.vec3(0.09, 0.09, 0.1) * spent + wp.vec3(0.92, 0.94, 0.96) * vapor
    color += wp.vec3(0.26, 0.20, 0.14) * fuel + wp.vec3(0.12, 0.92, 0.52) * plume
    color += wp.vec3(1.0, 0.55, 0.18) * warmth
    fog.mist[i] = pack(color, spent + vapor + fuel + warmth + plume)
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


def surface(m, vis, radius=0.):
    mat, tree = material(m["name"])
    finish = m.get("finish", "grain")
    xyz = node(tree, "TexCoord").outputs["Object"]
    color, normal = (*m["color"], 1.), None
    if radius:
        gr = vis["ground"]
        grid = node(tree, "TexBrick", Vector=xyz, Scale=1., Color1=(*gr["base"], 1.), Color2=(*gr["base"], 1.),
                    Mortar=(*gr["grid"], 1.), Mortar_Size=gr["line_m"], Brick_Width=gr["cell_m"], Row_Height=gr["cell_m"])
        grid.offset = 0.
        color = grid.outputs["Color"]
    elif finish == "coursed":
        geom = node(tree, "NewGeometry")
        parts = node(tree, "SeparateXYZ", xyz)
        axes = node(tree, "SeparateXYZ", geom.outputs["Normal"])
        mask = node(tree, "Math", axes.outputs["Z"], vis["roof_normal_z"])
        mask.operation = "GREATER_THAN"
        lateral = node(tree, "Math", axes.outputs[0])
        lateral.operation = "ABSOLUTE"
        along = node(tree, "MixRGB", lateral.outputs[0], parts.outputs[0], parts.outputs[1])
        wall = node(tree, "CombineXYZ", along.outputs[0], parts.outputs[2])
        finishes = []
        for key, coord in (("brick", wall.outputs[0]), ("tile", xyz)):
            spec = vis[key]
            base = np.asarray(spec.get("color", m["color"]))
            tex = node(tree, "TexBrick", Vector=coord, Scale=spec["scale"], Mortar=(*vis["mortar_color"], 1.),
                       Mortar_Size=spec["mortar"], Mortar_Smooth=vis["brick"]["mortar_smooth"],
                       Brick_Width=spec["width"], Row_Height=spec["row"],
                       Color1=(*base * spec["light_gain"], 1.), Color2=(*base * spec["dark_gain"], 1.))
            bump = node(tree, "Bump", Strength=spec["bump"], Distance=vis["brick"]["bump_m"], Height=tex.outputs["Fac"])
            finishes.append((tex.outputs["Color"], bump.outputs[0]))
        color, normal = [node(tree, "MixRGB", mask.outputs[0], x, y).outputs[0] for x, y in zip(*finishes)]
    elif finish != "metal":
        grain = vis["grain"]
        size = m.get("grain_mm", 4.)
        noise = node(tree, "TexNoise", Vector=xyz, Scale=1000. / size, Detail=grain["detail"], Roughness=grain["noise_roughness"])
        tone = node(tree, "ValToRGB", noise.outputs["Fac"])
        for mark, pos, gain in zip(tone.color_ramp.elements, grain["stops"], grain["gains"]):
            mark.position, mark.color = pos, (*np.clip(np.array(m["color"]) * gain, 0, 1), 1.)
        color = tone.outputs[0]
        normal = node(tree, "Bump", Strength=grain["bump"], Distance=size * grain["relief"], Height=noise.outputs["Fac"]).outputs[0]
    shader = node(tree, "BsdfPrincipled", Base_Color=color, Normal=normal, Roughness=m["roughness"], Metallic=m.get("metallic", 0.))
    if radius:
        dist = node(tree, "VectorMath", xyz)
        dist.operation = "LENGTH"
        fade = node(tree, "MapRange", Value=dist.outputs["Value"], From_Min=radius * .55, From_Max=radius, To_Min=1., To_Max=0.)
        tree.links.new(fade.outputs[0], shader.inputs["Alpha"])
        mat.surface_render_method = "BLENDED"
    node(tree, "OutputMaterial", Surface=shader.outputs[0])
    add_glow(mat, m.get("emissivity", .9), vis)
    return mat


def light_scene(w):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    ee = scene.eevee
    ee.use_taa_reprojection, ee.use_volumetric_shadows = False, True
    ee.volumetric_tile_size, ee.volumetric_samples, ee.volumetric_end = "2", 128, 80.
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
    elevation = node(tree, "MapRange", Value=z, From_Min=-.55, From_Max=.25)
    gradient = node(tree, "MixRGB", elevation.outputs[0], (.34, .43, .56, 1.), (.13, .15, .19, 1.))
    background = node(tree, "Background", gradient.outputs[0])
    mix = node(tree, "MixShader", node(tree, "LightPath").outputs["Is Camera Ray"], sky_light.outputs[0], background.outputs[0])
    node(tree, "OutputWorld", Surface=mix.outputs[0])
    sun = link("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = power
    sun.rotation_euler = (math.radians(90 - alt), 0., math.radians(az))


def layers(solver):
    c, f = solver.grid, solver.levels[-1]
    return [c.d, solver.state(c), f.d, solver.state(f)]


def basis(wind, bounds):
    speed = np.linalg.norm(wind)
    along = wind / speed if speed else np.zeros(3)
    across = np.array([-along[1], along[0], 0.])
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
        self.timings = solver.timings
        self.bytes = []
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
        self.src, self.tmp = wp.zeros(n, dtype=float), wp.empty(n, dtype=float)
        self.out = [wp.zeros(math.prod(self.shape), dtype=t) for t in (float, wp.vec3, wp.vec3)]
        self.location = c.lo + (.5 - self.pad) * fog.box.h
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
        self.timings["vdb_build_write_disk"].append(elapsed)
        self.bytes.append(path.stat().st_size)
        if self.obj is None:
            mat, tree = material("Air volume")
            shader = node(tree, "VolumePrincipled", Anisotropy=.3, Density=attribute(tree, "density", "Fac"),
                          Color=attribute(tree, "color"), Emission_Strength=1., Emission_Color=attribute(tree, "glow"))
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
            try:
                self.paths.pop(0).unlink(missing_ok=True)
            except PermissionError:
                pass
        print(f"Air volume {self.shape} written in {elapsed:.3f} s", flush=True)

    def close(self):
        atexit.unregister(self.close)
        self.writer.shutdown()
        self.folder.cleanup()

    def update(self, solver, bounds, frame, smoke, rgb, opacity):
        self.flush()
        start = perf_counter()
        fog = self.fog
        h = fog.box.h
        wind, transverse, u, v = basis(solver.wind, bounds)
        fog.wind, fog.transverse = wp.vec3(*wind), wp.vec3(*transverse)
        fog.width = wp.vec4(u.min() - max(.25, 3 * h), v.mean(), max(.22, np.ptp(v) * .75), max(.22, bounds[1][2] * 1.25))
        fog.rgb, fog.opacity = wp.vec3(*rgb), opacity if smoke else 0.
        wp.launch(fill_fog, self.n, [*layers(solver), fog, self.src])
        if smoke and frame != self.last:
            ref = max([.5, np.linalg.norm(solver.wind)] + [s.a for s in solver.sources if s.kind == "jet"])
            duration = (frame - self.last) / FPS if self.last else min(4.2, np.linalg.norm(solver.grid.high - solver.grid.lo) / ref)
            steps = max(1, min(24 if self.last else 48, math.ceil(1.6 * ref * duration / h)))
            for _ in range(steps):
                for correct in (0, 1):
                    wp.launch(advect, self.n, [fog, duration / steps, self.src, self.tmp, correct])
            self.last = frame
            print(f"Wind smoke volume {1000*h:g} mm, {steps} tracer steps")
        wp.launch(compose, self.n, [fog, self.src, self.pad, int(self.vis["air_reach"]), *self.out])
        arrays = [self.out[0].numpy().reshape(self.shape)]
        if arrays[0].any():
            arrays.extend(v.numpy().reshape(*self.shape, 3) for v in self.out[1:3 if solver.thermal else 2])
            if not solver.device.is_cuda:
                arrays = [v.copy() for v in arrays]
            self.serial += 1
            path = Path(self.folder.name) / f"{self.serial}.vdb"
            self.job = self.writer.submit(self.write, path, arrays, h)
        elif self.obj:
            self.obj.hide_render = self.obj.hide_viewport = True
        self.timings["air_look_cpu"].append(perf_counter() - start)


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
        seeds = []
        if np.any(wind):
            z0, z1 = bounds[0][2], bounds[1][2]
            width = np.ptp(v)
            for z in np.linspace(z0 + .65 * c.h, min(z1 + .35 * max(z1 - z0, .3), c.high[2] - c.h), 5):
                for offset in np.linspace(v.min() - .16 * width, v.max() + .16 * width, 25):
                    x = transverse * offset + wind * u.min() + [0, 0, z]
                    # Intersect the inflow rake with the box along wind, including oblique inflow.
                    enter = max((side - x[k]) / wind[k] for k in range(2) if abs(wind[k]) > 1e-8
                                for side in [c.lo[k] if wind[k] > 0 else c.high[k]])
                    x += (enter + c.h) * wind
                    seeds.extend([(*x, 1.), (*x, -1.)])
        for s in solver.sources:
            if s.kind in ("jet", "outlet"):
                for angle in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                    x = s.pos + s.rot @ np.array([.58 * s.size[0] * math.cos(angle), .58 * s.size[0] * math.sin(angle), .5 * f.h])
                    seeds.append((*x, 1.))
                seeds.append((*s.pos, 1.))
        if self.revision != solver.revision:
            self.revision = solver.revision
            solid = (f.p == 0).reshape(f.vol)
            cavity = np.zeros_like(solid)
            for axis in (1, 2):
                front = np.maximum.accumulate(solid, axis=axis)
                back = np.flip(np.maximum.accumulate(np.flip(solid, axis), axis=axis), axis)
                cavity |= front & back
            ids = np.flatnonzero(cavity & ~solid)
            self.cavity = f.centers(ids[::max(1, math.ceil(len(ids) / 65))])
        local_seeds = [self.cavity]
        if solver.thermal or not np.any(wind):
            heat = np.maximum(data["temperature"] - solver.materials.db.ambient, 0.)
            speed = np.linalg.norm(data["velocity"], axis=1)
            mask = (c.p > 0) & (speed > .0001)
            if np.any(wind):
                mask &= heat > max(.01, heat.max() * .025)
            else:
                mask &= (speed > speed.max() * .08) | (heat > max(.01, heat.max() * .025))
            ids = np.flatnonzero(mask)
            local_seeds.append(c.centers(ids[::max(1, math.ceil(len(ids) / 80))]))
        for x in np.concatenate(local_seeds):
            seeds.extend([(*x, 1.), (*x, -1.)])
        return np.asarray(seeds, np.float32)

    def update(self, solver, data, bounds):
        start = perf_counter()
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
        threshold = .005 if ref else .0001
        if not ref:
            ref = max(.002, np.linalg.norm(data["velocity"], axis=1).max() * .65)
        wp.launch(integrate, n, [*layers(solver), wp.array(seeds, dtype=wp.vec4), wp.vec3(*solver.wind),
                                 limit, threshold, self.points, self.lengths])
        radius = max(.0024, .068 * solver.grid.h)
        wp.launch(tubes, self.capacity * rings, [self.points, self.lengths, limit, rings, radius, float(ref),
                                                 self.stops, self.colors, self.verts, self.rgba])
        vertices, rgba = self.verts.numpy(), self.rgba.numpy()
        solver.timings["streamlines_integrate_gpu"].append(perf_counter() - start)
        start = perf_counter()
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
            shader = node(tree, "BsdfPrincipled", Base_Color=color, Emission_Color=color, Emission_Strength=.35)
            node(tree, "OutputMaterial", Surface=shader.outputs[0])
            mesh.materials.append(mat)
        mesh = self.obj.data
        mesh.vertices.foreach_set("co", vertices.ravel())
        mesh.color_attributes["speed"].data.foreach_set("color", rgba.ravel())
        mesh.update()
        self.obj.hide_render = self.obj.hide_viewport = False
        solver.timings["streamlines_mesh_build"].append(perf_counter() - start)
        print(f"Wind streamlines: {np.count_nonzero(self.lengths.numpy() > 2)} traces")


class Slice:
    def __init__(self, grid, axis, pos):
        self.axis = axis
        i, j = [k for k in range(3) if k != axis]
        verts = np.zeros((4, 3))
        verts[:, i] = [grid.lo[i], grid.high[i], grid.high[i], grid.lo[i]]
        verts[:, j] = [grid.lo[j], grid.lo[j], grid.high[j], grid.high[j]]
        self.obj = mesh_object("Cut plane", verts.tolist(), [(0, 1, 2, 3)])
        self.obj.location[axis] = pos
        self.obj.lock_location = tuple(k != axis for k in range(3))
        uv = self.obj.data.uv_layers.new()
        for loop, coord in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
            loop.uv = coord
        self.image = bpy.data.images.new("Slice", int(grid.shape[i]), int(grid.shape[j]), alpha=True, float_buffer=True)
        mat, tree = material("Cut plane")
        texture = node(tree, "TexImage")
        texture.image = self.image
        emission = node(tree, "Emission", texture.outputs["Color"], 1.15)
        mix = node(tree, "MixShader", texture.outputs["Alpha"], node(tree, "BsdfTransparent").outputs[0], emission.outputs[0])
        node(tree, "OutputMaterial", Surface=mix.outputs[0])
        self.obj.data.materials.append(mat)

    def update(self, data, field, section, ambient, vis):
        if field == "speed":
            values = np.linalg.norm(data["velocity"][section], axis=1)
        elif field == "temp":
            values = data["temperature"][section] - K - ambient
        else:
            values = data[field][section]
        low, high = 0., max(.0001, np.percentile(abs(values), 99.5))
        if field == "pressure" or (field == "temp" and values.min() < -.1):
            low = -high
        normalized = (values - low) / (high - low)
        colors = np.array(vis["stream_rgb"])
        stops = np.linspace(0, 1, len(colors))
        rgba = np.column_stack([np.interp(normalized, stops, c) for c in colors.T] + [np.where(data["void"][section] > 0, .72, 0.)])
        self.image.pixels.foreach_set(rgba.astype(np.float32).ravel())
        self.image.update()


class View:
    def __init__(self, args, cfg, bodies, bounds, ground):
        self.args, self.vis, self.bodies, self.bounds = args, cfg["visuals"], bodies, bounds
        self.volume = self.lines = self.slice = self.area = self.camera = None
        self.samples, self.revision = [], -1
        self.ground = ground
        self.orbit = cfg["world"]["orbit_deg_s"] if args.orbit is None else args.orbit
        self.running_orbit = False
        self.last = perf_counter()
        light_scene(cfg["world"])
        self.rotation = Euler((math.radians(args.view_elevation), 0., math.radians(args.view_azimuth))).to_quaternion()
        lo, hi = bounds
        self.aim = Vector((lo + hi) / 2)
        top = hi + [0, 0, .22 * max((hi - lo)[:2])]
        box = np.array(list(product(*zip(lo, top)))) - np.asarray(self.aim)
        rel = box @ np.asarray(self.rotation.to_matrix())
        aspect = args.record_width / args.record_height
        self.distance = max(.25, np.max(np.maximum(abs(rel[:, 0]) / aspect, abs(rel[:, 1])) / .36 + rel[:, 2])) * args.view_distance_scale
        if not bpy.app.background:
            self.window = bpy.context.window_manager.windows[0]
            self.area = next(a for a in self.window.screen.areas if a.type == "VIEW_3D")
            space = self.area.spaces.active
            space.clip_start, space.clip_end, space.lens = .01, 1000., 50.
            with bpy.context.temp_override(window=self.window, screen=self.window.screen, area=self.area):
                space.show_region_ui, space.show_region_toolbar = args.panel, False
            space.shading.type = "MATERIAL"
            space.shading.use_scene_lights = space.shading.use_scene_world = True
            self.region = r = space.region_3d
            r.view_perspective, r.view_location = "PERSP", self.aim
            r.view_rotation, r.view_distance = self.rotation, self.distance
            space.overlay.show_floor = space.overlay.show_axis_x = space.overlay.show_axis_y = False
            self.area.tag_redraw()

    def rotate(self, dt=None):
        now = perf_counter()
        elapsed = min(2., now - self.last) if dt is None else dt
        self.last = now
        if self.area and abs(self.rotation.dot(self.region.view_rotation)) < .99999:
            self.running_orbit = False
            self.rotation = self.region.view_rotation.copy()
        if self.running_orbit:
            turn = Quaternion((0, 0, 1), math.radians(self.orbit * elapsed))
            self.rotation = (turn @ self.rotation).normalized()
            if self.area:
                self.region.view_rotation = self.rotation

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
                    co[:, 2] -= .5 * solver.grid.h
                    k = -1
                temp = np.full(len(co), ob["initial_c"] + K, np.float32)
                maps = []
                for g in solver.levels:
                    ids = g.indices(co)
                    ok = (g.owner[ids] == k) & np.all((co >= g.lo) & (co < g.high), axis=1)
                    if g.fine:
                        ok &= ~g.shell.ravel()[ids]
                    maps.append((np.flatnonzero(ok), ids[ok]))
                self.samples.append((ob, maps, temp))
        fields = [solver.state(g).solid.numpy()[:, 0] for g in solver.levels]
        for ob, maps, temp in self.samples:
            if ob.mode != "EDIT":
                for arr, (verts, ids) in zip(fields, maps):
                    temp[verts] = arr[ids]
                mesh = ob.data
                attr = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
                attr.data.foreach_set("value", temp)
                mesh.update()

    def present(self, solver, data, frame, ui):
        if solver.thermal:
            self.surfaces(solver)
        if ui.smoke or solver.thermal or solver.grid.d.species:
            if self.volume is None:
                self.volume = Volume(solver, self.vis)
            self.volume.update(solver, self.bounds, frame, ui.smoke, ui.rgb, ui.opacity)
        elif self.volume:
            self.volume.flush()
            if self.volume.obj:
                self.volume.obj.hide_viewport = self.volume.obj.hide_render = True
        if ui.lines:
            if self.lines is None:
                self.lines = Lines(self.vis)
            self.lines.update(solver, data, self.bounds)
        elif self.lines and self.lines.obj:
            self.lines.obj.hide_viewport = self.lines.obj.hide_render = True
        if self.area:
            self.area.tag_redraw()

    def shot(self, path):
        if self.volume:
            self.volume.flush()
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.area:
            with bpy.context.temp_override(window=self.window, area=self.area):
                end = perf_counter() + .5
                while perf_counter() < end:
                    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
                bpy.ops.screen.screenshot(filepath=str(path), check_existing=False)
            return
        scene = bpy.context.scene
        if self.camera is None:
            self.camera = link("Camera", bpy.data.cameras.new("Camera"))
            self.camera.data.lens, self.camera.data.sensor_fit, self.camera.data.sensor_height = 26., "VERTICAL", 24.
            self.camera.data.clip_start, self.camera.data.clip_end = .01, 1000.
            self.camera.rotation_mode = "QUATERNION"
        self.camera.location = self.aim + self.rotation @ Vector((0, 0, self.distance))
        self.camera.rotation_quaternion = self.rotation
        scene.camera = self.camera
        r = scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = self.args.record_width, self.args.record_height, 100
        r.image_settings.file_format, r.filepath = "PNG", str(path)
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
