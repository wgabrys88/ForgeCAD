import atexit
import math
import os
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

import domain as _domain
from domain import (
    Arrays, COURSED, Config, GAS_FUEL, GAS_OXYGEN, GAS_VAPOR, GRAIN, Grid,
    HALF, Item, Jet, K0, METAL, MM, Material, SOIL, Scene, XYZ,
    basis, bounds, import_named_meshes, link, mesh_world, place, project,
    rest, select, subject_bounds,
)

EEVEE_VOLUME_TILE, EEVEE_VOLUME_SAMPLES, EEVEE_VOLUME_END_M = "2", 128, 80.
SHOT_WIDTH, SHOT_HEIGHT, SENSOR_HEIGHT_MM, VIEW_EXPOSURE, SHOT_SETTLE_S = 1600, 900, 24., 0., 0.35
VIEW_ELEVATION, VIEW_AZIMUTH = 64., -36.
ORBIT_HZ, ORBIT_DEG_S = 30., 6.
SUBJECT_LENS_MM, SUBJECT_SENSOR_MM, SUBJECT_FILL, SUBJECT_AIM, SUBJECT_HEADROOM, SUBJECT_MIN_DISTANCE_M = 50., 72., 0.76, 0.42, 0.22, 0.8
CLIP_START, CLIP_END = 0.01, 1000.
AIR_FOLDER = "forgecad-air"
STREAM_ACROSS, STREAM_HEIGHT, STREAM_CAVITY_TARGET, STREAM_MIN_SPEED, STREAM_SIDES, AIR_MAX_VOXELS = 19, 5, 90, 0.005, 5, 2_400_000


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

def _air_factor(grid: Grid, vis: dict) -> int:
    factor = max(1, round(float(grid.step) / float(vis["air_voxel_mm"])))
    while factor > 1 and grid.count * (factor ** 3) > AIR_MAX_VOXELS:
        factor -= 1
    return factor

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
        self._gpu = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending = None
        self._ready = None
        self._busy = False
        self._stop = False
        self._worker = threading.Thread(target=self._writer_loop, name="ForgeCAD-VDB-Writer", daemon=True)
        self._worker.start()
        atexit.register(self.cleanup)

    def _grid(self, kind, name: str, values: np.ndarray, voxel: float):
        g = kind(); g.copyFromArray(values); g.name = name
        g.transform = self.vdb.createLinearTransform(voxelSize=voxel)
        return g

    def _writer_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop and self._pending is None:
                    return
                job = self._pending
                self._pending = None
                self._busy = True
            serial, voxel, loc_tuple, density, color, glow, n_active, peak = job
            t0 = time.perf_counter()
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"air-{serial:06d}.vdb"
            tmp_path = self.folder / f".air-{serial:06d}.vdb.tmp"
            try:
                grids = [
                    self._grid(self.vdb.FloatGrid, "density", density, voxel),
                    self._grid(self.vdb.Vec3SGrid, "color", color, voxel),
                ]
                if glow is not None:
                    grids.append(self._grid(self.vdb.Vec3SGrid, "glow", glow, voxel))
                self.vdb.write(str(tmp_path), grids=grids)
                os.replace(str(tmp_path), str(path))
                dt = time.perf_counter() - t0
                stale = None
                with self._cond:
                    stale = self._ready[1] if self._ready is not None else None
                    self._ready = (serial, path, loc_tuple, n_active, density.shape, voxel, peak, dt)
                    self._busy = False
                    self._cond.notify_all()
                if stale is not None and stale != path:
                    try: stale.unlink(missing_ok=True)
                    except OSError: pass
            except Exception as exc:
                try: tmp_path.unlink(missing_ok=True)
                except OSError: pass
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()
                print(f"AirVolume async write error: {exc}", flush=True)

    def _apply_ready(self) -> None:
        with self._lock:
            ready = self._ready
            self._ready = None
        if ready is None:
            return
        _serial, path, loc_tuple, n_active, shape, voxel, peak, dt = ready
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        if _p is not None:
            try: _p.vdb_bytes.append(path.stat().st_size)
            except OSError: pass
        loc = Vector(loc_tuple)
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
        print(f"Air volume {shape[0]}x{shape[1]}x{shape[2]} voxels of {voxel / MM:.0f} mm, {n_active} active, peak density {peak:.2f}, written async in {dt:.3f} s", flush=True)

    def flush(self) -> None:
        with self._cond:
            while self._pending is not None or self._busy:
                self._cond.wait(timeout=0.05)
        self._apply_ready()

    def cleanup(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)
        for p in list(self.files):
            try: p.unlink(missing_ok=True)
            except OSError: pass
        self.files.clear()
        shutil.rmtree(self.folder, ignore_errors=True)

    def update(self, grid: Grid, data: Arrays, ambient_c: float, tracer=None, ground_enabled: bool = True, solver=None, tracer_gpu=None) -> None:
        self._apply_ready()
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        if self._gpu is None:
            from nvidia import AirLookGPU
            self._gpu = AirLookGPU()
        factor = _air_factor(grid, self.vis)
        vis_use = self.vis
        sp = data.get("species")
        if sp is not None and tracer_gpu is None and tracer is None:
            nx, ny, nz = (int(v) for v in grid.shape)
            sp3 = np.clip(np.asarray(sp, np.float32).reshape((nz, ny, nx)) * 0.55, 0.0, 1.0)
            if float(sp3.max()) > 0.015:
                tracer = sp3
                vis_use = dict(self.vis, wind_smoke_color=[0.12, 0.92, 0.52], wind_smoke_opacity=0.45)
        density, color, glow, factor, n_active, peak = self._gpu.compute(
            grid, data, ambient_c, vis_use, factor,
            tracer_gpu=tracer_gpu, tracer_np=tracer,
            ground_enabled=ground_enabled, solver=solver,
        )
        if _p is not None:
            _p.add_stage("air_look_cpu", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        if n_active == 0 or density is None:
            with self._cond:
                self._pending = None
            if self.obj is not None:
                self.obj.hide_viewport = self.obj.hide_render = True
            if _p is not None:
                _p.add_stage("vdb_build_write_disk", time.perf_counter() - _t0)
            return
        voxel = float(grid.step) * MM / factor
        loc_tuple = (np.asarray(grid.low, float) * MM + (HALF - int(self.vis["air_pad"])) * voxel).tolist()
        self.serial += 1
        job = (self.serial, voxel, loc_tuple, density, color, glow, n_active, peak)
        with self._cond:
            self._pending = job
            self._cond.notify()
        if _p is not None:
            _p.add_stage("vdb_build_write_disk", time.perf_counter() - _t0)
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

def _jet_seeds(jets: tuple[Jet, ...], lo_g: np.ndarray, hi_g: np.ndarray, step_m: float) -> np.ndarray:
    pts = []
    lo_c = lo_g + 0.5 * step_m
    hi_c = hi_g - 0.5 * step_m
    for j in jets:
        if not j.enabled or j.speed_ms <= 0.0:
            continue
        pos = np.asarray(j.position, np.float32)
        jdir = np.asarray(j.direction, np.float32)
        dn = float(np.linalg.norm(jdir))
        if dn <= 1e-6:
            continue
        jdir = jdir / dn
        ref = np.array((0., 0., 1.), np.float32) if abs(float(jdir[2])) < 0.9 else np.array((1., 0., 0.), np.float32)
        t1 = np.cross(jdir, ref); t1 = t1 / max(float(np.linalg.norm(t1)), 1e-6)
        t2 = np.cross(jdir, t1)
        rad = max(float(j.radius_m), 0.75 * step_m)
        base = pos + (0.65 * step_m) * jdir
        pts.append(np.clip(base, lo_c, hi_c))
        for ring_frac, count in ((0.38, 6), (0.76, 10)):
            r_ring = ring_frac * rad
            for k in range(count):
                ang = 2.0 * math.pi * k / count
                p = base + r_ring * (math.cos(ang) * t1 + math.sin(ang) * t2)
                pts.append(np.clip(p, lo_c, hi_c))
    return np.asarray(pts, np.float32) if pts else np.empty((0, 3), np.float32)


def _nozzle_material() -> bpy.types.Material:
    if (existing := bpy.data.materials.get("Jet nozzle")) is not None:
        return existing
    mat = bpy.data.materials.new("Jet nozzle")
    mat.use_nodes = True
    nodes = Nodes(mat.node_tree); nodes.tree.nodes.clear()
    bsdf = nodes.node(
        "ShaderNodeBsdfPrincipled",
        Base_Color=(0.55, 0.58, 0.62, 1.0),
        Metallic=0.92,
        Roughness=0.28,
        Emission_Color=(0.22, 0.55, 0.85, 1.0),
        Emission_Strength=0.18,
    )
    nodes.wire(bsdf, "BSDF", nodes.node("ShaderNodeOutputMaterial"), "Surface")
    return mat


def _prim_material(name: str, rgba_col: tuple[float, float, float, float], emit: float = 0.35) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = Nodes(mat.node_tree)
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = rgba_col
        bsdf.inputs["Roughness"].default_value = 0.4
        bsdf.inputs["Alpha"].default_value = rgba_col[3]
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = rgba_col
            bsdf.inputs["Emission Strength"].default_value = emit
    return mat

class PrimitiveIndicators:
    def __init__(self):
        self.objects: list[bpy.types.Object] = []

    def clear(self) -> None:
        for obj in self.objects:
            mesh = obj.data
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        self.objects.clear()

    def update(self, heat_sources=(), outlets=(), porous_zones=(), species_sources=()) -> None:
        self.clear()
        for k, h in enumerate(heat_sources):
            if not h.enabled: continue
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.scale(bm, vec=Vector(h.half_size), verts=bm.verts)
            mesh = bpy.data.meshes.new(f"HeatSource_{k}")
            bm.to_mesh(mesh); bm.free()
            col = (1.0, 0.32, 0.06, 0.30) if (h.watts >= 0.0 and (h.target_c is None or h.target_c >= 20.0)) else (0.12, 0.65, 1.0, 0.30)
            mesh.materials.append(_prim_material("HeatSourceWarm" if col[0] > 0.5 else "HeatSourceCool", col, 0.8))
            obj = link(f"HeatSource_{k}", mesh)
            obj.location = Vector(h.position)
            obj.display_type = "WIRE"
            self.objects.append(obj)
        for k, o in enumerate(outlets):
            if not o.enabled: continue
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=False, segments=20, radius1=o.radius_m, radius2=o.radius_m, depth=max(0.03, o.radius_m * 0.45))
            mesh = bpy.data.meshes.new(f"Outlet_{k}")
            bm.to_mesh(mesh); bm.free()
            col = (0.15, 0.85, 0.95, 0.65) if o.dp_pa >= 0.0 else (0.85, 0.35, 0.95, 0.65)
            mesh.materials.append(_prim_material("OutletPush" if o.dp_pa >= 0.0 else "OutletPull", col, 0.5))
            obj = link(f"Outlet_{k}", mesh)
            obj.location = Vector(o.position)
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(o.direction).normalized())
            self.objects.append(obj)
        for k, pz in enumerate(porous_zones):
            if not pz.enabled: continue
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.scale(bm, vec=Vector(pz.half_size), verts=bm.verts)
            mesh = bpy.data.meshes.new(f"PorousZone_{k}")
            bm.to_mesh(mesh); bm.free()
            mesh.materials.append(_prim_material("PorousZoneMat", (0.35, 0.78, 0.30, 0.25), 0.25))
            obj = link(f"PorousZone_{k}", mesh)
            obj.location = Vector(pz.position)
            obj.display_type = "WIRE"
            self.objects.append(obj)
        for k, sp in enumerate(species_sources):
            if not sp.enabled: continue
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=sp.radius_m)
            mesh = bpy.data.meshes.new(f"SpeciesSource_{k}")
            bm.to_mesh(mesh); bm.free()
            mesh.materials.append(_prim_material("SpeciesSourceMat", (0.10, 0.95, 0.55, 0.55), 0.7))
            obj = link(f"SpeciesSource_{k}", mesh)
            obj.location = Vector(sp.position)
            self.objects.append(obj)

def _turbo_colormap(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)
    rgb = np.array([
        [0.18, 0.07, 0.45],
        [0.08, 0.55, 0.92],
        [0.15, 0.85, 0.48],
        [0.96, 0.76, 0.08],
        [0.90, 0.14, 0.04],
    ], np.float32)
    out = np.empty((*t.shape, 3), np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops, rgb[:, c])
    return out

class SlicePlane:
    def __init__(self):
        self.obj: bpy.types.Object | None = None
        self.img: bpy.types.Image | None = None
        self.mat: bpy.types.Material | None = None
        self.axis: str = "z"
        self.field: str = "speed"
        self._shape: tuple[int, int] = (0, 0)

    def clear(self) -> None:
        if self.obj is not None and self.obj.name in bpy.data.objects:
            m = self.obj.data
            bpy.data.objects.remove(self.obj, do_unlink=True)
            if m is not None and m.users == 0:
                bpy.data.meshes.remove(m)
        self.obj = None

    def _ensure_plane(self, grid: Grid, axis: str, pos_m: float):
        lo = np.asarray(grid.low, float) * MM
        hi = np.asarray(grid.high, float) * MM
        if self.obj is not None and self.obj.name in bpy.data.objects and self.axis == axis:
            # Read live dragged position if user moved the plane in Blender
            ax_i = {"x": 0, "y": 1, "z": 2}[axis]
            return float(self.obj.location[ax_i])
        self.clear()
        self.axis = axis
        mesh = bpy.data.meshes.new("ForgeCAD_SlicePlane")
        if axis == "z":
            verts = [(lo[0], lo[1], 0.0), (hi[0], lo[1], 0.0), (hi[0], hi[1], 0.0), (lo[0], hi[1], 0.0)]
            loc = (0.0, 0.0, pos_m)
        elif axis == "y":
            verts = [(lo[0], 0.0, lo[2]), (hi[0], 0.0, lo[2]), (hi[0], 0.0, hi[2]), (lo[0], 0.0, hi[2])]
            loc = (0.0, pos_m, 0.0)
        else:
            verts = [(0.0, lo[1], lo[2]), (0.0, hi[1], lo[2]), (0.0, hi[1], hi[2]), (0.0, lo[1], hi[2])]
            loc = (pos_m, 0.0, 0.0)
        mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
        uv = mesh.uv_layers.new(name="UVMap")
        uv_coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for k, loop in enumerate(uv.data):
            loop.uv = uv_coords[k]
        mesh.update()
        if self.mat is None:
            mat = bpy.data.materials.new("ForgeCAD_SliceMat")
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            mix_n = nt.nodes.new("ShaderNodeMixShader")
            tr_n = nt.nodes.new("ShaderNodeBsdfTransparent")
            em_n = nt.nodes.new("ShaderNodeEmission")
            tex_n = nt.nodes.new("ShaderNodeTexImage")
            tex_n.name = "SliceTexNode"
            tex_n.interpolation = "Linear"
            em_n.inputs["Strength"].default_value = 1.15
            nt.links.new(tex_n.outputs["Color"], em_n.inputs["Color"])
            nt.links.new(tex_n.outputs["Alpha"], mix_n.inputs["Fac"])
            nt.links.new(tr_n.outputs["BSDF"], mix_n.inputs[1])
            nt.links.new(em_n.outputs["Emission"], mix_n.inputs[2])
            nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])
            self.mat = mat
        mesh.materials.append(self.mat)
        obj = link("ForgeCAD_SlicePlane", mesh)
        obj.location = Vector(loc)
        self.obj = obj
        return pos_m

    def update(self, grid: Grid, data: dict, spec, config: Config, scale_ms: float = 10.0) -> None:
        if spec is None or not spec.enabled:
            if self.obj is not None:
                self.obj.hide_viewport = self.obj.hide_render = True
            return
        pos_m = self._ensure_plane(grid, spec.axis, spec.position_m)
        self.obj.hide_viewport = self.obj.hide_render = False
        nx, ny, nz = (int(v) for v in grid.shape)
        step_m = float(grid.step) * MM
        lo_m = np.asarray(grid.low, float) * MM
        mat3 = np.asarray(data["material"], np.int32).reshape((nz, ny, nx))
        if spec.field == "temp":
            f3 = (np.asarray(data["temperature"], np.float32) - K0).reshape((nz, ny, nx))
            vmin, vmax = float(config.ambient_c), max(float(config.ambient_c) + 25.0, float(np.percentile(f3[mat3 == 0], 99.5)) if (mat3 == 0).any() else float(config.ambient_c) + 50.0)
        elif spec.field == "pressure":
            p_scale = float(config.air_density) * (float(scale_ms) ** 2) / 3.0
            f3 = ((np.asarray(data["rho"], np.float32) - 1.0) * p_scale).reshape((nz, ny, nx))
            pmax = max(5.0, float(np.percentile(np.abs(f3[mat3 == 0]), 98.0)) if (mat3 == 0).any() else 10.0)
            vmin, vmax = -pmax, pmax
        elif spec.field == "species" and data.get("species") is not None:
            f3 = np.asarray(data["species"], np.float32).reshape((nz, ny, nx))
            vmin, vmax = 0.0, max(0.25, float(f3.max()))
        else:
            vel3 = np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3))
            f3 = np.linalg.norm(vel3, axis=-1)
            vmin, vmax = 0.0, max(1.0, float(np.percentile(f3[mat3 == 0], 99.0)) if (mat3 == 0).any() else 3.0)

        if spec.axis == "z":
            idx = int(np.clip(round((pos_m - lo_m[2]) / step_m), 0, nz - 1))
            sl, m2 = f3[idx, :, :], mat3[idx, :, :]
        elif spec.axis == "y":
            idx = int(np.clip(round((pos_m - lo_m[1]) / step_m), 0, ny - 1))
            sl, m2 = f3[:, idx, :], mat3[:, idx, :]
        else:
            idx = int(np.clip(round((pos_m - lo_m[0]) / step_m), 0, nx - 1))
            sl, m2 = f3[:, :, idx], mat3[:, :, idx]

        h, w = sl.shape
        t = np.clip((sl - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        rgb = _turbo_colormap(t)
        rgba = np.empty((h, w, 4), np.float32)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.where(m2 == 0, 0.72, 0.0)
        if self.img is None or self._shape != (w, h):
            if self.img is not None:
                bpy.data.images.remove(self.img)
            self.img = bpy.data.images.new("ForgeCAD_SliceTex", width=w, height=h, alpha=True, float_buffer=False)
            self._shape = (w, h)
            tex_n = self.mat.node_tree.nodes.get("SliceTexNode")
            if tex_n is not None:
                tex_n.image = self.img
        self.img.pixels.foreach_set(rgba.ravel())
        self.img.update()

class ProbePins:
    def __init__(self):
        self.objects: list[bpy.types.Object] = []

    def clear(self) -> None:
        for obj in self.objects:
            m = obj.data
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
            if m is not None and m.users == 0:
                bpy.data.meshes.remove(m)
        self.objects.clear()

    def update(self, probes=()) -> None:
        self.clear()
        for k, pr in enumerate(probes):
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.035)
            mesh = bpy.data.meshes.new(f"Probe_{k}_{pr.name}")
            bm.to_mesh(mesh); bm.free()
            mesh.materials.append(_prim_material("ProbePinMat", (1.0, 0.92, 0.12, 0.95), 1.0))
            obj = link(f"Probe_{k}_{pr.name}", mesh)
            obj.location = Vector(pr.position)
            self.objects.append(obj)

class JetNozzles:
    def __init__(self):
        self.obj = None
        self._key = None

    def hide(self) -> None:
        if self.obj is not None:
            self.obj.hide_viewport = self.obj.hide_render = True

    def update(self, jets: tuple[Jet, ...]) -> None:
        active = [j for j in jets if j.enabled and j.speed_ms > 0.0]
        if not active:
            self.hide()
            self._key = ()
            return
        key = tuple(
            (round(j.position[0], 4), round(j.position[1], 4), round(j.position[2], 4),
             round(j.direction[0], 4), round(j.direction[1], 4), round(j.direction[2], 4),
             round(j.radius_m, 4))
            for j in active
        )
        if self._key == key and self.obj is not None:
            self.obj.hide_viewport = self.obj.hide_render = False
            return
        self._key = key
        bm = bmesh.new()
        segs = 24
        for j in active:
            pos = Vector(j.position)
            jdir = Vector(j.direction)
            if jdir.length < 1e-6:
                jdir = Vector((1.0, 0.0, 0.0))
            else:
                jdir.normalize()
            rot = jdir.to_track_quat("Z", "Y").to_matrix().to_4x4()
            r = max(float(j.radius_m), 0.015)
            length = max(0.08, 1.6 * r)
            wall = max(0.008, 0.14 * r)
            r_out_front = r + wall
            r_out_back = r * 1.28 + wall
            r_in_front = r
            r_in_back = r * 1.22
            z_front = 0.0
            z_back = -length
            ring_of, ring_ob, ring_if, ring_ib = [], [], [], []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                ca, sa = math.cos(a), math.sin(a)
                for lst, rad, zz in (
                    (ring_of, r_out_front, z_front),
                    (ring_ob, r_out_back, z_back),
                    (ring_if, r_in_front, z_front),
                    (ring_ib, r_in_back, z_back),
                ):
                    pt = pos + (rot @ Vector((rad * ca, rad * sa, zz)))
                    lst.append(bm.verts.new(pt))
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((ring_ob[k], ring_ob[kn], ring_of[kn], ring_of[k]))
                bm.faces.new((ring_of[k], ring_of[kn], ring_if[kn], ring_if[k]))
                bm.faces.new((ring_if[k], ring_if[kn], ring_ib[kn], ring_ib[k]))
                bm.faces.new((ring_ib[k], ring_ib[kn], ring_ob[kn], ring_ob[k]))
        mesh = bpy.data.meshes.new("Jet Nozzles")
        bm.to_mesh(mesh)
        bm.free()
        for p in mesh.polygons:
            p.use_smooth = True
        mesh.materials.append(_nozzle_material())
        mesh.update()
        if self.obj is None:
            self.obj = link("Jet Nozzles", mesh)
        else:
            old, self.obj.data = self.obj.data, mesh
            if old.users == 0:
                bpy.data.meshes.remove(old)
        self.obj.hide_viewport = self.obj.hide_render = False


class WindStreamlines:
    def __init__(self, vis: dict):
        self.obj, self.vis, self._gpu = None, vis, None
        self._mesh_key = None

    def hide(self) -> None:
        if self.obj is not None:
            self.obj.hide_viewport = self.obj.hide_render = True

    def update(self, grid: Grid, data: Arrays, subject_box: tuple[np.ndarray, np.ndarray] | None,
               cavity_mask: np.ndarray | None = None, solver=None, cavity_grid: Grid | None = None,
               jets: tuple[Jet, ...] = ()) -> None:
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
        _p = _domain.ACTIVE_PROFILER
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

        _t_int = time.perf_counter() if _p is not None else 0.0
        has_wind = float(np.linalg.norm(data["wind"][:2])) > 0.05
        active_jets = tuple(j for j in jets if j.enabled and j.speed_ms > 0.0)
        jet_pts = _jet_seeds(active_jets, lo_g, hi_g, fine_step_m) if active_jets else np.empty((0, 3), np.float32)
        if not has_wind and len(jet_pts):
            rake_pts = np.empty((0, 3), np.float32)
        rake_steps = max(48, min(720, int(math.ceil(1.55 * span / ds))))
        n_rake, n_jet, n_cpts = len(rake_pts), len(jet_pts), len(cavity_pts)
        seed_chunks, sign_chunks, lim_chunks = [], [], []
        max_st = rake_steps
        if n_rake:
            seed_chunks.append(rake_pts)
            sign_chunks.append(np.ones(n_rake, dtype=np.float32))
            lim_chunks.append(np.full(n_rake, rake_steps, dtype=np.int32))
        if n_jet:
            seed_chunks.append(jet_pts)
            sign_chunks.append(np.ones(n_jet, dtype=np.float32))
            lim_chunks.append(np.full(n_jet, rake_steps, dtype=np.int32))
        if n_cpts:
            c_steps = max(40, min(460, int(math.ceil(span / ds))))
            seed_chunks.extend((cavity_pts, cavity_pts))
            sign_chunks.extend((np.ones(n_cpts, dtype=np.float32), -np.ones(n_cpts, dtype=np.float32)))
            lim_chunks.append(np.full(2 * n_cpts, c_steps, dtype=np.int32))
            max_st = max(max_st, c_steps)
        if not seed_chunks:
            self.hide(); return
        all_seeds = np.concatenate(seed_chunks, axis=0)
        all_signs = np.concatenate(sign_chunks, axis=0)
        all_lims = np.concatenate(lim_chunks, axis=0)
        all_t, all_s = self._gpu.integrate_batch(
            all_seeds, all_signs, all_lims, shape, lo_g, hi_g, step_m, STREAM_MIN_SPEED, max_st,
            gpu_vel=gpu_vel, gpu_mat=gpu_mat, vel_scale=vel_scale,
            **fine_kw,
        )
        traces = list(all_t[:n_rake + n_jet])
        speeds = list(all_s[:n_rake + n_jet])
        is_cavity = [False] * (n_rake + n_jet)
        is_jet = [False] * n_rake + [True] * n_jet
        n_cav = 0
        if n_cpts:
            c0 = n_rake + n_jet
            ft_l, fs_l = all_t[c0:c0 + n_cpts], all_s[c0:c0 + n_cpts]
            bt_l, bs_l = all_t[c0 + n_cpts:], all_s[c0 + n_cpts:]
            for ft, fs, bt, bs in zip(ft_l, fs_l, bt_l, bs_l):
                if len(bt) > 1 and len(ft):
                    ct, cs = np.concatenate((bt[:0:-1], ft)), np.concatenate((bs[:0:-1], fs))
                elif len(ft) >= len(bt):
                    ct, cs = ft, fs
                else:
                    ct, cs = bt[::-1], bs[::-1]
                if len(ct) >= 4:
                    n_cav += 1; traces.append(ct); speeds.append(cs); is_cavity.append(True); is_jet.append(False)
        if _p is not None:
            _p.add_stage("streamlines_integrate_gpu", time.perf_counter() - _t_int)
            _t_mesh = time.perf_counter()

        # Zero-cost analytic far-field continuation beyond active physics domain (steady u_inf)
        r_ext, r_cav = max(0.0024, 0.068 * step_m), max(0.0036, 0.105 * step_m)
        r_jet = max(0.0032, 0.095 * step_m)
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
        for P, S, cav, jline in zip(traces, speeds, is_cavity, is_jet):
            if len(P) < 4:
                continue
            r0 = r_jet if jline else (r_cav if cav else r_ext)
            R = np.full(len(P), r0, dtype=np.float32)
            if has_wind and not jline:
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
        m_cap = 88
        prev_k = self._mesh_key[0] if self._mesh_key is not None else 0
        k_cap = max(prev_k, ((kept + 31) // 32) * 32)

        p_pad = np.zeros((k_cap, m_cap, 3), dtype=np.float32)
        s_pad = np.zeros((k_cap, m_cap), dtype=np.float32)
        r_pad = np.zeros((k_cap, m_cap), dtype=np.float32)
        lengths = np.zeros(k_cap, dtype=np.int32)
        ref_idx = np.zeros(k_cap, dtype=np.int32)
        p0_default = ext_valid[0][0][0]
        p_pad[kept:, :, :] = p0_default
        for li, (P, S, R) in enumerate(ext_valid):
            if len(P) > m_cap:
                idx = np.linspace(0, len(P) - 1, m_cap, dtype=np.intp)
                P, S, R = P[idx], S[idx], R[idx]
            ln = len(P)
            lengths[li] = ln
            p_pad[li, :ln] = P
            s_pad[li, :ln] = S
            r_pad[li, :ln] = R
            if ln < m_cap:
                p_pad[li, ln:] = P[-1]
                s_pad[li, ln:] = S[-1]
            # Stable per-line reference axis
            dP = P[1:] - P[:-1]
            dn = np.maximum(np.linalg.norm(dP, axis=-1, keepdims=True), 1e-6)
            ref_idx[li] = int(np.argmin(np.abs(dP / dn).max(axis=0)))

        speed_ref = w_ref if has_wind else (max(0.5, 0.65 * max(j.speed_ms for j in active_jets)) if active_jets else w_ref)
        verts, colors = self._gpu.build_tubes(
            p_pad, s_pad, r_pad, lengths, ref_idx,
            speed_ref, STREAM_SIDES, self.vis["stream_stops"], self.vis["stream_rgb"],
        )

        mesh_key = (k_cap, m_cap)
        if self.obj is not None and self._mesh_key == mesh_key:
            mesh = self.obj.data
            mesh.vertices.foreach_set("co", verts.ravel())
            mesh.color_attributes["stream_color"].data.foreach_set("color", colors.ravel())
            mesh.update()
        else:
            S = STREAM_SIDES
            n_verts = k_cap * m_cap * S
            n_seg = k_cap * (m_cap - 1)
            n_polys = n_seg * S
            n_loops = n_polys * 4

            # Build disconnected tube faces + explicit edges (no calc_edges hash!)
            li_base = (np.arange(k_cap, dtype=np.int32) * (m_cap * S))[:, None, None]
            pt_base = (np.arange(m_cap - 1, dtype=np.int32) * S)[None, :, None]
            k_i = np.arange(S, dtype=np.int32)[None, None, :]
            k_n = (k_i + 1) % S
            v00 = li_base + pt_base + k_i
            v01 = li_base + pt_base + k_n
            v11 = v01 + S
            v10 = v00 + S
            faces = np.ascontiguousarray(np.stack((v00, v01, v11, v10), axis=-1).reshape(-1, 4), dtype=np.int32)

            # Ring edges: k_cap * m_cap * S; Axial edges: k_cap * (m_cap - 1) * S
            pt_all = (np.arange(m_cap, dtype=np.int32) * S)[None, :, None]
            e_ring_0 = li_base + pt_all + k_i
            e_ring_1 = li_base + pt_all + k_n
            e_ring = np.stack((e_ring_0, e_ring_1), axis=-1).reshape(-1, 2)
            e_ax = np.stack((v00, v10), axis=-1).reshape(-1, 2)
            edges = np.ascontiguousarray(np.concatenate((e_ring, e_ax), axis=0), dtype=np.int32)

            n_ring_edges = k_cap * m_cap * S
            r_li = (np.arange(k_cap, dtype=np.int32) * (m_cap * S))[:, None, None]
            r_pt = (np.arange(m_cap - 1, dtype=np.int32) * S)[None, :, None]
            a_li = (np.arange(k_cap, dtype=np.int32) * ((m_cap - 1) * S))[:, None, None]
            e0 = r_li + r_pt + k_i                    # v00 -> v01 (ring at pt)
            e1 = n_ring_edges + a_li + r_pt + k_n     # v01 -> v11 (axial at k_next)
            e2 = r_li + r_pt + S + k_i                # v11 -> v10 (ring at pt+1)
            e3 = n_ring_edges + a_li + r_pt + k_i     # v10 -> v00 (axial at k)
            loop_edges = np.ascontiguousarray(np.stack((e0, e1, e2, e3), axis=-1).reshape(-1), dtype=np.int32)

            mesh = bpy.data.meshes.new("Wind Streamlines")
            mesh.vertices.add(n_verts)
            mesh.vertices.foreach_set("co", verts.ravel())
            mesh.edges.add(len(edges))
            mesh.edges.foreach_set("vertices", edges.ravel())
            mesh.loops.add(n_loops)
            mesh.loops.foreach_set("vertex_index", faces.ravel())
            mesh.loops.foreach_set("edge_index", loop_edges)
            mesh.polygons.add(n_polys)
            mesh.polygons.foreach_set("loop_start", np.arange(0, n_loops, 4, dtype=np.int32))
            mesh.polygons.foreach_set("loop_total", np.full(n_polys, 4, dtype=np.int32))
            mesh.polygons.foreach_set("use_smooth", np.ones(n_polys, dtype=bool))
            mesh.color_attributes.new("stream_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel())
            mesh.materials.append(_stream_material())
            mesh.update(calc_edges=False)
            if self.obj is None:
                self.obj = link("Wind Streamlines", mesh)
            else:
                old, self.obj.data = self.obj.data, mesh
                if old.users == 0: bpy.data.meshes.remove(old)
            self._mesh_key = mesh_key
        self.obj.hide_viewport = self.obj.hide_render = False
        if _p is not None: _p.add_stage("streamlines_mesh_build", time.perf_counter() - _t_mesh)
        print(f"Wind streamlines: {kept} lines ({n_cav} cavity), {len(verts)} verts in {time.perf_counter() - clock:.3f} s", flush=True)

class WindSmokeTracer:
    def __init__(self):
        self.field = self.field_gpu = self.last_frame = self._shape = self._emitter_key = self._gpu = None
        self._u_min = self._u_max = 0.0

    def reset(self) -> None:
        self.field = self.field_gpu = self.last_frame = self._emitter_key = None
        if self._gpu is not None: self._gpu.reset()

    def step(self, grid: Grid, data: Arrays, frame: int, fps: float, subject_box,
             vis: dict, geo_rev: int = -1, solver=None, jets: tuple[Jet, ...] = ()) -> np.ndarray:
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
        has_wind = float(np.linalg.norm(data["wind"][:2])) > 0.05
        active_jets = tuple(j for j in jets if j.enabled and j.speed_ms > 0.0)
        jets_key = tuple(
            (round(j.position[0], 3), round(j.position[1], 3), round(j.position[2], 3),
             round(j.direction[0], 3), round(j.direction[1], 3), round(j.direction[2], 3),
             round(j.radius_m, 3), round(j.speed_ms, 2))
            for j in active_jets
        )
        key = (shape, geo_rev, has_wind, round(float(w_dir[0]), 3), round(float(w_dir[1]), 3), round(u_emit, 3), jets_key)
        if self._emitter_key != key:
            self._emitter_key, self.last_frame = key, None
            self._u_min, self._u_max = u_dom_min, u_dom_max
            if self._gpu is not None: self._gpu.reset()
        priming = self.last_frame is None or frame <= self.last_frame
        v_ref = w_ref if has_wind else (max(0.5, 0.65 * max(j.speed_ms for j in active_jets)) if active_jets else w_ref)
        dt_sim = (min(4.2, 1.15 * u_dom_span / max(v_ref, 0.5))
                  if priming
                  else min((frame - self.last_frame) / max(fps, 1.), 1.5))
        self.last_frame = frame
        sub_cap = 48 if priming else 24
        n_sub = max(1, min(sub_cap, int(math.ceil(max(2.2 * v_ref, 1.0) * dt_sim / (1.15 * t_step_m)))))
        from nvidia import TracerGPU
        if self._gpu is None or self._gpu.shape != shape: self._gpu = TracerGPU(shape)
        emitter_params = (w_dir, w_perp, u_emit, sigma_u, v0, v1, feather_v, z0, z1, feather_z, u_dom_min, u_dom_max)
        self.field_gpu = self._gpu.step(
            solver, lo_g, t_step_m, emitter_params, key, n_sub,
            float(dt_sim / (n_sub * t_step_m)), int(vis["air_reach"]),
            return_numpy=False, has_wind=has_wind, jets=active_jets,
        )
        print(f"Wind smoke volume (GPU {t_step_m / MM:.0f} mm): {n_sub} substeps ({dt_sim:.2f} s sim) in {time.perf_counter() - clock:.3f} s", flush=True)
        return self.field_gpu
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
        self.subject_box = self.streamlines = self.smoke_tracer = self.fields = self.vis = self.jet_nozzles = self.prim_indicators = self.slice_plane = self.probe_pins = None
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
        self.fields = self.streamlines = self.smoke_tracer = self.subject_box = self._cavity_cache = self.jet_nozzles = self.prim_indicators = self.slice_plane = self.probe_pins = None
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

    def assemble(self, items: tuple[Item, ...], up_axis: str | None = None,
                 units: str = "auto", align_wind_angle: float | None = None):
        for body in self.bodies:
            m = body.data; bpy.data.objects.remove(body, do_unlink=True); bpy.data.meshes.remove(m)
        self.bodies, self.masses, self.vertices, self.local_bounds = [], [], [], []
        self._body_ids_cache, self._body_kelvin_cache, self._body_pose_cache = [], [], []
        by_file: dict[str, dict[str, tuple[bpy.types.Mesh, float]]] = {}
        for item in items:
            material, shader = self.materials[item.material]
            if item.file not in by_file:
                by_file[item.file] = import_named_meshes(
                    project(item.file), up_axis=up_axis, units=units, align_wind_angle=align_wind_angle
                )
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
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.environment_heat.update(data)
        if _p is not None:
            _p.add_stage("present_env_heat", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        thermal_on = (solver is None) or bool(getattr(solver, "thermal_active", True))
        for index, (obj, coords, pose) in enumerate(zip(self.bodies, self.vertices, data["pose"])):
            last_pose = self._body_pose_cache[index]
            pose_changed = last_pose is None or not np.allclose(pose, last_pose, rtol=0., atol=1e-6)
            if pose_changed:
                place(obj, pose)
                self._body_pose_cache[index] = np.array(pose, float, copy=True)
            if not thermal_on:
                continue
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
                    miss_idx = np.flatnonzero(missed)
                    for b0 in range(0, len(miss_idx), 512):
                        blk = miss_idx[b0:b0 + 512]
                        d2 = np.sum((world[blk, None, :] - centres[None, :, :]) ** 2, axis=2)
                        ids[blk] = samples[np.argmin(d2, axis=1)]
                self._body_ids_cache[index] = (geo_rev, ids)
            new_k = data["surface"][ids]
            last_k = self._body_kelvin_cache[index]
            if last_k is None or pose_changed or float(np.max(np.abs(new_k - last_k))) >= 0.05:
                obj.data.attributes["kelvin"].data.foreach_set("value", new_k)
                obj.data.update()
                self._body_kelvin_cache[index] = np.array(new_k, np.float32, copy=True)
        if _p is not None:
            _p.add_stage("present_bodies_kelvin", time.perf_counter() - _t0)
        jets = tuple(getattr(solver, "jets", ())) if solver is not None else ()
        if jets or self.jet_nozzles is not None:
            self.update_jets(jets)
        cmask, cgrid = self._get_cavity_mask(grid, data, geo_rev, solver=solver) if wind_streamlines else (None, grid)
        tracer_gpu = None
        if wind_smoke:
            if self.smoke_tracer is None: self.smoke_tracer = WindSmokeTracer()
            if reuse_tracer and self.smoke_tracer.field_gpu is not None:
                tracer_gpu = self.smoke_tracer.field_gpu
            else:
                tracer_gpu = self.smoke_tracer.step(grid, data, frame, self.config.fps, self.subject_box, self.vis, geo_rev, solver=solver, jets=jets)
        elif self.smoke_tracer is not None:
            self.smoke_tracer.reset()
        if self.fields is None: self.fields = AirVolume(self.vis)
        self.fields.update(grid, data, self.config.ambient_c, ground_enabled=getattr(self, 'ground_enabled', True), solver=solver, tracer_gpu=tracer_gpu)
        if wind_streamlines:
            if self.streamlines is None: self.streamlines = WindStreamlines(self.vis)
            self.streamlines.update(grid, data, self.subject_box, cmask, solver=solver, cavity_grid=cgrid, jets=jets)
        elif self.streamlines is not None:
            self.streamlines.hide()
        self.area.tag_redraw()

    def update_jets(self, jets: tuple[Jet, ...]) -> None:
        if not jets and self.jet_nozzles is None:
            return
        if self.jet_nozzles is None:
            self.jet_nozzles = JetNozzles()
        self.jet_nozzles.update(jets)

    def update_primitives(self, heat_sources=(), outlets=(), porous_zones=(), species_sources=()) -> None:
        if not (heat_sources or outlets or porous_zones or species_sources) and self.prim_indicators is None:
            return
        if self.prim_indicators is None:
            self.prim_indicators = PrimitiveIndicators()
        self.prim_indicators.update(heat_sources, outlets, porous_zones, species_sources)

    def update_probes(self, probes=()) -> None:
        if not probes and self.probe_pins is None:
            return
        if self.probe_pins is None:
            self.probe_pins = ProbePins()
        self.probe_pins.update(probes)

    def update_slice(self, grid: Grid, data: dict, spec, scale_ms: float = 10.0) -> None:
        if spec is None and self.slice_plane is None:
            return
        if self.slice_plane is None:
            self.slice_plane = SlicePlane()
        self.slice_plane.update(grid, data, spec, self.config, scale_ms=scale_ms)

    def screenshot(self, path: Path):
        if self.fields is not None:
            self.fields.flush()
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

