import atexit
import math
import os
import shutil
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
    HALF, Item, K0, METAL, MM, Material, SOIL, Scene, XYZ,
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
        _p = _domain.ACTIVE_PROFILER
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
        _p = _domain.ACTIVE_PROFILER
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

