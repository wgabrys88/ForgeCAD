import argparse
import json
import math
import mmap
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from display import add_glow, link, material, mesh_object, node, surface
from lattice import K, Source

ROOT = Path(__file__).resolve().parent.parent
UNITS = {"m": 1., "mm": .001, "cm": .01, "in": .0254}
CAD = {".stp", ".step", ".igs", ".iges"}
KINDS = {
    "heat": ("heat_sources", "half_size", "watts", "target_c"),
    "porous": ("porous_zones", "half_size", "darcy", "forchheimer"),
    "jet": ("jets", "direction", "speed_ms", "temperature_c"),
    "outlet": ("outlets", "direction", "dp_pa", None),
    "species": ("species_sources", "", "rate", "diffusivity"),
    "probe": ("probes", "", "name", None),
}
FLAGS = {"heat-source": "heat", **{k: k for k in KINDS if k != "heat"}}
DEFAULTS = {"heat": (.15, .15, .15, 10000.), "jet": (1., 0., 0., .06, 8.),
            "outlet": (1., 0., 0., .18, -60.), "porous": (.15, .25, .25, 25., 5.),
            "species": (.12, 4., .0001), "probe": ()}


def path(value):
    return (ROOT / value).resolve()


def finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite value {value}")
    return x


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="ForgeCAD")
    add = parser.add_argument
    add("mesh", nargs="?", type=path)
    add("--serve", type=int, nargs="?", const=47420)
    add("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add("--units", choices=("auto", *UNITS), default="auto")
    add("--min-wall-cells", choices=range(4), type=int, default=1)
    add("--material")
    add("--wind-smoke-color")
    add("--slice")
    add("--shot-at", nargs=2, action="append", default=[])
    for key in ("start", "calm", "wind-smoke", "wind-streamlines", "panel", "no-refine", "auto-ground", "align-wind"):
        add("--" + key, action="store_true")
    for key, default in (("cell", 20.), ("scale", 1.), ("temperature", None), ("wind-speed", None),
                         ("wind-angle", None), ("wind-smoke-opacity", None), ("wall", None),
                         ("view-azimuth", -36.), ("view-elevation", 64.), ("view-distance-scale", 1.), ("orbit", None)):
        add("--" + key, type=finite, default=default)
    for key, default in (("stop-at", 1_000_000), ("record-every", 1), ("record-warmup", 0),
                         ("record-width", 1600), ("record-height", 900)):
        add("--" + key, type=int, default=default)
    for key in ("shot", "profile", "record-dir", "probe-csv", "export-vtk"):
        add("--" + key, type=path)
    repeat = ["--" + key for key in (*FLAGS, "body-material", "move-body")]
    for key in repeat:
        add(key, action="append", default=[])
    tokens = iter(argv if argv is not None else sys.argv[sys.argv.index("--") + 1:])
    a = parser.parse_args([f"{s}={next(tokens, '')}" if s in repeat else s for s in tokens])
    if not a.mesh and a.serve is None:
        parser.error("Provide a mesh or --serve")
    if a.mesh and (not a.mesh.is_file() or a.mesh.suffix.lower() not in CAD | {".obj", ".3mf", ".glb", ".gltf", ".fbx", ".stl", ".ply"}):
        parser.error(f"Missing or unsupported mesh {a.mesh}")
    if not 0 < a.cell < 400 or min(a.scale, a.view_distance_scale, a.stop_at, a.record_every) <= 0:
        parser.error("Require 0 < cell < 400 mm and positive scale, view distance, stop frame and capture interval")
    if a.record_warmup < 0 or min(a.record_width, a.record_height) < 16 or (a.wall is not None and a.wall <= 0):
        parser.error("Invalid recording dimensions, warmup or wall time")
    if a.wind_speed is not None and a.wind_speed < 0:
        parser.error("Wind speed must be nonnegative")
    if a.wind_smoke_opacity is not None and not 0 <= a.wind_smoke_opacity <= 1:
        parser.error("Opacity must be in [0,1]")
    if a.wind_smoke_color:
        rgb = a.wind_smoke_color
        a.wind_smoke_color = ([x / 255 for x in bytes.fromhex(rgb[1:])] if rgb.startswith("#")
                              else [finite(v) for v in rgb.split(",")])
        if len(a.wind_smoke_color) != 3 or not all(0 <= v <= 1 for v in a.wind_smoke_color):
            parser.error("Expected R,G,B in [0,1] or #RRGGBB")
    axis, pos, field = "z", .25, "speed"
    if a.slice:
        axis, rest = a.slice.lower().split("=")
        raw, _, field = rest.partition(",")
        pos, field = finite(raw), field.strip() or "speed"
        if axis not in ("x", "y", "z") or field not in ("speed", "temp", "pressure", "species"):
            parser.error("Expected x|y|z=position[,speed|temp|pressure|species]")
    a.cut = ("xyz".index(axis), pos, field)
    a.shot_at = [(int(n), path(dest)) for n, dest in a.shot_at]
    return a


def settings(mesh):
    cfg = json.loads((ROOT / "world.json").read_text(encoding="utf-8-sig"))
    def merge(base, update):
        for k, v in update.items():
            if isinstance(v, dict):
                merge(base.setdefault(k, {}), v)
            else:
                base[k] = v
    for sidecar in (Path(str(mesh) + ".json"), mesh.with_suffix(".json")):
        if sidecar.is_file():
            extra = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            materials = {m["name"]: m for m in cfg["materials"]}
            for m in extra.pop("materials", []):
                merge(materials.setdefault(m["name"], {}), m)
            cfg["materials"] = list(materials.values())
            merge(cfg, extra)
            break
    return cfg


def read_3mf(file):
    units = {"millimeter": .001, "centimeter": .01, "meter": 1., "inch": .0254, "foot": .3048, "micron": 1e-6}
    with zipfile.ZipFile(file) as z:
        root = ET.fromstring(z.read(next(n for n in z.namelist() if n.lower().endswith(".model"))))
    for el in root.iter():
        el.tag = el.tag.split("}")[-1]
    objects = {o.get("id"): o for o in root.findall("./resources/object")}
    def build(item, parent):
        ob = objects[item.get("objectid")]
        pose = parent
        if "transform" in item.attrib:
            transform = np.fromstring(item.get("transform"), sep=" ").reshape(4, 3).T
            pose = parent @ Matrix(np.vstack([transform, [0, 0, 0, 1]]))
        if ob.find("mesh") is not None:
            verts = [tuple(float(v.get(k)) for k in "xyz") for v in ob.iter("vertex")]
            faces = [tuple(int(t.get(k)) for k in ("v1", "v2", "v3")) for t in ob.iter("triangle")]
            mesh_object(ob.get("name", file.stem), verts, faces).matrix_world = pose
        for child in ob.iter("component"):
            build(child, pose)
    for item in root.findall("./build/item"):
        build(item, Matrix.Identity(4))
    return units[root.get("unit", "millimeter")]


def import_objects(file):
    ext = file.suffix.lower()
    unit = 1.
    names = []
    if ext == ".obj":
        with file.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
            names = [m[1].decode("utf-8", "replace").strip() for m in re.finditer(rb"(?m)^o[ \t]+([^\r\n]+)", data)]
            groups = not names and len(re.findall(rb"(?m)^g[ \t]+", data)) > 1
        bpy.ops.wm.obj_import(filepath=str(file), forward_axis="Y", up_axis="Z", use_split_objects=True, use_split_groups=groups)
    elif ext == ".3mf":
        unit = read_3mf(file)
    elif ext in CAD:
        import cascadio
        data = cascadio.load(file.read_bytes(), file_type=ext[1:], merge_primitives=True)
        with tempfile.TemporaryDirectory() as folder:
            glb = Path(folder) / (file.stem + ".glb")
            glb.write_bytes(data)
            bpy.ops.import_scene.gltf(filepath=str(glb))
    elif ext in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=str(file))
    else:
        getattr(bpy.ops.wm, ext[1:] + "_import")(filepath=str(file))
    bpy.context.view_layer.update()
    bodies = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons)]
    if not bodies:
        raise ValueError(f"No mesh in {file}")
    return bodies, unit, names


def vertices(mesh):
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    return coords


def evaluated(ob):
    if ob.mode == "EDIT":
        ob.update_from_editmode()
    obj = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.to_mesh()
    try:
        matrix = np.asarray(obj.matrix_world, np.float32)
        verts = vertices(mesh) @ matrix[:3, :3].T + matrix[:3, 3]
        mesh.calc_loop_triangles()
        faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    finally:
        obj.to_mesh_clear()
    # Determine winding without rebuilding the scan or discarding UV and split normals.
    volume = 0.
    for i in range(0, len(faces), 100000):
        a, b, c = verts[faces[i:i+100000]].transpose(1, 0, 2)
        volume += np.einsum("ij,ij->", a, np.cross(b, c), dtype=float)
    return verts, faces, -1. if volume < 0 else 1.


def bounds(bodies):
    points = np.array([ob.matrix_world @ Vector(x) for ob in bodies for x in ob.bound_box])
    return np.stack((points.min(0), points.max(0)))


def match_bodies(bodies, entries, flag):
    mapping = {}
    for key, value in entries:
        name = key.strip().casefold()
        matches = [ob for ob in bodies if name == ob["body"].casefold()]
        if not matches:
            matches = [ob for ob in bodies if name == "*" or name in ob["aliases"].casefold().split("\n")]
        if not matches:
            available = ", ".join(o["body"] for o in bodies)
            print(f"WARNING: --{flag} target {key!r} NOT FOUND. Available bodies: {available}", file=sys.stderr, flush=True)
        for ob in matches:
            mapping[ob] = value
    return mapping


def assemble(args, cfg, angle):
    scene, file = bpy.context.scene, args.mesh
    if scene.rigidbody_world:
        bpy.ops.rigidbody.world_remove()
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for blocks in (bpy.data.meshes, bpy.data.volumes, bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras):
        for block in list(blocks):
            if not block.users and block.name not in ("Render Result", "Viewer Node"):
                blocks.remove(block)
    w, vis = cfg["world"], cfg["visuals"]
    materials = {m["name"]: m for m in cfg["materials"]}
    bodies, unit, names = import_objects(file)
    textures = {ob: any(m and m.node_tree and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes)
                        for m in ob.data.materials) for ob in bodies}
    photo = len(bodies) == 1 and textures[bodies[0]]
    up = cfg.get("up_axis", "Y" if photo or not names else "Z")
    transform = Matrix.Identity(4)
    if file.suffix.lower() == ".obj" and up == "Y":
        transform = Matrix.Rotation(math.pi / 2, 4, "X")
    matrices = [o.matrix_world.copy() for o in bodies]
    default = args.material or cfg.get("material", w["default_material"])
    temp = cfg.get("temperature", w["ambient_c"]) if args.temperature is None else args.temperature
    mounts = {}
    for ob, matrix in zip(bodies, matrices):
        raw = ob.name
        if names and len(raw.encode("utf-8")) >= 60:
            raw = next((name for name in names if name.startswith(raw)), raw)
        tokens = raw.split("@")
        name, mat, c = raw, default, temp
        if len(tokens) in (3, 4):
            mat, c, name = tokens[0], finite(tokens[1]), tokens[2]
            if len(tokens) == 4:
                mounts[ob] = tokens[3]
        aliases = [raw, ob.name, ob.data.name]
        if ob.parent:
            aliases.append(ob.parent.name)
        if len(bodies) == 1:
            aliases.append(file.stem)
        ob["body"], ob["aliases"] = name, "\n".join(aliases)
        ob["material"], ob["initial_c"] = mat, float(c)
        ob.parent = None
        ob.animation_data_clear()
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        ob.data.transform(transform @ matrix)
        ob.matrix_world = Matrix.Identity(4)
        ob.data.update()
    for ob in list(scene.objects):
        if ob not in bodies:
            bpy.data.objects.remove(ob, do_unlink=True)
    overrides = match_bodies(bodies, (s.rsplit(":", 1) for s in args.body_material), "body-material")
    bpy.context.view_layer.update()
    lo, hi = bounds(bodies)
    if args.units == "auto" and file.suffix.lower() in CAD | {".ply", ".stl"} and (hi - lo).max() > 25:
        unit = .001
    scale = UNITS.get(args.units, unit) * args.scale
    world = Matrix.Scale(scale, 4)
    if args.align_wind:
        xy = np.concatenate([vertices(o.data)[:, :2] for o in bodies])
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        world = Matrix.Rotation(math.radians(angle) - math.atan2(axis[1], axis[0]), 4, "Z") @ world
    if scale != 1. or args.align_wind:
        for ob in bodies:
            ob.data.transform(world)
            ob.data.update()
        bpy.context.view_layer.update()
        lo, hi = bounds(bodies)
    offset = -(lo + hi) / 2
    offset[2] = -lo[2] + (0. if args.auto_ground else .002)
    shaders, skins = {}, {}
    for ob in bodies:
        mesh = ob.data
        ob.name = ob["body"]
        requested = overrides.get(ob, ob["material"]).strip()
        key = next((name for name in materials if name.casefold() == requested.casefold()), None)
        if key is None:
            raise ValueError(f"Unknown material {requested!r} on {ob['body']}")
        ob["material"] = key
        m = materials[key]
        pivot = sum((Vector(v) for v in ob.bound_box), Vector((0, 0, 0))) * .125
        mesh.transform(Matrix.Translation(-pivot))
        ob.location = pivot + Vector(offset)
        if textures[ob]:
            for i, original in enumerate(list(mesh.materials)):
                if original:
                    key = (original, ob["material"])
                    if key not in skins:
                        skins[key] = original.copy()
                        add_glow(skins[key], m.get("emissivity", .9), vis)
                    mesh.materials[i] = skins[key]
        else:
            if ob["material"] not in shaders:
                shaders[ob["material"]] = surface(m, vis)
            mesh.materials.clear()
            mesh.materials.append(shaders[ob["material"]])
        attr = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
        attr.data.foreach_set("value", np.full(len(mesh.vertices), ob["initial_c"] + K, np.float32))
        mesh.update()
        ob.select_set(False)
        print(f"Seated {ob['body']} {ob['material']} {ob['initial_c']:g} C, scale {scale:g}")
    bpy.context.view_layer.update()
    by_name = {ob["body"]: ob for ob in bodies}
    for ob, parent in mounts.items():
        ob.parent = by_name[parent]
        ob.matrix_parent_inverse = ob.parent.matrix_world.inverted()
    bpy.context.view_layer.update()
    box = bounds(bodies)
    ground = None
    g = w["ground"]
    if g["enabled"]:
        radius = max(abs(box[:, :2].ravel())) + g["margin_m"]
        count = min(256, max(32, math.ceil(2000 * radius / args.cell)))
        x = np.linspace(-radius, radius, count)
        verts = np.column_stack([v.ravel() for v in np.meshgrid(x, x)] + [np.zeros(count**2)])
        i = np.arange(count**2).reshape(count, count)[:-1, :-1]
        faces = np.stack((i, i + 1, i + count + 1, i + count), -1).reshape(-1, 4)
        ground = mesh_object("Ground", verts.tolist(), faces.tolist())
        ground.data.materials.append(surface(materials[g["material"]], vis, radius * .95))
        ground["initial_c"], ground.hide_select = w["ambient_c"], True
        ground.hide_render = ground.hide_viewport = photo
        ground.data.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set("value", np.full(len(verts), w["ambient_c"] + K, np.float32))
    bpy.context.view_layer.objects.active = None
    return bodies, box, ground


def inputs(args, world):
    for flag, kind in FLAGS.items():
        key, vector, first, second = KINDS[kind]
        for row in world.get(key, []):
            if row.get("enabled", True):
                values = list(row["position"]) + list(row.get(vector, ()))
                if "radius_m" in row:
                    values.append(row["radius_m"])
                values.append(row.get(first, "Probe" if kind == "probe" else 0.))
                if second and row.get(second) is not None:
                    values.append(row[second])
                yield kind, values
        for raw in getattr(args, flag.replace("-", "_")):
            yield kind, [v.strip() for v in raw.split(",")]


def indicator(kind, values, ambient, index):
    vals = list(values)
    if kind == "probe":
        name = str(vals.pop() or f"P{index}") if len(vals) == 4 else f"P{index}"
    if kind in ("jet", "heat") and str(vals[-1]).lower() in ("ambient", "none", ""):
        vals.pop()
    x = list(map(finite, vals))
    pos, rest = x[:3], x[3:]
    opts = {}
    rot = Vector((0, 0, 1))
    if kind in ("heat", "porous"):
        size = rest[:3]
        if kind == "heat":
            watts, *target = rest[3:]
            if len(target) > 1:
                raise ValueError("Expected watts[,target_c]")
            opts = dict(watts=watts, target=bool(target), target_c=target[0] if target else ambient)
        else:
            darcy, forch = rest[3:]
            opts = dict(darcy=darcy, forchheimer=forch)
    elif kind in ("jet", "outlet"):
        dx, dy, dz, r, value, *temp = rest
        rot = Vector((dx, dy, dz))
        if not rot.length or len(temp) > (kind == "jet"):
            raise ValueError(f"Invalid {kind} direction or parameters")
        size = [r] * 3
        opts = (dict(speed_ms=value, ambient=not temp, temperature_c=temp[0] if temp else ambient)
                if kind == "jet" else dict(dp_pa=value))
    elif kind == "species":
        r, rate, *diff = rest
        if len(diff) > 1:
            raise ValueError("Expected rate[,diffusivity]")
        size, opts = [r] * 3, dict(rate=rate, diffusivity=diff[0] if diff else .0001)
    else:
        size, opts = [.035] * 3, dict(label=name)
    if len(pos) != 3 or len(size) != 3 or min(size) <= 0 or any(opts.get(k, 0.) < 0 for k in ("speed_ms", "darcy", "forchheimer", "rate", "diffusivity")):
        raise ValueError(f"Invalid {kind} dimensions or rate")
    if kind in ("jet", "outlet"):
        rings = [(1., 0.), (1.22, -1.6), (1.36, -1.6), (1.14, 0.)] if kind == "jet" else [(1., -.2), (1., .2)]
        verts = [(r * math.cos(a), r * math.sin(a), z) for r, z in rings for a in np.arange(24) * math.pi / 12]
        faces = [(j * 24 + i, j * 24 + (i + 1) % 24, ((j + 1) * 24 + (i + 1) % 24) % len(verts),
                  ((j + 1) * 24 + i) % len(verts)) for j in range(4 if kind == "jet" else 1) for i in range(24)]
        ob = mesh_object(kind.title(), verts, faces)
        mat, tree = material(kind.title())
        color = (.55, .58, .62, 1.) if kind == "jet" else (.18, .67, .92, 1.)
        shader = node(tree, "BsdfPrincipled", Base_Color=color, Metallic=.85, Roughness=.28)
        node(tree, "OutputMaterial", Surface=shader.outputs[0])
        ob.data.materials.append(mat)
    elif kind == "probe":
        mesh = bpy.data.meshes.new("Probe")
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.)
        bm.to_mesh(mesh)
        bm.free()
        ob = link(name, mesh)
        ob.show_name = True
        mat, tree = material("Probe")
        node(tree, "OutputMaterial", Surface=node(tree, "Emission", (1., .85, .08, 1.), 2.).outputs[0])
        mesh.materials.append(mat)
    else:
        ob = link(kind.title(), None)
        ob.empty_display_type = "CUBE" if kind in ("heat", "porous") else "SPHERE"
        ob.empty_display_size = 1.
        ob.show_in_front = True
    ob.location, ob.scale = pos, size
    ob.rotation_euler = rot.to_track_quat("Z", "Y").to_euler()
    ob["kind"], ob["enabled"] = kind, True
    for k, v in opts.items():
        ob[k] = v
        if k in ("rate", "diffusivity", "speed_ms", "darcy", "forchheimer"):
            ob.id_properties_ui(k).update(min=0.)
    return ob


def read_source(ob):
    kind = ob["kind"]
    _, _, key, optional = KINDS[kind]
    value = ob.get(optional) if optional else None
    if ob.get("ambient") or (kind == "heat" and not ob["target"]):
        value = None
    pos, quat, size = ob.matrix_world.decompose()
    return Source(kind, np.array(pos), np.array(quat.to_matrix()), np.maximum(abs(np.array(size)), .0001), ob[key], value)
