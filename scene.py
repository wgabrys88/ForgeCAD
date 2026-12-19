import argparse
import json
import math
import mmap
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from physics import K, Source
from view import add_glow, attach_fea, link, mesh_object, surface

ROOT = Path(__file__).resolve().parent
HERE = ROOT
KINDS = {
    "heat": ("heat_sources", "half_size", "watts", "target_c"),
    "porous": ("porous_zones", "half_size", "darcy", "forchheimer"),
    "jet": ("jets", "direction", "speed_ms", "temperature_c"),
    "outlet": ("outlets", "direction", "dp_pa", None),
    "species": ("species_sources", "", "rate", "diffusivity"),
}
FLAGS = {"heat-source": "heat", **{k: k for k in KINDS if k != "heat"}}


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
    add("--min-wall-cells", choices=range(4), type=int, default=1)
    add("--material")
    add("--wind-smoke-color")
    add("--wind", default=None)
    for key in ("start", "wind-smoke", "wind-streamlines", "panel", "no-refine", "auto-ground", "fea"):
        add("--" + key, action="store_true")
    add("--low-mach", action=argparse.BooleanOptionalAction, default=True)
    add("--fsi", action=argparse.BooleanOptionalAction, default=True)
    for key, default in (("cell", 20.0), ("scale", 1.0), ("temperature", None), ("wind-speed", None),
                         ("wind-smoke-opacity", None), ("view-azimuth", -36.0), ("view-elevation", 64.0),
                         ("view-distance-scale", 1.0), ("orbit", None)):
        add("--" + key, type=finite, default=default)
    add("--stop-at", type=int, default=1_000_000)
    add("--shot", type=path)
    repeat = ["--" + key for key in (*FLAGS, "body-material", "water", "dynamic")]
    for key in repeat:
        add(key, action="append", default=[])
    tokens = iter(argv if argv is not None else sys.argv[sys.argv.index("--") + 1:])
    args = parser.parse_args([f"{s}={next(tokens, '')}" if s in repeat else s for s in tokens])
    if not args.mesh or not args.mesh.is_file() or args.mesh.suffix.lower() != ".obj":
        parser.error(f"Missing OBJ mesh {args.mesh}")
    if not 0 < args.cell < 400 or args.scale <= 0 or args.view_distance_scale <= 0 or args.stop_at < 0:
        parser.error("Require 0 < cell < 400 mm, positive scale and view distance, and stop-at >= 0")
    if args.wind_speed is not None and args.wind_speed < 0:
        parser.error("Wind speed must be nonnegative")
    if args.wind_smoke_opacity is not None and not 0 <= args.wind_smoke_opacity <= 1:
        parser.error("Opacity must be in [0, 1]")
    if args.wind_smoke_color:
        rgb = args.wind_smoke_color
        args.wind_smoke_color = ([x / 255 for x in bytes.fromhex(rgb[1:])] if rgb.startswith("#")
                                 else [finite(v) for v in rgb.split(",")])
        if len(args.wind_smoke_color) != 3 or not all(0 <= v <= 1 for v in args.wind_smoke_color):
            parser.error("Expected R,G,B in [0, 1] or #RRGGBB")
    if args.wind:
        wind = [finite(v) for v in args.wind.split(",")]
        if len(wind) != 3:
            parser.error("Expected --wind vx,vy,vz")
        args.wind = wind
    args.water_boxes = []
    for raw in args.water:
        vals = [finite(v) for v in raw.split(",")]
        if len(vals) != 6 or min(vals[3:]) <= 0:
            parser.error("Expected --water x,y,z,hx,hy,hz")
        args.water_boxes.append(vals)
    return args


def settings(mesh):
    cfg = json.loads((ROOT / "world.json").read_text(encoding="utf-8-sig"))

    def merge(base, update):
        for k, v in update.items():
            if isinstance(v, dict):
                merge(base.setdefault(k, {}), v)
            else:
                base[k] = v

    def merge_file(file):
        if not file.is_file():
            return
        extra = json.loads(file.read_text(encoding="utf-8-sig"))
        materials = {m["name"]: m for m in cfg["materials"]}
        for m in extra.pop("materials", []):
            merge(materials.setdefault(m["name"], {}), m)
        cfg["materials"] = list(materials.values())
        merge(cfg, extra)

    for sidecar in (Path(str(mesh) + ".json"), mesh.with_suffix(".json")):
        if sidecar.is_file():
            merge_file(sidecar)
            break
    return cfg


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
    volume = 0.0
    for i in range(0, len(faces), 100000):
        a, b, c = verts[faces[i:i + 100000]].transpose(1, 0, 2)
        volume += np.einsum("ij,ij->", a, np.cross(b, c), dtype=float)
    return verts, faces, -1.0 if volume < 0 else 1.0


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


def assemble(args, cfg):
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
    with file.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
        names = [m[1].decode("utf-8", "replace").strip() for m in re.finditer(rb"(?m)^o[ \t]+([^\r\n]+)", data)]
        groups = not names and len(re.findall(rb"(?m)^g[ \t]+", data)) > 1
    bpy.ops.wm.obj_import(filepath=str(file), forward_axis="Y", up_axis="Z", use_split_objects=True, use_split_groups=groups)
    bpy.context.view_layer.update()
    bodies = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons)]
    if not bodies:
        raise ValueError(f"No mesh in {file}")
    textures = {ob: any(m and m.node_tree and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes)
                        for m in ob.data.materials) for ob in bodies}
    photo = len(bodies) == 1 and textures[bodies[0]]
    up = cfg.get("up_axis", "Y" if photo or not names else "Z")
    transform = Matrix.Rotation(math.pi / 2, 4, "X") if up == "Y" else Matrix.Identity(4)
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
    if args.scale != 1.0:
        world = Matrix.Scale(args.scale, 4)
        for ob in bodies:
            ob.data.transform(world)
            ob.data.update()
        bpy.context.view_layer.update()
    lo, hi = bounds(bodies)
    offset = -(lo + hi) / 2
    offset[2] = -lo[2] + (0.0 if args.auto_ground else 0.002)
    shaders, skins = {}, {}
    structural = cfg.get("structural", {})
    for ob in bodies:
        mesh = ob.data
        ob.name = ob["body"]
        requested = overrides.get(ob, ob["material"]).strip()
        key = next((name for name in materials if name.casefold() == requested.casefold()), None)
        if key is None:
            raise ValueError(f"Unknown material {requested!r} on {ob['body']}")
        ob["material"] = key
        m = materials[key]
        ob["fluid"] = key.casefold() == "water" or m.get("finish") == "fluid"
        ob["dynamic"] = bool(structural.get(key, {}).get("dynamic", False)) and not ob["fluid"]
        pivot = sum((Vector(v) for v in ob.bound_box), Vector((0, 0, 0))) * 0.125
        mesh.transform(Matrix.Translation(-pivot))
        ob.location = pivot + Vector(offset)
        if textures[ob] and not ob["fluid"]:
            for i, original in enumerate(list(mesh.materials)):
                if original:
                    pair = (original, ob["material"])
                    if pair not in skins:
                        skins[pair] = original.copy()
                        add_glow(skins[pair], m.get("emissivity", 0.9), vis)
                        attach_fea(skins[pair])
                    mesh.materials[i] = skins[pair]
        else:
            if ob["material"] not in shaders:
                shaders[ob["material"]] = surface(m, vis)
            mesh.materials.clear()
            mesh.materials.append(shaders[ob["material"]])
        kelvin = mesh.attributes.get("kelvin") or mesh.attributes.new("kelvin", "FLOAT", "POINT")
        kelvin.data.foreach_set("value", np.full(len(mesh.vertices), ob["initial_c"] + K, np.float32))
        if not ob["fluid"]:
            color = mesh.color_attributes.get("fea") or mesh.color_attributes.new("fea", "FLOAT_COLOR", "POINT")
            color.data.foreach_set("color", np.tile(np.array([0.15, 0.35, 0.9, 1.0], np.float32), len(mesh.vertices)))
        mesh.update()
        ob.select_set(False)
        print(f"Seated {ob['body']} {ob['material']} {ob['initial_c']:g} C, scale {args.scale:g}")
    bpy.context.view_layer.update()
    seated = bounds(bodies)
    span = seated[1] - seated[0]
    print(f"Metric bounds m lo {seated[0]} hi {seated[1]} span {span}", flush=True)
    marked = match_bodies([ob for ob in bodies if not ob["fluid"]], ((name, True) for name in args.dynamic), "dynamic")
    for ob in marked:
        ob["dynamic"] = True
    bpy.context.view_layer.update()
    by_name = {ob["body"]: ob for ob in bodies}
    for ob, parent in mounts.items():
        ob.parent = by_name[parent]
        ob.matrix_parent_inverse = ob.parent.matrix_world.inverted()
    bpy.context.view_layer.update()
    solids = [ob for ob in bodies if not ob["fluid"]]
    fluids = [ob for ob in bodies if ob["fluid"]]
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
        ground.data.materials.append(surface(materials[g["material"]], vis, radius * 0.95))
        ground["initial_c"], ground.hide_select = w["ambient_c"], True
        ground.hide_render = ground.hide_viewport = photo
        ground.data.attributes.new("kelvin", "FLOAT", "POINT").data.foreach_set(
            "value", np.full(len(verts), w["ambient_c"] + K, np.float32))
    bpy.context.view_layer.objects.active = None
    return solids, fluids, box, ground


def inputs(args, world):
    for flag, kind in FLAGS.items():
        key, vector, first, second = KINDS[kind]
        for row in world.get(key, []):
            if row.get("enabled", True):
                values = list(row["position"]) + list(row.get(vector, ()))
                if "radius_m" in row:
                    values.append(row["radius_m"])
                values.append(row.get(first, 0.0))
                if second and row.get(second) is not None:
                    values.append(row[second])
                yield kind, values
        rows = {"heat-source": args.heat_source, "porous": args.porous, "jet": args.jet,
                "outlet": args.outlet, "species": args.species}[flag]
        for raw in rows:
            yield kind, [v.strip() for v in raw.split(",")]


def indicator(kind, values, ambient):
    vals = list(values)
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
    else:
        r, rate, *diff = rest
        if len(diff) > 1:
            raise ValueError("Expected rate[,diffusivity]")
        size, opts = [r] * 3, dict(rate=rate, diffusivity=diff[0] if diff else 0.0001)
    if len(pos) != 3 or len(size) != 3 or min(size) <= 0 or any(opts.get(k, 0.0) < 0 for k in ("speed_ms", "darcy", "forchheimer", "rate", "diffusivity")):
        raise ValueError(f"Invalid {kind} dimensions or rate")
    ob = link(kind.title(), None)
    ob.empty_display_type = "CUBE" if kind in ("heat", "porous") else "SINGLE_ARROW" if kind in ("jet", "outlet") else "SPHERE"
    ob.empty_display_size = 1.0
    ob.show_in_front = True
    ob.location, ob.scale = pos, size
    ob.rotation_euler = rot.to_track_quat("Z", "Y").to_euler()
    ob["kind"], ob["enabled"] = kind, True
    for k, v in opts.items():
        ob[k] = v
    return ob


def read_source(ob):
    kind = ob["kind"]
    _, _, key, optional = KINDS[kind]
    value = ob.get(optional) if optional else None
    if ob.get("ambient") or (kind == "heat" and not ob["target"]):
        value = None
    pos, quat, size = ob.matrix_world.decompose()
    return Source(kind, np.array(pos), np.array(quat.to_matrix()), np.maximum(np.abs(np.array(size)), 0.0001), ob[key], value)
