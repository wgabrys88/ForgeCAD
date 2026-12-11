"""Blender 5.3 viewer. One mesh object per build entry. Does not write JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forgecad.model import default_part_path, load_build  # noqa: E402
from forgecad.shapes.box import FACES, SIGNS  # noqa: E402


def main(argv: list[str]) -> None:
    args = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser(prog="show_build")
    parser.add_argument("build")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--expect-count", type=int)
    parser.add_argument("--part", default=None)
    parser.add_argument("--color-by", default=None, help="numeric state field, e.g. temperature_max_c")
    parser.add_argument("--render", default=None, help="write a PNG and exit")
    parsed = parser.parse_args(args)
    path = Path(parsed.build)
    part_path = Path(parsed.part) if parsed.part else default_part_path()
    try:
        build = load_build(path, default_part=part_path)
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    clear_objects()
    build_scene(build)
    if parsed.color_by:
        _color_by(build, parsed.color_by)
    if parsed.render:
        _render(build, parsed.render)
        return
    if not parsed.check:
        if parsed.color_by:
            bpy.app.timers.register(_viewport_object_colors, first_interval=0.5)
        return
    count = len(build.boxes)
    objects = list(bpy.data.objects)
    required = count if parsed.expect_count is None else parsed.expect_count
    if len(objects) != required or count != required:
        _fail(f"expected {required} objects, scene has {len(objects)}, build has {count}")
    by_name = {entry.name: entry for entry in build.boxes}
    for obj in objects:
        entry = by_name.get(obj.name)
        if entry is None:
            _fail(f"scene object {obj.name!r} is not a build entry")
        centre = entry.centre
        dx = obj.location.x * 1000.0 - centre[0]
        dy = obj.location.y * 1000.0 - centre[1]
        dz = obj.location.z * 1000.0 - centre[2]
        if abs(dx) > 0.01 or abs(dy) > 0.01 or abs(dz) > 0.01:
            _fail(
                f"{entry.name} centre is off by "
                f"{dx:.4f} {dy:.4f} {dz:.4f} mm"
            )
    print(f"OK {count} objects, centres within 0.01 mm")


def clear_objects() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def build_scene(build) -> None:
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "MILLIMETERS"
    materials: dict[str, bpy.types.Material] = {}
    for entry in build.boxes:
        mesh = bpy.data.meshes.new(entry.name)
        hx, hy, hz = entry.dx / 2000.0, entry.dy / 2000.0, entry.dz / 2000.0
        verts = [(sx * hx, sy * hy, sz * hz) for sx, sy, sz in SIGNS]
        mesh.from_pydata(verts, [], [list(face) for face in FACES])
        mesh.validate()
        mesh.update()
        obj = bpy.data.objects.new(entry.name, mesh)
        centre = entry.centre
        obj.location = (centre[0] / 1000.0, centre[1] / 1000.0, centre[2] / 1000.0)
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = entry.rotation
        obj.data.materials.append(_material(build, entry, materials))
        scene.collection.objects.link(obj)


def _color_by(build, field: str) -> None:
    values = {e.name: e.state[field] for e in build.boxes if isinstance(e.state.get(field), (int, float))}
    lo, hi = min(values.values()), max(values.values())
    print(f"colour by {field}: blue {lo:.1f} -> red {hi:.1f} (grey = no value)")
    for obj in bpy.data.objects:
        if obj.name not in values:
            obj.color = (0.6, 0.6, 0.6, 0.25)
            continue
        t = (values[obj.name] - lo) / (hi - lo) if hi > lo else 1.0
        obj.color = _ramp(t)
        obj[field] = values[obj.name]


def _ramp(t: float) -> tuple[float, float, float, float]:
    stops = [(0.0, (0.05, 0.1, 0.9)), (0.33, (0.0, 0.8, 0.9)), (0.66, (1.0, 0.85, 0.0)), (1.0, (0.9, 0.05, 0.0))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            s = (t - t0) / (t1 - t0)
            return (*[a + (b - a) * s for a, b in zip(c0, c1)], 1.0)
    return (*stops[-1][1], 1.0)


def _viewport_object_colors():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                shading = area.spaces.active.shading
                shading.type = "SOLID"
                shading.color_type = "OBJECT"
                area.spaces.active.clip_end = 100.0
    return None


def _render(build, png: str) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "OBJECT"
    scene.display.shading.light = "STUDIO"
    scene.render.resolution_x = 1400
    scene.render.resolution_y = 1000
    xs = [c for e in build.boxes for c in (e.x, e.x + e.dx)]
    ys = [c for e in build.boxes for c in (e.y, e.y + e.dy)]
    zs = [c for e in build.boxes for c in (e.z, e.z + e.dz)]
    centre = ((min(xs) + max(xs)) / 2000, (min(ys) + max(ys)) / 2000, (min(zs) + max(zs)) / 2000)
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) / 1000
    target = bpy.data.objects.new("target", None)
    target.location = centre
    scene.collection.objects.link(target)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.location = (centre[0] - 1.3 * span, centre[1] - 1.0 * span, centre[2] + 1.3 * span)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.filepath = str(Path(png).resolve())
    bpy.ops.render.render(write_still=True)
    print(f"rendered {png}")


def _material(build, entry, cache):
    key = entry.group or entry.name
    if key in cache:
        return cache[key]
    group = build.groups.get(entry.group)
    color = entry.color or (group.color if group else "#e9b48a")
    rgb = _hex_rgb(color)
    mat = bpy.data.materials.new(key)
    mat.diffuse_color = (*rgb, 1.0)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    cache[key] = mat
    return mat


def _hex_rgb(text: str) -> tuple[float, float, float]:
    value = text.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _fail(message: str) -> None:
    print(message)
    sys.exit(1)


if __name__ == "__main__":
    main(sys.argv)
