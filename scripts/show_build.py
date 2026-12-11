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
    parsed = parser.parse_args(args)
    path = Path(parsed.build)
    part_path = Path(parsed.part) if parsed.part else default_part_path()
    try:
        build = load_build(path, default_part=part_path)
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    _clear_objects()
    _build_scene(build)
    if not parsed.check:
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


def _clear_objects() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _build_scene(build) -> None:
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
