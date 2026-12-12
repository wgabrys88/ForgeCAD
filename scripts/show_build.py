"""Blender 5.3 scene from a build: one mesh object per entry, coloured by group. No bpy writes to JSON."""

from __future__ import annotations

import bpy
from forgecad import config

# Local corner order matches fixtures/techdraw3d.py, before the centre offset.
SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (1, 2, 6, 5),
    (0, 3, 7, 4),
)


def clear_objects() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def build_scene(build) -> None:
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    cache = {}
    for entry in build.boxes:
        mesh = bpy.data.meshes.new(entry.name)
        h = (entry.dx / 2000.0, entry.dy / 2000.0, entry.dz / 2000.0)
        mesh.from_pydata([(sx * h[0], sy * h[1], sz * h[2]) for sx, sy, sz in SIGNS], [], [list(face) for face in FACES])
        mesh.update()
        obj = bpy.data.objects.new(entry.name, mesh)
        obj.location = tuple(c / 1000.0 for c in entry.centre)
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = entry.rotation
        key = entry.group or entry.name
        if key not in cache:
            group = build.groups.get(entry.group)
            hexc = (entry.color or (group.color if group else config.DEFAULT_COLOR)).lstrip("#")
            rgb = tuple(int(hexc[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
            cache[key] = bpy.data.materials.new(key)
            cache[key].diffuse_color = (*rgb, 1.0)
        obj.data.materials.append(cache[key])
        obj.color = cache[key].diffuse_color
        scene.collection.objects.link(obj)
