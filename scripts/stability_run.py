"""Blender 5.3 Bullet runner. Writes only a poses JSON; never writes the build."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from forgecad.checks import contact_pairs, entry_mass_kg  # noqa: E402
from forgecad.model import default_part_path, load_build  # noqa: E402
from show_build import build_scene, clear_objects  # noqa: E402

FPS = 60
SECONDS = 2


def main(argv):
    build_path, poses_path = argv[argv.index("--") + 1 :]
    build = load_build(build_path, default_part=default_part_path())
    clear_objects()
    build_scene(build)
    scene = bpy.context.scene
    movable = {e.name for e in build.boxes if not e.props.get("anchored") and e.part.shape != "granular_bed"}
    touching = set()
    for pair in contact_pairs(build):
        a, b = tuple(pair)
        if a in movable:
            touching.add(b)
        if b in movable:
            touching.add(a)
    passive = {e.name for e in build.boxes if e.props.get("anchored") and e.name in touching}
    omitted = [e.name for e in build.boxes if e.name not in movable and e.name not in passive]
    for name in omitted:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.05))
    ground = bpy.context.active_object
    ground.name = "ground"
    ground.scale = (20.0, 20.0, 0.1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    by_name = {e.name: e for e in build.boxes}
    bodies = [(ground, "PASSIVE", 0.5, 1.0)]
    for name in movable | passive:
        entry = by_name[name]
        mu = entry.part.material.extra.get("friction", 0.5)
        bodies.append((bpy.data.objects[name], "ACTIVE" if name in movable else "PASSIVE", mu, entry_mass_kg(entry)))
    for obj, kind, mu, mass in bodies:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.rigidbody.object_add(type=kind)
        rb = obj.rigid_body
        rb.collision_shape = "CYLINDER" if by_name.get(obj.name) and by_name[obj.name].part.shape == "tube" else "BOX"
        rb.use_margin = True
        rb.collision_margin = 0.0
        rb.mass = mass
        rb.friction = math.sqrt(mu)
        rb.restitution = 0.0
        rb.use_deactivation = False
        rb.use_start_deactivated = False
    world = scene.rigidbody_world
    world.substeps_per_frame = 20
    world.solver_iterations = 20
    world.time_scale = 1.0
    scene.render.fps = FPS
    frames = FPS * SECONDS
    scene.frame_start = 1
    scene.frame_end = frames + 1
    world.point_cache.frame_start = 1
    world.point_cache.frame_end = frames + 1
    scene.frame_set(1)
    start = {name: bpy.data.objects[name].matrix_world.copy() for name in movable | passive}
    worst = {name: [0.0, 0.0] for name in start}
    for frame in range(2, frames + 2):
        scene.frame_set(frame)
        for name, m0 in start.items():
            m = bpy.data.objects[name].matrix_world
            d = (m.translation - m0.translation).length * 1000.0
            a = math.degrees(m0.to_quaternion().rotation_difference(m.to_quaternion()).angle)
            worst[name][0] = max(worst[name][0], d)
            worst[name][1] = max(worst[name][1], a)
    data = {
        "seconds": SECONDS,
        "bodies": {n: {"max_translation_mm": w[0], "max_rotation_deg": w[1], "active": n in movable} for n, w in worst.items()},
        "omitted": omitted,
    }
    Path(poses_path).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"OK poses {len(worst)} bodies")


main(sys.argv)
