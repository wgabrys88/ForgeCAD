"""ForgeCAD live co-simulation for Blender 5.3 (UI). Run:
    blender --python scripts/forgecad_live.py -- examples/forge_v2.json --start
One shared clock: each step the current poses (entries and coke lumps) go to the GPU engine
(forgecad.engine, worker thread), which voxelises them and advances air, coke drag, heat, fire and air
markers by one frame of sim time; only then Blender steps one frame of Bullet. Live info is in the 3D
View sidebar (N) > Item > ForgeCAD live. Options after the JSON path: --start, --view x y z qw qx qy qz dist, --tracers N."""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".warp"))

from forgecad import config  # noqa: E402
from forgecad.engine import Engine  # noqa: E402
from show_build import build_scene, clear_objects  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else ["examples/forge_v2.json"]
BUILD = str((Path.cwd() / ARGS[0]).resolve())
START = "--start" in ARGS
VIEW = [float(v) for v in ARGS[ARGS.index("--view") + 1 : ARGS.index("--view") + 9]] if "--view" in ARGS else config.LIVE_VIEW
TRACERS = int(ARGS[ARGS.index("--tracers") + 1]) if "--tracers" in ARGS else config.LIVE_TRACERS
STATE = {"stop": False, "status": "idle"}


def heat(t):
    s = max(0.0, min(1.0, (t - 20.0) / 1280.0))
    stops = [(0.0, (0.12, 0.12, 0.14)), (0.3, (0.55, 0.05, 0.02)), (0.55, (1.0, 0.3, 0.0)), (0.8, (1.0, 0.85, 0.1)), (1.0, (1.0, 1.0, 0.9))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if s <= b:
            k = (s - a) / (b - a)
            return (*[x + (y - x) * k for x, y in zip(ca, cb)], 1.0)
    return (1.0, 1.0, 0.9, 1.0)


def air(t):
    s = max(0.0, min(1.0, (t - 20.0) / 800.0))
    return (0.2 + 0.8 * s, 0.9 - 0.6 * s, 1.0 - 0.9 * s, 1.0)


class Live:
    def __init__(self):
        self.engine = Engine(BUILD, TRACERS)
        b = self.engine.build
        clear_objects()
        build_scene(b)
        scene = bpy.context.scene
        bed = next(e for e in b.boxes if e.part.shape == "granular_bed")
        bpy.data.objects.remove(bpy.data.objects[bed.name], do_unlink=True)
        self.entries = [e for e in b.boxes if e is not bed]
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.05))
        ground = bpy.context.active_object
        ground.name = "ground"
        ground.scale = (20.0, 20.0, 0.1)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ground.hide_set(True)
        rng = random.Random(7)
        r = bed.part.material.extra["particle_diameter_mm"] / 2000
        self.lumps = []
        for i in range(config.LIVE_LUMPS):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r)
            obj = bpy.context.active_object
            obj.name = f"lump_{i:03d}"
            s = [rng.uniform(0.7, 1.3) for _ in range(3)]
            for v in obj.data.vertices:
                v.co = (v.co.x * s[0], v.co.y * s[1], v.co.z * s[2])
            obj.location = ((bed.x + bed.dx / 2) / 1000 + rng.uniform(-0.07, 0.07), (bed.y + bed.dy / 2) / 1000 + rng.uniform(-0.04, 0.04), 0.26 + i * 0.0015)
            obj.color = heat(20.0)
            self.lumps.append(obj)
        for obj, kind in [(ground, "PASSIVE")] + [(bpy.data.objects[e.name], "PASSIVE") for e in self.entries] + [(o, "ACTIVE") for o in self.lumps]:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.rigidbody.object_add(type=kind)
            obj.rigid_body.collision_shape = "CONVEX_HULL" if kind == "ACTIVE" else "BOX"
            obj.rigid_body.friction = 0.7
            obj.rigid_body.restitution = 0.0
            obj.rigid_body.use_deactivation = False
            if kind == "PASSIVE":
                obj.rigid_body.kinematic = True
            else:
                obj.rigid_body.mass = 0.008
        bpy.ops.object.select_all(action="DESELECT")
        world = scene.rigidbody_world
        world.substeps_per_frame = 10
        world.solver_iterations = 20
        scene.frame_start, scene.frame_end = 1, 1_000_000
        world.point_cache.frame_end = 1_000_000
        scene.render.fps = config.LIVE_FPS
        scene.frame_set(1)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.005)
        dot = bpy.context.active_object
        self.tracers = [dot] + [bpy.data.objects.new(f"air_{i:03d}", dot.data) for i in range(1, TRACERS)]
        dot.name = "air_000"
        for t in self.tracers[1:]:
            scene.collection.objects.link(t)
        for t in self.tracers:
            t.hide_set(True)
        self.thread = None
        self.result = None
        self.wall = 0.0
        self.set_label(f"ForgeCAD live: press Start | GPU {self.engine.device.name}")
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    sp = area.spaces.active
                    sp.shading.type = "SOLID"
                    sp.shading.color_type = "OBJECT"
                    sp.region_3d.view_perspective = "PERSP"
                    sp.region_3d.view_location = VIEW[:3]
                    sp.region_3d.view_rotation = VIEW[3:7]
                    sp.region_3d.view_distance = VIEW[7]

    def set_label(self, text):
        STATE["status"] = text

    def geometry(self):
        """Entry poses: min corner (mm) of the unrotated box and rotation w x y z (w >= 0); lump centres (mm)."""
        pos = {}
        for e in self.entries:
            m = bpy.data.objects[e.name].matrix_world
            t, q = m.translation, m.to_quaternion()
            if q.w < 0:
                q.negate()
            pos[e.name] = (t.x * 1000 - e.dx / 2, t.y * 1000 - e.dy / 2, t.z * 1000 - e.dz / 2, *q)
        return pos, [tuple(v * 1000 for v in o.matrix_world.translation) for o in self.lumps]

    def update(self):
        """Lockstep: when the GPU has reached the next frame's sim time, show it and step Bullet one frame, then hand the new poses over."""
        if self.thread and self.thread.is_alive():
            return
        if self.thread:
            self.apply(self.result)
            bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        pos, lumps = self.geometry()
        self.thread = threading.Thread(target=self.work, args=(pos, lumps), daemon=True)
        self.thread.start()

    def work(self, pos, lumps):
        t0 = time.time()
        self.engine.set_geometry(pos, lumps)
        self.engine.advance(1.0 / config.LIVE_FPS)
        self.result = self.engine.result()
        self.wall = time.time() - t0

    def apply(self, res):
        for name, t in res["entries"].items():
            if name in bpy.data.objects:
                bpy.data.objects[name].color = heat(t)
        for o, t in zip(self.lumps, res["lumps"]):
            o.color = heat(t)
        pts = res["markers"]
        for i, t in enumerate(self.tracers):
            if i < len(pts):
                x, y, z, c = pts[i]
                t.location = (x / 1000, y / 1000, z / 1000)
                t.color = air(c)
                if t.hide_get():
                    t.hide_set(False)
            elif not t.hide_get():
                t.hide_set(True)
        c = res["cells"]
        frame = bpy.context.scene.frame_current
        self.set_label(f"sim t = {res['sim_s']:.3f} s | frame {frame} = {frame / config.LIVE_FPS:.3f} s Bullet | wall {self.wall:.2f} s per frame "
                       f"({self.wall * config.LIVE_FPS:.0f}x slower than real time) | pipe air {abs(res['pipe_kg_h']):.1f} kg/h | air into coke {res['mdot_kg_h']:.2f} kg/h | fire {res['q_w'] / 1000:.2f} kW | "
                       f"max T {res['t_max_c']:.0f} C | markers {len(pts)} | cells air {c['air']} coke {c['coke']} solid {c['solid']} inlet {c['inlet']} | "
                       f"GPU {self.engine.device.name}, {res['steps']} LBM steps")
        if frame % 12 == 0:
            print("STEP", STATE["status"], flush=True)


LIVE = Live()


class FORGECAD_OT_live(bpy.types.Operator):
    bl_idname = "forgecad.live_start"
    bl_label = "Start"
    _timer = None

    def invoke(self, context, event):
        STATE["stop"] = False
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(config.LIVE_TIMER_S, window=context.window)
        LIVE.set_label("running: GPU compiling kernels, first frame soon")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" or STATE["stop"]:
            context.window_manager.event_timer_remove(self._timer)
            LIVE.set_label("stopped | " + STATE["status"])
            return {"CANCELLED"}
        if event.type == "TIMER":
            LIVE.update()
        return {"PASS_THROUGH"}


class FORGECAD_OT_stop(bpy.types.Operator):
    bl_idname = "forgecad.live_stop"
    bl_label = "Stop"

    def execute(self, context):
        STATE["stop"] = True
        return {"FINISHED"}


class FORGECAD_OT_save(bpy.types.Operator):
    """Write every entry's Blender pose back to the build JSON (moved coordinates to 0.1 mm, rotation to 7 decimals)"""
    bl_idname = "forgecad.save_json"
    bl_label = "Save to JSON"

    def execute(self, context):
        path, pos = Path(BUILD), LIVE.geometry()[0]
        data = json.loads(path.read_text(encoding="utf-8"))
        for raw in data["boxes"]:
            if raw["name"] in pos:
                p = pos[raw["name"]]
                for k, v in zip("xyz", p):
                    if abs(v - raw[k]) >= 0.05:
                        raw[k] = int(r) if (r := round(v, 1)).is_integer() else r
                q = [round(c, 7) + 0.0 for c in p[3:]]
                if q == [1.0, 0.0, 0.0, 0.0]:
                    raw.pop("rotation", None)
                else:
                    raw["rotation"] = [int(c) if c.is_integer() else c for c in q]
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        LIVE.set_label(f"saved {path.name}")
        return {"FINISHED"}


class FORGECAD_PT_live(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Item"
    bl_label = "ForgeCAD live"

    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        self.layout.operator("forgecad.save_json", icon="FILE_TICK")
        for line in STATE["status"].split(" | "):
            self.layout.label(text=line)


for cls in (FORGECAD_OT_live, FORGECAD_OT_stop, FORGECAD_OT_save, FORGECAD_PT_live):
    bpy.utils.register_class(cls)


def _start():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    area.spaces.active.show_region_ui = True
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.forgecad.live_start("INVOKE_DEFAULT")


if START:
    bpy.app.timers.register(_start, first_interval=3.0)
