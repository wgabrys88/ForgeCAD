"""ForgeCAD live wind for Blender 5.3 (UI). Run:
    blender --python scripts/forgecad_live.py -- examples/forge_v2.json --start
One shared clock: each step Blender hands the part poses to the GPU engine (forgecad.engine, worker thread),
which advances the wind by one frame of sim time, within one lattice step; only then Blender steps one frame. Live info is in
the 3D View sidebar (N) > Item > ForgeCAD live. Options after the JSON path: --start, --cell MM,
--view x y z qw qx qy qz dist, --tracers N."""

from __future__ import annotations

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
from forgecad.engine import Wind  # noqa: E402
from show_build import build_scene, clear_objects  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else ["examples/forge_v2.json"]
BUILD = str((Path.cwd() / ARGS[0]).resolve())
START = "--start" in ARGS
CELL = float(ARGS[ARGS.index("--cell") + 1]) if "--cell" in ARGS else config.WIND_CELL_MM
VIEW = [float(v) for v in ARGS[ARGS.index("--view") + 1 : ARGS.index("--view") + 9]] if "--view" in ARGS else config.LIVE_VIEW
TRACERS = int(ARGS[ARGS.index("--tracers") + 1]) if "--tracers" in ARGS else config.LIVE_TRACERS
STATE = {"stop": False, "status": "idle"}


def air(s):
    s = max(0.0, min(1.0, s / 1.5))
    return (s, 0.4 + 0.5 * (1 - abs(2 * s - 1)), 1.0 - s, 1.0)


class Live:
    def __init__(self):
        self.wind = Wind(BUILD, CELL, TRACERS)
        clear_objects()
        build_scene(self.wind.build)
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 1_000_000
        scene.render.fps = config.LIVE_FPS
        scene.frame_set(1)
        self.carry = 0.0
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.006)
        dot = bpy.context.active_object
        self.tracers = [dot] + [bpy.data.objects.new(f"air_{i:03d}", dot.data) for i in range(1, TRACERS)]
        dot.name = "air_000"
        for t in self.tracers[1:]:
            scene.collection.objects.link(t)
        for t in self.tracers:
            t.hide_set(True)
        self.thread, self.result, self.wall, self.t0 = None, None, 0.0, None
        log_dir = ROOT / "out"
        log_dir.mkdir(exist_ok=True)
        self.log = (log_dir / "live.log").open("w", encoding="utf-8")
        self.set_label(f"ForgeCAD wind: press Start | GPU {self.wind.device.name}")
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
        """Entry poses: min corner (mm) of the unrotated box and rotation w x y z (w >= 0)."""
        pos = {}
        for e in self.wind.build.boxes:
            m = bpy.data.objects[e.name].matrix_world
            t, q = m.translation, m.to_quaternion()
            if q.w < 0:
                q.negate()
            pos[e.name] = (t.x * 1000 - e.dx / 2, t.y * 1000 - e.dy / 2, t.z * 1000 - e.dz / 2, *q)
        return pos

    def update(self):
        """Lockstep: show the frame the GPU finished, step Blender one frame, hand over the new poses."""
        if self.thread and self.thread.is_alive():
            return
        if self.t0 is None:
            self.t0 = time.time()
        if self.thread:
            self.apply(self.result)
            bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        if self.wind.steps >= self.wind.total:
            STATE["stop"] = True
            print("RESULT", STATE["status"], flush=True)
            return
        self.carry += 1.0 / config.LIVE_FPS
        n = int(self.carry / self.wind.dt)
        self.carry -= n * self.wind.dt
        self.thread = threading.Thread(target=self.work, args=(self.geometry(), n), daemon=True)
        self.thread.start()

    def work(self, pos, n):
        t0 = time.time()
        self.wind.set_geometry(pos)
        self.wind.advance(min(n, self.wind.total - self.wind.steps))
        self.result = self.wind.markers()
        self.wall = time.time() - t0

    def apply(self, pts):
        for i, t in enumerate(self.tracers):
            if i < len(pts):
                x, y, z, s = pts[i]
                t.location = (x / 1000, y / 1000, z / 1000)
                t.color = air(s)
                if t.hide_get():
                    t.hide_set(False)
            elif not t.hide_get():
                t.hide_set(True)
        w = self.wind
        frame = bpy.context.scene.frame_current
        phase = "averaging" if w.steps > w.spin else "spin-up"
        still = w.dead()
        sim_t = w.steps * w.dt
        blender_t = frame / config.LIVE_FPS
        self.set_label(f"sim t = {sim_t:.3f} s | frame {frame} = {blender_t:.3f} s Blender | wall {self.wall:.2f} s per frame, "
                       f"{time.time() - self.t0:.0f} s total | steps {w.steps} / {w.total} ({phase}) | still air {100 * still:.2f} % | "
                       f"{w.cells} cells of {w.dx_mm:.0f} mm, {w.solid_cells} solid | markers {len(pts)} | GPU {w.device.name}")
        line = (f"STATUS frame={frame} steps={w.steps} total={w.total} sim_t={sim_t:.10f} "
                f"blender_t={blender_t:.10f} gap={blender_t - sim_t:.10e} still={still:.10f} "
                f"solid={w.solid_cells} cells={w.cells}")
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()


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


class FORGECAD_PT_live(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Item"
    bl_label = "ForgeCAD live"

    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        for line in STATE["status"].split(" | "):
            self.layout.label(text=line)


for cls in (FORGECAD_OT_live, FORGECAD_OT_stop, FORGECAD_PT_live):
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
