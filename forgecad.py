import math
import site
import sys
import traceback
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warp_home = HERE / ".warp"
if warp_home.is_dir():
    sys.path.insert(0, str(warp_home))
sys.path.append(site.getusersitepackages())

import bpy
import numpy as np
import warp as wp
from mathutils import Matrix, Quaternion, Vector
from physics import FPS, GRAVITY, Solver
from scene import KINDS, arguments, assemble, evaluated, indicator, inputs, read_source, settings
from view import View

APP = None


def workspace():
    import ctypes
    from ctypes import wintypes
    import os
    screen = bpy.context.window_manager.windows[0].screen
    for area in list(screen.areas):
        if area.type != "VIEW_3D":
            with bpy.context.temp_override(window=bpy.context.window_manager.windows[0], area=area):
                bpy.ops.screen.area_close()
    win = bpy.context.window_manager.windows[0]
    view_area = next(a for a in screen.areas if a.type == "VIEW_3D")
    space = view_area.spaces.active
    with bpy.context.temp_override(window=win, screen=screen, area=view_area):
        space.show_region_toolbar = False
        space.show_region_tool_header = False
    user = ctypes.windll.user32
    work = wintypes.RECT()
    user.SystemParametersInfoW(0x30, 0, ctypes.byref(work), 0)

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def dock(hwnd, param):
        pid, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        user.GetClassNameW(hwnd, name, 64)
        if pid.value != os.getpid() or name.value != "GHOST_WindowClass" or not user.IsWindowVisible(hwnd):
            return True
        x = work.left + (work.right - work.left) // 4
        user.ShowWindow(hwnd, 9)
        user.SetWindowPos(hwnd, 0, x, work.top, work.right - x, work.bottom - work.top, 0x14)
        return False

    user.EnumWindows(dock, 0)


def signature(ob):
    return tuple(v for row in ob.matrix_world for v in row)


def changed(scene, graph):
    if APP and APP.solver and not APP.publishing:
        for update in graph.updates:
            if update.is_updated_geometry or update.is_updated_transform:
                ob = update.id.original
                if ob in APP.watched:
                    APP.dirty.add(APP.watched[ob])


class Application:
    def __init__(self, args):
        self.args = args
        self.cfg = settings(args.mesh)
        w = self.cfg["world"]
        self.phase, self.frame, self.substeps = "Ready", 0, 0
        self.solver = self.last_data = None
        self.law_cache = None
        self.publishing, self.dirty = False, set()
        self.home = None
        self.moved = False
        self.physics_key = None
        self.wind = self.initial_wind()
        self.ambient = w["ambient_c"]
        scene = bpy.context.scene
        scene.render.fps, scene.render.fps_base = FPS, 1.0
        scene.frame_start, scene.frame_end = 1, max(1, min(1_000_000, args.stop_at))
        scene.frame_set(1)
        scene.unit_settings.system = "METRIC"
        self.solids, self.fluids, box, ground = assemble(args, self.cfg)
        self.view = View(args, self.cfg, self.solids, box, ground)
        self.objects = [indicator(kind, values, self.ambient) for kind, values in inputs(args, w)]
        self.water_boxes = [(np.array([x - hx, y - hy, z - hz], float), np.array([x + hx, y + hy, z + hz], float))
                            for x, y, z, hx, hy, hz in args.water_boxes]
        self.water_requested = bool(self.water_boxes or self.fluids)
        self.any_dynamic = any(ob.get("dynamic") for ob in self.solids)
        self.bind()

    def initial_wind(self):
        w = self.cfg["world"]["wind"]
        ang = math.radians(w["angle"])
        wind = w["speed"] * np.array([math.cos(ang), math.sin(ang), 0.0])
        if self.args.wind is not None:
            wind = np.array(self.args.wind, float)
            if self.args.wind_speed is not None:
                nrm = np.linalg.norm(wind)
                wind = wind / nrm * self.args.wind_speed if nrm else np.zeros(3)
        elif self.args.wind_speed is not None:
            wind = np.array([self.args.wind_speed, 0.0, 0.0])
        return wind

    def bind(self):
        ui = self.ui = bpy.context.scene.forgecad
        ui.smoke, ui.lines = self.args.wind_smoke, self.args.wind_streamlines
        ui.lowmach, ui.fea = self.args.low_mach, self.args.fea
        ui.water = self.water_requested
        ui.fsi = self.args.fsi and self.any_dynamic
        ui.vx, ui.vy, ui.vz = (float(v) for v in self.wind)
        ui.rgb = self.args.wind_smoke_color or self.view.vis["wind_smoke_color"]
        ui.opacity = self.view.vis["wind_smoke_opacity"] if self.args.wind_smoke_opacity is None else self.args.wind_smoke_opacity

    def gather(self):
        bpy.context.view_layer.update()
        self.objects = [ob for ob in bpy.context.scene.objects if ob.get("kind") in KINDS]
        tools = []
        for ob in self.objects:
            if not ob["enabled"]:
                continue
            if ob["kind"] in ("jet", "outlet", "species") and (ob.scale.x != ob.scale.y or ob.scale.x != ob.scale.z):
                ob.scale = (abs(ob.scale.x),) * 3
            tools.append(ob)
        bpy.context.view_layer.update()
        self.wind = np.array([self.ui.vx, self.ui.vy, self.ui.vz], np.float64)
        self.sources = [read_source(ob) for ob in tools]
        self.physics_key = (tuple(np.round(self.wind, 5)), *((signature(ob), tuple(ob.items())) for ob in tools))

    def start(self):
        if self.home is None:
            self.home = [ob.matrix_world.copy() for ob in self.view.bodies]
        self.gather()
        span = np.array(self.view.bounds, float)
        for lo, hi in self.water_boxes:
            span[0] = np.minimum(span[0], lo)
            span[1] = np.maximum(span[1], hi)
        dynamic = np.array([int(bool(ob.get("dynamic"))) for ob in self.view.bodies], np.int32)
        self.watched = {key: k for k, ob in enumerate(self.view.bodies) for key in (ob, ob.data)}
        self.transforms = [signature(ob) for ob in self.view.bodies]
        self.solver = Solver(self.args, self.cfg, self.view.bodies, span,
                             {i: evaluated(ob) for i, ob in enumerate(self.view.bodies)},
                             self.wind, self.sources, self.ui.lowmach, self.water_requested and self.ui.water,
                             self.ui.fsi, self.ui.fea, self.water_boxes, [evaluated(ob) for ob in self.fluids], dynamic)
        wp.load_module(module=sys.modules["view"], device=self.solver.device)
        self.grid = self.solver.grid
        self.last = min(1_000_000, self.args.stop_at)
        self.phase = "Running"
        self.view.running_orbit = bool(self.view.orbit)
        self.clock = self.view.last = perf_counter()

    def reset(self):
        if self.home:
            for ob, mat in zip(self.view.bodies, self.home):
                ob.matrix_world = mat.copy()
            bpy.context.view_layer.update()
        if self.view.volume:
            self.view.volume.close()
            self.view.volume = None
        self.view.fog_at = self.view.line_at = 0.0
        self.view.revision = -1
        self.view.samples = []
        self.phase = "Ready"
        self.frame = self.substeps = 0
        self.solver = self.last_data = None
        self.dirty.clear()
        self.physics_key = None
        self.moved = False
        bpy.context.scene.frame_set(1)

    def sync(self):
        if not self.solver:
            return
        ui = self.ui
        self.solver.set_flags(ui.lowmach, ui.water, ui.fsi, ui.fea)
        wind = np.array([ui.vx, ui.vy, ui.vz], np.float64)
        self.objects = [ob for ob in bpy.context.scene.objects if ob.get("kind") in KINDS]
        tools = [ob for ob in self.objects if ob["enabled"]]
        key = (tuple(np.round(wind, 5)), *((signature(ob), tuple(ob.items())) for ob in tools))
        if key != self.physics_key:
            self.physics_key = key
            self.wind = wind
            self.sources = [read_source(ob) for ob in tools]
            self.solver.configure(self.wind, self.sources)
            if self.view.volume:
                self.view.volume.src.zero_()
                self.view.volume.last = 0

    def apply_motion(self, motion):
        vel, omega, com = motion
        moved = False
        for k, ob in enumerate(self.solver.bodies):
            if not self.solver.dynamic[k]:
                continue
            disp = vel[k] / FPS
            ang = omega[k] / FPS
            angle = float(np.linalg.norm(ang))
            if np.linalg.norm(disp) < 1e-6 and angle < 1e-5:
                continue
            pivot = Vector(com[k])
            loc = ob.matrix_world.translation.copy()
            quat = ob.matrix_world.to_quaternion()
            if angle > 0.0:
                turn = Quaternion(Vector(ang / angle), angle)
                quat = turn @ quat
                loc = pivot + turn @ (loc - pivot)
            loc = loc + Vector(disp)
            ob.matrix_world = Matrix.LocRotScale(loc, quat, ob.matrix_world.to_scale())
            moved = True
        if moved:
            bpy.context.view_layer.update()

    def contact_solve(self, motion):
        vel, omega, com = (np.array(a, copy=True) for a in motion)
        g = self.solver.grid
        spec = self.cfg["contact"]
        restitution = float(spec["restitution"])
        friction = float(spec["friction"])
        baumgarte = float(spec["baumgarte"])
        floor = 0.0 if self.cfg["world"]["ground"]["enabled"] else float(g.lo[2])
        mass = self.solver.mass_d.numpy()
        inv_i = self.solver.inv_i.numpy()
        touched = False
        for k, ob in enumerate(self.solver.bodies):
            if not self.solver.dynamic[k]:
                continue
            verts = evaluated(ob)[0]
            step = max(1, len(verts) // 2048)
            pts = verts[::step]
            m = float(mass[k])
            contacts = []
            low = pts[:, 2] - floor
            hit = np.flatnonzero(low < 0.25 * g.h)
            if len(hit):
                contacts.append((pts[hit].mean(0), np.array([0.0, 0.0, 1.0]), max(0.0, -float(low.min()))))
            inside = np.all((pts >= g.lo) & (pts < g.high), axis=1)
            ids = g.indices(np.clip(pts, g.lo, g.high - 1.0e-6))
            centers = g.centers(ids)
            support = (g.p[ids] < 1.0) & (centers[:, 2] < floor + 0.51 * g.h)
            static = (~inside) | ((g.owner[ids] != k) & (g.p[ids] < 1.0) & ~support)
            blocked = np.flatnonzero(static)
            if len(blocked):
                p = pts[blocked].mean(0)
                n = p - com[k]
                nrm = np.linalg.norm(n)
                n = n / nrm if nrm else np.array([0.0, 0.0, 1.0])
                contacts.append((p, n, 0.15 * g.h))
            shift = np.zeros(3)
            for p, n, pen in contacts:
                r = p - com[k]
                v = vel[k] + np.cross(omega[k], r)
                vn = float(np.dot(v, n))
                if vn < 0.0 or pen > 0.0:
                    bounce = 0.0 if abs(vn) <= GRAVITY / FPS else restitution
                    jn = -(1.0 + bounce) * min(vn, 0.0) * m
                    jn += baumgarte * pen * m * FPS
                    impulse = jn * n
                    vt = v - vn * n
                    speed = float(np.linalg.norm(vt))
                    if speed > 0.0:
                        jt = min(friction * abs(jn), speed * m)
                        impulse -= jt * vt / speed
                    vel[k] = vel[k] + impulse / m
                    omega[k] = omega[k] + inv_i[k] * np.cross(r, impulse)
                    shift += n * (baumgarte * pen)
                    touched = True
            if np.any(shift):
                ob.location = ob.location + Vector(shift)
        self.solver.vel.assign(vel.astype(np.float32))
        self.solver.omega.assign(omega.astype(np.float32))
        if touched:
            bpy.context.view_layer.update()
        return vel, omega, com

    def check_dirty(self):
        current = [signature(ob) for ob in self.view.bodies]
        self.dirty.update(i for i, (a, b) in enumerate(zip(current, self.transforms)) if a != b)
        if not self.dirty:
            return
        self.transforms = current
        meshes = {k: evaluated(self.view.bodies[k]) for k in sorted(self.dirty)}
        self.dirty.clear()
        ms = self.solver.revoxelize(meshes)
        self.moved = True
        self.view.bounds = np.array([ob.matrix_world @ Vector(x) for ob in self.view.bodies for x in ob.bound_box])
        self.view.bounds = np.stack((self.view.bounds.min(0), self.view.bounds.max(0)))
        print(f"Hot re-voxelization {ms:.2f} ms", flush=True)

    def step_once(self):
        self.solver.step()
        self.substeps += self.solver.steps
        self.frame += 1

    def present(self, force=False):
        self.publishing = True
        try:
            fog_due, line_due = self.view.due(self.solver, self.ui, force)
            if force or line_due:
                self.last_data = self.solver.snapshot(self.frame, force)
            self.view.present(self.solver, self.last_data, self.frame, self.ui, fog_due, line_due, force)
            if force or self.frame % int(self.view.vis["check_interval"]) == 0:
                self.law_cache = self.solver.laws()
                print("Laws " + " ".join(f"{k}={v}" for k, v in self.law_cache.items() if k != "momentum"), flush=True)
            if fog_due or line_due or force:
                bpy.context.view_layer.update()
        finally:
            self.publishing = False

    def tick(self):
        if self.phase not in ("Running", "Paused"):
            return
        if self.solver and self.frame >= self.last:
            self.present(True)
            self.finish()
            return
        self.sync()
        if self.phase == "Paused":
            self.present(False)
            return
        if self.solver and self.solver.fsi_on:
            motion = self.solver.rigid_step()
            if motion:
                motion = self.contact_solve(motion)
                self.apply_motion(motion)
        self.check_dirty()
        start = perf_counter()
        target = self.last
        if self.solver.fsi_on or self.moved:
            target = min(target, self.frame + 1)
        end = start + (1.0 if bpy.app.background else float(self.view.vis["tick_budget_s"]))
        ran = 0
        while self.frame < target:
            self.step_once()
            ran += 1
            wp.synchronize_device(self.solver.device)
            if perf_counter() >= end:
                break
        if self.moved:
            for grid in self.solver.levels:
                grid.d.wall.zero_()
            self.moved = False
        bpy.context.scene.frame_current = self.frame
        if bpy.app.background:
            self.view.rotate((self.frame and ran) and ran / FPS)
        finishing = self.frame >= self.last
        self.present(finishing)
        if finishing:
            self.finish()

    def finish(self):
        if self.view.volume:
            self.view.volume.flush()
        if self.args.shot:
            self.view.shot(self.args.shot)
        if self.solver and self.solver.fsi_on:
            for k, ob in enumerate(self.view.bodies):
                if self.solver.dynamic[k]:
                    loc = ob.matrix_world.translation
                    print(f"{ob['body']} pose m {loc.x:.4f} {loc.y:.4f} {loc.z:.4f}", flush=True)
        if self.solver and self.solver.thermal and self.last_data:
            for k, ob in enumerate(self.view.bodies):
                values = self.last_data["surface"][self.grid.owner == k]
                if values.size:
                    print(f"{ob['body']} mean {values.mean() - 273.15:.2f} min {values.min() - 273.15:.1f} max {values.max() - 273.15:.1f} C", flush=True)
        if self.solver:
            laws = self.solver.laws()
            print("Laws " + " ".join(f"{k}={v}" for k, v in laws.items() if k != "momentum"), flush=True)
            print(f"Laws momentum {laws['momentum']}", flush=True)
        elapsed = perf_counter() - self.clock
        self.phase = "Finished"
        print(f"Frames {self.frame}\nState stayed finite\nElapsed {elapsed:.3f} s", flush=True)

    def close(self):
        if self.view.volume:
            self.view.volume.close()


class Controls(bpy.types.PropertyGroup):
    smoke: bpy.props.BoolProperty(name="Smoke")
    lines: bpy.props.BoolProperty(name="Streamlines")
    lowmach: bpy.props.BoolProperty(name="Low-Mach", default=True)
    water: bpy.props.BoolProperty(name="Water")
    fsi: bpy.props.BoolProperty(name="FSI")
    fea: bpy.props.BoolProperty(name="FEA stress")
    vx: bpy.props.FloatProperty(name="Wind X")
    vy: bpy.props.FloatProperty(name="Wind Y")
    vz: bpy.props.FloatProperty(name="Wind Z")
    rgb: bpy.props.FloatVectorProperty(name="Color", subtype="COLOR", min=0.0, max=1.0, size=3)
    opacity: bpy.props.FloatProperty(name="Opacity", subtype="FACTOR", min=0.0, max=1.0)


class Command(bpy.types.Operator):
    bl_idname = "forgecad.action"
    bl_label = "ForgeCAD"
    action: bpy.props.StringProperty()

    def execute(self, context):
        app = APP
        if self.action == "play":
            if app.phase == "Ready":
                app.start()
            elif app.phase == "Finished":
                app.reset()
                app.start()
            else:
                app.phase = "Paused" if app.phase == "Running" else "Running"
        elif self.action == "reset":
            app.reset()
        context.area.tag_redraw()
        return {"FINISHED"}


class Panel(bpy.types.Panel):
    bl_idname = "FORGECAD_PT_live"
    bl_space_type, bl_region_type = "VIEW_3D", "UI"
    bl_label = bl_category = "ForgeCAD"

    def draw(self, context):
        layout, app = self.layout, APP
        if not app:
            layout.label(text="Waiting for a mesh")
            return
        ui = app.ui
        layout.label(text=f"{app.args.mesh.stem}    {app.frame}    {app.frame / FPS:.2f} s")
        if app.law_cache:
            laws = app.law_cache
            layout.label(text=f"Water {laws['water_m3']:.4f} m3   |u|max {laws['vmax']:.3f} m/s")
            if "vm_max" in laws:
                layout.label(text=f"FEA {laws['vm_p50']:.2e} .. {laws['vm_max']:.2e} Pa")
        row = layout.row(align=True)
        row.operator(Command.bl_idname, text={"Ready": "Start", "Paused": "Resume", "Running": "Pause", "Finished": "Start"}[app.phase],
                     depress=app.phase == "Running").action = "play"
        row.operator(Command.bl_idname, text="Reset").action = "reset"
        box = layout.box()
        box.prop(ui, "vx")
        box.prop(ui, "vy")
        box.prop(ui, "vz")
        row = box.row(align=True)
        row.prop(ui, "smoke", toggle=True)
        row.prop(ui, "lines", toggle=True)
        row = box.row(align=True)
        row.prop(ui, "lowmach", toggle=True)
        row.prop(ui, "water", toggle=True)
        row = box.row(align=True)
        row.prop(ui, "fsi", toggle=True)
        row.prop(ui, "fea", toggle=True)


def register_props():
    for cls in (Controls, Command, Panel):
        bpy.utils.register_class(cls)
    bpy.types.Scene.forgecad = bpy.props.PointerProperty(type=Controls)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    if APP:
        APP.bind()


class Session:
    def __init__(self, args):
        self.panel = args.panel
        self.load(args)

    def load(self, args):
        global APP
        if APP:
            APP.close()
            APP = None
        APP = Application(args)
        if args.start:
            APP.start()

    def tick(self):
        try:
            app = APP
            if not app:
                return 0.05
            view = app.view
            if view.area:
                if self.panel:
                    ui = next(r for r in view.area.regions if r.type == "UI")
                    if ui.width > 1:
                        with bpy.context.temp_override(window=view.window, screen=view.window.screen, area=view.area):
                            view.area.spaces.active.show_region_ui = True
                        if not ui.is_property_readonly("active_panel_category"):
                            ui.active_panel_category = Panel.bl_category
                        self.panel = False
                view.rotate()
                if view.volume and view.volume.job and view.volume.job.done():
                    view.volume.flush()
                    view.area.tag_redraw()
            if app.phase == "Running":
                end = perf_counter() + float(app.view.vis["session_budget_s"])
                while app.phase == "Running":
                    app.tick()
                    if app.phase != "Running" or perf_counter() >= end:
                        break
            elif app.phase == "Paused":
                app.tick()
            if app.phase == "Finished":
                if app.args.start or bpy.app.background:
                    return self.close()
                return None
            if bpy.app.background and app.phase == "Ready":
                return None
            return 0.0 if app.phase == "Running" else 0.033
        except Exception:
            traceback.print_exc()
            self.close()
            raise

    def close(self):
        if APP:
            APP.close()
        if not bpy.app.background:
            bpy.ops.wm.quit_blender()


def main():
    prefs = bpy.context.preferences
    prefs.view.show_splash = prefs.view.use_save_prompt = False
    prefs.filepaths.use_auto_save_temporary_files = False
    prefs.filepaths.save_version = 0
    prefs.is_dirty = False
    register_props()
    session = Session(arguments())
    if bpy.app.background:
        while (delay := session.tick()) is not None:
            if not APP or APP.phase != "Running":
                import time
                time.sleep(delay)
    else:
        bpy.app.timers.register(workspace, first_interval=0.0)
        bpy.app.timers.register(session.tick, first_interval=0.1)


if __name__ == "__main__":
    main()
