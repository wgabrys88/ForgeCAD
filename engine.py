import csv
import json
import math
import site
import sys
from collections import defaultdict
from time import perf_counter

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.append(site.getusersitepackages())
import warp as wp
from display import Slice, View, basis
from lattice import FPS, K, RHO, Solver
from scene_io import (ROOT, KINDS, DEFAULTS, arguments, assemble, bounds, evaluated, finite,
                      indicator, inputs, match_bodies, read_source, settings)

APP = None


def export(path, g, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    origin = g.lo + .5 * g.h
    def line(s):
        file.write((s + "\n").encode("ascii"))
    def binary(x):
        file.write(np.asarray(x, dtype=">f4").tobytes())
        line("")
    with path.open("wb") as file:
        line("# vtk DataFile Version 3.0\nForgeCAD\nBINARY\nDATASET STRUCTURED_POINTS")
        line("DIMENSIONS " + " ".join(map(str, g.shape)))
        line("ORIGIN " + " ".join(map(str, origin)))
        line(f"SPACING {g.h} {g.h} {g.h}\nPOINT_DATA {g.count}\nVECTORS velocity float")
        binary(data["velocity"])
        for name, x in (("speed_ms", np.linalg.norm(data["velocity"], axis=1)),
                        ("temperature_c", np.where(g.p > 0, data["temperature"], data["surface"]) - K),
                        ("pressure_pa", data["pressure"]), ("solid_mask", g.mat != 0),
                        ("species", data["species"]), ("power_w_m3", data["power"])):
            line(f"SCALARS {name} float 1\nLOOKUP_TABLE default")
            binary(x)
    print(f"Exported VTK snapshot {path}")


def readings(g, data, probes, section, axis):
    air = (g.p > 0).reshape(g.vol)
    subject = (g.owner >= 0).reshape(g.vol)
    air &= ~subject
    pressure = data["pressure"].reshape(g.vol)
    force = np.zeros(3)
    for k in range(3):
        left = [slice(None)] * 3
        right = left.copy()
        left[2 - k], right[2 - k] = slice(None, -1), slice(1, None)
        l, r = tuple(left), tuple(right)
        force[k] = (pressure[l][air[l] & subject[r]].sum() - pressure[r][air[r] & subject[l]].sum()) * g.h**2
    wind = data["wind"]
    drag = force @ wind / np.linalg.norm(wind) if np.any(wind) else force[0]
    flow = data["velocity"][section, axis] @ g.p[section] * g.h**2
    stats = (drag, force[2], flow * RHO, data["power"].sum() * g.h**3)
    rows = []
    for ob in probes:
        pos = np.asarray(ob.matrix_world.translation)
        x = np.clip((pos - g.lo) / g.h - .5, 0., g.shape - 1.00001)
        base = x.astype(int)
        f = x - base
        offsets = np.indices((2, 2, 2)).reshape(3, -1).T
        ids = (base + offsets) @ g.offset
        weights = np.where(offsets, f, 1. - f).prod(axis=1)
        vel = weights @ data["velocity"][ids]
        temp = weights @ np.where(g.p[ids] > 0, data["temperature"][ids], data["surface"][ids]) - K
        rows.append((ob["label"], *pos, temp, np.linalg.norm(vel), *vel,
                     weights @ data["pressure"][ids], weights @ data["species"][ids]))
    return rows, stats


def wake(g, data, box):
    wind = data["wind"]
    if not np.any(wind):
        return
    direction, across, us, vs = basis(wind, box)
    xy = g.centers(np.arange(g.offset[2]))
    u, v = xy @ direction, xy @ across
    z = g.lo[2] + (np.arange(g.shape[2]) + .5) * g.h
    corridor = (v >= vs.min() - .35) & (v <= vs.max() + .35)
    corridor = corridor[None, :] & ((z > max(0., box[0, 2])) & (z < box[1, 2] + .45))[:, None]
    corridor &= g.mat.reshape(corridor.shape) == 0
    distance = u.max() - us.max()
    ref = max(.1, np.ptp(box[:, 2]), .45 * np.ptp(box[:, :2], axis=0).min())
    fraction = (u - us.max()) / distance
    def perturb(lo, hi):
        ids = np.flatnonzero(corridor & (fraction >= lo) & (fraction <= hi))
        if not ids.size:
            return float("nan")
        return np.percentile(np.linalg.norm(data["velocity"][ids] - wind, axis=1), 90) / np.linalg.norm(wind)
    near, mid, out = perturb(.08, .25), perturb(.45, .62), perturb(.82, 1 - 1.5 * g.h / distance)
    print(f"Wake decay (downwind {distance:.2f} m = {distance/ref:.1f}x L): near p90={near:.3f}, "
          f"mid p90={mid:.3f}, outflow p90={out:.3f} (decay {100*(1-out/max(near,1e-8)):.1f}%)")


def profile(app, elapsed):
    def stats(x):
        return dict(count=len(x), total_s=sum(x), mean_ms=1000 * np.mean(x),
                    p50_ms=1000 * np.percentile(x, 50), p95_ms=1000 * np.percentile(x, 95),
                    pct_wall=100 * sum(x) / elapsed)
    g, solver, n = app.grid, app.solver, app.frame
    f = solver.fine
    cells = g.count + (2 * f.count if f else 0)
    burst = sum(app.timings["solver_burst_gpu"])
    cal = dict(graphed_frame_ms=sum(app.compute_ms) / n, n_active_cells=len(g.fast) + len(g.edge),
               n_interior_cells=len(g.fast), n_boundary_cells=len(g.edge), flow_dtype="float16_deviation_soa_split")
    breakdown = {}
    for key, mask in (("solid", g.p == 0), ("porous_partial", (g.p > 0) & (g.p < 1)), ("air", g.p == 1),
                      ("ground", g.base != 0), ("subject", g.owner >= 0)):
        breakdown[key + "_cells"] = int(mask.sum())
        breakdown[key + "_pct"] = 100 * mask.mean()
    nested = None if not f else dict(coarse_shape=g.shape.tolist(), fine_shape=f.shape.tolist(), fine_cells=f.count,
                                    coarse_cells=g.count, fine_cell_mm=f.h * 1000, fine_steps_per_frame=2 * solver.steps,
                                    fine_offset=list(solver.off), n_fine_ghost=len(f.ghost), n_restrict_coarse=len(solver.restrict),
                                    n_fine_interior=len(f.fast), n_fine_boundary=len(f.edge), total_nested_cells=g.count + f.count)
    meta = dict(device=str(solver.device), grid_shape=g.shape.tolist(), total_cells=g.count, cell_mm=g.h * 1000,
                dx_m=g.h, dt_s=g.d.dt, steps_per_frame=solver.steps, fps=FPS, total_frames=n,
                total_substeps=app.substeps, sim_seconds=n / FPS, sim_s_per_wall_s=n / FPS / elapsed,
                mlups_wall=cells * app.substeps / elapsed / 1e6, mlups_burst=cells * app.substeps / burst / 1e6,
                kernel_calibration=cal, cell_breakdown=breakdown, nested_refinement=nested)
    files = app.view.volume.bytes if app.view.volume else []
    report = dict(wall_elapsed_s=elapsed, startup_s=app.startup, meta=meta,
                  stages={k: stats(v) for k, v in app.timings.items() if v},
                  frames_per_slice=dict(count=len(app.batches), total=n, min=min(app.batches),
                                        mean=np.mean(app.batches), max=max(app.batches)),
                  vdb_io=dict(files_written=len(files), total_mb=sum(files)/2**20, mean_mb=sum(files)/max(1, len(files))/2**20))
    path = app.args.profile
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")


def changed(scene, graph):
    if APP and APP.solver and not APP.publishing:
        for update in graph.updates:
            if update.is_updated_geometry:
                ob = update.id.original
                if ob in APP.watched:
                    APP.dirty.add(APP.watched[ob])


def signature(ob):
    return tuple(v for row in ob.matrix_world for v in row)


class Application:
    def __init__(self, args):
        start = perf_counter()
        self.args = args
        self.cfg = settings(args.mesh)
        w = self.cfg["world"]
        self.phase, self.frame, self.substeps = "Ready", 0, 0
        self.solver = self.last_data = self.report = None
        self.publishing, self.dirty = False, set()
        self.timings, self.startup = defaultdict(list), {}
        self.compute_ms, self.batches, self.shots = [], [], defaultdict(list)
        self.csv_started = False
        self.revox_ms = self.record = 0
        self.moved = False
        for n, path in args.shot_at:
            self.shots[max(n, 1)].append(path)
        self.speed = w["wind"]["speed"] if args.wind_speed is None else args.wind_speed
        self.angle = w["wind"]["angle"] if args.wind_angle is None else args.wind_angle
        self.ambient = w["ambient_c"]
        scene = bpy.context.scene
        scene.render.fps, scene.render.fps_base = FPS, 1.
        scene.frame_start, scene.frame_end = 1, min(1_000_000, args.stop_at)
        scene.frame_set(1)
        scene.unit_settings.system = "METRIC"
        bodies, box, ground = assemble(args, self.cfg, self.angle)
        self.view = View(args, self.cfg, bodies, box, ground)
        self.objects = [indicator(kind, values, self.ambient, i) for i, (kind, values) in enumerate(inputs(args, w), 1)]
        motions = [(m["name"], [*m.get("linear", [0.]*3), *m.get("angular", [0.]*3)]) for m in w.get("body_motions", [])]
        for raw in args.move_body:
            name, values = raw.rsplit(":", 1)
            v = list(map(finite, values.split(",")))
            if len(v) not in (3, 6):
                raise ValueError("Expected name:vx,vy,vz[,wx,wy,wz]")
            motions.append((name, v + [0.] * (6 - len(v))))
        self.motion = match_bodies(bodies, motions, "move-body")
        self.axis, self.position, self.field = args.cut
        self.startup["scene_s"] = perf_counter() - start
        if hasattr(scene, "forgecad"):
            self.bind()

    def bind(self):
        ui = self.ui = bpy.context.scene.forgecad
        ui.smoke, ui.lines, ui.cut = self.args.wind_smoke, self.args.wind_streamlines, bool(self.args.slice)
        ui.angle, ui.speed = self.angle, self.speed
        ui.rgb = self.args.wind_smoke_color or self.view.vis["wind_smoke_color"]
        ui.opacity = self.view.vis["wind_smoke_opacity"] if self.args.wind_smoke_opacity is None else self.args.wind_smoke_opacity
        ui.field = self.field
        self.display_key = None

    def sync(self):
        bpy.context.view_layer.update()
        self.objects = [ob for ob in bpy.context.scene.objects if ob.get("kind") in KINDS]
        active = [ob for ob in self.objects if ob["enabled"] and ob.get("speed_ms", 1.) > 0.]
        for ob in active:
            if ob["kind"] in ("jet", "outlet", "species") and (ob.scale.x != ob.scale.y or ob.scale.x != ob.scale.z):
                ob.scale = (abs(ob.scale.x),) * 3
                bpy.context.view_layer.update()
        self.probes = [ob for ob in active if ob["kind"] == "probe"]
        tools = [ob for ob in active if ob["kind"] != "probe"]
        angle = math.radians(self.ui.angle)
        self.wind = self.ui.speed * np.array([math.cos(angle), math.sin(angle), 0.])
        key = (tuple(self.wind), *((signature(ob), tuple(ob.items())) for ob in tools))
        if key != getattr(self, "physics_key", None):
            self.physics_key = key
            self.sources = [read_source(ob) for ob in tools]
            if self.solver:
                self.solver.configure(self.wind, self.sources)
                if self.view.volume:
                    self.view.volume.src.zero_()
                    self.view.volume.last = 0
            self.display_key = None

    def start(self):
        t = perf_counter()
        self.sync()
        bodies = self.view.bodies
        self.view.bounds = bounds(bodies)
        self.base = {ob: ob.matrix_world.copy() for ob in self.motion}
        self.watched = {key: k for k, ob in enumerate(bodies) for key in (ob, ob.data)}
        self.transforms = [signature(o) for o in bodies]
        self.solver = Solver(self.args, self.cfg, bodies, self.view.bounds, {i: evaluated(o) for i, o in enumerate(bodies)},
                             self.wind, self.sources, self.timings)
        self.grid = self.solver.grid
        if self.solver.device.is_cuda:
            self.events = [wp.Event(enable_timing=bool(self.args.profile)) for _ in range(3)]
        self.phase = "Running"
        self.view.running_orbit = bool(self.view.orbit)
        self.clock = self.view.last = perf_counter()
        self.startup["solver_init_total_s"] = self.clock - t
        self.deadline = self.clock + (self.args.wall or math.inf)
        self.last = min(1_000_000, self.args.stop_at)

    def _check_live_cad_dirty(self):
        current = [signature(o) for o in self.view.bodies]
        self.dirty.update(i for i, (a, b) in enumerate(zip(current, self.transforms)) if a != b)
        if not self.dirty:
            return 0.
        self.transforms = current
        meshes = {k: evaluated(self.view.bodies[k]) for k in sorted(self.dirty)}
        self.dirty.clear()
        self.revox_ms = self.solver.revoxelize(meshes)
        self.moved = True
        self.view.bounds = bounds(self.view.bodies)
        self.display_key = None
        print(f"Hot re-voxelization {self.revox_ms:.2f} ms")
        return self.revox_ms

    def _step_exact(self, count):
        for _ in range(min(count, self.last - self.frame)):
            if self.motion:
                t = self.frame / FPS
                for ob, v in self.motion.items():
                    axis = Vector(v[3:])
                    rot = Matrix.Rotation(axis.length * t, 4, axis) if axis.length else Matrix.Identity(4)
                    pose = self.base[ob]
                    mat = rot @ pose
                    mat.translation = pose.translation + Vector(v[:3]) * t
                    ob.matrix_world = mat
                bpy.context.view_layer.update()
                self._check_live_cad_dirty()
            self.solver.step()
            if self.moved:
                for g in self.solver.levels:
                    g.d.wall.zero_()
                self.moved = False
            self.substeps += self.solver.steps
            self.frame += 1

    def measurements(self, data):
        g, ui, view = self.grid, self.ui, self.view
        if ui.cut and view.slice is None:
            view.slice = Slice(g, self.axis, self.position)
        if view.slice:
            view.slice.obj.hide_viewport = view.slice.obj.hide_render = not ui.cut
            self.position = view.slice.obj.location[self.axis]
        axis, pos = (self.axis, self.position) if ui.cut else (0, 0.)
        j = int(np.clip((pos - g.lo[axis]) / g.h, 0, g.shape[axis] - 1))
        section = np.arange(g.count, dtype=np.int32).reshape(g.vol).take(j, axis=2-axis).ravel()
        if ui.cut:
            view.slice.update(data, ui.field, section, self.ambient, view.vis)
        if self.probes or self.args.probe_csv or ui.cut:
            rows, stats = self.report = readings(g, data, self.probes, section, axis)
            path = self.args.probe_csv
            if path and self.phase == "Running":
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a" if self.csv_started else "w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    if not self.csv_started:
                        writer.writerow("frame,time_s,probe,x,y,z,temp_c,speed_ms,vx,vy,vz,pressure_pa,species,drag_n,lift_n,mass_flow_kgs,heat_flux_w".split(","))
                        self.csv_started = True
                    for row in rows or [("Domain", *([0.] * 10))]:
                        writer.writerow([self.frame, self.frame / FPS, *row, *stats])

    def present(self):
        self.publishing = True
        try:
            self.last_data = data = self.solver.snapshot(self.frame)
            self.view.present(self.solver, data, self.frame, self.ui)
            if self.probes or self.args.probe_csv or self.ui.cut or self.view.slice:
                self.measurements(data)
            if self.solver.thermal:
                for k, ob in enumerate(self.view.bodies):
                    values = data["surface"][self.grid.owner == k]
                    if values.size:
                        print(f"{ob['body']} mean {values.mean()-K:.2f} max {values.max()-K:.1f} C")
            bpy.context.view_layer.update()
        finally:
            self.publishing = False

    def tick(self):
        if self.phase not in ("Running", "Paused"):
            return
        if self.frame >= self.last:
            self.present()
            self.finish()
            return
        self.sync()
        self._check_live_cad_dirty()
        args, view, ui = self.args, self.view, self.ui
        key = (ui.smoke, ui.lines, ui.cut, ui.field, tuple(ui.rgb), ui.opacity,
               tuple(signature(p) for p in self.probes), signature(view.slice.obj) if view.slice else ())
        if self.phase == "Paused":
            if key != self.display_key:
                self.present()
                self.display_key = key
            return
        self.display_key = key
        start = perf_counter()
        before = self.frame
        target = min([self.last, *self.shots])
        if args.record_dir:
            target = min(target, args.record_warmup + (self.record + 1) * args.record_every)
        if self.moved or self.motion:
            target = min(target, self.frame + 1)
        cuda = self.solver.device.is_cuda
        if cuda and args.profile:
            wp.record_event(self.events[2])
        end = min(self.deadline, start + (1. if bpy.app.background else .16))
        slot = None
        while self.frame < target:
            self._step_exact(1)
            if cuda:
                slot = self.frame % 2
                wp.record_event(self.events[slot])
                if self.frame > before + 1:
                    wp.synchronize_event(self.events[1 - slot])
            if perf_counter() >= end:
                break
        if cuda and slot is not None:
            wp.synchronize_event(self.events[slot])
        burst = perf_counter() - start
        self.timings["solver_burst_gpu"].append(burst)
        compute = wp.get_event_elapsed_time(self.events[2], self.events[slot]) if cuda and args.profile and slot is not None else 1000 * burst
        self.compute_ms.append(compute)
        self.batches.append(self.frame - before)
        bpy.context.scene.frame_current = self.frame
        if bpy.app.background:
            view.rotate((self.frame - before) / FPS if not args.record_dir or self.record else 0.)
        self.present()
        for path in self.shots.pop(self.frame, []):
            view.shot(path)
        if args.record_dir and self.frame >= args.record_warmup + (self.record + 1) * args.record_every:
            self.record += 1
            view.shot(args.record_dir / f"frame_{self.record:06d}.png")
        self.timings["solve_slice_total"].append(perf_counter() - start)
        if self.frame >= self.last or perf_counter() >= self.deadline:
            self.finish()

    def finish(self):
        if self.view.volume:
            self.view.volume.flush()
        if self.args.shot:
            self.view.shot(self.args.shot)
        if self.args.export_vtk:
            export(self.args.export_vtk, self.grid, self.last_data)
        elapsed = perf_counter() - self.clock
        wake(self.grid, self.last_data, self.view.bounds)
        if self.args.profile:
            profile(self, elapsed)
        self.phase = "Finished"
        print(f"Frames {self.frame}\nState stayed finite\nElapsed {elapsed:.3f} s", flush=True)

    def close(self):
        if self.view.volume:
            self.view.volume.close()


class Controls(bpy.types.PropertyGroup):
    smoke: bpy.props.BoolProperty(name="Smoke")
    lines: bpy.props.BoolProperty(name="Streamlines")
    cut: bpy.props.BoolProperty(name="2D cut plane")
    field: bpy.props.EnumProperty(name="Field", items=[(k, k.title(), "") for k in ("speed", "temp", "pressure", "species")])
    angle: bpy.props.FloatProperty(name="Angle (deg)")
    speed: bpy.props.FloatProperty(name="Wind (m/s)", min=0.)
    rgb: bpy.props.FloatVectorProperty(name="Color", subtype="COLOR", min=0., max=1.)
    opacity: bpy.props.FloatProperty(name="Opacity", subtype="FACTOR", min=0., max=1.)


class Command(bpy.types.Operator):
    bl_idname = "forgecad.action"
    bl_label = "ForgeCAD"
    action: bpy.props.StringProperty()

    def execute(self, context):
        app, cmd = APP, self.action
        if cmd == "play":
            if app.phase == "Ready":
                app.start()
            else:
                app.phase = "Paused" if app.phase == "Running" else "Running"
        elif cmd == "orbit":
            app.view.orbit = app.view.orbit or app.cfg["world"]["orbit_deg_s"] or 6.
            app.view.running_orbit = not app.view.running_orbit
        elif cmd in ("-45", "+45", "180"):
            app.ui.angle = 180. if cmd == "180" else (app.ui.angle + float(cmd)) % 360.
        elif cmd in KINDS:
            ob = indicator(cmd, [*context.scene.cursor.location, *DEFAULTS[cmd]], app.ambient, len(app.objects) + 1)
            for other in context.selected_objects:
                other.select_set(False)
            ob.select_set(True)
            context.view_layer.objects.active = ob
            app.objects.append(ob)
        elif cmd == "ground":
            lo, hi = bounds(app.view.bodies)
            move = Vector((-.5 * (lo[0] + hi[0]), -.5 * (lo[1] + hi[1]), -lo[2]))
            for ob in app.view.bodies:
                if not ob.parent:
                    ob.location += move
            context.view_layer.update()
        elif cmd == "refresh":
            app.dirty.update(range(len(app.view.bodies)))
            app._check_live_cad_dirty()
            app.present()
        elif cmd == "vtk":
            export(ROOT / "_view" / f"{app.args.mesh.stem}_f{app.frame}.vtk", app.grid, app.last_data)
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
        def button(container, cmd, label, active=False):
            container.operator(Command.bl_idname, text=label, depress=active).action = cmd
        layout.label(text=f"{app.args.mesh.stem}    {app.frame}    {app.frame/FPS:.2f} s")
        row = layout.row(align=True)
        if app.phase != "Finished":
            button(row, "play", {"Ready": "Start", "Paused": "Resume", "Running": "Pause"}[app.phase])
        button(row, "orbit", "Orbit", app.view.running_orbit)
        box = layout.box()
        box.prop(ui, "speed")
        box.prop(ui, "angle")
        row = box.row(align=True)
        for key in ("-45", "180", "+45"):
            button(row, key, key + "°")
        row = box.row()
        row.prop(ui, "lines", toggle=True)
        row.prop(ui, "smoke", toggle=True)
        row = box.row()
        row.prop(ui, "rgb", text="")
        row.prop(ui, "opacity")
        box = layout.box()
        button(box, "ground", "Center and ground")
        if app.solver:
            button(box, "refresh", f"Re-voxelize    {app.revox_ms:.1f} ms")
        for group in (("jet", "heat", "outlet"), ("porous", "species", "probe")):
            row = box.row(align=True)
            for key in group:
                button(row, key, "+ " + key.title())
        ob = context.active_object
        if ob and ob.get("kind") in KINDS:
            edit = box.box()
            edit.label(text=ob.name)
            edit.prop(ob, "location")
            if ob["kind"] in ("jet", "outlet", "species"):
                edit.prop(ob, "scale", index=0, text="Radius (m)")
            elif ob["kind"] != "probe":
                edit.prop(ob, "scale", text="Half size (m)")
            if ob["kind"] not in ("species", "probe"):
                edit.prop(ob, "rotation_euler", text="Orientation")
            for key in ob.keys():
                if key != "kind":
                    edit.prop(ob, f'["{key}"]', text=key.replace("_", " ").title())
        layout.prop(ui, "cut", toggle=True)
        if ui.cut:
            layout.prop(ui, "field")
            if app.view.slice:
                layout.prop(app.view.slice.obj, "location", index=app.axis, text="xyz"[app.axis] + " (m)")
        if app.last_data:
            button(layout, "vtk", "Export VTK snapshot")
        if app.report:
            rows, (drag, lift, flow, power) = app.report
            layout.label(text=f"Drag {drag:.2f} N   Lift {lift:.2f} N")
            layout.label(text=f"{flow:.3f} kg/s   {power:.1f} W")
            for row in rows:
                layout.label(text=f"{row[0]}  {row[5]:.2f} m/s  {row[4]:.1f} °C  {row[9]:+.1f} Pa")


def register_props():
    for cls in (Controls, Command, Panel):
        bpy.utils.register_class(cls)
    bpy.types.Scene.forgecad = bpy.props.PointerProperty(type=Controls)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    if APP:
        APP.bind()
