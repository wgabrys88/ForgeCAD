import argparse
import json
import math
import os
import socket
import sys
import time
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector
import numpy as np

import domain as _domain
from domain import (
    Arrays, BodyMotion, CAD_BREP_EXTS, Config, Grid, HALF, HeatSource, Item, Jet, K0, MESH_MARGIN_MM, MM,
    PorousZone, PressureOutlet, Profiler, SEAT_CLEARANCE_MM, SUPPORTED_MESH_EXTS, Scene,
    SpeciesSource, XYZ, bodies_scene, domain_margins, import_named_meshes, link, load_world,
    Probe, SliceSpec, body_fingerprint, evaluate_probes, export_vtk_snapshot, make_heat_source, make_jet,
    make_outlet, make_porous, make_species, make_wind_keys,
    parse_heat_source_cli, parse_jet_cli, parse_move_body_cli, parse_outlet_cli,
    parse_porous_cli, parse_probe_cli, parse_slice_cli, parse_species_cli, place, plan_nested_grids,
    project, rest, scene_physics_flags, select, subject_bounds, wind_at,
)
from viz import (
    EnvironmentHeat, ORBIT_DEG_S, ORBIT_HZ, SENSOR_HEIGHT_MM, SHOT_HEIGHT,
    SHOT_SETTLE_S, SHOT_WIDTH, VIEW_AZIMUTH, VIEW_ELEVATION, View,
    WindSmokeTracer, WindStreamlines, _rake_bounds, _wind_basis,
)

WORK_AREA_SHARE = 4
SOLVE_SLICE_S, DRAW_YIELD_S = 1., 0.01

class Dynamics:
    def __init__(self, view, items: tuple[Item, ...], config: Config):
        scene = bpy.context.scene; scene.gravity = (0., 0., -config.gravity)
        for obj in view.environment: self.attach(obj, "PASSIVE", "MESH")
        self.objects = {}
        for item, visible, mass in zip(items, view.bodies, view.masses):
            ob = link(f"Motion {item.name}", visible.data)
            place(ob, rest(item)); ob.hide_render = True
            self.attach(ob, "ACTIVE", "CONVEX_HULL")
            ob.rigid_body.mass, ob.rigid_body.use_deactivation = mass, True
            self.objects[item.name] = ob
        w = scene.rigidbody_world
        w.substeps_per_frame, w.solver_iterations = 24, 40
        w.point_cache.frame_start, w.point_cache.frame_end = 1, config.end_frame
        for item in items:
            if item.fixed_to:
                j = link(f"Mount {item.name}", None); j.location = self.objects[item.name].location
                bpy.context.view_layer.update(); select(j); bpy.ops.rigidbody.constraint_add(type="FIXED")
                c = j.rigid_body_constraint
                c.object1, c.object2, c.disable_collisions = self.objects[item.fixed_to], self.objects[item.name], True
                j.hide_set(True)
        for obj in self.objects.values(): obj.hide_set(True)
        scene.frame_set(1)

    @staticmethod
    def attach(obj: bpy.types.Object, kind: str, shape: str):
        was_hidden = obj.hide_viewport
        if was_hidden: obj.hide_viewport = False
        bpy.context.view_layer.update(); select(obj); bpy.ops.rigidbody.object_add(type=kind)
        b = obj.rigid_body
        b.collision_shape, b.mesh_source, b.use_margin, b.collision_margin, b.friction, b.restitution = shape, "BASE", True, .0001, .75, 0.
        if was_hidden: obj.hide_viewport = True

    def advance(self, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        g = bpy.context.evaluated_depsgraph_get()
        return np.array([(*(m.translation / MM), *m.to_quaternion()) for m in (o.evaluated_get(g).matrix_world for o in self.objects.values())])

class Phase(StrEnum):
    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"

def processor_name() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(name).strip()
    import platform
    return platform.processor() or platform.machine()

def log_hardware(requested_device: str = "auto"):
    threads = os.cpu_count()
    if not threads: raise RuntimeError("CPU thread count is unavailable")
    from nvidia import auto_fine_budget, detect_compute_device
    info = detect_compute_device(requested_device)
    print(f"CPU {processor_name()} {threads} threads", flush=True)
    if info["is_cuda"]:
        print(f"Backend warp CUDA device {info['device']} ({info['name']}, {info['vram_gb']:.2f} GB, sm_{info['arch']}) | fine budget iso={auto_fine_budget(False):,} therm={auto_fine_budget(True):,}", flush=True)
    else:
        print(f"Backend warp CPU fallback | fine budget iso={auto_fine_budget(False):,} therm={auto_fine_budget(True):,}", flush=True)

class Application:
    def __init__(self, args: argparse.Namespace):
        _domain.ACTIVE_PROFILER = Profiler(args.profile) if getattr(args, "profile", None) is not None else None
        log_hardware(getattr(args, "device", "auto"))
        self.server_sock = self._pending_client = self._reload_t0 = None
        self._orbit_timer_running = False
        self.view = None
        self._apply_args(args)

    def _apply_args(self, args: argparse.Namespace):
        self.args, self.phase, self.frame, self.last_data, self.shots = args, Phase.READY, 0, None, {}
        rec_dir = getattr(args, "record_dir", None)
        self._recording = bool(bpy.app.background and rec_dir is not None)
        self._record_dir = project(rec_dir) if self._recording else None
        self._record_every = max(1, int(getattr(args, "record_every", 1) or 1))
        self._record_warmup = max(0, int(getattr(args, "record_warmup", 0) or 0))
        self._record_width = int(args.record_width) if getattr(args, "record_width", None) else SHOT_WIDTH
        self._record_height = int(args.record_height) if getattr(args, "record_height", None) else SHOT_HEIGHT
        self._record_index = 0
        self._record_warmed = False
        if self._record_dir is not None:
            self._record_dir.mkdir(parents=True, exist_ok=True)
        for number, path in args.shot_at:
            self.shots.setdefault(int(number), []).append(Path(path))
        world_cfg = load_world(args.mesh)
        w = world_cfg["world"]
        ambient_c = float(w["ambient_c"])
        self.config = Config(
            cell_mm=args.cell,
            ambient_c=ambient_c,
            min_wall_cells=int(getattr(args, "min_wall_cells", 1)),
            device=str(getattr(args, "device", "auto")),
        )
        self.calm = args.calm
        wind_speed = float(w["wind"]["speed"]) if args.wind_speed is None else float(args.wind_speed)
        wind_angle = float(w["wind"]["angle"]) if args.wind_angle is None else float(args.wind_angle)
        self.wind_speed = 0. if args.calm else wind_speed
        self.wind_angle = wind_angle % 360.
        self.wind_streamlines, self.wind_smoke = bool(args.wind_streamlines), bool(args.wind_smoke)
        vis = world_cfg["visuals"]
        if getattr(args, "wind_smoke_color", None) is not None:
            vis["wind_smoke_color"] = list(args.wind_smoke_color)
        if getattr(args, "wind_smoke_opacity", None) is not None:
            vis["wind_smoke_opacity"] = float(args.wind_smoke_opacity)
        _sync_wind_smoke_props(vis)
        self.last = min(self.config.end_frame, args.stop_at) if args.stop_at else self.config.end_frame
        bs = bpy.context.scene
        bs.render.fps, bs.render.fps_base = self.config.fps, 1.
        bs.frame_start, bs.frame_end = 1, self.config.end_frame
        bs.frame_set(1); bs.unit_settings.system = "METRIC"
        az = VIEW_AZIMUTH if args.view_azimuth is None else float(args.view_azimuth)
        el = VIEW_ELEVATION if args.view_elevation is None else float(args.view_elevation)
        d_scale = 1.0 if getattr(args, "view_distance_scale", None) is None else float(args.view_distance_scale)
        self.orbit_deg_s = float(w.get("orbit_deg_s", ORBIT_DEG_S)) if args.orbit is None else float(args.orbit)
        if self.view is None:
            self.view = View(self.config, view_azimuth=az, view_elevation=el, orbit_deg_s=self.orbit_deg_s, view_distance_scale=d_scale)
        else:
            self.view.config, self.view.view_azimuth, self.view.view_elevation, self.view.view_distance_scale = self.config, az, el, d_scale
            self.view.set_orbit(False, self.orbit_deg_s)
        if args.mesh is not None:
            mat = args.material or world_cfg.get("material") or w["default_material"]
            temp = float(world_cfg.get("temperature", ambient_c)) if args.temperature is None else float(args.temperature)
            cli_jets = tuple(getattr(args, "jets", ()))
            cli_heat = tuple(getattr(args, "heat_sources", ()))
            cli_outlets = tuple(getattr(args, "outlets", ()))
            cli_porous = tuple(getattr(args, "porous_zones", ()))
            cli_species = tuple(getattr(args, "species_sources", ()))
            cli_motions = tuple(getattr(args, "body_motions", ()))
            cli_bmats = dict(getattr(args, "body_materials", {}))
            cli_probes = tuple(getattr(args, "probes", ()))
            scene = bodies_scene(
                args.mesh, world_cfg, self.config, mat, temp, self.wind_speed, self.wind_angle,
                jets=cli_jets, heat_sources=cli_heat, outlets=cli_outlets,
                porous_zones=cli_porous, species_sources=cli_species,
                body_motions=cli_motions, body_materials=cli_bmats, probes=cli_probes,
            )
            self.jets: list[Jet] = list(scene.jets)
            self.heat_sources: list[HeatSource] = list(scene.heat_sources)
            self.outlets: list[PressureOutlet] = list(scene.outlets)
            self.porous_zones: list[PorousZone] = list(scene.porous_zones)
            self.species_sources: list[SpeciesSource] = list(scene.species_sources)
            self.probes: list[Probe] = list(scene.probes)
            self.slice_spec: SliceSpec | None = getattr(args, "slice_spec", None)
            self.last_probe_report: dict | None = None
            self._probe_csv_path: Path | None = project(args.probe_csv) if getattr(args, "probe_csv", None) else None
            self._probe_csv_init = False
            self._export_vtk_path: Path | None = project(args.export_vtk) if getattr(args, "export_vtk", None) else None
            _sync_jet_props(self.jets, self.config.ambient_c)
            with self.view.context():
                self.view.load(scene); self.choose(scene)
                self.view.update_jets(tuple(self.jets))
                self.view.update_primitives(self.heat_sources, self.outlets, self.porous_zones, self.species_sources)
                self.view.update_probes(self.probes)
        else:
            self.spec = None; self.items = (); self.jets = []
            self.heat_sources = []; self.outlets = []; self.porous_zones = []; self.species_sources = []
            self.probes = []; self.slice_spec = None; self.last_probe_report = None
            self._probe_csv_path = None; self._probe_csv_init = False; self._export_vtk_path = None

    def reload(self, argv: list[str]) -> None:
        self._reload_t0 = time.perf_counter()
        new_args = arguments(argv)
        new_args.serve = self.args.serve
        self._apply_args(new_args)
        if new_args.start and new_args.mesh is not None:
            with self.view.context():
                self.start()
            bpy.app.timers.register(self.timer, first_interval=0.)

    def start_server(self, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(4); sock.setblocking(False)
        self.server_sock = sock
        print(f"ForgeCAD server listening on 127.0.0.1:{port}", flush=True)
        bpy.app.timers.register(self._poll_server, first_interval=0.05)

    def _reply_client(self, payload: dict) -> None:
        if self._pending_client is None: return
        try:
            self._pending_client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        finally:
            self._pending_client.close(); self._pending_client = None

    def _poll_server(self) -> float | None:
        if self.server_sock is None: return None
        if self._pending_client is not None: return 0.05
        try:
            conn, _ = self.server_sock.accept()
        except BlockingIOError:
            return 0.05
        conn.settimeout(5.)
        chunks = []
        while data := conn.recv(4096):
            chunks.append(data)
        req = json.loads(b"".join(chunks).decode("utf-8") or "{}")
        if req.get("cmd") == "quit":
            if self.view and self.view.fields: self.view.fields.cleanup()
            try: conn.sendall((json.dumps({"ok": True, "quit": True}) + "\n").encode("utf-8"))
            finally: conn.close()
            self.server_sock.close(); self.server_sock = None
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()
            return None
        self._pending_client = conn
        try:
            self.reload(req.get("argv", []))
            if not self.args.start:
                self._reply_client({"ok": True, "reload_s": round(time.perf_counter() - self._reload_t0, 3)})
        except Exception as exc:
            self._reply_client({"ok": False, "error": str(exc)})
        return 0.05

    def choose(self, scene: Scene):
        self.spec, self.items = scene, scene.items
        align_ang = self.wind_angle if bool(getattr(self.args, "align_wind", False)) else None
        self.view.assemble(self.items, scene.up_axis, units=str(getattr(self.args, "units", "auto")), align_wind_angle=align_ang)
        self.items = self.seat_imported(self.items)
        _t_e = time.perf_counter() if _domain.ACTIVE_PROFILER is not None else 0.0
        self.view.clear_earth(); self.view.build_earth(self.items, scene)
        if _domain.ACTIVE_PROFILER is not None: _domain.ACTIVE_PROFILER.add_startup("ground_build_s", time.perf_counter() - _t_e)

    def seat_imported(self, items: tuple[Item, ...]) -> tuple[Item, ...]:
        boxes = [b for b in self.view.local_bounds if b is not None]
        if not boxes: return items
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        mid = (lo + hi) * HALF
        clearance = 0.0 if bool(getattr(self.args, "auto_ground", False)) else SEAT_CLEARANCE_MM
        offset = (float(-mid[0]), float(-mid[1]), float(-lo[2] + clearance))
        seated = []
        for item, local in zip(items, self.view.local_bounds):
            seated.append(item if local is None else replace(item, position=offset))
            if local is not None:
                print(f"Seated {item.name} {item.material} {item.initial_c:.0f} C at {offset[0]:.1f} {offset[1]:.1f} {offset[2]:.1f} mm", flush=True)
        for item, obj in zip(seated, self.view.bodies): place(obj, rest(item))
        return tuple(seated)

    def report_wake_decay(self, data: Arrays) -> None:
        w = np.asarray(data["wind"], np.float32).reshape(3)
        w_spd = float(np.linalg.norm(w[:2]))
        if w_spd < 0.1 or self.view.subject_box is None:
            return
        w_dir, w_perp, _ = _wind_basis(w)
        lo_g, hi_g, lo_s, hi_s, u_min, u_max, v_min, v_max = _rake_bounds(self.grid, self.view.subject_box, w_dir, w_perp)
        nx, ny, nz = (int(v) for v in self.grid.shape)
        step_m = float(self.grid.step) * MM
        air = np.asarray(data["material"]).reshape((nz, ny, nx)) == 0
        vel = np.asarray(data["velocity"], np.float32).reshape((nz, ny, nx, 3))
        xs = lo_g[0] + (np.arange(nx, dtype=np.float32) + 0.5) * step_m
        ys = lo_g[1] + (np.arange(ny, dtype=np.float32) + 0.5) * step_m
        zs = lo_g[2] + (np.arange(nz, dtype=np.float32) + 0.5) * step_m
        ug = xs[None, None, :] * w_dir[0] + ys[None, :, None] * w_dir[1]
        vg = xs[None, None, :] * w_perp[0] + ys[None, :, None] * w_perp[1]
        u_dom_max = float(ug.max())
        d_down = u_dom_max - u_max
        if d_down < 4.0 * step_m:
            return
        in_v = (vg >= v_min - 0.35) & (vg <= v_max + 0.35)
        in_z = (zs[:, None, None] >= max(float(lo_s[2]), 0.02)) & (zs[:, None, None] <= float(hi_s[2]) + 0.45)
        corr = air & in_v & in_z
        pert = np.linalg.norm(vel - w[None, None, None, :], axis=-1) / w_spd
        m_near = corr & (ug >= u_max + 0.08 * d_down) & (ug <= u_max + 0.25 * d_down)
        m_mid = corr & (ug >= u_max + 0.45 * d_down) & (ug <= u_max + 0.62 * d_down)
        m_out = corr & (ug >= u_max + 0.82 * d_down) & (ug <= u_dom_max - 1.5 * step_m)
        if m_near.any() and m_out.any():
            p_near = float(np.percentile(pert[m_near], 90))
            p_mid = float(np.percentile(pert[m_mid], 90)) if m_mid.any() else float("nan")
            p_out = float(np.percentile(pert[m_out], 90))
            decay_pct = 100.0 * (1.0 - p_out / max(p_near, 1e-6))
            l_ref = max(float(hi_s[2] - lo_s[2]), 0.45 * min(float(hi_s[0] - lo_s[0]), float(hi_s[1] - lo_s[1])))
            print(f"Wake decay (downwind {d_down:.2f} m = {d_down / max(l_ref, 0.1):.1f}x L): near p90={p_near:.3f}, mid p90={p_mid:.3f}, outflow p90={p_out:.3f} (decay {decay_pct:.1f}%)", flush=True)

    def report_heat(self, data: Arrays) -> None:
        surface, parts, ignition, tables = np.asarray(data["surface"], float) - K0, [], None, self.solver.tables
        for i, item in enumerate(self.items):
            cells = data["owner"] == i
            if np.any(cells):
                t = surface[cells]
                parts.append(f"{item.name} mean {float(np.mean(t)):.2f} max {float(np.max(t)):.1f} C")
                ignition = tables.rows[tables.ids[item.material]].ignition_c
        if parts:
            print("  ".join(parts) + (f"  ignition {ignition:.0f} C" if ignition is not None else ""), flush=True)

    def start(self):
        self.phase, self.frame, self.clock, self._poses, self._continued = Phase.RUNNING, 1, time.perf_counter(), None, False
        thermal_active, _, _ = scene_physics_flags(self.spec, self.items, self.config)
        full_depth_mm = (self.spec.ground_depth_m / MM) if self.spec.ground_enabled else 0.0
        allow_refine = not bool(getattr(self.args, "no_refine", False))
        self.grid, self.fine_grid, self.fine_offset = plan_nested_grids(
            self.items, self.config, self.view.local_bounds, MESH_MARGIN_MM,
            full_depth_mm, self.spec.ground_enabled, thermal_active, allow_refine,
            wind_keys=() if self.calm else self.spec.wind,
        )
        if self.fine_grid is not None:
            print(f"Nested grid: coarse {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm + fine {'x'.join(str(int(v)) for v in self.fine_grid.shape)} at {self.fine_grid.step:g} mm (offset {self.fine_offset})", flush=True)
        else:
            print(f"Grid {'x'.join(str(int(v)) for v in self.grid.shape)} at {self.grid.step:g} mm", flush=True)
        _p = _domain.ACTIVE_PROFILER
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.motion = Dynamics(self.view, self.items, self.config)
        self._motion_map = {bm.name: bm for bm in getattr(self.spec, "body_motions", ())}
        self._base_poses = np.array([rest(item) for item in self.items], float) if self.items else np.zeros((0, 7))
        if _p is not None:
            _p.add_startup("dynamics_init_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        from nvidia import Solver
        self.solver = Solver(
            self.spec, self.items, self.grid, self.config, self.view.environment,
            self.calm, self.view.bodies, fine_grid=self.fine_grid, fine_offset=self.fine_offset,
        )
        if _p is not None:
            _p.add_startup("solver_init_total_s", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        self.view.frame_subject(self.items)
        if self._recording:
            self.view.set_orbit(False, self.orbit_deg_s)
        elif abs(self.orbit_deg_s) > 1e-6:
            self.view.set_orbit(True, self.orbit_deg_s)
            self.ensure_orbit_timer()
        self.view.environment_heat = EnvironmentHeat(self.view.environment, self.grid, self.view.materials[self.spec.environment.material], self.config.ambient_c + K0, self.spec.visuals)
        self._poses = self.motion.advance(self.frame)
        self.solver.move(self._poses)
        self.solver._posed = np.array(self._poses, copy=True)
        self._cad_fingerprints = [body_fingerprint(ob) for ob in self.view.bodies]
        self.last_hot_revox_ms = 0.0
        if _p is not None:
            _p.add_startup("env_heat_init_s", time.perf_counter() - _t0)
            _p.add_startup("total_to_start_done_s", time.perf_counter() - _p.t_app_start)
        if bpy.app.background and self.args.wall is not None and not self.args.stop_at:
            self._poses = self.motion.advance(self.frame)
            self.frame = self.solver.burst(self._poses, self.frame, self.clock + self.args.wall)
            self.finish()

    def _prescribed_poses(self, frame: int) -> np.ndarray | None:
        if not getattr(self, "_motion_map", None):
            return None
        t_s = max(0.0, float(frame - 1) / float(self.config.fps))
        poses = self._base_poses.copy()
        for idx, (item, ob) in enumerate(zip(self.items, self.view.bodies)):
            bm = self._motion_map.get(item.name) or self._motion_map.get("*")
            if bm is None:
                continue
            poses[idx, 0] += (bm.linear[0] * t_s) / MM
            poses[idx, 1] += (bm.linear[1] * t_s) / MM
            poses[idx, 2] += (bm.linear[2] * t_s) / MM
            wx, wy, wz = bm.angular
            wmag = math.sqrt(wx * wx + wy * wy + wz * wz)
            if wmag > 1e-8:
                dq = Quaternion((wx / wmag, wy / wmag, wz / wmag), wmag * t_s)
                q0 = Quaternion(poses[idx, 3:])
                qn = (dq @ q0).normalized()
                poses[idx, 3:] = (qn.w, qn.x, qn.y, qn.z)
            place(ob, poses[idx])
        bpy.context.view_layer.update()
        return poses

    def _step_exact(self, count: int) -> None:
        for _ in range(count):
            start_f = self.frame + int(self._continued)
            if start_f > self.last:
                break
            presc = self._prescribed_poses(start_f)
            if presc is not None:
                self._poses = presc
            self.frame = self.solver.burst(self._poses, start_f, -1.0)
            self._continued = True

    def _render_record_frame(self, dest: Path) -> None:
        if self.view.fields is not None:
            self.view.fields.flush()
        scene, reg = bpy.context.scene, self.view.space.region_3d
        cam = bpy.data.objects.get("Shot camera") or link("Shot camera", bpy.data.cameras.new("Shot camera"))
        cam.location = Vector(reg.view_location) + reg.view_rotation @ Vector((0., 0., reg.view_distance))
        cam.rotation_mode, cam.rotation_quaternion = "QUATERNION", reg.view_rotation
        cam.data.lens, cam.data.sensor_fit, cam.data.sensor_height = self.view.space.lens, "VERTICAL", SENSOR_HEIGHT_MM
        cam.data.clip_start, cam.data.clip_end = self.view.space.clip_start, self.view.space.clip_end
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = self._record_width, self._record_height
        scene.render.image_settings.file_format, scene.render.filepath = "PNG", str(dest)
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)

    def _record_step(self) -> None:
        wall_hit = lambda: self.args.wall is not None and time.perf_counter() >= self.clock + self.args.wall
        if self.frame >= self.last:
            self.finish(); return
        if wall_hit():
            self.solver.snapshot(self.frame); self.finish(); return
        if self._poses is None:
            self._poses = self.motion.advance(self.frame)
        if not self._record_warmed:
            self._record_warmed = True
            rem = self._record_warmup
            while rem > 0 and self.frame < self.last:
                chunk = min(6, rem)
                self._step_exact(chunk)
                rem -= chunk
                data = self.last_data = self.solver.snapshot(self.frame)
                self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke, self.solver.geo.revision, solver=self.solver)
            if self.frame >= self.last or wall_hit():
                self.finish(); return
        self._step_exact(self._record_every)
        data = self.last_data = self.solver.snapshot(self.frame)
        if self._record_index > 0 and abs(self.orbit_deg_s) > 1e-6:
            d_deg = self.orbit_deg_s * (self._record_every / float(self.config.fps))
            reg = self.view.space.region_3d
            reg.view_rotation = (Quaternion((0., 0., 1.), math.radians(d_deg)) @ reg.view_rotation).normalized()
            self.view._orbit_angle_deg += d_deg
        self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke, self.solver.geo.revision, solver=self.solver)
        bpy.context.scene.frame_current = min(self.frame, self.config.end_frame)
        self._record_index += 1
        dest = self._record_dir / f"frame_{self._record_index:06d}.png"
        self._render_record_frame(dest)
        if self._record_index == 1 or self._record_index % 10 == 0 or self.frame >= self.last:
            print(f"Recorded {dest.name} (sim frame {self.frame}, orbit {self.view._orbit_angle_deg:+.1f} deg)", flush=True)
        for n in [k for k in self.shots if k <= self.frame]:
            for path in self.shots.pop(n): self.view.screenshot(path)
        if self.frame >= self.last or wall_hit():
            self.finish()

    def solve_slice(self):
        if self._recording:
            self._record_step()
            return
        _p = _domain.ACTIVE_PROFILER
        _slice_t0 = time.perf_counter() if _p is not None else 0.0
        if _p is not None:
            if _p.last_slice_end is None:
                _p.add_startup("total_to_first_slice_s", _slice_t0 - _p.t_app_start)
            else:
                _p.add_stage("between_slices_blender_render", _slice_t0 - _p.last_slice_end)
        wall_hit = lambda: self.args.wall is not None and time.perf_counter() >= self.clock + self.args.wall
        if self.frame >= self.last: self.finish(); return
        if wall_hit(): self.solver.snapshot(self.frame); self.finish(); return
        horizon = time.perf_counter() + SOLVE_SLICE_S
        if self.args.wall is not None: horizon = min(horizon, self.clock + self.args.wall)
        if self._poses is None:
            _t0 = time.perf_counter() if _p is not None else 0.0
            self._poses = self.motion.advance(self.frame)
            if _p is not None: _p.add_stage("dynamics_advance", time.perf_counter() - _t0)
        self._sync_viewport_gizmos()
        self._check_live_cad_dirty()
        _start_frame = self.frame + int(self._continued)
        presc = self._prescribed_poses(_start_frame)
        if presc is not None:
            self._poses = presc
            horizon = -1.0
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.frame = self.solver.burst(self._poses, _start_frame, horizon)
        if _p is not None:
            _p.add_stage("solver_burst_gpu", time.perf_counter() - _t0)
            _p.frames_per_slice.append(self.frame - _start_frame + 1)
        self._continued = True
        data = self.last_data = self.solver.snapshot(self.frame)
        self.view.step_orbit()
        self.view.present(self.grid, data, self.frame, self.wind_streamlines, self.wind_smoke, self.solver.geo.revision, solver=self.solver)
        self._update_probes_and_slice(data)
        _t0 = time.perf_counter() if _p is not None else 0.0
        self.report_heat(data)
        if _p is not None:
            _p.add_stage("report_heat_cpu", time.perf_counter() - _t0)
            _t0 = time.perf_counter()
        bpy.context.scene.frame_current = min(self.frame, self.config.end_frame)
        for n in [k for k in self.shots if k <= self.frame]:
            for path in self.shots.pop(n): self.view.screenshot(path)
        self.view.ui.tag_redraw()
        if _p is not None:
            _p.add_stage("scene_frame_ui_redraw", time.perf_counter() - _t0)
            _end = time.perf_counter()
            _p.add_stage("solve_slice_total", _end - _slice_t0)
            _p.last_slice_end = _end
        if self.frame >= self.last or wall_hit(): self.finish()

    def finish(self):
        if self.phase == Phase.FINISHED: return
        self.phase = Phase.FINISHED; self.view.area.tag_redraw()
        if self.args.shot:
            self.view.screenshot(self.args.shot)
        elif not bpy.app.background:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        solver = getattr(self, "solver", None)
        if bpy.app.background and solver is not None and (solver.done is None or solver.done.is_complete):
            solver.snapshot(self.frame)
        elapsed = time.perf_counter() - self.clock
        print(f"Frames {self.frame}\nState stayed finite\nElapsed {elapsed:.3f} s", flush=True)
        if _domain.ACTIVE_PROFILER is not None and solver is not None:
            _domain.ACTIVE_PROFILER.record_run(self, solver, elapsed)
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            self.report_wake_decay(self.last_data)
            if self._export_vtk_path is not None:
                export_vtk_snapshot(self._export_vtk_path, self.grid, self.last_data, self.config, scale_ms=self.solver.scale)
        if solver is not None and len(solver.geo.poses):
            print(f"Body centre {solver.geo.poses[0, :3].tolist()} mm", flush=True)
        self.view.ui.tag_redraw()
        if self._pending_client is not None:
            reload_s = round(time.perf_counter() - self._reload_t0, 3) if self._reload_t0 else round(elapsed, 3)
            self._reply_client({"ok": True, "frames": self.frame, "elapsed_s": round(elapsed, 3), "total_s": reload_s})
            return
        if self.args.start and self.server_sock is None:
            if self.view.fields is not None: self.view.fields.cleanup()
            bpy.context.preferences.view.use_save_prompt = False
            bpy.ops.wm.quit_blender()

    def _sync_viewport_gizmos(self) -> None:
        if getattr(self, "solver", None) is None or self.view is None:
            return
        prim_changed = False
        # Sync HeatSource gizmos
        if self.heat_sources:
            new_h = []
            for k, h in enumerate(self.heat_sources):
                ob = bpy.data.objects.get(f"HeatSource_{k}")
                if ob is not None:
                    pos = tuple(float(v) for v in ob.location)
                    hs = tuple(max(1e-3, abs(float(h.half_size[c]) * float(ob.scale[c]))) for c in range(3))
                    if any(abs(pos[c] - h.position[c]) > 1e-3 for c in range(3)) or any(abs(hs[c] - h.half_size[c]) > 1e-3 for c in range(3)):
                        h = replace(h, position=pos, half_size=hs)
                        prim_changed = True
                new_h.append(h)
            self.heat_sources = new_h
        # Sync Outlet gizmos
        if self.outlets:
            new_o = []
            for k, o in enumerate(self.outlets):
                ob = bpy.data.objects.get(f"Outlet_{k}")
                if ob is not None:
                    pos = tuple(float(v) for v in ob.location)
                    dvec = ob.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
                    if dvec.length > 1e-6:
                        dvec.normalize()
                    odir = (float(dvec.x), float(dvec.y), float(dvec.z))
                    if any(abs(pos[c] - o.position[c]) > 1e-3 for c in range(3)) or any(abs(odir[c] - o.direction[c]) > 1e-3 for c in range(3)):
                        o = replace(o, position=pos, direction=odir)
                        prim_changed = True
                new_o.append(o)
            self.outlets = new_o
        # Sync PorousZone gizmos
        if self.porous_zones:
            new_p = []
            for k, pz in enumerate(self.porous_zones):
                ob = bpy.data.objects.get(f"PorousZone_{k}")
                if ob is not None:
                    pos = tuple(float(v) for v in ob.location)
                    hs = tuple(max(1e-3, abs(float(pz.half_size[c]) * float(ob.scale[c]))) for c in range(3))
                    if any(abs(pos[c] - pz.position[c]) > 1e-3 for c in range(3)) or any(abs(hs[c] - pz.half_size[c]) > 1e-3 for c in range(3)):
                        pz = replace(pz, position=pos, half_size=hs)
                        prim_changed = True
                new_p.append(pz)
            self.porous_zones = new_p
        # Sync SpeciesSource gizmos
        if self.species_sources:
            new_s = []
            for k, sp in enumerate(self.species_sources):
                ob = bpy.data.objects.get(f"SpeciesSource_{k}")
                if ob is not None:
                    pos = tuple(float(v) for v in ob.location)
                    if any(abs(pos[c] - sp.position[c]) > 1e-3 for c in range(3)):
                        sp = replace(sp, position=pos)
                        prim_changed = True
                new_s.append(sp)
            self.species_sources = new_s
        if prim_changed:
            self.solver.set_primitives(self.heat_sources, self.outlets, self.porous_zones, self.species_sources)
        # Sync Probe gizmos
        if self.probes:
            new_pr = []
            for k, pr in enumerate(self.probes):
                ob = bpy.data.objects.get(f"Probe_{k}_{pr.name}")
                if ob is not None:
                    pos = tuple(float(v) for v in ob.location)
                    if any(abs(pos[c] - pr.position[c]) > 1e-3 for c in range(3)):
                        pr = replace(pr, position=pos)
                new_pr.append(pr)
            self.probes = new_pr

    def _check_live_cad_dirty(self) -> float:
        if getattr(self, "solver", None) is None or self.view is None or not self.view.bodies:
            return 0.0
        if getattr(self, "_motion_map", None):
            return 0.0
        cur = [body_fingerprint(ob) for ob in self.view.bodies]
        prev = getattr(self, "_cad_fingerprints", None)
        if prev is None or len(prev) != len(cur):
            self._cad_fingerprints = cur
            return 0.0
        dirty = [i for i, (a, b) in enumerate(zip(prev, cur)) if a != b]
        if not dirty:
            return 0.0
        self._cad_fingerprints = cur
        ms = self.solver.hot_revoxelize(dirty)
        self.last_hot_revox_ms = ms
        self._poses = np.array(self.solver.geo.poses, copy=True)
        return ms

    def force_hot_revox(self) -> float:
        if getattr(self, "solver", None) is None or self.view is None:
            return 0.0
        self._cad_fingerprints = [body_fingerprint(ob) for ob in self.view.bodies]
        ms = self.solver.hot_revoxelize(None)
        self.last_hot_revox_ms = ms
        self._poses = np.array(self.solver.geo.poses, copy=True)
        if self.last_data is not None:
            self.refresh_wind_viz(reuse_tracer=False)
        return ms

    def _update_probes_and_slice(self, data: Arrays) -> None:
        if getattr(self, "grid", None) is None or getattr(self, "solver", None) is None:
            return
        if self.slice_spec is not None:
            self.view.update_slice(self.grid, data, self.slice_spec, scale_ms=self.solver.scale)
        if self.probes or self._probe_csv_path is not None:
            rep = evaluate_probes(self.grid, data, tuple(self.probes), self.config, scale_ms=self.solver.scale, slice_spec=self.slice_spec)
            self.last_probe_report = rep
            if self._probe_csv_path is not None:
                self._probe_csv_path.parent.mkdir(parents=True, exist_ok=True)
                mode = "a" if self._probe_csv_init else "w"
                with self._probe_csv_path.open(mode, encoding="utf-8") as f:
                    if not self._probe_csv_init:
                        f.write("frame,time_s,probe,x,y,z,temp_c,speed_ms,vx,vy,vz,pressure_pa,species,drag_n,lift_n,mass_flow_kgs,heat_flux_w\n")
                        self._probe_csv_init = True
                    t_s = float(self.frame) / float(self.config.fps)
                    rows = rep["probes"] or [{"name": "Domain", "pos": (0.0, 0.0, 0.0), "temp_c": self.config.ambient_c, "speed_ms": 0.0, "vel": (0.0, 0.0, 0.0), "pressure_pa": 0.0, "species": 0.0}]
                    for r in rows:
                        px, py, pz = r["pos"]; vx, vy, vz = r["vel"]
                        f.write(f"{self.frame},{t_s:.4f},{r['name']},{px:.4f},{py:.4f},{pz:.4f},{r['temp_c']:.3f},{r['speed_ms']:.4f},{vx:.4f},{vy:.4f},{vz:.4f},{r['pressure_pa']:.3f},{r['species']:.5f},{rep['drag_n']:.4f},{rep['lift_n']:.4f},{rep['mass_flow_kgs']:.5f},{rep['heat_flux_w']:.3f}\n")

    def tick(self):
        if self.phase == Phase.RUNNING: self.solve_slice()

    def set_wind_angle(self, angle_deg: float) -> None:
        self.wind_angle = float(angle_deg) % 360.
        keys = () if self.calm else make_wind_keys(self.wind_speed, self.wind_angle)
        self.spec = replace(self.spec, wind=keys)
        if (solver := getattr(self, "solver", None)) is not None: solver.wind = keys
        if self.view.smoke_tracer is not None: self.view.smoke_tracer.reset()
        self.view.ui.tag_redraw()

    def refresh_wind_viz(self, reuse_tracer: bool = False) -> None:
        if self.last_data is not None and getattr(self, "grid", None) is not None:
            with self.view.context():
                _rev = self.solver.geo.revision if getattr(self, "solver", None) is not None else -1
                self.view.present(self.grid, self.last_data, self.frame, self.wind_streamlines, self.wind_smoke, _rev, solver=getattr(self, "solver", None), reuse_tracer=reuse_tracer)
        self.view.ui.tag_redraw()

    def update_jets_live(self) -> None:
        jets_t = tuple(self.jets)
        if self.spec is not None:
            self.spec = replace(self.spec, jets=jets_t)
        if getattr(self, "solver", None) is not None:
            self.solver.set_jets(jets_t)
        if self.view is not None:
            with self.view.context():
                self.view.update_jets(jets_t)
            if self.last_data is not None and (self.wind_streamlines or self.wind_smoke):
                self.refresh_wind_viz(reuse_tracer=False)
            else:
                self.view.area.tag_redraw()
                self.view.ui.tag_redraw()

    def ensure_orbit_timer(self) -> None:
        if not bpy.app.background and self.view.orbit_active and not self._orbit_timer_running:
            self._orbit_timer_running = True
            bpy.app.timers.register(self._orbit_timer, first_interval=1. / ORBIT_HZ)

    def _orbit_timer(self) -> float | None:
        if self.phase == Phase.FINISHED or self.view is None or not self.view.orbit_active:
            self._orbit_timer_running = False
            return None
        with self.view.context():
            active = self.view.step_orbit()
        if not active:
            self._orbit_timer_running = False
            return None
        return 1. / ORBIT_HZ

    def timer(self) -> float | None:
        with self.view.context(): self.tick()
        return DRAW_YIELD_S if self.phase != Phase.FINISHED else None

_SYNCING_PROPS = False

def _on_wind_smoke_style(scene, _context):
    if _SYNCING_PROPS or globals().get("APP") is None or APP.view is None or APP.view.vis is None:
        return
    APP.view.vis["wind_smoke_color"] = [float(c) for c in scene.forgecad_wind_smoke_color]
    APP.view.vis["wind_smoke_opacity"] = float(scene.forgecad_wind_smoke_opacity)
    if APP.wind_smoke:
        APP.refresh_wind_viz(reuse_tracer=True)

def _sync_wind_smoke_props(vis: dict) -> None:
    global _SYNCING_PROPS
    scene = bpy.context.scene
    if not hasattr(scene, "forgecad_wind_smoke_color"):
        return
    _SYNCING_PROPS = True
    try:
        scene.forgecad_wind_smoke_color = tuple(float(c) for c in vis.get("wind_smoke_color", (0.45, 0.75, 0.96)))
        scene.forgecad_wind_smoke_opacity = float(vis.get("wind_smoke_opacity", 0.35))
    finally:
        _SYNCING_PROPS = False

def _on_jet_props(scene, _context):
    if _SYNCING_PROPS or globals().get("APP") is None or APP.spec is None:
        return
    temp_c = None if scene.forgecad_jet_use_ambient else float(scene.forgecad_jet_temp_c)
    primary = make_jet(
        tuple(float(v) for v in scene.forgecad_jet_pos),
        tuple(float(v) for v in scene.forgecad_jet_dir),
        float(scene.forgecad_jet_radius_m),
        float(scene.forgecad_jet_speed_ms),
        temp_c,
        bool(scene.forgecad_jet_enabled),
    )
    rest = list(APP.jets[1:]) if getattr(APP, "jets", None) else []
    APP.jets = [primary, *rest]
    APP.update_jets_live()

def _sync_jet_props(jets: list[Jet] | tuple[Jet, ...], ambient_c: float) -> None:
    global _SYNCING_PROPS
    scene = bpy.context.scene
    if not hasattr(scene, "forgecad_jet_enabled"):
        return
    _SYNCING_PROPS = True
    try:
        if jets:
            j = jets[0]
            scene.forgecad_jet_enabled = bool(j.enabled)
            scene.forgecad_jet_pos = tuple(float(v) for v in j.position)
            scene.forgecad_jet_dir = tuple(float(v) for v in j.direction)
            scene.forgecad_jet_radius_m = float(j.radius_m)
            scene.forgecad_jet_speed_ms = float(j.speed_ms)
            scene.forgecad_jet_use_ambient = (j.temperature_c is None)
            scene.forgecad_jet_temp_c = float(ambient_c if j.temperature_c is None else j.temperature_c)
        else:
            scene.forgecad_jet_enabled = False
            scene.forgecad_jet_pos = (-0.6, 0.0, 0.5)
            scene.forgecad_jet_dir = (1.0, 0.0, 0.0)
            scene.forgecad_jet_radius_m = 0.06
            scene.forgecad_jet_speed_ms = 8.0
            scene.forgecad_jet_use_ambient = True
            scene.forgecad_jet_temp_c = float(ambient_c)
    finally:
        _SYNCING_PROPS = False

def register_props() -> None:
    bpy.types.Scene.forgecad_wind_smoke_color = bpy.props.FloatVectorProperty(
        name="Color", subtype="COLOR", size=3, min=0.0, max=1.0,
        default=(0.45, 0.75, 0.96), update=_on_wind_smoke_style,
    )
    bpy.types.Scene.forgecad_wind_smoke_opacity = bpy.props.FloatProperty(
        name="Opacity", subtype="FACTOR", min=0.0, max=1.0,
        default=0.35, update=_on_wind_smoke_style,
    )
    bpy.types.Scene.forgecad_jet_enabled = bpy.props.BoolProperty(
        name="Enable Jet", default=False, update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_pos = bpy.props.FloatVectorProperty(
        name="Position", subtype="XYZ", unit="LENGTH", size=3,
        default=(-0.6, 0.0, 0.5), update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_dir = bpy.props.FloatVectorProperty(
        name="Direction", subtype="XYZ", size=3,
        default=(1.0, 0.0, 0.0), update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_radius_m = bpy.props.FloatProperty(
        name="Radius (m)", min=0.01, max=1.0, default=0.06, update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_speed_ms = bpy.props.FloatProperty(
        name="Speed (m/s)", min=0.0, max=50.0, default=8.0, update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_use_ambient = bpy.props.BoolProperty(
        name="Ambient Temp", default=True, update=_on_jet_props,
    )
    bpy.types.Scene.forgecad_jet_temp_c = bpy.props.FloatProperty(
        name="Temp (C)", min=-50.0, max=2000.0, default=20.0, update=_on_jet_props,
    )
    if globals().get("APP") is not None and APP.view is not None and APP.view.vis is not None:
        _sync_wind_smoke_props(APP.view.vis)
        _sync_jet_props(getattr(APP, "jets", ()), APP.config.ambient_c)

class Playback(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.playback", "Run"
    def execute(self, context):
        if APP.phase == Phase.READY:
            APP.start(); bpy.app.timers.register(APP.timer, first_interval=0.)
        elif APP.phase == Phase.RUNNING: APP.phase = Phase.PAUSED
        elif APP.phase == Phase.PAUSED: APP.phase = Phase.RUNNING
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ToggleWindViz(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_wind_viz", "Toggle Wind Visualization"
    mode: bpy.props.StringProperty()
    def execute(self, context):
        if self.mode == "streamlines": APP.wind_streamlines = not APP.wind_streamlines
        elif self.mode == "smoke": APP.wind_smoke = not APP.wind_smoke
        APP.refresh_wind_viz()
        return {"FINISHED"}

class SetWindDirection(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.set_wind_dir", "Set Wind Direction"
    delta: bpy.props.FloatProperty(default=0.)
    def execute(self, context):
        APP.set_wind_angle(180. if abs(self.delta - 180.) < 1e-3 else APP.wind_angle + self.delta)
        return {"FINISHED"}

class ToggleOrbit(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_orbit", "Toggle Camera Orbit"
    def execute(self, context):
        speed = APP.orbit_deg_s if abs(APP.orbit_deg_s) > 1e-6 else ORBIT_DEG_S
        APP.view.set_orbit(not APP.view.orbit_active, speed)
        APP.ensure_orbit_timer()
        return {"FINISHED"}

class HotRevox(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.hot_revox", "Re-Voxelize Now"
    def execute(self, context):
        APP.force_hot_revox()
        return {"FINISHED"}

class AddPrimitive(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.add_primitive", "Add Physics Primitive"
    kind: bpy.props.StringProperty(default="probe")
    def execute(self, context):
        if APP.spec is None:
            return {"CANCELLED"}
        c = tuple(float(v) for v in context.scene.cursor.location)
        if self.kind == "jet":
            APP.jets.append(make_jet(c, (1.0, 0.0, 0.0), 0.06, 8.0, None, True))
            APP.update_jets_live()
        elif self.kind == "heat":
            APP.heat_sources.append(make_heat_source(c, (0.15, 0.15, 0.15), 10000.0, None, True))
            if getattr(APP, "solver", None) is not None:
                APP.solver.set_primitives(heat_sources=APP.heat_sources)
            APP.view.update_primitives(APP.heat_sources, APP.outlets, APP.porous_zones, APP.species_sources)
        elif self.kind == "outlet":
            APP.outlets.append(make_outlet(c, (1.0, 0.0, 0.0), 0.18, -60.0, True))
            if getattr(APP, "solver", None) is not None:
                APP.solver.set_primitives(outlets=APP.outlets)
            APP.view.update_primitives(APP.heat_sources, APP.outlets, APP.porous_zones, APP.species_sources)
        elif self.kind == "porous":
            APP.porous_zones.append(make_porous(c, (0.15, 0.25, 0.25), 25.0, 5.0, True))
            if getattr(APP, "solver", None) is not None:
                APP.solver.set_primitives(porous_zones=APP.porous_zones)
            APP.view.update_primitives(APP.heat_sources, APP.outlets, APP.porous_zones, APP.species_sources)
        elif self.kind == "species":
            APP.species_sources.append(make_species(c, 0.12, 4.0, 1e-4, True))
            if getattr(APP, "solver", None) is not None:
                APP.solver.set_primitives(species_sources=APP.species_sources)
            APP.view.update_primitives(APP.heat_sources, APP.outlets, APP.porous_zones, APP.species_sources)
        elif self.kind == "probe":
            APP.probes.append(Probe(c, f"P{len(APP.probes) + 1}"))
            APP.view.update_probes(APP.probes)
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ToggleSlice(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.toggle_slice", "Toggle 2D Cut-Plane"
    def execute(self, context):
        if APP.slice_spec is None:
            APP.slice_spec = SliceSpec("z", 0.25, "speed", True)
        else:
            APP.slice_spec = replace(APP.slice_spec, enabled=not APP.slice_spec.enabled)
        if APP.last_data is not None and getattr(APP, "grid", None) is not None:
            APP.view.update_slice(APP.grid, APP.last_data, APP.slice_spec, scale_ms=APP.solver.scale)
        APP.view.ui.tag_redraw()
        return {"FINISHED"}

class ExportVtkOp(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.export_vtk", "Export VTK Snapshot"
    def execute(self, context):
        if APP.last_data is None or getattr(APP, "grid", None) is None:
            return {"CANCELLED"}
        dest = project(f"_view/{APP.spec.name}_f{APP.frame}.vtk")
        export_vtk_snapshot(dest, APP.grid, APP.last_data, APP.config, scale_ms=APP.solver.scale)
        return {"FINISHED"}

class GroundAlign(bpy.types.Operator):
    bl_idname, bl_label = "forgecad.ground_align", "Ground & Align to Wind"
    def execute(self, context):
        if APP.view is None or not APP.view.bodies:
            return {"CANCELLED"}
        pts = []
        for ob in APP.view.bodies:
            for v in ob.bound_box:
                pts.append(ob.matrix_world @ Vector(v))
        min_z = min(p.z for p in pts)
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        for ob in APP.view.bodies:
            ob.location.x -= cx
            ob.location.y -= cy
            ob.location.z -= min_z
        bpy.context.view_layer.update()
        APP.view.area.tag_redraw()
        return {"FINISHED"}

class Sidebar(bpy.types.Panel):
    bl_idname, bl_label, bl_category, bl_space_type, bl_region_type = "FORGECAD_PT_panel", "ForgeCAD", "ForgeCAD", "VIEW_3D", "UI"
    def draw(self, context):
        layout = self.layout
        if APP.spec is None:
            layout.label(text="Waiting for scene..."); return
        layout.label(text=APP.spec.name)
        if APP.phase == Phase.FINISHED:
            layout.label(text="Finished")
        else:
            lbl = {Phase.READY: "Start", Phase.RUNNING: "Pause", Phase.PAUSED: "Resume"}[APP.phase]
            layout.operator(Playback.bl_idname, text=lbl, icon="PAUSE" if APP.phase == Phase.RUNNING else "PLAY")
        layout.label(text=f"Frame {APP.frame}")
        layout.label(text=f"Solved {(APP.frame - 1) / APP.config.fps if APP.frame else 0.:.2f} s")
        box = layout.box(); box.label(text="Wind Visualization")
        box.operator(ToggleWindViz.bl_idname, text="Streamlines", depress=APP.wind_streamlines, icon="FORCE_WIND").mode = "streamlines"
        box.operator(ToggleWindViz.bl_idname, text="Smoke Tracer", depress=APP.wind_smoke, icon="VOLUME_DATA").mode = "smoke"
        if hasattr(context.scene, "forgecad_wind_smoke_color"):
            row = box.row(align=True)
            row.prop(context.scene, "forgecad_wind_smoke_color", text="")
            row.prop(context.scene, "forgecad_wind_smoke_opacity", text="Opacity", slider=True)
        if not APP.calm and APP.wind_speed > 0.:
            box.label(text=f"Wind {APP.wind_speed:.1f} m/s @ {APP.wind_angle:.0f} deg")
            row = box.row(align=True)
            for txt, val in (("-45", -45.), ("180", 180.), ("+45", 45.)):
                row.operator(SetWindDirection.bl_idname, text=txt).delta = val
        if hasattr(context.scene, "forgecad_jet_enabled"):
            jbox = layout.box(); jbox.label(text="Forced-Air Jet")
            jbox.prop(context.scene, "forgecad_jet_enabled", text="Enabled")
            if context.scene.forgecad_jet_enabled:
                jbox.prop(context.scene, "forgecad_jet_pos", text="Pos")
                jbox.prop(context.scene, "forgecad_jet_dir", text="Dir")
                jbox.prop(context.scene, "forgecad_jet_radius_m", text="Radius (m)")
                jbox.prop(context.scene, "forgecad_jet_speed_ms", text="Speed (m/s)")
                jbox.prop(context.scene, "forgecad_jet_use_ambient", text="Ambient Temp")
                if not context.scene.forgecad_jet_use_ambient:
                    jbox.prop(context.scene, "forgecad_jet_temp_c", text="Temp (C)")
        cad = layout.box(); cad.label(text="CAD Prep & Live Edit")
        cad.operator(GroundAlign.bl_idname, text="Ground & Align to Wind", icon="SNAP_ON")
        cad.operator(HotRevox.bl_idname, text="Re-Voxelize Now", icon="MOD_REMESH")
        if getattr(APP, "last_hot_revox_ms", 0.0) > 0.0:
            cad.label(text=f"Hot Re-Vox: {APP.last_hot_revox_ms:.1f} ms")
        pbox = layout.box(); pbox.label(text="Physics Primitives & Probes")
        r1 = pbox.row(align=True)
        r1.operator(AddPrimitive.bl_idname, text="+Jet").kind = "jet"
        r1.operator(AddPrimitive.bl_idname, text="+Heat").kind = "heat"
        r1.operator(AddPrimitive.bl_idname, text="+Outlet").kind = "outlet"
        r2 = pbox.row(align=True)
        r2.operator(AddPrimitive.bl_idname, text="+Porous").kind = "porous"
        r2.operator(AddPrimitive.bl_idname, text="+Species").kind = "species"
        r2.operator(AddPrimitive.bl_idname, text="+Probe").kind = "probe"
        s_on = APP.slice_spec is not None and APP.slice_spec.enabled
        pbox.operator(ToggleSlice.bl_idname, text="2D Cut-Plane: On" if s_on else "2D Cut-Plane: Off", depress=s_on, icon="MOD_BOOLEAN")
        pbox.operator(ExportVtkOp.bl_idname, text="Export VTK Snapshot", icon="EXPORT")
        rep = getattr(APP, "last_probe_report", None)
        if rep is not None:
            pbox.label(text=f"Drag {rep['drag_n']:.2f} N | Lift {rep['lift_n']:.2f} N")
            pbox.label(text=f"Mass Flow {rep['mass_flow_kgs']:.3f} kg/s")
            for pr in rep["probes"][:4]:
                pbox.label(text=f"{pr['name']}: {pr['speed_ms']:.2f} m/s, {pr['temp_c']:.1f} C, {pr['pressure_pa']:+.1f} Pa")
        cam = layout.box(); cam.label(text="Camera")
        cam.operator(ToggleOrbit.bl_idname, text="Orbit On" if APP.view.orbit_active else "Orbit Off",
                     depress=APP.view.orbit_active, icon="ORIENTATION_GIMBAL")

def dock_window() -> bool:
    if sys.platform != "win32": return True
    import ctypes
    from ctypes import wintypes
    u32, work, found, pid = ctypes.windll.user32, wintypes.RECT(), [], os.getpid()
    u32.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0)
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner)); u32.GetClassNameW(hwnd, name, 64)
        if owner.value == pid and name.value == "GHOST_WindowClass" and u32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    u32.EnumWindows(visit, 0)
    if not found: return False
    hwnd = found[0]
    if u32.IsZoomed(hwnd) or u32.IsIconic(hwnd): u32.ShowWindow(hwnd, 9)
    width, height = work.right - work.left, work.bottom - work.top
    x, y, w, h = work.left + width // WORK_AREA_SHARE, work.top, width - width // WORK_AREA_SHARE, height
    outer, frame = wintypes.RECT(), wintypes.RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(outer))
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)):
        frame = outer
    l, t, r, b = frame.left - outer.left, frame.top - outer.top, outer.right - frame.right, outer.bottom - frame.bottom
    u32.SetWindowPos(hwnd, 0, x - l, y - t, w + l + r, h + t + b, 0x0014)
    print(f"Window {x} {y} {w}x{h} in work area {work.left} {work.top} {work.right} {work.bottom}", flush=True)
    return True

def setup_ui(view: View, show_panel: bool = False) -> float | None:
    screen = view.window.screen
    for area in [a for a in screen.areas if a.type != "VIEW_3D"]:
        with bpy.context.temp_override(window=view.window, screen=screen, area=area):
            bpy.ops.screen.area_close()
    with bpy.context.temp_override(window=view.window, screen=screen, area=view.area, region=view.region):
        if hasattr(screen, "show_statusbar"):
            screen.show_statusbar = False
        view.space.show_region_toolbar = False
        view.space.show_region_tool_header = False
        view.space.show_region_ui = bool(show_panel)
        if show_panel:
            try:
                next(r for r in view.area.regions if r.type == "UI").active_panel_category = Sidebar.bl_category
            except (AttributeError, TypeError, StopIteration):
                pass
    view.area.tag_redraw()
    return None if dock_window() else 0.05

def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ForgeCAD")
    p.add_argument("target", nargs="?")
    p.add_argument("--cell", type=float, default=Config().cell_mm)
    p.add_argument("--material", default=None)
    p.add_argument("--temperature", type=float, default=None)
    for flag in ("calm", "start", "wind-streamlines", "wind-smoke", "panel", "no-refine", "auto-ground", "align-wind"):
        p.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--units", default="auto", choices=("auto", "m", "mm", "cm", "in"))
    p.add_argument("--min-wall-cells", type=int, default=1, metavar="0..3")
    p.add_argument("--wind-angle", type=float, default=None)
    p.add_argument("--wind-speed", type=float, default=None)
    p.add_argument("--jet", action="append", default=[], metavar="X,Y,Z,DX,DY,DZ,R,SPEED[,TEMP_C]")
    p.add_argument("--heat-source", action="append", default=[], metavar="X,Y,Z,RX,RY,RZ,WATTS[,TARGET_C]")
    p.add_argument("--outlet", action="append", default=[], metavar="X,Y,Z,DX,DY,DZ,R,DP_PA")
    p.add_argument("--porous", action="append", default=[], metavar="X,Y,Z,RX,RY,RZ,DARCY,FORCHHEIMER")
    p.add_argument("--species", action="append", default=[], metavar="X,Y,Z,R,RATE[,DIFFUSIVITY]")
    p.add_argument("--move-body", action="append", default=[], metavar="NAME:VX,VY,VZ[,WX,WY,WZ]")
    p.add_argument("--body-material", action="append", default=[], metavar="NAME:MATERIAL")
    p.add_argument("--probe", action="append", default=[], metavar="X,Y,Z[,NAME]")
    p.add_argument("--slice", default=None, metavar="AXIS=POS[,FIELD]")
    p.add_argument("--probe-csv", type=Path, default=None, metavar="PATH")
    p.add_argument("--export-vtk", type=Path, default=None, metavar="PATH")
    p.add_argument("--wind-smoke-color", default=None, metavar="R,G,B|#RRGGBB")
    p.add_argument("--wind-smoke-opacity", type=float, default=None, metavar="0..1")
    p.add_argument("--view-azimuth", type=float, default=None)
    p.add_argument("--view-elevation", type=float, default=None)
    p.add_argument("--view-distance-scale", type=float, default=None)
    p.add_argument("--orbit", type=float, default=None, metavar="DEG_PER_SEC")
    p.add_argument("--shot", type=Path)
    p.add_argument("--shot-at", nargs=2, action="append", default=[], metavar=("FRAME", "PATH"))
    p.add_argument("--stop-at", type=int)
    p.add_argument("--wall", type=float, metavar="SECONDS")
    p.add_argument("--serve", nargs="?", const=47420, type=int, default=None, metavar="PORT")
    p.add_argument("--profile", type=Path, default=None, metavar="PATH")
    p.add_argument("--record-dir", type=Path, default=None, metavar="DIR")
    p.add_argument("--record-every", type=int, default=1, metavar="N")
    p.add_argument("--record-warmup", type=int, default=0, metavar="N")
    p.add_argument("--record-width", type=int, default=None, metavar="PX")
    p.add_argument("--record-height", type=int, default=None, metavar="PX")
    raw = list(argv if argv is not None else sys.argv[sys.argv.index("--") + 1:])
    norm_raw = []
    i = 0
    while i < len(raw):
        if raw[i] in ("--jet", "--heat-source", "--outlet", "--porous", "--species", "--move-body", "--body-material", "--probe", "--slice") and i + 1 < len(raw):
            norm_raw.append(f"{raw[i]}={raw[i + 1]}")
            i += 2
        else:
            norm_raw.append(raw[i])
            i += 1
    args = p.parse_args(norm_raw)
    if args.target:
        mesh = project(args.target)
        valid_exts = SUPPORTED_MESH_EXTS | CAD_BREP_EXTS
        if mesh.suffix.lower() not in valid_exts or not mesh.is_file():
            p.error(f"Pass a supported mesh/CAD file ({', '.join(sorted(valid_exts))})")
        args.mesh = mesh
    elif args.serve is not None:
        args.mesh = None
    else:
        p.error("Pass a supported mesh/CAD file")
    if not (0 <= args.min_wall_cells <= 3):
        p.error("--min-wall-cells must be between 0 and 3")
    if args.temperature is not None and not math.isfinite(args.temperature):
        p.error("Temperature must be finite")
    if args.wind_angle is not None and not math.isfinite(args.wind_angle):
        p.error("Wind angle must be finite")
    if args.cell <= 0. or not math.isfinite(args.cell) or args.cell >= 400.:
        p.error("Cell size must be positive, finite, and finer than 400 mm")
    if args.wall is not None and (args.wall <= 0. or not math.isfinite(args.wall)):
        p.error("Wall-clock limit must be positive and finite")
    if args.wind_speed is not None and (args.wind_speed < 0. or not math.isfinite(args.wind_speed)):
        p.error("Wind speed must be non-negative and finite")
    if args.view_distance_scale is not None and (args.view_distance_scale <= 0. or not math.isfinite(args.view_distance_scale)):
        p.error("--view-distance-scale must be positive and finite")
    if args.orbit is not None and not math.isfinite(args.orbit):
        p.error("Orbit speed must be finite")
    if args.record_every < 1:
        p.error("--record-every must be >= 1")
    if args.record_warmup < 0:
        p.error("--record-warmup must be >= 0")
    if args.record_width is not None and args.record_width < 16:
        p.error("--record-width must be >= 16")
    if args.record_height is not None and args.record_height < 16:
        p.error("--record-height must be >= 16")
    if args.wind_smoke_color is not None:
        raw_c = args.wind_smoke_color.strip()
        try:
            if raw_c.startswith("#") and len(raw_c) == 7:
                rgb = [int(raw_c[k:k + 2], 16) / 255.0 for k in (1, 3, 5)]
            else:
                rgb = [float(x) for x in raw_c.split(",")]
                if len(rgb) != 3: raise ValueError
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in rgb): raise ValueError
            args.wind_smoke_color = tuple(rgb)
        except ValueError:
            p.error("--wind-smoke-color must be R,G,B in 0..1 or #RRGGBB")
    if args.wind_smoke_opacity is not None and (not math.isfinite(args.wind_smoke_opacity) or not (0.0 <= args.wind_smoke_opacity <= 1.0)):
        p.error("--wind-smoke-opacity must be in 0..1")
    parsed_jets = []
    for raw_j in args.jet:
        try:
            parsed_jets.append(parse_jet_cli(raw_j))
        except ValueError as exc:
            p.error(f"--jet {raw_j!r}: {exc}")
    args.jets = tuple(parsed_jets)
    for attr, raw_list, fn, flag in (
        ("heat_sources", args.heat_source, parse_heat_source_cli, "--heat-source"),
        ("outlets", args.outlet, parse_outlet_cli, "--outlet"),
        ("porous_zones", args.porous, parse_porous_cli, "--porous"),
        ("species_sources", args.species, parse_species_cli, "--species"),
    ):
        parsed = []
        for item_str in raw_list:
            try:
                parsed.append(fn(item_str))
            except ValueError as exc:
                p.error(f"{flag} {item_str!r}: {exc}")
        setattr(args, attr, tuple(parsed))
    parsed_motions = []
    for raw_m in args.move_body:
        try:
            parsed_motions.append(parse_move_body_cli(raw_m))
        except ValueError as exc:
            p.error(f"--move-body {raw_m!r}: {exc}")
    args.body_motions = tuple(parsed_motions)
    bmats = {}
    for raw_bm in args.body_material:
        if ":" not in raw_bm:
            p.error(f"--body-material {raw_bm!r}: expected NAME:MATERIAL")
        bn, bm = raw_bm.split(":", 1)
        bmats[bn.strip()] = bm.strip()
    args.body_materials = bmats
    parsed_probes = []
    for raw_p in args.probe:
        try:
            parsed_probes.append(parse_probe_cli(raw_p))
        except ValueError as exc:
            p.error(f"--probe {raw_p!r}: {exc}")
    args.probes = tuple(parsed_probes)
    if args.slice is not None:
        try:
            args.slice_spec = parse_slice_cli(args.slice)
        except ValueError as exc:
            p.error(f"--slice {args.slice!r}: {exc}")
    else:
        args.slice_spec = None
    return args
