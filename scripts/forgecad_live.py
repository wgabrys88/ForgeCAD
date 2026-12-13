"""ForgeCAD Blender viewer and frame-synchronized GPU runner."""

import argparse
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".warp"))

from forgecad import config  # noqa: E402
from forgecad.engine import Engine, wp  # noqa: E402
from scan_mesh import attach  # noqa: E402
from show_build import build_scene, clear_objects  # noqa: E402

parser = argparse.ArgumentParser(prog="ForgeCAD")
parser.add_argument("build", type=Path)
for option in ("wind", "blower", "heat", "fire", "gravity", "start", "write-back", "arrows"):
    parser.add_argument("--" + option, action="store_true")
parser.add_argument("--cell", type=float, default=config.WIND_CELL_MM)
parser.add_argument("--view", type=float, nargs=8, default=config.LIVE_VIEW)
parser.add_argument("--tracers", type=int, default=config.LIVE_TRACERS)
parser.add_argument("--stop-at", type=int)
parser.add_argument("--shot", type=Path)
parser.add_argument("--align", action="store_true")
parser.add_argument("--still", type=Path)
parser.add_argument("--gpu", choices=("CUDA", "OPTIX"), default="CUDA")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
STATE = {"stop": False, "save": False, "quit": False, "status": "idle"}


def dismiss_splash():
    prefs = bpy.context.preferences
    prefs.view.show_splash = False
    if prefs.is_dirty:
        prefs.is_dirty = False
    for window in list(bpy.context.window_manager.windows):
        screen = window.screen
        areas = [area.type for area in screen.areas] if screen else []
        if "VIEW_3D" not in areas and len(bpy.context.window_manager.windows) > 1:
            with bpy.context.temp_override(window=window):
                bpy.ops.wm.window_close()


def _die():
    import os
    import traceback
    text = traceback.format_exc()
    sys.stderr.write(text)
    LIVE.log.write(text)
    LIVE.log.flush()
    LIVE.log.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def _world(scene):
    scene.render.engine = "BLENDER_EEVEE"
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(config.SUN_ELEVATION_DEG)
    sky.sun_rotation = math.radians(config.SUN_ROTATION_DEG)
    back = nodes.new("ShaderNodeBackground")
    back.inputs["Strength"].default_value = config.SUN_STRENGTH
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(sky.outputs["Color"], back.inputs["Color"])
    links.new(back.outputs["Background"], out.inputs["Surface"])


def _cycles_devices(kind):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = kind
    prefs.refresh_devices()
    names = []
    for device in prefs.devices:
        device.use = device.type == kind
        if device.use:
            names.append(device.name)
    print(f"render_device={kind} gpus={','.join(names)}", flush=True)
    return names


def _render_still(path, kind):
    scene = bpy.context.scene
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    view = area.spaces.active.region_3d
    camera = bpy.data.objects.new("still", bpy.data.cameras.new("still"))
    scene.collection.objects.link(camera)
    camera.matrix_world = view.view_matrix.inverted()
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = config.STILL_SAMPLES
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    _cycles_devices(kind)
    scene.render.filepath = str(path)
    scene.render.image_settings.file_format = "PNG"
    started = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print(f"STILL device={kind} seconds={time.perf_counter() - started:.2f}", flush=True)


dismiss_splash()


def temperature_color(t):
    scale, *rgb = np.array(config.TEMP_PALETTE).T
    return np.column_stack([np.interp(t, scale, c) for c in rgb] + [np.ones(len(t))]).astype(np.float32)


def _cmap(s):
    """Dark below DEAD, green to bright above. s is speed / free stream."""
    s = np.asarray(s, dtype=np.float64)
    dark = s < config.DEAD
    td = np.divide(s, config.DEAD, out=np.zeros_like(s), where=dark)
    tb = np.minimum(1.0, np.maximum(0.0, s - config.DEAD))
    lo, hi, g0 = config.CMAP_LO, config.CMAP_HI, config.CMAP_DARK_G
    return np.stack((np.where(dark, 0.0, lo[0] + hi[0] * tb), np.where(dark, g0 * td, lo[1] + hi[1] * tb),
                     np.where(dark, 0.0, lo[2] + hi[2] * tb), np.ones_like(s)), 1).astype(np.float32)


def _sheet_index(wind, axis, plane):
    lo, n, dx = wind.lo_mm, wind.n, wind.dx_mm
    i_plane = int(np.floor((plane - lo[axis]) / dx))
    if not 0 <= i_plane < n[axis]:
        return None
    box0, box1 = wind.blo - config.AIR_PAD_MM, wind.bhi + config.AIR_PAD_MM
    a, b = [k for k in (0, 1, 2) if k != axis]
    ia = np.arange(int(n[a]))
    ib = np.arange(int(n[b]))
    ca, cb = lo[a] + (ia + 0.5) * dx, lo[b] + (ib + 0.5) * dx
    ia, ib = ia[(ca >= box0[a]) & (ca <= box1[a])], ib[(cb >= box0[b]) & (cb <= box1[b])]
    aa, bb = np.meshgrid(ia, ib, indexing="ij")
    idx = np.empty((aa.size, 3), np.int32)
    idx[:, axis], idx[:, a], idx[:, b] = i_plane, aa.ravel(), bb.ravel()
    return idx


def _quad_coords(idx, lo, dx, plane, axis):
    a, b = [k for k in (0, 1, 2) if k != axis]
    co = np.zeros((len(idx), 4, 3), dtype=np.float64)
    co[:, :, axis] = plane / 1000.0
    a0, a1 = (lo[a] + idx[:, a] * dx) / 1000.0, (lo[a] + (idx[:, a] + 1) * dx) / 1000.0
    b0, b1 = (lo[b] + idx[:, b] * dx) / 1000.0, (lo[b] + (idx[:, b] + 1) * dx) / 1000.0
    co[:, 0, a], co[:, 0, b] = a0, b0
    co[:, 1, a], co[:, 1, b] = a1, b0
    co[:, 2, a], co[:, 2, b] = a1, b1
    co[:, 3, a], co[:, 3, b] = a0, b1
    return [(co[i, j, 0], co[i, j, 1], co[i, j, 2]) for i in range(len(idx)) for j in range(4)]


def _arrow_coords(idx, lo, dx, plane, axis, u, solid):
    a, b = [k for k in (0, 1, 2) if k != axis]
    c = np.zeros((len(idx), 3), dtype=np.float64)
    c[:, axis] = plane / 1000.0 + config.ARROW_OFFSET_M
    c[:, a] = (lo[a] + (idx[:, a] + 0.5) * dx) / 1000.0
    c[:, b] = (lo[b] + (idx[:, b] + 0.5) * dx) / 1000.0
    vel = np.stack((u[idx[:, 2], idx[:, 1], idx[:, 0], a], u[idx[:, 2], idx[:, 1], idx[:, 0], b]), 1)
    nvel = np.linalg.norm(vel, axis=1)
    length = np.where(solid[idx[:, 2], idx[:, 1], idx[:, 0]], 0.0, config.ARROW_SHAPE[0] * (dx / 1000.0) * np.minimum(nvel / config.U_LB, 1.0))
    d = np.zeros_like(vel)
    ok = nvel > 1e-12
    d[ok] = vel[ok] / nvel[ok, None]
    p = np.column_stack((-d[:, 1], d[:, 0]))
    width, back = config.ARROW_SHAPE[1] * length, config.ARROW_SHAPE[2] * length
    tri = np.repeat(c[:, None, :], 3, axis=1)
    tri[:, 0, a] += d[:, 0] * length
    tri[:, 0, b] += d[:, 1] * length
    tri[:, 1, a] += -d[:, 0] * back + p[:, 0] * width
    tri[:, 1, b] += -d[:, 1] * back + p[:, 1] * width
    tri[:, 2, a] += -d[:, 0] * back - p[:, 0] * width
    tri[:, 2, b] += -d[:, 1] * back - p[:, 1] * width
    return tri.reshape(-1)


def _mesh(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    attr = mesh.color_attributes.new("speed", type="FLOAT_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = attr
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, attr


class Glyphs:
    def __init__(self, particles):
        self.p = particles
        # Two perpendicular profiles, each a triangular tip and a short shaft.
        n = particles.size * 14
        faces = [(j, j+1, j+2) for j in range(0, n, 7)]
        faces += [(j, j+1, j+2, j+3) for j in range(3, n, 7)]
        self.obj, self.attr = _mesh("Air motion", [(0, 0, 0)] * n, faces)

    def update(self):
        p = self.p
        x, u, elapsed = p.read()
        speed = np.linalg.norm(u, axis=1)
        active = speed >= config.MARKER_MIN_MS
        d = np.divide(u, speed[:, None], out=np.zeros_like(u), where=active[:, None])
        r = np.cross(d, np.eye(3, dtype=np.float32)[np.argmin(abs(d), axis=1)])
        r *= (config.MARKER_RADIUS_MM / 1000) / np.where(active, np.linalg.norm(r, axis=1), 1)[:, None]
        tail = x - d * (config.MARKER_LENGTH_MM / 1000)
        neck = x + (tail - x) * config.MARKER_HEAD
        verts = []
        for w in (r, np.cross(d, r)):
            t = w * config.MARKER_SHAFT
            verts.extend((x, neck+w, neck-w, neck+t, tail+t, tail-t, neck-t))
        mesh = self.obj.data
        mesh.vertices.foreach_set("co", np.stack(verts, 1).ravel())
        s = np.minimum(speed[:, None] / config.REFERENCE_MS, 1)
        rgb = (1-s) * np.float32(config.MARKER_SLOW) + s * np.float32(config.MARKER_FAST)
        rgba = np.concatenate((np.repeat(rgb, 6, 0), np.repeat(rgb, 8, 0)))
        self.attr.data.foreach_set("color", rgba.ravel())
        mesh.update()
        return int(active[:p.count].sum()), elapsed


class Live:
    def __init__(self):
        self.physics = [k.capitalize() for k in ("wind", "blower", "heat", "fire", "gravity") if getattr(args, k)]
        self.engine = Engine(args.build.resolve(), args.cell, args.tracers, args.wind, args.heat, args.blower, args.fire, args.arrows, args.gravity)
        clear_objects()
        build_scene(self.engine.build)
        attach(self.engine.build, args.align)
        bpy.context.view_layer.objects.active = bpy.data.objects[self.engine.build.boxes[0].name]
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, config.FRAME_END
        scene.render.fps = config.LIVE_FPS
        scene.frame_set(1)
        self.dyn = {e.name: e.centre[2] for e in self.engine.build.boxes if e.dynamic}
        if args.gravity:
            self._bodies()
        self.carry = 0.0
        self.glyphs = Glyphs(self.engine.particles) if self.engine.particles else None
        self.hot = bool(self.engine.thermal)
        self.sheets = True
        self.map, self.base = [], {}
        self.skipped = []
        centre = self.engine.build.regions[0].centre
        for name, axis, plane in (("slice_y", 1, centre[1]), ("slice_z", 2, centre[2])):
            idx = _sheet_index(self.engine, axis, plane)
            if idx is None:
                self.skipped.append(name)
                continue
            n = len(idx)
            obj, attr = _mesh(name, _quad_coords(idx, self.engine.lo_mm, self.engine.dx_mm, plane, axis),
                              [(i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3) for i in range(n)])
            aobj, aattr = _mesh("arrow_" + name[-1], [(0.0, 0.0, 0.0)] * (n * 3), [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(n)])
            aattr.data.foreach_set("color", list(config.ARROW_RGBA) * (n * 3))
            self.map.append((idx, axis, plane, obj, attr, aobj))
            self.base[obj.name] = np.array([v.co[:] for v in obj.data.vertices]).reshape(-1, 4, 3)
        self.simulated = {}
        self.pending, self.wall, self.t0 = False, 0.0, None
        self.peak = 0
        log_dir = ROOT / "out"
        log_dir.mkdir(exist_ok=True)
        self.log = (log_dir / "live.log").open("w", encoding="utf-8")
        self.set_label(f"ForgeCAD: press Start | GPU {self.engine.device.name}")
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    sp = area.spaces.active
                    sp.overlay.show_overlays = False
                    sp.show_gizmo = False
                    scanned = bpy.data.objects.get("scan") is not None
                    sp.shading.type = "MATERIAL" if scanned else "SOLID"
                    sp.shading.color_type = "VERTEX"
                    sp.shading.show_backface_culling = False
                    sp.region_3d.view_perspective = "PERSP"
                    sp.region_3d.view_location = args.view[:3]
                    sp.region_3d.view_rotation = args.view[3:7]
                    sp.region_3d.view_distance = args.view[7]
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
        _world(scene)
        _cycles_devices("CUDA")
        if bpy.data.objects.get("scan"):
            for *_, sheet, _, arrows in self.map:
                sheet.hide_set(True)
                arrows.hide_set(True)

    def set_label(self, text):
        STATE["status"] = text
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type == "UI":
                            region.tag_redraw()

    def geometry(self):
        """Entry poses: min corner (mm) of the unrotated box and rotation w x y z (w >= 0)."""
        pos = {}
        graph = bpy.context.evaluated_depsgraph_get()
        for e in self.engine.build.boxes:
            m = bpy.data.objects[e.name].evaluated_get(graph).matrix_world
            t, q = m.translation, m.to_quaternion()
            if q.w < 0:
                q.negate()
            pos[e.name] = (t.x * 1000 - e.dx / 2, t.y * 1000 - e.dy / 2, t.z * 1000 - e.dz / 2, *q)
        return pos

    def update(self):
        """Lockstep: show the frame the GPU finished, step Blender one frame, hand over the new poses."""
        w = self.engine
        if self.pending and not w.done.is_complete:
            return
        if self.t0 is None:
            self.t0 = time.perf_counter()
        if self.pending:
            self.pending = False
            self.wall = time.perf_counter() - self.tick
            self.apply()
            if STATE["stop"] or STATE["save"]:
                self.save(args.write_back or STATE["save"])
                STATE["save"] = False
            if STATE["stop"]:
                return

        if STATE["stop"]:
            return
        if w.steps:
            bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        self.carry += 1.0 / config.LIVE_FPS
        n = int(self.carry / w.dt)
        self.carry -= n * w.dt
        self.tick = time.perf_counter()
        self.simulated = self.geometry()
        w.set_geometry(self.simulated)
        w.advance(n)
        self.pending = True

    def apply(self):
        glyph_start = time.perf_counter()
        count, marker_ms = self.glyphs.update() if self.glyphs else (0, 0.0)
        glyph_ms = (time.perf_counter() - glyph_start) * 1000
        w = self.engine
        frame = bpy.context.scene.frame_current
        started = time.perf_counter()
        u, solid, _ = w._field()
        if frame == 1:
            bpy.context.view_layer.objects.active = None
        self.regions = w.measure(u, solid)
        still = next(iter(self.regions.values()))["still"] if self.regions else None
        rho = w.live_rho.numpy()[~solid.ravel()]
        nan = int((~np.isfinite(rho)).sum())
        low = rho.min()
        self.peak = max(self.peak, w.device.total_memory - w.device.free_memory)
        pool = wp.get_mempool_used_mem_high(w.device)
        self.last = u, solid
        self._paint(u, solid)
        ms = (time.perf_counter() - started) * 1000
        sim_t = w.steps * w.dt
        blender_t = frame / config.LIVE_FPS
        status = [", ".join(self.physics) or "Still air", f"Frame {frame}   {sim_t:.4f} s", f"{w.steps} steps   {self.wall:.3f} s/frame",
                  f"{w.cells:,} cells   {w.dx_mm:g} mm", f"{w.solid_cells:,} solid   {count} particles",
                  f"{pool / 2**20:.1f} MiB Warp", w.device.name]
        if w.thermal:
            status.append("Region    Still    Mean / peak C")
        for name, d in self.regions.items():
            label = f"{name}  {d['still']:.1%} still"
            if w.thermal:
                label += f"  {d['mean_C']:.0f} / {d['max_C']:.0f} C"
            status.append(label)
        status += [name + " outside grid" for name in self.skipped]
        self.metrics = w.thermal.report() if w.thermal else {}
        if w.thermal:
            self.metrics.update(gas_C=w.temperature[~solid].max(), solid_C=w.matrix_C.ravel()[w.eps < 1].max(),
                                max_ms=np.linalg.norm(u, axis=-1).max() * w.ul)
            status.append(f"Gas {self.metrics['gas_C']:.1f} C   Solid {self.metrics['solid_C']:.1f} C")
        if w.fire:
            oxygen = w.thermal.O.numpy()
            if not np.isfinite(oxygen).all() or oxygen.min() < 0:
                raise FloatingPointError("Invalid oxygen inventory")
            m = self.metrics
            status += [f"{m['Q_W']/1000:.3f} kW   {m['fuel_kg_h']:.3f} kg/h",
                       f"O2 consumed {1000*m['O2_burn_kg']:.3f} g", f"Energy error {m['energy_pct']:.4f}%"]
        self.metrics.update(w.port_metrics())
        for name in w.ports:
            status.append(f"{name} {self.metrics[name+'.m3_h']:.2f} m3/h   {self.metrics[name+'.tip_ms']:.2f} m/s")
        if args.gravity:
            for name in self.dyn:
                status.append(f"{name}   z {bpy.data.objects[name].matrix_world.translation.z * 1000:.3f} mm")
        self.set_label(" | ".join(status))
        line = (f"STATUS frame={frame} steps={w.steps} sim_t={sim_t:.10f} gap={blender_t - sim_t:.10e} "
                f"still={still} solid={w.solid_cells} cells={w.cells} rho_min={low:.7f} nan={nan} "
                f"pool_MiB={pool / 2**20:.2f} device_MiB={self.peak / 2**20:.2f} elapsed={time.perf_counter()-self.t0:.3f}")
        self.metrics.update({f"{name}.{key}": val for name, stats in self.regions.items() for key, val in stats.items()})
        line += "".join(f" {k}={v:.9g}" for k, v in self.metrics.items())
        print(line, flush=True)
        map_line = f"MAP ms={ms:.3f} wall={self.wall:.4f} marker_ms={marker_ms:.6f} glyph_ms={glyph_ms:.5f}"
        print(map_line, flush=True)
        self.log.write(line + "\n" + map_line + "\n")
        if args.gravity and self.dyn:
            scene = bpy.context.scene
            sub = scene.rigidbody_world.substeps_per_frame
            g = abs(scene.gravity.z) * 1000.0
            dtb = 1.0 / (scene.render.fps * sub)
            nsub = (frame - 1) * sub
            for name, z0 in self.dyn.items():
                z_mm = bpy.data.objects[name].matrix_world.translation.z * 1000.0
                euler = z0 - g * dtb * dtb * nsub * (nsub + 1) / 2.0
                half = z0 - 0.5 * g * ((frame - 1) / scene.render.fps) ** 2
                body = (f"BODY name={name} frame={frame} z_mm={z_mm:.4f} "
                        f"euler_mm={euler:.4f} half_mm={half:.4f}")
                print(body, flush=True)
                self.log.write(body + "\n")
        if nan or low <= 0:
            raise FloatingPointError(line)
        if args.stop_at and frame >= args.stop_at:
            STATE["stop"] = True
            STATE["quit"] = True
        self.log.flush()

    def _bodies(self):
        scene = bpy.context.scene
        scene.gravity.z = -config.GRAVITY_MS2
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=win, area=area, region=region):
            for e in self.engine.build.boxes:
                if e.part.shape == "porous":
                    continue
                obj = bpy.data.objects[e.name]
                for other in bpy.context.view_layer.objects:
                    other.select_set(False)
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.rigidbody.object_add(type="ACTIVE" if e.dynamic else "PASSIVE")
                rb = obj.rigid_body
                rb.collision_shape = "MESH" if e.holes or e.part.shape == "tube" else "BOX"
                if rb.collision_shape == "MESH":
                    rb.mesh_source = "FINAL"
                for key, value in config.BODY_SETTINGS.items():
                    setattr(rb, key, value)
                if e.dynamic:
                    rb.mass = e.part.material.density * e.dx * e.dy * e.dz * 1e-9
                    for key, value in config.ACTIVE_SETTINGS.items():
                        setattr(rb, key, value)
            static = [e for e in self.engine.build.boxes if not e.dynamic]
            pad, thick = config.GROUND_MARGIN_MM, config.GROUND_THICK_MM
            x0, x1 = min(e.x for e in static) - pad, max(e.x + e.dx for e in static) + pad
            y0, y1 = min(e.y for e in static) - pad, max(e.y + e.dy for e in static) + pad
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=((x0 + x1) / 2000.0, (y0 + y1) / 2000.0, (config.GROUND_Z_MM - thick / 2) / 1000.0))
            ground = bpy.context.active_object
            ground.name = "ground"
            ground.dimensions = ((x1 - x0) / 1000.0, (y1 - y0) / 1000.0, thick / 1000.0)
            bpy.context.view_layer.update()
            mat = bpy.data.materials.new("ground")
            mat.diffuse_color = config.GROUND_RGBA
            ground.data.materials.append(mat)
            ground.color = mat.diffuse_color
            bpy.ops.rigidbody.object_add(type="PASSIVE")
            ground.rigid_body.collision_shape = "BOX"
            for key, value in config.BODY_SETTINGS.items():
                setattr(ground.rigid_body, key, value)
            pc = scene.rigidbody_world.point_cache
            pc.frame_start = scene.frame_start
            pc.frame_end = scene.frame_end
            print(f"CACHE {pc.frame_start} {pc.frame_end}", flush=True)

    def _paint(self, u, solid):
        sp = np.where(solid, 0.0, np.linalg.norm(u, axis=-1)) / config.U_LB
        w = self.engine
        if w.thermal:
            # Associate each visible surface vertex with its nearest occupied cell.
            if getattr(self, "surface_key", None) != w.vox_key:
                self.surface_key, self.surfaces = w.vox_key, []
                owner = w.owner.numpy()
                for i, e in enumerate(w.build.boxes, 1):
                    obj = bpy.data.objects[e.name]
                    cells = np.flatnonzero(owner == i)
                    if len(cells):
                        centres = np.stack(np.unravel_index(cells, w.n[::-1])[::-1], 1)
                        centres = (centres + 0.5) * w.dx_mm + w.lo_mm
                        points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices]) * 1000
                        near = [cells[np.argmin(np.sum((centres - p)**2, axis=1))] for p in points]
                        self.surfaces.append((obj.data, near))
            for mesh, near in self.surfaces:
                celsius = w.matrix_C.ravel()[near]
                rgb = temperature_color(celsius)
                mesh.color_attributes["surface"].data.foreach_set("color", rgb.ravel())
                mesh.attributes["celsius"].data.foreach_set("value", celsius.astype(np.float32))
                mesh.update()
        for idx, axis, plane, obj, attr, aobj in self.map:
            sub = tuple(idx.T[::-1])
            colors = temperature_color(w.temperature[sub]) if self.hot else _cmap(sp[sub])
            cols = np.repeat(colors, 4, axis=0)
            if w.thermal:
                # Leave empty and solid tiles open to see the model and arrows.
                show = ~solid[sub]
                if self.hot:
                    show &= w.temperature[sub] > config.AMBIENT_C + config.SHEET_DELTA_C
                else:
                    show &= sp[sub] * config.REFERENCE_MS > config.MARKER_MIN_MS
                vertices = self.base[obj.name]
                mid = vertices.mean(axis=1, keepdims=True)
                co = mid + (vertices - mid) * (show[:, None, None] * config.SHEET_FILL)
                obj.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
            attr.data.foreach_set("color", cols.reshape(-1).tolist())
            obj.data.update()
            aobj.data.vertices.foreach_set("co", _arrow_coords(idx, self.engine.lo_mm, self.engine.dx_mm, plane, axis, u, solid).tolist())
            aobj.data.update()

    def save(self, write):
        w = self.engine
        w.save(ROOT / "out" / "air.npz")
        if write:
            w.build.save_results(w.results(self.regions), self.simulated)
            self.set_label("Results saved | " + STATE["status"])


LIVE = Live()


def finish():
    try:
        dismiss_splash()
        if args.shot:
            args.shot.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.screen.screenshot(filepath=str(args.shot.resolve()), check_existing=False)
        if args.still:
            args.still.parent.mkdir(parents=True, exist_ok=True)
            _render_still(args.still, args.gpu)
        bpy.ops.wm.quit_blender()
    except Exception:
        _die()


class FORGECAD_OT_live(bpy.types.Operator):
    bl_idname = "forgecad.live_start"
    bl_label = "Start"
    _timer = None

    def invoke(self, context, event):
        STATE["stop"] = False
        STATE["quit"] = False
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(config.LIVE_TIMER_S, window=context.window)
        LIVE.set_label("running: GPU compiling kernels, first frame soon")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        try:
            if event.type == "ESC":
                STATE["stop"] = True
            if event.type == "TIMER" or (STATE["stop"] and not LIVE.pending):
                LIVE.update()
            if STATE["stop"] and not LIVE.pending:
                context.window_manager.event_timer_remove(self._timer)
                LIVE.set_label("stopped | " + STATE["status"])
                if STATE["quit"]:
                    context.area.tag_redraw()
                    bpy.app.timers.register(finish, first_interval=config.SHOT_DELAY_S)
                return {"CANCELLED"}
            return {"PASS_THROUGH"}
        except Exception:
            _die()


class FORGECAD_OT_stop(bpy.types.Operator):
    bl_idname = "forgecad.live_stop"
    bl_label = "Stop"

    def execute(self, context):
        STATE["stop"] = True
        return {"FINISHED"}


class FORGECAD_OT_save(bpy.types.Operator):
    bl_idname = "forgecad.live_save"
    bl_label = "Save results"

    @classmethod
    def poll(cls, context):
        return bool(LIVE.engine.steps)

    def execute(self, context):
        if LIVE.pending:
            STATE["save"] = True
        else:
            LIVE.save(True)
        return {"FINISHED"}


class FORGECAD_OT_poses(bpy.types.Operator):
    bl_idname = "forgecad.save_poses"
    bl_label = "Save edited poses"

    @classmethod
    def poll(cls, context):
        return not LIVE.pending

    def execute(self, context):
        poses = LIVE.geometry()
        if args.gravity:
            for name in LIVE.dyn:
                if poses[name] == LIVE.simulated.get(name):
                    del poses[name]
        LIVE.engine.build.save_poses(poses)
        self.report({"INFO"}, "Saved inputs. Reopen to rebuild derived geometry.")
        return {"FINISHED"}


class FORGECAD_OT_display(bpy.types.Operator):
    bl_idname = "forgecad.display"
    bl_label = "Switch display"
    field: bpy.props.BoolProperty()

    def execute(self, context):
        if self.field:
            LIVE.hot = not LIVE.hot
            if hasattr(LIVE, "last"):
                LIVE._paint(*LIVE.last)
        else:
            LIVE.sheets = not LIVE.sheets
            for *_, sheet, _, arrows in LIVE.map:
                sheet.hide_set(not LIVE.sheets)
                arrows.hide_set(not LIVE.sheets)
        return {"FINISHED"}


class FORGECAD_PT_live(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Item"
    bl_order = -1
    bl_label = "ForgeCAD live"

    def draw(self, context):
        row = self.layout.row()
        row.operator("forgecad.live_start", icon="PLAY")
        row.operator("forgecad.live_stop", icon="PAUSE")
        row = self.layout.row(align=True)
        row.operator("forgecad.live_save")
        row.operator("forgecad.save_poses")
        row = self.layout.row(align=True)
        if LIVE.engine.thermal:
            row.operator("forgecad.display", text="Show speed" if LIVE.hot else "Show temperature").field = True
        row.operator("forgecad.display", text="Hide slices" if LIVE.sheets else "Show slices").field = False
        col = self.layout.column(align=True)
        col.scale_y = config.PANEL_SCALE
        for line in STATE["status"].split(" | "):
            col.label(text=line)


for cls in (FORGECAD_OT_live, FORGECAD_OT_stop, FORGECAD_OT_save, FORGECAD_OT_poses, FORGECAD_OT_display, FORGECAD_PT_live):
    bpy.utils.register_class(cls)


def _start():
    try:
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        area.spaces.active.show_region_ui = True
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.forgecad.live_start("INVOKE_DEFAULT")
    except Exception:
        _die()


if args.start:
    bpy.app.timers.register(_start, first_interval=config.START_DELAY_S)
