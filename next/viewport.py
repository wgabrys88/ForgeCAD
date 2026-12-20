import math
from itertools import product
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from assembly import link
from plumes import Lines, Plumes
from settings import FPS
from simulation import Simulation
from surfaces import Solids, WaterSurface, material, node


def lighting(scene: bpy.types.Scene, size: float) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.eevee.use_volumetric_shadows = True
    scene.eevee.volumetric_end = 12 * size
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    tree.nodes.clear()
    environment = node(tree, "Background", (0.25, 0.32, 0.43, 1.0), 0.55)
    node(tree, "OutputWorld", Surface=environment.outputs[0])
    sun = link("Key", bpy.data.lights.new("Key", "SUN"))
    sun.rotation_euler = (0.56, -0.37, -0.48)
    sun.data.energy = 3.2
    sun.data.angle = math.radians(9)


def ground(sim: Simulation) -> None:
    g = sim.canvas.grid
    points = [(x, y, g.lo[2]) for x, y in ((g.lo[0], g.lo[1]), (g.hi[0], g.lo[1]),
                                            (g.hi[0], g.hi[1]), (g.lo[0], g.hi[1]))]
    mesh = bpy.data.meshes.new("Ground")
    mesh.from_pydata(points, [], [(0, 1, 2, 3)])
    mesh.update()
    mat = material("Ground")
    tree = mat.node_tree
    surface = node(tree, "BsdfPrincipled", Base_Color=(0.16, 0.18, 0.21, 1.0), Roughness=0.85)
    node(tree, "OutputMaterial", Surface=surface.outputs[0])
    mesh.materials.append(mat)
    link("Ground", mesh).hide_select = True


def camera(scene: bpy.types.Scene, bounds: np.ndarray) -> bpy.types.Object:
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = 1600, 900, 100
    cam = link("Observation", bpy.data.cameras.new("Observation"))
    scene.camera = cam
    focus = bounds.mean(0)
    orientation = Vector((-1.15, 1.65, -0.87)).to_track_quat("-Z", "Y")
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = orientation
    optics = cam.data
    optics.lens, optics.sensor_width, optics.sensor_fit = 50.0, 36.0, "HORIZONTAL"
    box = (np.array(list(product(*zip(*bounds)))) - focus) @ np.asarray(orientation.to_matrix())
    half_width = np.maximum(abs(box[:, 0]), abs(box[:, 1]) * render.resolution_x / render.resolution_y)
    distance = float(max(box[:, 2] + half_width * 2.45 * optics.lens / optics.sensor_width))
    cam.location = Vector(focus) + orientation @ Vector((0, 0, distance))
    optics.clip_start, optics.clip_end = distance * 0.0001, distance * 20
    cam.hide_select = True
    return cam


class Viewport:
    def __init__(self, sim: Simulation) -> None:
        self.sim, self.scene = sim, bpy.context.scene
        self.scene.render.fps, self.scene.render.fps_base = FPS, 1.0
        self.scene.unit_settings.system = "METRIC"
        self.scene.frame_start, self.scene.frame_end = 0, sim.cfg.stop_at
        self.scene.frame_set(0)
        bounds = sim.scene.domain.bounds
        lighting(self.scene, float(np.linalg.norm(bounds[1] - bounds[0])))
        self.cam = camera(self.scene, bounds)
        if sim.cfg.ground is not None:
            ground(sim)
        self.solids = Solids(sim.canvas)
        self.water = WaterSurface(sim.cfg, sim.pool) if sim.pool else None
        self.fog, self.lines = Plumes(sim.canvas), Lines(sim.canvas)
        if not bpy.app.background:
            area = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D")
            space = area.spaces.active
            space.lens = self.cam.data.lens
            space.clip_start, space.clip_end = self.cam.data.clip_start, self.cam.data.clip_end
            space.camera = self.cam
            space.region_3d.view_perspective = "CAMERA"
            space.lock_camera = True
            space.shading.type = "RENDERED"
            space.shading.use_scene_lights = space.shading.use_scene_world = True
            space.overlay.show_floor = space.overlay.show_axis_x = space.overlay.show_axis_y = False
            space.show_region_ui = True
            area.tag_redraw()

    def publish(self, ui: bpy.types.PropertyGroup) -> None:
        sim = self.sim
        self.scene.frame_set(sim.frame)
        self.solids.publish(sim.canvas, sim.fea, ui.stress)
        if self.water:
            self.water.publish(sim.canvas.geo)
        self.fog.publish(sim.canvas, ui.plumes)
        self.lines.publish(sim.canvas, sim.wind.air, ui.lines)
        bpy.context.view_layer.update()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def shot(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        render = self.scene.render
        render.image_settings.file_format = "PNG"
        render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
