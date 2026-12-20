import site
import sys
from enum import StrEnum
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / ".warp")]
sys.path.append(site.getusersitepackages())

import bpy
import numpy as np
import warp as wp

wp.config.kernel_cache_dir = str(HERE / ".warp-cache")
wp.config.enable_backward = False
wp.init()
wp.set_device("cuda:0")

from assembly import Assembly
from settings import FPS, Options, log, options, start_logging
from simulation import Simulation
from viewport import Viewport


class Phase(StrEnum):
    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"


class Controls(bpy.types.PropertyGroup):
    wind: bpy.props.FloatVectorProperty(name="Wind (m/s)", size=3, subtype="VELOCITY")
    plumes: bpy.props.BoolProperty(name="Smoke, fire and steam", default=True)
    lines: bpy.props.BoolProperty(name="Streamlines")
    stress: bpy.props.BoolProperty(name="Von Mises stress")


class Application:
    def __init__(self, cfg: Options) -> None:
        self.cfg = cfg
        self.ui = bpy.context.scene.forgecad
        self.ui.wind, self.ui.lines, self.ui.stress = cfg.wind, cfg.lines, cfg.stress
        self.sim = Simulation(cfg, Assembly.load(cfg))
        self.view = Viewport(self.sim)
        self.phase = Phase.RUNNING if cfg.start else Phase.READY
        self.single = False
        self.display = self.switches()
        self.view.publish(self.ui)

    def switches(self) -> tuple[bool, bool, bool]:
        return self.ui.plumes, self.ui.lines, self.ui.stress

    def tick(self) -> float | None:
        start = perf_counter()
        if self.phase == Phase.RUNNING or self.single:
            self.single = False
            try:
                self.sim.step(np.array(self.ui.wind))
                self.view.publish(self.ui)
            except Exception as error:
                self.phase = Phase.PAUSED
                log.error("%s", error)
                for window in bpy.context.window_manager.windows:
                    for area in window.screen.areas:
                        if area.type == "VIEW_3D":
                            area.tag_redraw()
            else:
                self.display = self.switches()
                if self.sim.frame == self.cfg.stop_at:
                    self.phase = Phase.FINISHED
                    if self.cfg.shot:
                        self.view.shot(self.cfg.shot)
                    if self.cfg.quit and not bpy.app.background:
                        bpy.ops.wm.quit_blender()
                        return None
        elif self.display != self.switches():
            self.display = self.switches()
            self.view.publish(self.ui)
        return max(0.0, 1 / FPS - (perf_counter() - start))


APP: Application


class Playback(bpy.types.Operator):
    bl_idname = "forgecad.playback"
    bl_label = "ForgeCAD playback"
    single: bpy.props.BoolProperty()

    def execute(self, context: bpy.types.Context) -> set[str]:
        if self.single:
            APP.single = True
            APP.phase = Phase.PAUSED
        else:
            APP.phase = Phase.PAUSED if APP.phase == Phase.RUNNING else Phase.RUNNING
        context.area.tag_redraw()
        return {"FINISHED"}


class LivePanel(bpy.types.Panel):
    bl_idname = "FORGECAD_PT_live"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = bl_category = "ForgeCAD"

    def draw(self, context: bpy.types.Context) -> None:
        layout, ui = self.layout, context.scene.forgecad
        frame = APP.sim.frame
        layout.label(text=f"{APP.phase}   {frame}   {frame / FPS:.3f} s")
        row = layout.row(align=True)
        row.enabled = APP.phase != Phase.FINISHED
        row.operator(Playback.bl_idname, text="Pause" if APP.phase == Phase.RUNNING else "Play").single = False
        row.operator(Playback.bl_idname, text="Step").single = True
        layout.prop(ui, "wind")
        layout.prop(ui, "plumes")
        layout.prop(ui, "lines")
        if APP.sim.fea:
            layout.prop(ui, "stress")


def main() -> None:
    global APP
    cfg = options()
    if bpy.app.background and not cfg.start:
        raise ValueError("Background runs require --start")
    for cls in (Controls, Playback, LivePanel):
        bpy.utils.register_class(cls)
    bpy.types.Scene.forgecad = bpy.props.PointerProperty(type=Controls)
    start_logging()
    log.info("ForgeCAD using %s at %s FPS", wp.get_device("cuda:0").name, FPS)
    APP = Application(cfg)
    if bpy.app.background:
        while APP.phase == Phase.RUNNING:
            APP.tick()
    else:
        bpy.app.timers.register(APP.tick, first_interval=1 / FPS)


if __name__ == "__main__":
    main()
