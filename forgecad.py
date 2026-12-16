"""Entry point. Blender runs this file. OBJ in, recorded fields out."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine

engine.NVIDIA = shutil.which("nvidia-smi") is not None
if engine.NVIDIA:
    sys.path.insert(0, str(ROOT / ".warp"))

import bpy

def main():
    bpy.context.preferences.view.show_splash = False
    app = engine.Application(engine.arguments())
    engine.APP = app
    for ui_class in (engine.ChooseScene, engine.Playback, engine.ToggleVectors,
                     engine.SetAirMap, engine.Sidebar):
        bpy.utils.register_class(ui_class)
    if app.args.start or app.replay:
        with app.view.context():
            app.start()
            while app.phase != engine.Phase.FINISHED:
                app.tick()
        return
    bpy.app.timers.register(engine.open_panel, first_interval=.5)


main()
