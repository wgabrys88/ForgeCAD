import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT / ".warp"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bpy, engine

def main():
    bpy.context.preferences.view.show_splash = False
    app = engine.APP = engine.Application(engine.arguments())
    for cls in (engine.Playback, engine.ToggleWindViz, engine.SetWindDirection, engine.Sidebar):
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.app.timers.register(engine.open_panel, first_interval=.5)
    if app.args.start:
        with app.view.context():
            app.start()
        if bpy.app.background:
            while app.phase != engine.Phase.FINISHED:
                app.tick()
        else:
            bpy.app.timers.register(app.timer, first_interval=0.)

main()
