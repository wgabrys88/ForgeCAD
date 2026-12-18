import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def _send_client():
    argv = sys.argv[sys.argv.index("--send") + 1:]
    port = 47420
    if argv and argv[0] == "--port" and len(argv) >= 2:
        port, argv = int(argv[1]), argv[2:]
    payload = {"cmd": "quit"} if argv == ["quit"] else {"argv": argv}
    with socket.create_connection(("127.0.0.1", port), timeout=300.) as sock:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while data := sock.recv(4096):
            chunks.append(data)
    reply = json.loads(b"".join(chunks).decode("utf-8") or "{}")
    print(json.dumps(reply), flush=True)
    sys.exit(0 if reply.get("ok") else 1)

if "--send" in sys.argv:
    _send_client()

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if (ROOT / ".warp").is_dir() and str(ROOT / ".warp") not in sys.path:
    sys.path.insert(0, str(ROOT / ".warp"))

import bpy, engine

def main():
    prefs = bpy.context.preferences
    prefs.view.show_splash = False
    prefs.view.use_save_prompt = False
    prefs.filepaths.use_auto_save_temporary_files = False
    prefs.filepaths.save_version = 0
    prefs.is_dirty = False
    app = engine.APP = engine.Application(engine.arguments())
    engine.register_props()
    for cls in (engine.Playback, engine.ToggleWindViz, engine.SetWindDirection, engine.ToggleOrbit, engine.GroundAlign, engine.HotRevox, engine.AddPrimitive, engine.ToggleSlice, engine.ExportVtkOp, engine.Sidebar):
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.app.timers.register(lambda: engine.setup_ui(app.view, app.args.panel), first_interval=0.)
    if app.args.serve is not None:
        app.start_server(app.args.serve)
    if app.args.start and app.args.mesh is not None:
        with app.view.context():
            app.start()
        if bpy.app.background:
            while app.phase != engine.Phase.FINISHED:
                app.tick()
        else:
            bpy.app.timers.register(app.timer, first_interval=0.)

main()
