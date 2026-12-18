import json
import socket
import sys
import time
from pathlib import Path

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
        space.show_region_toolbar = space.show_region_tool_header = False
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


HERE = Path(__file__).resolve().parent
WARP = HERE.parent / ".warp"
sys.path.insert(0, str(HERE))
if WARP.is_dir():
    sys.path.insert(0, str(WARP))


def send(args):
    port = 47420
    if args[:1] == ["--port"]:
        port, args = int(args[1]), args[2:]
    request = {"cmd": "quit"} if args == ["quit"] else {"argv": args}
    with socket.create_connection(("127.0.0.1", port), timeout=300) as conn:
        conn.sendall((json.dumps(request) + "\n").encode())
        conn.shutdown(socket.SHUT_WR)
        reply = json.load(conn.makefile("rb"))
    print(json.dumps(reply), flush=True)
    sys.exit(0 if reply["ok"] else 1)


if "--send" in sys.argv:
    send(sys.argv[sys.argv.index("--send") + 1:])

import bpy
import engine


class Session:
    def __init__(self, args):
        self.socket = self.client = None
        if args.serve is not None:
            self.socket = socket.socket()
            self.socket.bind(("127.0.0.1", args.serve))
            self.socket.listen(4)
            self.socket.setblocking(False)
            print(f"ForgeCAD listening on 127.0.0.1:{args.serve}", flush=True)
        if args.mesh:
            self.load(args)

    def load(self, args):
        if engine.APP:
            engine.APP.close()
            engine.APP = None
        app = engine.APP = engine.Application(args)
        if args.start:
            app.start()
        self.panel = args.panel

    def reply(self, **payload):
        if self.client:
            with self.client as conn:
                self.client = None
                conn.sendall((json.dumps(payload) + "\n").encode())

    def poll(self):
        try:
            self.client, _ = self.socket.accept()
        except BlockingIOError:
            return True
        self.client.settimeout(5.)
        request = json.loads(self.client.makefile("rb").readline())
        if request.get("cmd") == "quit":
            self.reply(ok=True, quit=True)
            self.socket.close()
            return False
        self.started = time.perf_counter()
        args = engine.arguments(request["argv"])
        self.load(args)
        if not args.start:
            self.reply(ok=True, reload_s=time.perf_counter() - self.started)
        return True

    def tick(self):
        try:
            if self.socket and not self.client and not self.poll():
                return self.close()
            app = engine.APP
            if not app:
                return .05
            view = app.view
            if view.area:
                if self.panel:
                    ui = next(r for r in view.area.regions if r.type == "UI")
                    if ui.width > 1:
                        if not ui.is_property_readonly("active_panel_category"):
                            ui.active_panel_category = engine.Panel.bl_category
                        self.panel = False
                view.rotate()
                if view.volume and view.volume.job and view.volume.job.done():
                    view.volume.flush()
                    view.area.tag_redraw()
            app.tick()
            if app.phase == "Finished":
                if self.client:
                    now = time.perf_counter()
                    self.reply(ok=True, frames=app.frame, elapsed_s=now - app.clock, total_s=now - self.started)
                if not self.socket:
                    if app.args.start or bpy.app.background:
                        return self.close()
                    return None
            if bpy.app.background and not self.socket and app.phase == "Ready":
                return None
            return .01 if app.phase == "Running" else .033
        except (Exception, SystemExit) as exc:
            if not self.client:
                raise
            self.reply(ok=False, error=str(exc))
            if engine.APP:
                engine.APP.phase = "Paused"
            return .05

    def close(self):
        if engine.APP:
            engine.APP.close()
        if not bpy.app.background:
            bpy.ops.wm.quit_blender()


def main():
    prefs = bpy.context.preferences
    prefs.view.show_splash = prefs.view.use_save_prompt = False
    prefs.filepaths.use_auto_save_temporary_files = False
    prefs.filepaths.save_version = 0
    prefs.is_dirty = False
    engine.register_props()
    session = Session(engine.arguments())
    if bpy.app.background:
        while (delay := session.tick()) is not None:
            if not engine.APP or engine.APP.phase != "Running":
                time.sleep(delay)
    else:
        bpy.app.timers.register(workspace, first_interval=0.)
        bpy.app.timers.register(session.tick, first_interval=.1)


if __name__ == "__main__":
    main()
