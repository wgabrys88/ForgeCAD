# ForgeCAD agent rules

Marker: FIRECLAY. Quote it in the first reply of a new session.

Product: JSON is the only source of truth (`examples/`, `parts/`). One grid and one clock (`steps * dt`; one Blender frame is `1/LIVE_FPS` of simulated time). Blender views and runs. No text in the 3D viewport; live numbers are only in the ForgeCAD Live sidebar. No USD, OpenFOAM, checkpoints, or baked video.

Code: one file, `forgecad.py`. Every number lives in class `Config` or in JSON. No build-specific names in code. No `getattr` or `hasattr` defaults, no bare `except`, no `is None` for values that always exist, no test files.

Run from the repo root, one Blender at a time. Stop `blender` first. Launch `blender.exe` with `--window-geometry 553 0 1371 1031 --python-exit-code 1 --python forgecad.py`. Warp is the CUDA 12 wheel in `.warp` (this GTX 1060 is sm_61). Refuse a run until Warp reports `cuda:0`. PowerShell redirects write UTF-16; let Blender write `out/*.log` or use `Out-File -Encoding utf8`. Do not use `python -c`. Judge a native command by its exit code. The scan cache is `%LOCALAPPDATA%\ForgeCAD\scan-cache` (key is size, mtime, and decimate, not the crop). Do not refit a stored scan.

Git: stay on the rewrite branch. Commit and push after each milestone. Never force-push, never amend a pushed commit, never touch `main` or commit `dcc0200`. `out/`, `.warp/`, and `.venv/` stay ignored.

Before each commit, grep the diff for JSON names, `getattr` or `hasattr` defaults, bare `except`, `is None`, `isinstance`, and bare numeric literals outside `Config`. Count Python lines with `git ls-files "*.py"`.
