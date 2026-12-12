# ForgeCAD

JSON is the only source of truth (examples/forge_v2.json, parts/). Wind over the bricks runs on an NVIDIA GPU
(NVIDIA Warp, CUDA 12 wheel in .venv and .warp), shown live in Blender 5.3.1:

    blender.exe --window-geometry 553 0 1371 1031 --python scripts/forgecad_live.py -- examples/forge_v2.json --start

One coke lump: the same line with examples/coke_drop.json --start --cell 20 --gravity

Settings: forgecad/config.py.
