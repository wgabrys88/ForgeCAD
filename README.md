# ForgeCAD

JSON-first physics sandbox for DIY builds (the example is a brick coke forge). JSON files are the only
source of truth; Blender 5.3.1 is the viewer and the live front end; the physics run on an NVIDIA GPU
with NVIDIA Warp (CUDA 12 build, works on Pascal GTX 10xx and newer). No WSL, no OpenFOAM.

## Setup (Windows, once, no admin)

```text
python -m venv .venv
.venv\Scripts\python -m pip install warp_lang-1.20.1+cu12-py3-none-win_amd64.whl      (GitHub release asset of NVIDIA/warp)
.venv\Scripts\python -m pip install --no-deps --target .warp warp_lang-1.20.1+cu12-py3-none-win_amd64.whl   (copy for Blender's Python)
```

Blender 5.3.1: official zip unpacked to a user folder.

## Live session

```text
blender.exe --window-geometry 553 0 1371 1031 --python scripts/forgecad_live.py -- examples/forge_v2.json --start
```

## How it works

- `forgecad/model.py` loads the build JSON, parts and materials.
- `forgecad/engine.py` turns every part into cells of one voxel grid (air, porous coke, solid material) and runs on the GPU:
  air as a D3Q19 lattice Boltzmann flow (Smagorinsky), the inlet at the blower outlet inside the tube bore, open faces at
  constant density, the floor a wall; Ergun drag in coke; heat as advection-diffusion in air and conduction in solids;
  fire = air mass flow entering the coke x 2.85 MJ/kg; air markers moved by the GPU air field.
- `scripts/forgecad_live.py`: one shared clock. Each step Blender hands the poses (parts and falling coke lumps) to the
  engine, the GPU advances one frame of sim time, then Blender steps one Bullet frame. Slower than real time, never out of sync.
  Live numbers are in the sidebar (N) > Item > ForgeCAD live.
- Every swappable value and the physics switches (ON_AIR, ON_DRAG, ON_HEAT, ON_FIRE) are in `forgecad/config.py`.
