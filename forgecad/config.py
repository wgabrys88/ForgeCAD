"""Every swappable choice in one place: grid, physics switches, tick, Blender view."""

import os

BLENDER = os.environ.get("FORGECAD_BLENDER", "")

# GPU engine (NVIDIA Warp)
WARP_DEVICE = "cuda:0"
CELL_MM = 8.0                # voxel size; the DN25 bore (27.3 mm) is about 3.4 cells across
DOMAIN_MARGIN_MM = (50, 50, 50, 50, 0, 150)  # x- x+ y- y+ z- z+ around all parts; z- is the floor (wall)
INLET_CELLS = 6              # bore cells in front of the blower outlet face that carry the blower flow
LBM_U_LATTICE = 0.06         # pipe speed in lattice units; sets the time step dt = U * dx / u_pipe
LBM_TAU_MIN = 0.51           # BGK relaxation floor (stability), Smagorinsky adds eddy viscosity on top
LBM_SMAGORINSKY = 18 * 2 ** 0.5 * 0.17 ** 2
LBM_U_MAX = 0.2             # Mach limit of the lattice (|u| < 0.2 c)
FAN_MAX = 0.04              # cap of the blower fan push per LBM step (lattice velocity), stability
LUMP_POROUS_SCALE = 1.5      # cells within this x lump radius of a lump centre are porous coke
AIR_RHO = 1.204
FIRE_J_PER_KG_AIR = 2.85e6   # heat per kg of air that enters the coke (oxygen limited)
FIRE_TMAX_C = 2000.0         # adiabatic flame limit of coke in air
ON_AIR, ON_DRAG, ON_HEAT, ON_FIRE = 1, 1, 1, 1   # physics switches per run

# Live loop: one shared clock, Blender advances one frame only after the GPU reached that sim time
LIVE_FPS = 24
LIVE_TIMER_S = 0.02
# Live viewport start camera: target x y z (m), rotation quaternion w x y z, distance (m). Override with --view x y z qw qx qy qz dist.
LIVE_VIEW = (0.3727, 0.2423, 0.2063, 0.51746, 0.32072, 0.41793, 0.67432, 0.9163)
LIVE_LUMPS = 150
LIVE_TRACERS = 300           # air marker cap (--tracers N)
LIVE_TRACER_PER_L = 100.0    # markers released per litre of blower air (scaled by cap / LIVE_TRACERS)
LIVE_TRACER_AGE_S = 1.0      # simulated seconds a marker lives
