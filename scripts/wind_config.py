# Swappable values for wind_lbm.py (mm, m/s, s unless stated)
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(ROOT, "examples", "forge_v2.json")
BRICK_PARTS = ("firebrick.json", "firebrick_with_hole.json")  # only these parts are kept
OUT = os.path.join(ROOT, "out", "wind")
WIND_MS = 5.0              # free-stream speed, blowing along -x (from the open end x = 578 toward the closed end)
NU_AIR = 1.5e-5            # m2/s at 20 C
U_LB = 0.05                # lattice free-stream speed (Mach ~0.09)
CS = 0.14                  # Smagorinsky constant
GRIDS = (40, 20)           # cell sizes to run, mm
MARGIN = dict(up=650, down=1600, side=450, top=550)  # clear air around the forge before the sponge, mm
SPONGE = 300               # sponge thickness on inlet, sides, top and outlet, mm
SPONGE_MAX = 0.3           # sponge relaxation at the outer edge
SPIN_FT = 5                # flow-through times (domain length / U) before averaging
AVG_FT = 10                # flow-through times averaged
PIT = dict(x=(0, 578), y=(64, 294), z=(64, 458))  # fire-pit air above the floor bricks, between the walls
BED_TOP = 164              # coke bed top (bed itself is removed in this run)
DEAD = 0.2                 # dead if mean speed < DEAD * free stream
