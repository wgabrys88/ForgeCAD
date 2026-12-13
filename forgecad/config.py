"""Every swappable choice in one place: wind case, grid, Blender live view."""

WARP_DEVICE = "cuda:0"
WIND_CELL_MM = 40.0          # voxel size (--cell MM overrides)
REFERENCE_MS = 5.0           # numerical scale, independent of imposed wind
WIND_MS = 5.0
WIND_DIRECTION = (-1, 0, 0)  # horizontal cardinal direction
GROUND_Z_MM = 0.0
SIZE_TOL_MM = 0.01
DEFAULT_COLOR = "#e9b48a"
GROUND_RGBA = (0.22, 0.22, 0.22, 1.0)
BODY_SETTINGS = dict(restitution=0.0, use_margin=False)
ACTIVE_SETTINGS = dict(linear_damping=0.0, angular_damping=0.0, use_deactivation=False, use_start_deactivated=False)
FRAME_END = 1_000_000
GRAVITY_MS2 = 9.81
RNG_SEED = 7
NU_AIR = 1.5e-5              # m2/s at 20 C
U_LB = 0.05                  # lattice free-stream speed (Mach ~0.09); time step dt = U_LB * dx / REFERENCE_MS
CS = 0.14                    # Smagorinsky constant
MARGIN_MM = {"up": 650, "down": 1600, "side": 450, "top": 550}  # clear air around the bricks before the sponge
SPONGE_MM = 300              # sponge thickness on inlet, sides, top and outlet
SPONGE_MAX = 0.3             # sponge relaxation at the outer edge
SPIN_FT = 5                  # flow-through times (domain length / U) before averaging
DEAD = 0.2                   # fraction of reference speed
AIR_PAD_MM = 80              # slice window around the brick box
CMAP_DARK_G = 0.12           # still-air green, times speed/DEAD
CMAP_LO = (0.15, 0.45, 0.0)  # colour at DEAD
CMAP_HI = (0.85, 0.55, 0.05) # added up to one free-stream above DEAD
ARROW_RGBA = (0.05, 0.25, 0.95, 1.0)
ARROW_OFFSET_M = 0.0005      # arrows sit just off the sheet
GROUND_MARGIN_MM = 200.0     # ground extends past the static build
GROUND_THICK_MM = 100.0      # slab thickness, top face at GROUND_Z_MM
GRID_PAD_MM = 0.0            # extra air around the static boxes, before the margins
POSE_POS_DIGITS = 1          # pose key, 0.1 mm
POSE_ROT_DIGITS = 4          # pose key, 1e-4 on the quaternion
WALL_EPS = 1e-4              # m/s and rad/s; a slower solid is a still wall

LIVE_FPS = 24                # one Blender frame = 1 / LIVE_FPS s of sim time; Blender waits for the GPU
LIVE_TIMER_S = 0.02
SHOT_DELAY_S = 0.4
START_DELAY_S = 3.0
LIVE_TRACERS = 0             # air marker cap (--tracers N); 0 so the slices stay readable
MARKER_STEP = 0.35          # maximum displacement per substep, in cells
MARKER_SOURCE_FRACTION = 0.25
MARKER_LENGTH_MM = 15.0
MARKER_RADIUS_MM = 2.4
MARKER_HEAD = 0.4
MARKER_SHAFT = 0.25
MARKER_MIN_MS = 0.025
MARKER_SLOW = (0.06, 0.85, 1.5, 1.0)
MARKER_FAST = (1.0, 0.85, 0.02, 1.0)
ARROW_GRID_MM = 80
LIVE_TRACER_AGE_S = 1.2      # sim seconds a marker lives
# Live viewport: target x y z (m), quaternion w x y z, distance (m). Override with --view.
# pit looks into the fire from the tuyere side; tuyere looks along the blower.
LIVE_VIEW = (0.256, 0.179, 0.22, 0.87789, 0.43240, 0.09092, 0.18460, 1.72264)
LIVE_VIEWS = {
    "pit": LIVE_VIEW,
    "tuyere": (0.256, 0.179, 0.2, 0.59042, 0.46484, -0.40814, -0.51841, 1.19306),
}
SUN_ELEVATION_DEG = 42.0
SUN_ROTATION_DEG = -35.0
SUN_STRENGTH = 0.8
STILL_SAMPLES = 32
AMBIENT_C = 20.0
ENTHALPY_BINS = 4096
CALM_MARGIN_MM = dict(up=200, down=200, side=200, top=450)
CALM_SPONGE_MM = 100
MIN_BORE_CELLS = 4           # two cells across each transverse axis
ERGUN_A, ERGUN_B = 150.0, 1.75
BED_NU = (2.0, 1.1, 0.6)
TEMP_PALETTE = (
    (20, 0.125, 0.164, 0.23),
    (60, 0.075, 0.31, 0.51),
    (180, 0.04, 0.65, 0.62),
    (350, 0.95, 0.22, 0.045),
    (650, 1.0, 0.045, 0.005),
    (1000, 1.6, 0.32, 0.018),
    (1600, 2.0, 1.3, 0.35),
    (2600, 2.5, 2.4, 1.8),
)
ARROW_SHAPE = (0.45, 0.22, 0.2)
SHEET_FILL = 0.9
PANEL_SCALE = 0.74
SHEET_DELTA_C = 5.0
BED_SURFACE_CUTS = 13
SCAN_DECIMATE = 0.15
SCAN_COARSE_RING = 1.5
SCAN_MARGIN_MM = 400.0
SCAN_REPORT_MM = 10.0
SCAN_ICP_ITERS = 12
SCAN_INLIER_MM = 50.0
SCAN_RMS_MAX_MM = 40.0
SCAN_RANSAC = 40
SCAN_SAMPLES = 6000
