"""Every swappable choice in one place: programs, mesh size, tick, linear solvers."""

import os

BLENDER = os.environ.get("FORGECAD_BLENDER", "")
# Native Windows OpenFOAM (openfoam.com MinGW build, installed with /S /D=<dir>); no WSL.
OPENFOAM_DIR = os.environ.get("FORGECAD_OPENFOAM", os.path.join(os.environ.get("LOCALAPPDATA", ""), "OpenFOAM"))
OPENFOAM_VERSION = "v2606"
OPENFOAM_ARCH = "win64MingwDPInt32Opt"
FOAM_MU = "thermo_mu"           # thermo viscosity field name: thermo_mu on the Windows build, thermo:mu on Linux

LIVE_CELL_MM = 40.0          # coarse voxel grid for the live loop
LIVE_STEADY_ITERS = 120      # quasi-steady air per tick (chtMultiRegionSimpleFoam)
LIVE_TICK_SIM_S = 60.0       # simulated seconds of solid heat-up per tick (frozen air)
LIVE_TIMER_S = 0.1           # Blender UI timer
# Live viewport start camera: target x y z (m), rotation quaternion w x y z, distance (m). Override with --view x y z qw qx qy qz dist.
LIVE_VIEW = (0.3727, 0.2423, 0.2063, 0.51746, 0.32072, 0.41793, 0.67432, 0.9163)
LIVE_LUMPS = 150
LIVE_TRACERS = 300           # air marker cap (--tracers N)
LIVE_TRACER_PER_L = 100.0    # markers released per litre of blower air (scaled by cap / LIVE_TRACERS)
LIVE_TRACER_DT = 0.005       # simulated seconds the markers advance per UI timer step
LIVE_TRACER_AGE_S = 1.0      # simulated seconds a marker lives

# Linear solvers (CPU today). For a CUDA GPU swap these for the OGL/Ginkgo solvers here.
LINEAR = {
    "rho": "solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0;",
    "p_rgh": "solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel;",
    "transport": "solver PBiCGStab; preconditioner DILU; tolerance 1e-7; relTol 0.1;",
    "solid_h": "solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0.1;",
}
