# ForgeCAD

Edit the build and part JSON, then run Blender from the repository root. Geometry uses millimetres. Materials use SI units and include sources and assumptions in `parts/materials.json`.

## Run in PowerShell

Use Blender 5.3.1 with Warp 1.20.1 in the ignored `.warp` target directory. The GTX 1060 needs the [CUDA 12 wheel](https://nvidia.github.io/warp/v1.20/user_guide/compatibility.html). If needed, install it with the local virtual environment.

```powershell
.venv\Scripts\python.exe -m pip install --no-deps --target .warp https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1+cu12-py3-none-win_amd64.whl
```

Close Blender before each launch. Run one of the following commands at a time. Omit `--stop-at` for interactive use.

```powershell
$blender = "$env:LOCALAPPDATA\Programs\blender-5.3.1-windows-x64\blender.exe"
$launch = @("--window-geometry", "553", "0", "1371", "1031", "--python-exit-code", "1", "--python", "scripts/forgecad_live.py", "--")

# A. Wind over the masonry
& $blender @launch examples/forge_v2.json --start --wind --cell 40 --stop-at 121

# B. A falling solid in wind
& $blender @launch examples/coke_drop.json --start --wind --gravity --cell 20 --stop-at 30

# Preheated bed with combustion
& $blender @launch examples/forge_full.json --start --blower --heat --fire --cell 20 --tracers 2000 --stop-at 121

# Finer flow check with porous resistance and no heat
& $blender @launch examples/forge_full.json --start --blower --cell 10 --stop-at 30
```

| Option | Effect |
|---|---|
| No physics switches | Start in still air. The grid clock always runs. |
| `--wind` | Apply ambient wind. The default configuration gives 5 m/s along −x. |
| `--gravity` | Advance Blender rigid bodies and couple moving walls to the air. |
| `--blower` | Inject the volume flow specified by each connected source. |
| `--heat` | Initialize temperatures, conduct and advect heat, and apply buoyancy. |
| `--fire` | Consume oxygen in hot reactive porous cells. Requires `--heat`. |
| `--cell MM` | Set grid spacing. Smaller cells also shorten each time step. |
| `--tracers N`, `--arrows` | Show moving arrows with tails and an optional sparse vector lattice. |
| `--start`, `--stop-at N` | Start immediately and finish at the requested frame. |
| `--shot out/shots/view.png` | Capture the final displayed window before automatic exit. |
| `--view x y z qw qx qy qz distance` | Override the initial view in metres. |
| `--write-back` | Also save results to the launched build on stop. |

Open **Item → ForgeCAD Live** in the 3D View sidebar. Switch the sheets between speed and temperature or hide both. Each region shows the fraction of fluid cells below 1 m/s and, when heated, gas mean and peak °C. The sheets intersect at the first region's centre. Wind uses density-weighted mean velocity after spin-up. Before spin-up and without wind the displayed field is instantaneous.

Each completed frame advances 1/24 s within one lattice step. The runner waits for the GPU. Stops save `out/air.npz` and the frame log is `out/live.log`. Arrays are ordered z, y, x. Velocity uses lattice units. Multiply by `REFERENCE_MS / U_LB` for m/s. Density is relative to ambient. Positions use the saved origin and cell size. Temperatures are in °C. For pore cells, `temperature_C` is gas temperature and `solid_C` is the fuel matrix.

## Edit and save

Use a relative `part` path or a build-level default. A box starts at the minimum unrotated corner and rotates about its centre with a unit quaternion in wxyz order. `dynamic` enables an active rigid body with gravity. `regions` measure the field without changing occupancy. A build may include another build and override inherited entries by name.

**Save results** writes the measured state of each entry and evaluated final poses of dynamic objects. The next run initializes from inputs, ignoring `state`. **Save edited poses** updates input positions and rotations while stopped. Reopen after editing to rebuild dependent geometry. Changes to inherited entries stay in the launched file's `overrides`. Ordinary runs leave the build untouched.

## Full example and approximations

The pit floor ends at z = 64 mm and its sides span y = 64–294 mm. A 280 × 230 × 120 mm bed begins at x = 20 mm. A 10 m³/h source at (−160,179,120) feeds a 33.7 mm OD, 27.3 mm ID tube through a 36 mm opening in E2. The tip at (60,179,120) extends 40 mm into the bed. The outlet and tip determine the tube axis and opening. A missing opening in a crossed wall is an error.

A discrete bore uses at least four cells per section and a one-link sleeve. Its numerical wall can be substantially thicker than the physical wall. At 20 mm the numerical section is 1,600 mm². The effective open area is 585.35 mm². The inlet distributes the specified flow over the numerical faces. The meter integrates axial velocity at the last bore layer. The log gives mesh area and speed, physical area and equivalent speed, and both instantaneous and frame-averaged discharge. A coarse run preserves flow at the expense of the local jet profile and displaced material volume.

The air solver uses regularized D3Q19 with Smagorinsky viscosity. Thermal runs use temperature-dependent transport properties and buoyancy proportional to 1 − T₀/T. This low-Mach approximation omits full thermal expansion. Sensible energy and oxygen follow the net lattice mass crossing each link. Conduction uses harmonic face conductance. Packed cells apply Ergun drag and exchange heat between distinct gas and solid temperatures.

The initial zone around the outlet starts at 1,000 °C. All other cells start at 20 °C. Remove `zones` for the cold control, or omit `--fire` for cooling alone. The hot-state oxygen consumption rate ramps from zero at 650 °C to 100/s at 1,000 °C. Burning is limited by available oxygen and remaining fuel. The model assumes complete oxidation, 12.298 MJ/kg of oxygen and 28.2 MJ/kg of fuel. Initial pore oxygen can cause a short power spike. Air entering elsewhere can also burn.

Energy balance compares integrated chemical heat with changes in solid and gas energy plus net heat export, accounting for geometry changes. Boundary totals include air added and removed by the pressure sponge. Initial stored heat is excluded from chemical power. Radiation, detailed chemistry, carbon monoxide and bed shrinkage are outside this model. These results support visualization and comparison only.
