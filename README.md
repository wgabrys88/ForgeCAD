# ForgeCAD

ForgeCAD checks and draws a physical build from JSON. A brick is the first part, not a special case. Blender 5.3.1 only displays the build: one object per entry. The JSON file stays the source of truth.

Lengths in the files are millimetres.

## Setup (Windows)

1. Install [Python 3.11 or newer](https://www.python.org/downloads/) for the checks and the drawing. Blender's own Python is separate.
2. Install [Blender 5.3.1](https://www.blender.org/download/) for the viewer. The commands below use `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`.
3. In this folder:

```powershell
python -m pip install pytest
python -m pytest
```

## Optional PNG report

```powershell
python scripts/png_diff.py examples/forge_base_v1.json --part parts/firebrick.json
```

This writes `out/forge_base_v1_render.png`, `out/forge_base_v1_diff.png`, and `out/forge_base_v1_diff.txt`. It needs matplotlib and Pillow. A pixel counts as different when any channel differs by more than 16. The percentage is a report, not a test. Fonts and stroke widths differ from [examples/forge_base_v1_reference.png](examples/forge_base_v1_reference.png).

## Edit a build

Open [examples/forge_base_v1.json](examples/forge_base_v1.json). Each object in `boxes` is one solid: `name`, `group`, minimum corner `x`, `y`, `z`, size `dx`, `dy`, `dz`, and optional `label_at`, `phantom`, `part`, `state`, and `rotation`. `state` is an open object (a missing state means `{}`). `rotation` is a unit quaternion `[w, x, y, z]` about the box centre. Names and groups are labels. Group `color` and `edge` are the drawing colours.

Part files live in [parts/](parts/). [parts/firebrick.json](parts/firebrick.json) is a box, 230 × 114 × 64 mm when lying flat. This example does not name a part, so pass the firebrick file on the command line. A box whose size is not a permutation of that part (within 0.01 mm) is rejected.

To copy a group in memory, use `forgecad.edit.copy_group`. It appends new entries (names primed, `state` reset to `{}`) and does not write a file until you save.

## Run the checks

```powershell
python -m forgecad check examples/forge_base_v1.json --part parts/firebrick.json
```

The forge base is 578 × 358 × 344 mm, 19 bricks, 66.5 kg, with the centre of gravity at x 276.789, y 179.000, z 129.368 mm, and 18 face contacts.

## Draw

```powershell
python -m forgecad draw examples/forge_base_v1.json --part parts/firebrick.json -o out/forge_base_v1.svg
```

The drawing is an A3 landscape sheet (420 × 297 mm). The scale is the largest ISO 5455 reduction that fits the projected model in the drawing area. For this forge that is `SCALE 1:5`. Visible lines stay 0.50 mm on the paper and hidden lines stay 0.25 mm. Do not scale the SVG down to print it: that would shrink the line widths.

## View in Blender

Showing the build:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --python scripts/show_build.py -- examples/forge_base_v1.json
```

Headless check. `--python-exit-code 1` is required: without it, a Python exception still exits 0.

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup --background --python-exit-code 1 --python scripts/show_build.py -- --check examples/forge_base_v1.json --expect-count 19
```

Success prints `OK 19 objects, centres within 0.01 mm`. The script deletes every object in the scene, then creates one mesh per entry. It does not write the build file. Set `FORGECAD_BLENDER` if the executable is somewhere else. The viewer tests skip, with a reason, when that path and the default path are both missing.

## What comes later

Drop tests, more shapes, a smoke preview, an OpenFOAM airflow export, and strength or temperature all read this same build file. None of them becomes the source of truth. See [docs/PLAN.md](docs/PLAN.md).

## Physics slice (branch physics-slice-20261211)

Setup once (PowerShell, then open a new window):

```text
setx FORGECAD_BLENDER "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
setx FORGECAD_WSL_DISTRO "Ubuntu-22.04"
```

OpenFOAM ESI v2606 must be installed in that WSL distribution (`openfoam2606-default` from
dl.openfoam.com; see docs/HANDOVER.md).

The forge_v2 chain (run from the repository folder):

```text
python -m forgecad check examples/forge_v2.json
python -m forgecad simulate stability examples/forge_v2.json
python -m forgecad simulate thermal examples/forge_v2.json --cell-mm 20 --iterations 1000
& $env:FORGECAD_BLENDER --factory-startup --background --python scripts/show_build.py -- out/forge_v2/thermal/forge_v2.json --color-by temperature_c --render out/forge_v2_temperature.png
& $env:FORGECAD_BLENDER --python scripts/show_build.py -- out/forge_v2/thermal/forge_v2.json --color-by temperature_c
python -m forgecad draw examples/forge_v2.json
```

Each simulation writes `out/<build>/<sim>/<build>.json` (the input with `state` filled in) and
`report.txt`. The thermal case itself lives in WSL at `~/forgecad_cases/<build>`.
`--color-by` accepts any numeric state field (`temperature_c` = cell-volume mean,
`temperature_max_c`, `max_translation_mm`, ...): blue = lowest, red = highest, grey = no value.

### What each simulation can and cannot predict (slice)

- Stability: rigid bricks under gravity in Bullet for 2 s. It says whether a stack stands or
  tips. It knows nothing about mortar, thermal expansion or cracking.
- Thermal: a coarse steady airflow + heat run with the fire as a uniform heat source in the
  coke bed. It gives a first idea of where the heat goes. It has no radiation and no
  chemistry, and uses constant material properties, so gas and bed peak temperatures are far
  too high and brick temperatures are rough. Treat its numbers as trends, not values.
