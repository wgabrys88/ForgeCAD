# Physics slice handover (2026-12-11, branch physics-slice-20261211)

A one-hour, bare-minimum slice through every physics stage, built and run on the target
Windows 11 PC (Blender 5.3.1, OpenFOAM ESI v2606 in WSL Ubuntu-22.04). Not pushed.
The full specification this slice follows is the physics prompt (schema 3.1, gates 4 and 5).

## What works (seen running on the PC)

1. Schema and shapes: `props` on entries; part `material` may be a key into
   `parts/materials.json` (SI; converted in `model.resolve_material`); new shapes
   `box_with_hole`, `tube`, `granular_bed` in `forgecad/shapes/solids.py`;
   `examples/forge_v2.json`. `python -m forgecad check examples/forge_v2.json` gives 22
   entries, bounds 578 x 858 x 344 mm, 35 contacts, 0 overlaps, 75.413 kg. A tube through
   A2 without a hole is reported as an overlap (test).
2. Stability: `python -m forgecad simulate stability BUILD` runs `scripts/stability_run.py` in
   Blender Bullet (2 s, 60 fps, 20 substeps, friction sqrt(mu)), writes poses.json, merges into
   `out/<build>/stability/<build>.json`. forge_v2: STABLE, max 0.034 mm, 0.000 deg; coke bed,
   tuyere and blower omitted (bed is granular; tuyere and blower touch no movable entry).
3. Thermal: `python -m forgecad simulate thermal BUILD --cell-mm 20 --iterations 1000` writes
   a chtMultiRegionSimpleFoam case (forgecad/simulate/foamfiles.py), copies it to
   `~/forgecad_cases/<build>` in WSL, runs blockMesh, topoSet, createPatch, splitMeshRegions,
   topoSet -region gas (bed zone), the solver, writeCellCentres/writeCellVolumes, and writes
   `state.temperature_c` (cell-volume mean), `state.temperature_max_c` and `gas_samples`.
   Regions gas / firebrick_dense / steel_s235; kOmegaSST; DarcyForchheimer bed
   (d 7.97e5, f 845) plus scalarSemiImplicitSource h = 9531.7 W; inlet 585.3 mm2 at 4.746 m/s.
   forge_v2 at 20 mm: 77,400 cells, 1000 iterations, 144 s solve; final initial residuals
   about 5e-5 (Ux), 1.3e-4 (h), 3.5e-4 (p_rgh).
4. Viewing: `scripts/show_build.py BUILD --color-by FIELD [--render PNG]` colours objects by a
   numeric state field (obj.color + Workbench OBJECT colour), blue low, red high, grey none.
5. Tests: tests/test_physics.py (forge_v2 gate, tube-without-hole overlap, stability stable;
   stability skips when FORGECAD_BLENDER is missing).

## UNVERIFIED or crude (do these next)

- No radiation. The spec's viewFactor route (multiRegionHeaterRadiation) is not implemented.
  Without it the bed/gas peak reaches about 3220 C, which is not physical. Add viewFactor
  radiation first; it is the biggest error.
- Energy balance is NOT computed (gate: within 2 %). Add postProcess wallHeatFlux and
  boundary enthalpy flux.
- Constant properties (air cp 1093, mu 3.62e-5; brick k 1.0; steel k 45 as a mid value).
  The spec asks for janafThermo / temperature-dependent properties.
- Validation builds (plates_gas, slab_heat) and the 10 mm refinement are not done.
- Inlet handling covers only "blower feeds a tube that crosses the domain"; the
  blower-outlet-face case is not written. Domain-face rules: only ground wall at z = 0 and
  "open" elsewhere; solids crossing the domain get a zeroGradient (adiabatic) face.
- Per-entry results use the entry's snapped bounding box filtered by region, so a box with a
  hole and a tube are treated as their bounding boxes there.
- Shapes: geometry tests use bounding boxes except the exact tube-in-coaxial-hole radial test;
  drawing and Blender show tubes and holes as boxes; no per-shape ray test, no cylinder mesh;
  show_build --check does not yet compare mesh volume or bounds. CYLINDER collision for tubes
  is coded but not exercised (the tuyere is omitted in forge_v2).
- Not run as a pytest test: thermal (takes minutes). No gas_samples arrows in Blender, no
  sheet legend for result fields. docs/RESEARCH.md, DECISIONS.md, PLAN.md not updated.
- Mass of granular beds uses material voidage and particle density; centre of gravity of a
  box with an off-centre hole uses the box centre.

# ForgeCAD handover

Written 11 December 2026, and updated the same day when the open-work list was closed. No commit has been made. This folder has no git repository; do not run `git init`. Do not edit `fixtures/`. Do not regenerate the golden file. Do not delete `forge-engine.blend` or `forge-engine.blend1` unless the owner says so.

## Goal and philosophy

ForgeCAD is a generic engine for physical DIY builds. A firebrick is the first part type, not a special case. Later shapes (bar, tube, rebar, bends) and later checks (drop test, smoke preview, airflow, strength, temperature) read the same build file. None of them becomes the source of truth.

JSON text files are the only model. Humans and agents create, copy, and move parts by editing JSON. A copy is another entry. Names and groups are labels. Groups supply drawing colour and the legend. Each entry has an open `state` object (missing means `{}`) for later per-part values such as temperature. Pose is the minimum corner `(x, y, z)` in millimetres, the size `(dx, dy, dz)`, and an optional unit quaternion `[w, x, y, z]` about the box centre. Missing rotation is identity.

The core is pure Python on the standard library. It does not import `bpy`, numpy, or matplotlib. It loads part and build files, runs checks, and writes an ISO drawing as SVG with `xml.etree` only.

Blender 5.3.1 is only a viewer now, and later a simulation runner. It loads a build and shows one object per entry. There is no editing add-on, no write-back, no duplicate handler, and no MCP server. Target that Blender only. Do not add compatibility branches for older Blender, defensive fallbacks, or padding. The code should stay lean and fully working: bare metal, but the public behaviour has to be real.

The project will be published on GitHub. Do not put personal paths, machine-specific Python versions, or personal data in the code or the README.

## Test rule

Tests check what the engine promises, through public entry points, so they stay valid when the internals are rewritten:

- the `forgecad` CLI (`python -m forgecad check` and `draw`)
- `load_build` (and `load_part` / `save_build` / `save_part` where the promise is the file format)
- `draw_svg`
- the Blender viewer script

Good tests: the fixture's mass, centre of gravity, and 18 contacts; overlap, a duplicate name, or a bad file makes `check` exit 1; the sheet obeys the ISO rules; Blender matches the file.

Not allowed: tests of private helpers, exact internal coordinates, exact wording of messages beyond the part name, or one test per small code path. Fewer tests is better.

The golden-edge test, the no-bpy scan, and the headless viewer test stay. The PNG comparison is a report, not a gate. It is `scripts/png_diff.py`, run by hand. It is not a pytest test.

## Current state

Verified in this session on 11 December 2026.

- 17 pytest tests pass (`python -m pytest` from the repo root: `17 passed in 35.50s`). Before the review fixes there were 22. The sheet test was extended; no test file was added.
- The forge base is 19 bricks, bounds 578 × 358 × 344 mm, mass 66.5 kg, centre of gravity x 276.789, y 179.000, z 129.368 mm, 18 face contacts, no overlaps, nothing inside another brick.
- `python -m forgecad check examples/forge_base_v1.json --part parts/firebrick.json` exits 0.
- The same command on a build with a problem exits 1. Problems are overlap and inside. A duplicate entry name and any other `ValueError` or `OSError` from loading also exit 1. Contacts are printed and are not a failure.
- The drawing of this forge is A3 landscape at `SCALE 1:5`, printed once, in the title block. Paper line widths stay 0.50 mm visible and 0.25 mm hidden and phantom. There is no SVG `transform`. The scale is chosen from the free rectangle left after the legend, the 180 mm title block, the note, and the margin that holds each dimension line, its tick numbers, and its axis title. Dimension lines sit outside the projected outline (`data-role="dimension"`). Extension lines are `data-role="extension"` and may touch the outline. Tick numbers sit beyond the dimension line, and each axis title sits beyond the numbers. Both end ticks of an axis are always kept. An inner tick is dropped only when its paper label would overlap a tick already kept on that axis. Part labels are a white text under a coloured text, with no `paint-order`. The title block is a 180 mm rectangle with a 0.7 mm outline and 0.25 mm rules between the fields.
- A 3000 × 114 × 64 mm wall drawn to `out/long_wall.svg` (not a fixture) prints `SCALE 1:10`. Its dimension texts include `3000`, `114`, and `64`. The same promise is inside the existing sheet test, so the suite is still 17 tests.
- Headless viewer, exit 0, prints `OK 19 objects, centres within 0.01 mm`:

```text
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup --background --python-exit-code 1 --python scripts/show_build.py -- --check examples/forge_base_v1.json --expect-count 19
```

The same command with `--expect-count 20` calls `sys.exit(1)`. The pytest only asserts a non-zero exit, and it skips when Blender is missing, so a green pytest run is not a substitute for this command. A missing build path also exits non-zero. The script opens the build path as given, relative to the current folder. `--python-exit-code 1` is required: without it, a script exception still exits 0 on Blender 5.3.1.

Other commands:

```text
python -m pytest
python -m forgecad check examples/forge_base_v1.json --part parts/firebrick.json
python -m forgecad draw examples/forge_base_v1.json --part parts/firebrick.json -o out/forge_base_v1.svg
python scripts/png_diff.py examples/forge_base_v1.json --part parts/firebrick.json
```

Blender on this machine: 5.3.1, hash `6dba84d904e6`, built 2026-12-08 02:50:58. Embedded Python: `3.13.13 (main, Sep 28 2026, 06:58:05) [MSC v.1944 64 bit (AMD64)]`. The checker tests ran on system Python 3.11.9. That version belongs in `docs/RESEARCH.md`, not in the README.

`fixtures/` and `examples/` copies of the build JSON and the golden edges file are byte-identical. The golden file is 3,390 lines, 36,644 bytes, SHA-256 `2E209DBB1F64DBD2A7C44D19EDF75FFB54B7588A08F4848399BDA6F345ECF172`. View is elevation 35, azimuth −35, projection `ortho`. `overall_mm` is `[578, 358, 344]`. `overlaps` is empty. 225 segments: 92 visible, 133 hidden. Each segment has `part`, `group`, `from`, `to`, `state`.

## File map

- `APPROVED_PLAN.md` — the approved design for the first slice. Its front-matter todos are still marked pending; the work itself is done. Read it for the original acceptance numbers.
- `README.md` — Windows steps for pytest, check, draw, the viewer, and the hand-run PNG report. The viewer commands are run from the repo root. The machine-specific Python 3.11.9 sentence is gone; that version stays in `docs/RESEARCH.md`.
- `pyproject.toml` — package `forgecad` 0.1.0, Python `>=3.11`, no runtime dependencies. Optional `report` is matplotlib and Pillow. Optional `dev` is pytest. Pytest `pythonpath` is `.`.
- `.gitignore` — `out/`, `__pycache__/`, `.pytest_cache/`, `*.blend1`. It does not ignore `forge-engine.blend`.
- `docs/PLAN.md` — this slice in short, plus the five later slices. None of those slices is started.
- `docs/DECISIONS.md` — why JSON is the only model, why the viewer deletes every object, why `--python-exit-code 1` is required, why rotated boxes stay, why occlusion is the interior ray, why the sheet is A3 with coordinates scaled in Python, why SVG stays in the standard library, why there is no MCP, and why strength and airflow wait.
- `docs/RESEARCH.md` — 11 December 2026 machine versions and the URLs for Blender 5.3.1, the 5.4 alpha schedule, the mesh and material API, `--python-exit-code`, ISO 128-2, ISO 5455, ISO 5456-3, ISO 5457, ISO 7200, ISO 129-1, ISO 3098-1, OpenFOAM 14, OpenCFD v2606, and CfdOF's older supported range.
- `docs/HANDOVER.md` — this file.
- `forgecad/__init__.py` — re-exports the public load, save, check, copy, draw, and segment functions. Does not export `CHECKS`.
- `forgecad/__main__.py` — `check` prints `entries N`, walks `CHECKS`, exits 1 if any problems list is non-empty or loading raises `OSError` or `ValueError`. `draw` writes the SVG.
- `forgecad/model.py` — part and build load/save. Duplicate names raise `ValueError` that includes the name. Size must be a permutation of the part within 0.01 mm. Unknown keys round-trip. Empty `state` and identity rotation are omitted on save.
- `forgecad/quat.py` — unit quaternion `[w, x, y, z]`, Hamilton, right-handed. `from_axis_angle` takes degrees.
- `forgecad/vec.py` — `add`, `sub`, `scale`, `dot`, `cross`, `length`, and `centre` (minimum corner plus half size).
- `forgecad/edit.py` — `copy_group`: prime the name, set the new group, add the shift, set `state` to `{}`, append in memory, do not write a file.
- `forgecad/shapes/__init__.py` — shape registry. Only `box` is registered.
- `forgecad/shapes/box.py` — box volume, eight corners, twelve edges, six faces. Corner order matches the fixture scripts. Rotation is about the centre.
- `forgecad/checks/__init__.py` — re-exports the geometry checks and `CHECKS`. Importing it registers the reporters.
- `forgecad/checks/geometry.py` — the six public checks return plain values. Six report functions return `(text, problems)` and are what `CHECKS` holds. Mass is density times `shape.volume`. Overlap and inside are the only checks with a non-empty problems list. Vec helpers use the plain names `add`, `sub`, `scale`, `dot`, `cross`, `length`, and `centre`.
- `forgecad/draw/__init__.py` — re-exports `draw_svg`, `model_plane`, `paper_scale`, `visible_segments`, and the ray helpers.
- `forgecad/draw/occlusion.py` — `ray_hits_interior` matches the fixture (EPS `1e-4`, start offset `1e-3` mm). Oriented boxes use that test in the local frame. Edges split where visibility changes. Shared edges drop only on an exact unordered endpoint pair. Phantom parts do not occlude and are drawn as one phantom span. Vec helpers use the plain names `add`, `scale`, and `sub`.
- `forgecad/draw/svg.py` — A3 SVG. Frame 0.7 mm at x=20, y=10, 390 × 277. The title block is a 180 mm rectangle in the bottom-right, outline 0.7 mm, field rules 0.25 mm. Scale is chosen from the free rectangle after the legend, the title block, the note, and the per-side margin for dimension lines and their text. This forge is 1:5. Labels are two text elements, halo first, with no `paint-order`. Each dimension axis uses the bounding-box edge that lies on the projected outline. Both end ticks are kept; inner ticks are dropped only when their paper labels overlap. Layers are `frame`, `model`, `dimension`, `legend`, `note`, `title`.
- `scripts/show_build.py` — deletes every object, builds one mesh per entry in metres, origin at the box centre, quaternion `(w, x, y, z)`, one material per group from the node tree `materials.new` already creates. No `use_nodes`. Argparse on the tokens after `--`. The build path is used as given, relative to the current folder. One count check. `load_build` errors are caught only as `OSError` and `ValueError`.
- `scripts/png_diff.py` — hand-run report. Names `{stem}_render.png`, `{stem}_diff.png`, and `{stem}_diff.txt`. A pixel differs when any channel differs by more than 16. Always returns 0. Uses public `model_plane`.
- `parts/firebrick.json` — box 230 × 114 × 64 mm. Density `2.0857170099160945e-06` kg/mm³, which is 3.5 kg per brick. Extra material field `comment` is kept and ignored.
- `examples/forge_base_v1.json` — byte copy of the fixture build. 19 axis-aligned bricks. No `part`, `state`, or `rotation`. Floor bricks `F1`–`F5` have `label_at` `top`. Groups W1, F, W2.
- `examples/forge_base_v1_golden_edges.json` — byte copy of the golden segments. Never regenerate it.
- `examples/forge_base_v1_reference.png` — byte copy of `fixtures/forge_base_v1_3d.png`. Matplotlib picture, not a pass/fail gate.
- `fixtures/forge_base_v1.json` — approved build. Do not edit.
- `fixtures/forge_base_v1_golden_edges.json` — approved golden file. Do not edit.
- `fixtures/techdraw3d.py` — numpy/matplotlib record of the reference picture and of `ray_hits_interior`. Tests must not import it. It samples edges in bins of about 4 mm. The engine does not.
- `fixtures/make_golden.py` — how the golden file was written, with the same 4 mm bins. Tests must not import it. Do not run it to refresh the golden file.
- `fixtures/forge_base_v1_3d.png` — the reference picture that was copied to `examples/`.
- `tests/paths.py` — repo-relative paths to the part, the example build, the golden file, and `fixtures/`.
- `tests/test_model.py` — byte copies, unknown material field, bad size 230 × 114 × 65, and state plus rotation round-trip (including missing state and identity rotation on the forge).
- `tests/test_mass.py` — bounds, 66.5 kg, centre of gravity, and W1 copied to W2 with y + 294 mm without rewriting the fixture.
- `tests/test_checks.py` — the 18 contacts and no overlaps or insides; edge and point touches are not contacts; 90° yaw matches the swapped box; 45° yaw is an overlap.
- `tests/test_sheet.py` — one forge-sheet test: scale text once, 0.7 mm frame, text inside the frame, ISO line widths, model and dimension lines clear of the title and the legend, dimension lines and dimension texts outside the projected outline, no `paint-order`, and a 180 mm title block with a 0.7 mm outline and 0.25 mm field rules.
- `tests/test_review.py` — forge `check` exits 0; an A1 copy shifted +50 mm in x exits 1; a second box named `A1` raises and the CLI exits 1.
- `tests/test_golden.py` — 1 mm samples, drop anything within 5 mm of a golden endpoint, both directions, 0.05 mm, same visible/hidden state. Golden bytes unchanged.
- `tests/test_no_bpy.py` — no `import bpy` or `from bpy` under `forgecad/`.
- `tests/test_viewer.py` — the only test file that starts a process. Every `subprocess.run` passes `stdin=subprocess.DEVNULL`. Skips if Blender is not at `FORGECAD_BLENDER` or the Blender 5.3 default path.
- `forge-engine.blend` — unused default cube. Not an input. Owner decides whether to delete it.
- `forge-engine.blend1` — Blender backup of that cube. Ignored by git. Owner decides whether to delete it. Do not touch either file in the next session.
- `out/forge_base_v1.svg` — last drawing from this session. Generated. Not source of truth.

## Decisions and rejected options

- JSON is the only model. Rejected: editing in the Blender viewport and writing the scene back. That needs handlers, scale baking, and a second copy of the truth.
- The viewer deletes every object, not only Camera, Cube, and Light. A startup file can contain more.
- `--python-exit-code 1` is on the headless command. Rejected: relying on a raised exception alone. On Blender 5.3.1 that still exits 0. The script also calls `sys.exit(1)` and does not rely only on `assert`.
- Rotated boxes stay in this slice even though the forge file is axis-aligned. Rejected: a second geometry path the first time a part is yawed. Identity rotation uses the world-axis ray and the AABB contact test. Any other rotation uses the local-frame ray and the separating-axis test.
- Occlusion follows `ray_hits_interior` in `fixtures/techdraw3d.py`: open interior, EPS `1e-4`, start offset `1e-3` mm, view `(cos e cos a, cos e sin a, sin e)`. The engine splits at the real visibility change. Rejected: copying the fixture's 4 mm midpoint bins. Those bins produced the golden file (for example the cut at z = 64.561, while the plane is z = 64). The golden comparison drops samples within 5 mm of any golden endpoint so that rounding is not the gate. An exact check of this rule left 0 failing samples of 27069 when the slice was specified.
- An edge is dropped only when the same unordered pair of endpoints was already drawn. Sharing a corner is not a reason to drop it. Do not weld a short edge that only partly lies on a longer one.
- The sheet is A3, 420 × 297 mm, one user unit one paper millimetre. Strokes are 0.50 and 0.25 mm on the paper. Scale is applied by dividing coordinates in Python. Rejected: an SVG `transform`, and printing the 1:1 drawing smaller, both of which would shrink ISO 128-2 dashes.
- The scale is the largest ISO 5455 reduction that fits the free area left after the legend, the 180 mm title block, the note, and the margin for the dimension line, the tick numbers, and the axis title. Each side is at least 8 mm, and wider where that text needs it. For this forge that is still 1:5. 1:2 does not fit that free rectangle. Rejected: centring on the whole 390 × 277 mm drawing area, which lets a larger build cover the legend or the title block.
- The title is printed once, in the title block, and long lines wrap inside 180 mm (ISO 7200). Rejected: a second copy at the top of the sheet, and printing `SCALE 1:5` both in the footer and again above it.
- The six public check functions keep plain return values: bounds and centre of gravity are triples of millimetres, mass is a float, overlap and inside are lists of strings, contacts are a set of name pairs. `CHECKS` holds small report functions that call those and return `(text, problems)`. Rejected: changing the public functions to return a result object, and the earlier `_check_*` wrappers that only returned the same value and did nothing for the exit code.
- Contacts are information. Overlap and inside are failures. Duplicate names are a load error, not a check.
- The PNG diff is a hand-run script. Rejected: a pytest that spawns it. On a shell with no usable stdin that subprocess raised `OSError` WinError 50, so the suite was 1 failed and 21 passed. Also rejected: hard-coded `forge_base_v1` output names, and importing the private `_model_plane`.
- `fixtures/` is never edited. The three artifacts are filesystem copies. Tests do not import `techdraw3d.py` or `make_golden.py`. The golden file is never regenerated.
- Blender 5.3 only. `bpy.data.materials.new` already creates the node tree. `Material.use_nodes` is deprecated and setting it does nothing. Rejected: `if tree is None: mat.use_nodes = True`.
- No git commit in this session. The owner has not asked for one.
- `forge-engine.blend` and `forge-engine.blend1` stay until the owner decides. They are unused default-cube files, not a forge.

The sheet paragraph in `docs/DECISIONS.md` matches the code and this handover. The scale is chosen from the free rectangle and printed once, in the title block.

## How this session got here

The owner approved a design: JSON model, standard-library checks and SVG, Blender 5.3.1 as a viewer only, the forge base as the first test. The first implementation plan was then corrected before building: the headless command must pass `--python-exit-code 1` and `--expect-count`; `--check` is generic; the sheet is A3 with ISO 5455 scale applied to coordinates; edge dedup is an exact unordered endpoint pair. That slice was built. Pytest then had 22 tests, including ray helpers, a phantom dash test, and a PNG pytest.

A review found that `check` exited 0 on overlaps, duplicate names loaded and then confused the viewer, the PNG subprocess failed without a console stdin, and the sheet had a long footer, two scale lines, ticks on the bricks, labels with no backing, and no frame. A follow-up correction from the owner kept the six public check functions unchanged, printed the title only in the title block, fitted the model in the free area, replaced the PNG pytest with the hand script, and cut the suite to public promises. That correction was implemented. 17 tests pass. The owner's reviewer then listed the open work. This session closed that list.

## Open work closed on 11 December 2026

Do not start the later slices (drop test, more shapes, smoke, OpenFOAM, strength) until the owner says so.

- [x] **Dimension axes sit outside the outline.** Each axis uses the bounding-box edge on the projected outline, offset outward. Tick numbers sit beyond the line and the axis title sits beyond the numbers. `tests/test_sheet.py` rejects a dimension line or dimension text that enters the convex hull of the projected corners. Extension lines are `data-role="extension"` and may touch the model. The new assertions failed on the old drawing before the fix.
- [x] **Label halo does not use `paint-order`.** A white text is drawn first and the coloured name second.
- [x] **Space is reserved for the numbers and titles.** The free rectangle insets each side by the text that hangs past the model, and by at least 8 mm. The temporary 3000 mm wall printed `SCALE 1:10`, and every text stayed inside the frame. No pytest was added for that check.
- [x] **Title block borders.** The block is a 180 mm rectangle. The outline is 0.7 mm, the same width as the drawing frame. The field rules are 0.25 mm. The sheet test asserts both widths and failed before the rectangle was drawn.
- [x] **`scripts/show_build.py` is lean.** The build path is the path given, relative to the current folder. One count check. Only `OSError` and `ValueError` from loading are caught.
- [x] **Plain vec names.** `geometry.py` and `occlusion.py` import `add`, `sub`, `scale`, `dot`, `cross`, and `length` under those names.
- [x] **README.** The sentence `This machine's checker uses Python 3.11.9.` is gone. The version remains in `docs/RESEARCH.md`.
- [x] **Blend files were left in place.** `forge-engine.blend` and `forge-engine.blend1` are unused default-cube files. The owner has not asked to delete them. Do not touch them.

## Rules for the next session

- Check the date first. Research online where a version, API, or standard matters. Blender 5.3.1 was current on 11 December 2026. Blender 5.4 was still alpha until 3 February 2027. Confirm that again if the date has moved.
- Use subagents for research, planning, and implementation.
- Write a plan and wait for the owner's approval before changing code.
- New tests must fail on the current code before the fix. The large-wall frame check in open work (c) is the exception: look at the drawing, do not add a pytest.
- Paste real command output. Do not claim a pass without it.
- Keep the test rule in this file. Do not add tests of private helpers.
- JSON stays the only model. The core stays on the standard library. Blender stays a viewer. `fixtures/` stays untouched. The golden file stays untouched. No commit unless the owner asks.
- Latest Blender only. No compatibility code and no defensive padding.
- No personal paths or personal data in the code or the README.
