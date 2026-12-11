# ForgeCAD plan

JSON files are the only source of truth. ForgeCAD checks and draws them in pure Python. Blender 5.3.1 only displays a build, one object per entry. Bricks and `examples/forge_base_v1.json` are the first test. Airflow and strength stay later checks on the same model.

The engine is generic. A brick is the first part, not a special case. A later bar, tube, bend, airflow check, or temperature check is another shape or another check on the same build.

`fixtures/` is the approved reference. Nothing in this slice edits that folder. The three reference artifacts are copied byte for byte into `examples/`. `forge-engine.blend` is Blender's default cube and is not an input.

## This slice

- Part catalogue: `parts/firebrick.json` is a box, 230 × 114 × 64 mm flat. Density is 3.5 kg divided by that volume. Mass is density times volume. Unknown material fields are kept and ignored.
- Build entries name a part. A missing part uses the build's top-level `part`, or the path the caller passes. This fixture has neither, so the caller passes `parts/firebrick.json`. A box whose `dx, dy, dz` is not a permutation of the part size within 0.01 mm is rejected.
- `state` defaults to `{}`, is stored, and round-trips. Overlap, mass, centre of gravity, and the drawing ignore it.
- Pose is the minimum corner, the size, and an optional unit quaternion `[w, x, y, z]` about the box centre. The default rotation is identity.
- Checks: world bounds, mass, centre of gravity, overlap, a part whose corners lie inside another, and face contact. Contact is a shared face with gap at most 0.01 mm and area greater than 0. Edge and point touches are not contacts. A deeper intersection reports `Part X overlaps Part Y by N mm`.
- Copy helper: copy a group, prime each name, assign the new group, shift in millimetres, and set `state` to `{}`. It does not write the fixture.
- Drawing: SVG via `xml.etree`, A3 landscape, ISO 128-2 paper line widths, ISO 5455 scale chosen so the projected model fits the drawing area, ISO 5456-3 parallel projection with Z up, elevation 35°, azimuth −35°. Hidden lines follow the open-interior ray in `fixtures/techdraw3d.py`. The golden comparison is on 3D segments, and the golden file is never regenerated.
- Viewer: `scripts/show_build.py` deletes every object, then builds one mesh per entry in metres, origin at the box centre. The headless check uses `--python-exit-code 1`, `--check`, and optional `--expect-count`.

## Later slices

Each one ends with tests before the next starts. Each one reads the build file. None of them becomes the source of truth.

1. **Drop test.** Start from Blender. One rigid body per entry. Report any part whose pose changes by more than 1 mm or 1°. This is a fall test, not a strength test. Bricks are small for Bullet's "about 20 cm" tip, so the report records the substeps and the threshold.
2. **More shapes.** Square bar, round bar, tube, and rebar as new part files and shape modules. Bent stock is another shape module.
3. **Smoke preview.** Mantaflow gas domain, labelled visual only, not engineering numbers.
4. **Airflow export.** A mesh and one OpenFOAM case for cold air, a tuyere, a porous bed, and a heat source. Foundation v14 `solver fluid` with perfect gas, or OpenCFD v2606 `buoyantPimpleFoam` if a native Windows binary is required. Permeability is an input. No combustion.
5. **Strength and temperature.** Only when a real free solver is chosen. Per-part values go in `state`. Catalogue values stay on the material. Nothing in the brick slice fakes those results.
