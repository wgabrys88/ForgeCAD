---
name: ForgeCAD brick engine
overview: "JSON files are the only source of truth. ForgeCAD checks and draws them in pure Python. Blender 5.3.1 only displays a build, one object per entry. Bricks and forge_base_v1 are the first test. Airflow and strength stay later checks on the same model."
todos:
  - id: core-model
    content: "Copy the fixture files. Each entry names a part, defaulting to firebrick when omitted. Reject a box that is not a permutation of that part. State, mass, centre of gravity, and the W2 copy helper stay"
    status: pending
  - id: checks
    content: Overlap and inside tests, plus a contact test that requires exactly the 18 fixture pairs and fails on any extra or missing pair
    status: pending
  - id: drawing
    content: Stdlib SVG. Golden test samples every 1 mm and drops samples within 5 mm of any golden endpoint. PNG difference is a report only
    status: pending
  - id: viewer
    content: "Viewer deletes every object, then builds the file. Headless check uses blender --factory-startup --background --python scripts/show_build.py -- --check examples/forge_base_v1.json"
    status: pending
  - id: docs
    content: README and docs, including machine-verified Blender 5.3.1 and Python 3.13.13 in docs/RESEARCH.md
    status: pending
isProject: false
---

# ForgeCAD brick engine

## What this is

A free Windows tool for a DIY forge. Humans and scripts edit JSON. The core checks that JSON and draws it. Blender 5.3.1 only shows the build, and later slices start simulations from that same file. A copy is another JSON entry, not a Blender duplicate.

The engine is generic. A brick is the first part, not a special case. A later bar, tube, bend, airflow check, or temperature check is another shape or another check on the same build.

The existing [forge-engine.blend](forge-engine.blend) is Blender’s default cube. It is not a forge and is not an input. [fixtures/](fixtures/) is the approved reference. Nothing in this slice edits that folder.

## Approaches

- **Recommended.** The build file is the model. The core never reads a Blender scene. A viewer script creates one object per entry so you can look at it. Physics, when it arrives, reads the same entries as independent objects.
- Editing in the viewport and writing the scene back. That needs handlers, scale baking, and a second copy of the truth. This slice does not do it.
- A full structural and CFD program now. Blender’s rigid body and smoke systems do not calculate steel yield, bending, squeeze, or temperature. Those are later checks.

## Architecture

```mermaid
flowchart LR
  partFiles[Part JSON]
  buildFile[Build JSON]
  core[ForgeCAD core]
  checks[Check registry]
  drawing[ISO drawing]
  viewer[Blender viewer]
  partFiles --> core
  buildFile --> core
  core --> checks
  core --> drawing
  buildFile --> viewer
```

There is no arrow from Blender back to the build file.

- A **part file** is the catalogue. [parts/firebrick.json](parts/firebrick.json) is a box, `230 x 114 x 64` mm when lying flat, with a material name and density. Density is `3.5 kg / (230 × 114 × 64 mm³)`. Mass is always density times volume. Extra material fields are kept and ignored.
- A **build file** is the assembly. [fixtures/forge_base_v1.json](fixtures/forge_base_v1.json) is copied byte for byte to [examples/forge_base_v1.json](examples/forge_base_v1.json). It is not retyped. Each box is one independent solid: name, group, minimum corner, size, optional `label_at` and `phantom`, and a `part` field. Names and groups are labels. Groups supply the drawing colour and the legend.
- The fixture entries omit `part`, and the fixture is not edited to add it. The loader takes a build-level default. A top-level `part` on a build file fills entries that omit the field. This fixture has no top-level `part` either, so the caller passes `parts/firebrick.json`. Mass and material come from that part, not from the box.
- The loader rejects a box whose `dx, dy, dz` is not a permutation of the part size within 0.01 mm. Flat, on edge, and on end are those permutations. A test loads a `230 x 114 x 65` box with the firebrick default and expects rejection.
- Each build entry has an open `state` object. Missing `state` loads as `{}`. It is stored and round-trips. Overlap, mass, centre of gravity, and the drawing ignore it. A later temperature, or any other per-part value, is a field in that object.
- Pose stays in the model for later angled parts: centre plus rotation, identity when the file only has an axis-aligned box. This fixture is axis-aligned. Flat, on edge, and on end are sizes in the JSON, not Blender rotations.

Internal length in Blender is metres. Unit scale does not change internal coordinates ([scene units](https://docs.blender.org/manual/en/5.3/scene_layout/scene/properties.html)). The viewer divides millimetres by 1000. The core and the JSON stay in millimetres.

Seams that stay stable:

- `Shape` registry. `box` is the only shape in this slice.
- `Check` registry. Overlap and contact ship now. A drop test, smoke, an OpenFOAM export, or a strength check is another check on the same build. `state` and unknown material fields wait until a check reads them.

## Reference files

Present on 11 December 2026. Copy with the filesystem. Do not edit [fixtures/](fixtures/) and do not retype the JSON or the PNG.

- [fixtures/forge_base_v1.json](fixtures/forge_base_v1.json) to [examples/forge_base_v1.json](examples/forge_base_v1.json)
- [fixtures/forge_base_v1_golden_edges.json](fixtures/forge_base_v1_golden_edges.json) to [examples/forge_base_v1_golden_edges.json](examples/forge_base_v1_golden_edges.json)
- [fixtures/forge_base_v1_3d.png](fixtures/forge_base_v1_3d.png) to [examples/forge_base_v1_reference.png](examples/forge_base_v1_reference.png)

[fixtures/techdraw3d.py](fixtures/techdraw3d.py) and [fixtures/make_golden.py](fixtures/make_golden.py) are the record of how the golden file was made. The tests do not import them. They depend on numpy and matplotlib. The core stays on the standard library.

The fixture has no `elev` or `azim` keys. Both scripts default to elevation 35 and azimuth −35, and the golden file records that view. The engine uses those defaults. Group labels and colours are whatever the copied file contains.

## First slice

Target: installed Blender **5.3.1**. No add-on, no sidebar, no MCP server. Checked again on this machine on Friday 11 December 2026:

- `blender --version`: Blender 5.3.1, hash `6dba84d904e6`, built 2026-12-08 02:50:58
- `sys.version` inside that Blender: `3.13.13 (main, Sep 28 2026, 06:58:05) [MSC v.1944 64 bit (AMD64)]`
- The 5.3 corrective-release page still lists 5.3.1 (8 December 2026) as the only corrective. 5.4 is alpha until 3 February 2027

[docs/RESEARCH.md](docs/RESEARCH.md) records those strings and the URLs. Creating meshes in background mode is still `bpy.data.meshes.new`, `Mesh.from_pydata`, `bpy.data.objects.new`, and `Collection.objects.link` ([API 5.3](https://docs.blender.org/api/5.3/bpy.types.Mesh.html)).

Viewer, [scripts/show_build.py](scripts/show_build.py):

- `blender --python scripts/show_build.py -- examples/forge_base_v1.json` loads the build and shows it
- One mesh object per entry. Origin at the box centre ([object origin](https://docs.blender.org/manual/en/5.3/scene_layout/object/origin.html)). Location is that centre in metres. Object name is the JSON name. A material uses the group colour. A stored rotation is applied. This fixture has none
- The viewer deletes every object in the scene, then creates the build. A startup file can contain more than Camera, Cube, and Light, so deleting only those three names is not enough
- Headless command, flags before `--python` because Blender runs arguments in the order given ([command line](https://docs.blender.org/manual/en/5.3/advanced/command_line/arguments.html)):

`blender --factory-startup --background --python scripts/show_build.py -- --check examples/forge_base_v1.json`

It asserts exactly 19 objects and each centre within 0.01 mm of the JSON centre. It does not write a build file

This slice has no duplicate handler, no depsgraph handler, no write-back, no scale baking, no edit-mode warning, and no Shift+D rule.

Copy helper, pure Python, for agents and scripts:

- Copy every entry in a group, add a prime to each name (`A1` becomes `A1'`), assign the new group id, and add a shift in millimetres
- Test: copy group `W1` to group `W2` with a shift of 294 mm in y. The resulting name, group, x, y, z, dx, dy, dz match the fixture’s W2 entries in the same order. `state` on each new entry is `{}`. The fixture file is not rewritten

Checks, pure Python, no `bpy`:

- Oriented boxes stay in the model. Rejecting rotated entries here would mean a second geometry path the first time a part sits at an angle. This fixture is axis-aligned, and its file is unchanged. A shared face whose gap is at most 0.01 mm and whose area is greater than 0 is a contact. Edge-only and point-only touching are not contacts. A unit test covers both. A 2 mm joint is not a contact. A deeper intersection is `Part X overlaps Part Y by N mm`. A part whose corners lie inside another is `Part X is inside Part Y`
- Rotation unit tests. A firebrick rotated 90° about Z has the same eight corners, within 0.01 mm, as the axis-aligned box with those axes swapped. A firebrick yawed 45° about Z whose centre coincides with an axis-aligned firebrick is reported as an overlap
- Mass and centre of gravity from density and volume. The fixture’s centre of gravity is x 276.789, y 179.000, z 129.368 mm, within 0.01 mm
- Overall size is the world axis-aligned bounds, in mm

Drawing. The occlusion rule matches [fixtures/techdraw3d.py](fixtures/techdraw3d.py), not a looser face test. A point is hidden only when a ray from that point, offset `1e-3` mm along the view direction, passes through the open interior of a solid. The view direction is `(cos e cos a, cos e sin a, sin e)` with `e` and `a` in radians. Grazing and merely touching faces do not hide. `EPS` is `1e-4`, as in that file. Phantom parts do not occlude. An edge is split where visibility changes.

[fixtures/make_golden.py](fixtures/make_golden.py) sampled each edge in `n = max(12, int(length / 4))` steps, about 4 mm, and rounded coordinates to 0.001 mm. A transition such as z = 64.561 on `A1'` is that rounded step. The exact plane is z = 64. The golden file is never regenerated to make a test pass.

Paper line widths, ISO 128-2:2022, for the engine SVG. The reference PNG used matplotlib stroke widths 1.6 and 0.8 at 140 dpi. That PNG is not the line-width gate.

- narrow `d = 0.25 mm`, wide `0.50 mm`
- visible edges: continuous wide, type 01.2
- hidden edges: dashed narrow, type 02.1, dash `12d`, gap `3d`
- phantom parts: long-dashed double-dotted narrow, type 05.1, pattern `24d, 3d, d, 3d, d, 3d`
- parallel projection, Z vertical, elevation 35°, azimuth −35°
- group colour, legend, part labels, axis ticks at the real part-boundary coordinates, footer with the overall size
- SVG from `xml.etree` only. PDF (`reportlab`) and PNG (`matplotlib`) run outside Blender and are not imported by the core or by the viewer

Blender can bundle wheels ([Python wheels](https://docs.blender.org/manual/en/5.3/advanced/extensions/python_wheels.html)). This slice does not. The viewer only displays meshes. The drawing test reads geometry from JSON.

Golden comparison, geometry only. Part names and how a run is split into spans are ignored.

- Sample every golden segment every 1 mm, including both ends. Drop any sample within 5 mm of any golden segment endpoint. That includes box corners and transition points. The golden step is about 4 mm, so it misses real visible stubs of about 1 to 2 mm, such as the first ~1.45 mm of edge A1 from (114, 0, 0) to (114, 64, 0), which looks through the 2 mm joint. An exact engine will draw those stubs. Dropping every endpoint neighbourhood keeps them out of the comparison
- Every remaining golden sample must lie within 0.05 mm of an engine segment of the same state, visible or hidden
- Sample every engine segment every 1 mm, including both ends. Drop samples within 5 mm of any golden segment endpoint. Every remaining sample must lie within 0.05 mm of a golden segment of the same state. An extra engine line fails this direction
- A check of this rule against the exact `techdraw3d.py` visibility left 0 failing samples of 27069. Skipping only transition points, and still comparing the corner neighbourhoods, left 20. The golden file is not regenerated
- One unit case with a phantom part uses the 05.1 pattern. One unit case checks the interior rule: a ray through an open interior is hidden, and a face that only touches is not

PNG, report only, not a pass/fail gate. Outside Blender, write a difference image and the percentage of pixels that differ from [examples/forge_base_v1_reference.png](examples/forge_base_v1_reference.png). A pixel differs when any channel differs by more than 16. The percentage is printed and saved. The test does not fail on it. Fonts and the matplotlib stroke widths differ on Windows.

## Acceptance for this slice

- Bounds `578 x 358 x 344` mm
- 19 bricks, total mass 66.5 kg
- Centre of gravity x 276.789, y 179.000, z 129.368 mm, within 0.01 mm
- No overlaps
- Contacts are exactly these 18 unordered pairs. The test fails if any pair is missing or any extra pair is reported:
  - floor to front wall: `F1–A1`, `F2–B1`, `F3–A2`, `F4–B2`, `F5–A3`
  - floor to back wall: `F1–A1'`, `F2–B1'`, `F3–A2'`, `F4–B2'`, `F5–A3'`
  - front top course: `C1–A1`, `C1–B1`, `C2–A2`, `C2–B2`
  - back top course: `C1'–A1'`, `C1'–B1'`, `C2'–A2'`, `C2'–B2'`
- Copying W1 to W2 as specified above reproduces the fixture’s W2 entries
- A `230 x 114 x 65` box, with the firebrick default part, is rejected
- Edge-only touching and point-only touching are not contacts
- A firebrick rotated 90° about Z matches the swapped axis-aligned box. A firebrick yawed 45° about Z through another firebrick at the same centre is an overlap
- The golden sample test passes, and the golden file is unchanged
- The headless command above reports exactly 19 objects and centres within 0.01 mm

Core tests use pytest and do not import `bpy`. The viewer test is the headless command above.

## Docs in this slice

- [docs/RESEARCH.md](docs/RESEARCH.md): 11 December 2026. Machine Blender 5.3.1 and the full `sys.version`. 5.3.1 still the latest corrective, 5.4 still alpha. Scene units, mesh creation API, startup scene contents, Freestyle left unused, wheels left unused, ISO 128-2:2022 and ISO 5456-3:1996 catalogue status, Mantaflow still present, OpenFOAM Foundation 14 and OpenCFD v2606, CfdOF not claiming those versions, MCP left out
- [docs/DECISIONS.md](docs/DECISIONS.md): why JSON is the only source of truth, why the viewer deletes every object, why rotated boxes stay in this slice, why occlusion follows the interior ray in `techdraw3d.py`, why SVG stays in the standard library, why the PNG is a report, why MCP is absent, and why strength and airflow are later checks
- [docs/PLAN.md](docs/PLAN.md): this plan
- [README.md](README.md): Windows steps for Blender 5.3.1, pytest, edit a build file, run the checks, open the viewer

No git commit unless you ask.

## Later slices, same seams

Each one ends with tests before the next starts. Each one reads the build file. None of them becomes the source of truth.

1. **Drop test.** Start from Blender. One rigid body per entry. Report any part whose pose changes by more than 1 mm or 1°. This is a fall test, not a strength test. Bricks are small for Bullet’s “about 20 cm” tip, so the report records the substeps and the threshold.
2. **More shapes.** Square bar, round bar, tube, and rebar as new part files and shape modules. Bent stock is another shape module.
3. **Smoke preview.** Mantaflow gas domain, labelled visual only, not engineering numbers.
4. **Airflow export.** A mesh and one OpenFOAM case for cold air, a tuyere, a porous bed, and a heat source. Foundation v14 `solver fluid` with perfect gas, or OpenCFD v2606 `buoyantPimpleFoam` if a native Windows binary is required. Permeability is an input. No combustion.
5. **Strength and temperature.** Only when a real free solver is chosen. Per-part values go in `state`. Catalogue values stay on the material. Nothing in the brick slice fakes those results.

## Layout

- [forgecad/](forgecad/): core package, no `bpy`
- [parts/firebrick.json](parts/firebrick.json)
- [scripts/show_build.py](scripts/show_build.py): viewer only
- [examples/](examples/): copies of the three fixture artifacts
- [fixtures/](fixtures/): approved reference, never edited by this work
- [tests/](tests/)
- [docs/](docs/)
