# Research notes

Checked on this machine on 11 December 2026.

## This machine

- `blender --version`: Blender 5.3.1, hash `6dba84d904e6`, built 2026-12-08 02:50:58, branch `blender-v5.3-release`.
- `sys.version` inside that Blender: `3.13.13 (main, Sep 28 2026, 06:58:05) [MSC v.1944 64 bit (AMD64)]`.
- The checker and pytest run on the system interpreter, Python 3.11.9. The core does not import `bpy`.

## Blender

- Download: https://www.blender.org/download/ — 5.3.1 was still the current stable build on 11 December 2026 (released 8 December 2026).
- Corrective releases: https://developer.blender.org/docs/release_notes/5.3/corrective_releases/ — 5.3.1 is the only 5.3 corrective listed.
- 5.4 milestone: https://projects.blender.org/blender/blender/milestone/52 — alpha until 3 February 2027, release planned 11 May 2027. https://developer.blender.org/docs/release_notes/5.4/
- Scene units: https://docs.blender.org/manual/en/5.3/scene_layout/scene/properties.html — internal coordinates stay in metres when the unit scale is 1. The viewer divides millimetres by 1000 and sets the display unit to millimetres.
- Object origin: https://docs.blender.org/manual/en/5.3/scene_layout/object/origin.html — the viewer puts the origin at the box centre.
- Mesh creation, API 5.3: https://docs.blender.org/api/5.3/bpy.types.Mesh.html — `bpy.data.meshes.new`, `Mesh.from_pydata`, `bpy.data.objects.new`, `Collection.objects.link`.
- Materials, since Blender 5.0: `bpy.data.materials.new` creates the default node tree. `Material.use_nodes` is deprecated and setting it does nothing. https://developer.blender.org/docs/release_notes/5.0/python_api/
- Command line: https://docs.blender.org/manual/en/latest/advanced/command_line/arguments.html (Blender 5.3 manual, page last updated 11 December 2026). `--python-exit-code` sets the exit code in 0..255 when a command-line script raises; zero disables that behaviour. A script that raises, without the flag, still exits 0. With `--python-exit-code 1` the process exits 1, and `sys.exit(1)` in the script also exits 1. Flags belong before `--python`.
- Python wheels can be bundled (https://docs.blender.org/manual/en/5.3/advanced/extensions/python_wheels.html). This slice does not bundle any. Freestyle is unused. The viewer is a mesh display, not a line renderer.
- Mantaflow is still Blender's gas and liquid solver. A later smoke preview can use it as a picture only, not as engineering numbers.

## Drawing standards

- ISO 128-2:2022, Technical product documentation — General principles of representation — Part 2: Basic conventions for lines. https://www.iso.org/standard/83355.html. Narrow width `d = 0.25` mm, wide `0.50` mm. Type 01.2 continuous wide. Type 02.1 dashed narrow, dash `12d`, gap `3d`. Type 05.1 long-dashed double-dotted narrow, `24d, 3d, d, 3d, d, 3d`. These lengths are on the paper.
- ISO 5455:1979, Technical drawings — Scales. https://www.iso.org/standard/11500.html. Confirmed 8 January 2025 (stage 90.93). Recommended reductions include 1:1, 1:2, 1:5, 1:10, 1:20, and further powers of ten in that series. The sheet writes `SCALE 1:5` for the forge base, which is the largest of those scales that fits.
- ISO 5456-3:1996, Technical drawings — Projection methods — Part 3: Axonometric representations. https://www.iso.org/standard/11503.html. Confirmed 8 January 2025 (stage 90.93). Parallel projection, Z vertical. The forge view is elevation 35° and azimuth −35°, the view recorded by the golden file. That is not the equal-angle isometric in the standard.
- ISO 5457:1999, sizes and layout of drawing sheets. Confirmed in 2026. https://www.iso.org/standard/29017.html. A3 landscape trimmed sheet is 420 × 297 mm. The frame is a 0.7 mm line, 20 mm from the left edge and 10 mm from the other three (drawing area 390 × 277 mm). The title block is in the bottom-right of that area.
- ISO 7200:2004, data fields in title blocks. Confirmed in 2025. https://www.iso.org/standard/35446.html. The title block is 180 mm wide on every sheet size.
- ISO 129-1:2018, presentation of dimensions. Confirmed in 2023. https://www.iso.org/standard/64007.html. Dimension lines are continuous narrow lines placed outside the outline. The outline itself is not a dimension line.
- ISO 3098-1 lettering. Nominal heights include 3.5 mm. The SVG uses that size for text.

The reference PNG was drawn by matplotlib with stroke widths 1.6 and 0.8 at 140 dpi. It is a picture of the same model, not the line-width gate.

## Later solvers (not used in this slice)

- OpenFOAM Foundation 14, July 2026: https://openfoam.org/version/14/
- OpenCFD OpenFOAM v2606, June 2026: https://www.openfoam.com/news/main-news/openfoam-v2606
- CfdOF still documents Foundation 9–13 and OpenCFD 2006–2512: https://github.com/jaheyns/CfdOF

An airflow export would write a case from the same build file. It would not become the model.
