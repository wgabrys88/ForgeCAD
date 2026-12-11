# Decisions

## JSON is the only source of truth

People and scripts edit part files and build files. A copy of a brick is another entry, not a Blender duplicate. The core never reads a Blender scene, and the viewer never writes a build file. Editing in the viewport and writing the scene back would need handlers, scale baking, and a second copy of the truth.

## The viewer deletes every object

A startup file can contain more than Camera, Cube, and Light. The headless check uses `--factory-startup` and still deletes every object before it builds, so the object count is the number of entries.

## `--python-exit-code 1`

On Blender 5.3.1 a `--python` script that raises still exits 0 unless `--python-exit-code` is set. The manual says zero disables that behaviour. The check command sets it to 1, and the script also calls `sys.exit(1)` after printing the reason, instead of relying only on `assert`.

## Rotated boxes stay in this slice

The forge file is axis-aligned. The model still stores a centre and a unit quaternion, identity when the file has no rotation. Rejecting rotated entries here would mean a second geometry path the first time a part sits at an angle. Overlap and contact use a separating-axis test when either box is rotated. The hidden-line ray is the same slab test in the box's local frame, so an identity quaternion matches the world-axis test used for this forge.

## Occlusion follows the interior ray

A point is hidden only when a ray from that point, offset 0.001 mm along the view direction, has a chord longer than 0.0001 mm through the open interior of a solid. The view direction is `(cos e cos a, cos e sin a, sin e)`. A face the ray only touches does not hide the point. Phantom parts are not occluders. Edges are split where that predicate changes. The fixture scripts sampled edges in bins of about 4 mm; those bins are how the golden file was made, and the golden file is not regenerated. The comparison drops samples within 5 mm of any golden endpoint so those rounded cuts are not the gate.

## The sheet is A3, and the scale is applied to the coordinates

ISO 128-2 line widths are paper widths. At 1:1 the projected forge is about 625 × 671 mm. Printing that smaller would shrink the 0.50 mm and 0.25 mm strokes. The SVG is an A3 sheet, 420 × 297 mm, one user unit per paper millimetre. The largest ISO 5455 reduction that fits the projected corners in the free rectangle is chosen in code. That rectangle is what remains of the 390 × 277 mm drawing area after the legend, the 180 mm title block, the note, and the margin that holds each dimension line, its tick numbers, and its axis title. For this forge it is 1:5. Coordinates are divided in Python. The SVG has no `transform` attribute, so dash arrays stay `3 0.75` and `6 0.75 0.25 0.75 0.25 0.75` in paper millimetres. Text is 3.5 mm. The scale is printed once, in the title block, as `SCALE 1:5`.

## SVG stays in the standard library

The core uses `xml.etree` only. PDF and PNG libraries are not imported by the core or by the viewer. The PNG difference against the matplotlib reference is a report: any channel difference above 16 is counted and saved, and the test does not fail on the percentage.

## No MCP server

This slice has no add-on, no sidebar, and no MCP server. Agents edit the JSON.

## Strength and airflow are later checks

Mass, overlap, contact, and the drawing ship now. A drop test, more shapes, a smoke preview, an OpenFOAM export, and strength or temperature each read the same build. Catalogue values stay on the material. Per-part values, when a later check needs them, go in `state`. Nothing in this slice invents those results.
