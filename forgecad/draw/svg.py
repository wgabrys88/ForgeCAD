"""A3 SVG drawing. Line widths stay paper millimetres."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

from forgecad.draw.occlusion import view_direction, visible_segments
from forgecad.shapes import get_shape
from forgecad.vec import cross, dot, length

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

SHEET_W = 420.0
SHEET_H = 297.0
AREA_X0 = 20.0
AREA_Y0 = 10.0
AREA_X1 = 410.0
AREA_Y1 = 287.0
AREA_W = AREA_X1 - AREA_X0
AREA_H = AREA_Y1 - AREA_Y0
TITLE_W = 180.0
AXIS_MARGIN = 8.0
CHAR_MM = 0.6 * 3.5
ROW = 4.8

REDUCTION_SCALES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)

VISIBLE_WIDTH = "0.5"
HIDDEN_WIDTH = "0.25"
HIDDEN_DASH = "3 0.75"
PHANTOM_DASH = "6 0.75 0.25 0.75 0.25 0.75"
FONT_MM = "3.5"


def choose_scale(width_mm: float, height_mm: float, area_w: float = AREA_W, area_h: float = AREA_H) -> int:
    """Largest ISO 5455 reduction whose scaled bounds fit the given area."""
    for ratio in REDUCTION_SCALES:
        if width_mm / ratio <= area_w and height_mm / ratio <= area_h:
            return ratio
    return REDUCTION_SCALES[-1]


def scale_label(ratio: int) -> str:
    return f"SCALE 1:{ratio}"


def model_plane(point, elev: float = 35.0, azim: float = -35.0) -> tuple[float, float]:
    right, up = _screen_basis(elev, azim)
    return (dot(point, right), -dot(point, up))


def projected_size(build, elev: float = 35.0, azim: float = -35.0) -> tuple[float, float]:
    points = _corners(build)
    if not points:
        return (0.0, 0.0)
    plane = [model_plane(point, elev, azim) for point in points]
    xs = [point[0] for point in plane]
    ys = [point[1] for point in plane]
    return (max(xs) - min(xs), max(ys) - min(ys))


def paper_scale(build, elev: float = 35.0, azim: float = -35.0) -> int:
    return _reserved(build, elev, azim)["ratio"]


def draw_svg(build, path: Path | str, elev: float = 35.0, azim: float = -35.0) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reserved = _reserved(build, elev, azim)
    ratio = reserved["ratio"]
    to_paper = _paper_mapper(build, ratio, reserved["free"], elev, azim)
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": f"{SHEET_W:g}mm",
            "height": f"{SHEET_H:g}mm",
            "viewBox": f"0 0 {SHEET_W:g} {SHEET_H:g}",
        },
    )
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}rect",
        {"x": "0", "y": "0", "width": f"{SHEET_W:g}", "height": f"{SHEET_H:g}", "fill": "#ffffff"},
    )
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}rect",
        {
            "x": f"{AREA_X0:g}",
            "y": f"{AREA_Y0:g}",
            "width": f"{AREA_W:g}",
            "height": f"{AREA_H:g}",
            "fill": "none",
            "stroke": "#000000",
            "stroke-width": "0.7",
            "data-layer": "frame",
        },
    )
    _draw_faces(root, build, to_paper, elev, azim)
    _draw_edges(root, build, to_paper, elev, azim)
    _draw_labels(root, build, to_paper)
    _draw_dimensions(root, build, to_paper, elev, azim)
    _draw_legend(root, build)
    _draw_note(root, build, reserved)
    _draw_title_block(root, build, ratio, reserved)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _reserved(build, elev: float = 35.0, azim: float = -35.0) -> dict:
    legend_rows = 2 + len(build.groups) + (1 if any(entry.phantom for entry in build.boxes) else 0)
    legend_h = legend_rows * ROW + 6.0
    note_width = AREA_W - TITLE_W - 8.0
    note_lines = _wrap(build.note.strip(), note_width)
    title_lines = _title_lines(build, 1)
    bottom_h = max(len(title_lines), len(note_lines), 1) * ROW + 4.0
    content = (AREA_X0, AREA_Y0 + legend_h, AREA_X1, AREA_Y1 - bottom_h)
    margins = (AXIS_MARGIN, AXIS_MARGIN, AXIS_MARGIN, AXIS_MARGIN)
    free = _inset(content, margins)
    width, height = projected_size(build, elev, azim)
    for _ in range(4):
        if free[2] <= free[0] or free[3] <= free[1]:
            break
        ratio = choose_scale(width, height, free[2] - free[0], free[3] - free[1])
        measured = _dimension_margins(build, ratio, elev, azim)
        if measured == margins:
            break
        margins = measured
        free = _inset(content, margins)
    ratio = choose_scale(width, height, free[2] - free[0], free[3] - free[1])
    return {
        "legend_h": legend_h,
        "note_lines": note_lines,
        "note_width": note_width,
        "bottom_h": bottom_h,
        "free": free,
        "ratio": ratio,
    }


def _inset(content, margins):
    left, top, right, bottom = margins
    return (content[0] + left, content[1] + top, content[2] - right, content[3] - bottom)


def _title_lines(build, ratio: int) -> list[str]:
    width = TITLE_W - 4.0
    lines = _wrap(build.title, width)
    lines.append(scale_label(ratio))
    lines.append("sheet A3")
    lines.append("units mm")
    lines.append("parallel, Z up, elev 35, azim -35")
    lines.append(date.today().isoformat())
    return lines


def _wrap(text: str, width_mm: float) -> list[str]:
    if not text:
        return []
    limit = max(8, int(width_mm / CHAR_MM))
    lines = []
    current = ""
    for word in text.split():
        trial = word if not current else f"{current} {word}"
        if len(trial) <= limit:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _paper_mapper(build, ratio: int, free, elev: float, azim: float):
    points = _corners(build)
    plane = [model_plane(point, elev, azim) for point in points] or [(0.0, 0.0)]
    xs = [point[0] for point in plane]
    ys = [point[1] for point in plane]
    cx = (min(xs) + max(xs)) / 2.0 / ratio
    cy = (min(ys) + max(ys)) / 2.0 / ratio
    tx = (free[0] + free[2]) / 2.0 - cx
    ty = (free[1] + free[3]) / 2.0 - cy

    def mapper(point):
        x, y = model_plane(point, elev, azim)
        return (x / ratio + tx, y / ratio + ty)

    return mapper


def _screen_basis(elev: float, azim: float):
    view = view_direction(elev, azim)
    world_up = (0.0, 0.0, 1.0)
    right = cross(world_up, view)
    span = length(right)
    if span < 1e-12:
        right = (0.0, 1.0, 0.0)
    else:
        right = (right[0] / span, right[1] / span, right[2] / span)
    up = cross(view, right)
    return right, up


def _draw_faces(root, build, to_paper, elev, azim):
    view = view_direction(elev, azim)
    faces = []
    for entry in build.boxes:
        depth = dot(entry.centre, view)
        for face in get_shape(entry.part.shape).faces(entry):
            faces.append((depth, entry, face))
    for _depth, entry, face in sorted(faces, key=lambda item: item[0]):
        color, _edge = _style(build, entry)
        alpha = 0.28 * (0.35 if entry.phantom else 1.0)
        points = " ".join(f"{x:.4f},{y:.4f}" for x, y in (to_paper(point) for point in face))
        ET.SubElement(
            root,
            f"{{{SVG_NS}}}polygon",
            {
                "points": points,
                "fill": color,
                "fill-opacity": f"{alpha:.4f}",
                "stroke": "none",
                "data-layer": "model",
            },
        )


def _draw_edges(root, build, to_paper, elev, azim):
    for segment in visible_segments(build, elev, azim):
        x1, y1 = to_paper(segment.start)
        x2, y2 = to_paper(segment.end)
        attrib = {
            "x1": f"{x1:.4f}",
            "y1": f"{y1:.4f}",
            "x2": f"{x2:.4f}",
            "y2": f"{y2:.4f}",
            "stroke": _edge_color(build, segment.group, segment.part),
            "stroke-linecap": "butt",
            "fill": "none",
            "data-state": segment.state,
            "data-layer": "model",
        }
        if segment.state == "visible":
            attrib["stroke-width"] = VISIBLE_WIDTH
        elif segment.state == "hidden":
            attrib["stroke-width"] = HIDDEN_WIDTH
            attrib["stroke-dasharray"] = HIDDEN_DASH
        else:
            attrib["stroke-width"] = HIDDEN_WIDTH
            attrib["stroke-dasharray"] = PHANTOM_DASH
        ET.SubElement(root, f"{{{SVG_NS}}}line", attrib)


def _draw_labels(root, build, to_paper):
    for entry in build.boxes:
        if not entry.name:
            continue
        where = entry.label_at if entry.label_at is not None else "front"
        if where == "none":
            continue
        px, py = to_paper(_label_anchor(entry, where))
        _text(root, px, py, entry.name, fill=_style(build, entry)[1], anchor="middle", layer="model", halo=True)


def _label_anchor(entry, where):
    faces = get_shape(entry.part.shape).faces(entry)

    def centroid(face):
        count = len(face)
        return (
            sum(point[0] for point in face) / count,
            sum(point[1] for point in face) / count,
            sum(point[2] for point in face) / count,
        )

    if where == "top":
        face = max(faces, key=lambda item: centroid(item)[2])
        x, y, z = centroid(face)
        return (x, y, z + 2.0)
    face = min(faces, key=lambda item: centroid(item)[1])
    x, y, z = centroid(face)
    return (x, y - 3.0, z)


LABEL_GAP = 1.0
EXTENSION_PAST = 2.0
TEXT_CAP = 3.5


def _draw_dimensions(root, build, to_paper, elev, azim):
    for spec in _dimension_specs(build, to_paper, elev, azim):
        if spec["kind"] == "line":
            _dim_line(root, spec["start"], spec["end"], spec["role"])
        else:
            _text(root, spec["at"][0], spec["at"][1], spec["text"], anchor="middle", layer="dimension")


def _dimension_margins(build, ratio, elev, azim):
    corners = _corners(build)
    blank = (AXIS_MARGIN, AXIS_MARGIN, AXIS_MARGIN, AXIS_MARGIN)
    if not corners or ratio <= 0:
        return blank
    plane = [model_plane(point, elev, azim) for point in corners]
    minx = min(point[0] for point in plane)
    miny = min(point[1] for point in plane)
    width = (max(point[0] for point in plane) - minx) / ratio
    height = (max(point[1] for point in plane) - miny) / ratio

    def mapper(point):
        x, y = model_plane(point, elev, azim)
        return ((x - minx) / ratio, (y - miny) / ratio)

    left = top = right = bottom = 0.0
    for spec in _dimension_specs(build, mapper, elev, azim):
        if spec["kind"] != "text":
            continue
        box = _paper_text_box(spec["at"], spec["text"])
        left = max(left, -box[0])
        top = max(top, -box[1])
        right = max(right, box[2] - width)
        bottom = max(bottom, box[3] - height)
    return tuple(round(max(AXIS_MARGIN, side + LABEL_GAP), 4) for side in (left, top, right, bottom))


def _dimension_specs(build, mapper, elev, azim):
    corners = _corners(build)
    if not corners:
        return
    bounds = _corner_bounds(corners)
    plane = [model_plane(point, elev, azim) for point in corners]
    hull = _plane_hull(plane)
    centre_model = (
        (bounds[0] + bounds[1]) / 2.0,
        (bounds[2] + bounds[3]) / 2.0,
        (bounds[4] + bounds[5]) / 2.0,
    )
    centre = model_plane(centre_model, elev, azim)
    values = (
        [point[0] for point in corners],
        [point[1] for point in corners],
        [point[2] for point in corners],
    )
    titles = ("length [mm]", "depth [mm]", "height [mm]")
    for axis, title in enumerate(titles):
        picked = _pick_axis_edge(axis, bounds, corners, plane, hull, centre, elev, azim)
        if picked is None:
            continue
        start, end = picked
        span = end[axis] - start[axis]
        if abs(span) < 1e-9:
            continue
        a = mapper(start)
        b = mapper(end)
        normal = _outward_from_segment(a, b, mapper(centre_model))
        dim_a = (a[0] + normal[0] * AXIS_MARGIN, a[1] + normal[1] * AXIS_MARGIN)
        dim_b = (b[0] + normal[0] * AXIS_MARGIN, b[1] + normal[1] * AXIS_MARGIN)
        yield {"kind": "line", "role": "dimension", "start": dim_a, "end": dim_b}

        def box_for(tick):
            fraction = (tick - start[axis]) / span
            model = (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
                start[2] + (end[2] - start[2]) * fraction,
            )
            feature = mapper(model)
            outer = (feature[0] + normal[0] * AXIS_MARGIN, feature[1] + normal[1] * AXIS_MARGIN)
            return _paper_text_box(_beyond(outer, normal, str(tick), LABEL_GAP), str(tick))

        tick_boxes = []
        for tick in _kept_ticks(values[axis], box_for):
            fraction = (tick - start[axis]) / span
            model = (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
                start[2] + (end[2] - start[2]) * fraction,
            )
            feature = mapper(model)
            outer = (feature[0] + normal[0] * AXIS_MARGIN, feature[1] + normal[1] * AXIS_MARGIN)
            past = (outer[0] + normal[0] * EXTENSION_PAST, outer[1] + normal[1] * EXTENSION_PAST)
            yield {"kind": "line", "role": "extension", "start": feature, "end": past}
            label = str(tick)
            anchor = _beyond(outer, normal, label, LABEL_GAP)
            yield {"kind": "text", "at": anchor, "text": label}
            tick_boxes.append(_paper_text_box(anchor, label))
        mid = ((dim_a[0] + dim_b[0]) / 2.0, (dim_a[1] + dim_b[1]) / 2.0)
        far = 0.0
        for box in tick_boxes:
            for corner in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
                far = max(far, (corner[0] - mid[0]) * normal[0] + (corner[1] - mid[1]) * normal[1])
        yield {"kind": "text", "at": _beyond(mid, normal, title, far + LABEL_GAP), "text": title}


def _pick_axis_edge(axis, bounds, corners, plane, hull, centre, elev, azim):
    survivors = []
    for start, end in _aabb_edges(axis, bounds):
        if _on_hull_edge(start, end, hull, elev, azim):
            perp = _outward_plane(start, end, centre, elev, azim)
            survivors.append((perp[1], perp[0], start, end))
    if survivors:
        return max(survivors)[2:]
    return _fallback_hull_edge(axis, corners, plane, hull, centre, elev, azim)


def _aabb_edges(axis, bounds):
    x0, x1, y0, y1, z0, z1 = bounds
    if axis == 0:
        return [((x0, y, z), (x1, y, z)) for y in (y0, y1) for z in (z0, z1)]
    if axis == 1:
        return [((x, y0, z), (x, y1, z)) for x in (x0, x1) for z in (z0, z1)]
    return [((x, y, z0), (x, y, z1)) for x in (x0, x1) for y in (y0, y1)]


def _corner_bounds(corners):
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    zs = [point[2] for point in corners]
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _on_hull_edge(start, end, hull, elev, azim) -> bool:
    midpoint = (
        (start[0] + end[0]) / 2.0,
        (start[1] + end[1]) / 2.0,
        (start[2] + end[2]) / 2.0,
    )
    return all(
        _near_hull_boundary(model_plane(point, elev, azim), hull)
        for point in (start, end, midpoint)
    )


def _near_hull_boundary(point, hull, tol: float = 0.05) -> bool:
    if len(hull) < 2:
        return False
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        span = math.hypot(end[0] - start[0], end[1] - start[1])
        if span < 1e-12:
            continue
        cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])
        if cross / span < -tol:
            return False
    return min(_distance_to_segment(point, hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))) <= tol


def _plane_hull(points):
    unique = sorted({(round(point[0], 6), round(point[1], 6)) for point in points})
    if len(unique) <= 1:
        return unique

    def turn(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _outward_plane(start, end, centre, elev, azim):
    return _outward_from_segment(model_plane(start, elev, azim), model_plane(end, elev, azim), centre)


def _outward_from_segment(start, end, centre):
    vx, vy = end[0] - start[0], end[1] - start[1]
    norm = math.hypot(vx, vy) or 1.0
    perp = (-vy / norm, vx / norm)
    mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    if perp[0] * (centre[0] - mid[0]) + perp[1] * (centre[1] - mid[1]) > 0:
        perp = (-perp[0], -perp[1])
    return perp


def _fallback_hull_edge(axis, corners, plane, hull, centre, elev, azim):
    if len(hull) < 2:
        return None
    direction = _axis_plane_direction(axis, elev, azim)
    best = None
    for index, start_p in enumerate(hull):
        end_p = hull[(index + 1) % len(hull)]
        vx, vy = end_p[0] - start_p[0], end_p[1] - start_p[1]
        span = math.hypot(vx, vy) or 1.0
        alignment = abs((vx / span) * direction[0] + (vy / span) * direction[1])
        start = _nearest_corner(start_p, corners, plane)
        end = _nearest_corner(end_p, corners, plane)
        perp = _outward_plane(start, end, centre, elev, azim)
        rank = (alignment, perp[1], perp[0])
        if best is None or rank > best[0]:
            best = (rank, start, end)
    return best[1], best[2]


def _axis_plane_direction(axis, elev, azim):
    origin = model_plane((0.0, 0.0, 0.0), elev, azim)
    tip = [0.0, 0.0, 0.0]
    tip[axis] = 1.0
    end = model_plane(tuple(tip), elev, azim)
    vx, vy = end[0] - origin[0], end[1] - origin[1]
    span = math.hypot(vx, vy) or 1.0
    return (vx / span, vy / span)


def _nearest_corner(plane_point, corners, plane):
    return min(
        zip(corners, plane),
        key=lambda item: math.hypot(item[1][0] - plane_point[0], item[1][1] - plane_point[1]),
    )[0]


def _distance_to_segment(point, start, end) -> float:
    vx, vy = end[0] - start[0], end[1] - start[1]
    length2 = vx * vx + vy * vy
    if length2 < 1e-18:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    fraction = ((point[0] - start[0]) * vx + (point[1] - start[1]) * vy) / length2
    fraction = max(0.0, min(1.0, fraction))
    return math.hypot(point[0] - (start[0] + fraction * vx), point[1] - (start[1] + fraction * vy))


def _beyond(point, normal, text, gap):
    width = CHAR_MM * len(text)
    shift = gap
    for dx in (-width / 2.0, width / 2.0):
        for dy in (-TEXT_CAP, 0.0):
            shift = max(shift, gap - (dx * normal[0] + dy * normal[1]))
    return (point[0] + normal[0] * shift, point[1] + normal[1] * shift)


def _paper_text_box(anchor, text):
    width = CHAR_MM * len(text)
    return (anchor[0] - width / 2.0, anchor[1] - TEXT_CAP, anchor[0] + width / 2.0, anchor[1])


def _dim_line(root, start, end, role):
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}line",
        {
            "x1": f"{start[0]:.4f}",
            "y1": f"{start[1]:.4f}",
            "x2": f"{end[0]:.4f}",
            "y2": f"{end[1]:.4f}",
            "stroke": "#222222",
            "stroke-width": HIDDEN_WIDTH,
            "stroke-linecap": "butt",
            "data-layer": "dimension",
            "data-role": role,
        },
    )


def _kept_ticks(values, box_for) -> list[int]:
    ordered = sorted({round(value) for value in values})
    if len(ordered) <= 2:
        return ordered
    kept = [ordered[0], ordered[-1]]
    kept_boxes = [box_for(ordered[0]), box_for(ordered[-1])]
    for tick in ordered[1:-1]:
        box = box_for(tick)
        if any(_boxes_overlap(box, other) for other in kept_boxes):
            continue
        kept.append(tick)
        kept_boxes.append(box)
    return sorted(kept)


def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] - 0.05 and b[0] < a[2] - 0.05 and a[1] < b[3] - 0.05 and b[1] < a[3] - 0.05


def _draw_legend(root, build):
    x = 24.0
    y = 16.0
    samples = (
        ("visible edge (ISO 128-2 01.2)", VISIBLE_WIDTH, None, "visible"),
        ("hidden edge (ISO 128-2 02.1)", HIDDEN_WIDTH, HIDDEN_DASH, "hidden"),
    )
    if any(entry.phantom for entry in build.boxes):
        samples = samples + (("adjacent / reference part (05.1)", HIDDEN_WIDTH, PHANTOM_DASH, "phantom"),)
    for label, width, dash, state in samples:
        attrib = {
            "x1": f"{x:.2f}",
            "y1": f"{y:.2f}",
            "x2": f"{x + 18:.2f}",
            "y2": f"{y:.2f}",
            "stroke": "#000000",
            "stroke-width": width,
            "stroke-linecap": "butt",
            "data-state": state,
            "data-layer": "legend",
        }
        if dash:
            attrib["stroke-dasharray"] = dash
        ET.SubElement(root, f"{{{SVG_NS}}}line", attrib)
        _text(root, x + 22, y + 1.2, label, layer="legend")
        y += ROW
    for style in build.groups.values():
        ET.SubElement(
            root,
            f"{{{SVG_NS}}}rect",
            {
                "x": f"{x:.2f}",
                "y": f"{y - 3:.2f}",
                "width": "8",
                "height": "4",
                "fill": style.color,
                "stroke": style.edge,
                "stroke-width": "0.25",
                "data-layer": "legend",
            },
        )
        _text(root, x + 12, y, style.label or "", layer="legend")
        y += ROW


def _draw_note(root, build, reserved):
    if not reserved["note_lines"]:
        return
    y = AREA_Y1 - 2.0 - (len(reserved["note_lines"]) - 1) * ROW
    for line in reserved["note_lines"]:
        _text(root, 24.0, y, line, layer="note")
        y += ROW


def _draw_title_block(root, build, ratio: int, reserved):
    lines = _title_lines(build, ratio)
    if not lines:
        return
    title_count = len(_wrap(build.title, TITLE_W - 4.0))
    groups = ([title_count] if title_count else []) + [1, 1, 1, 1, 1]
    count = len(lines)
    height = count * ROW + 4.0
    x0 = AREA_X1 - TITLE_W
    y0 = AREA_Y1 - height
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}rect",
        {
            "x": f"{x0:g}",
            "y": f"{y0:g}",
            "width": f"{TITLE_W:g}",
            "height": f"{height:g}",
            "fill": "none",
            "stroke": "#000000",
            "stroke-width": "0.7",
            "data-layer": "title",
        },
    )
    baseline = AREA_Y1 - 2.0 - (count - 1) * ROW
    consumed = 0
    for group in groups[:-1]:
        consumed += group
        rule_y = baseline + (consumed - 1) * ROW + 0.7
        ET.SubElement(
            root,
            f"{{{SVG_NS}}}line",
            {
                "x1": f"{x0:.4f}",
                "y1": f"{rule_y:.4f}",
                "x2": f"{x0 + TITLE_W:.4f}",
                "y2": f"{rule_y:.4f}",
                "stroke": "#000000",
                "stroke-width": "0.25",
                "data-layer": "title",
                "data-role": "field",
            },
        )
    x = x0 + 2.0
    y = baseline
    for line in lines:
        _text(root, x, y, line, layer="title")
        y += ROW


def _text(parent, x, y, text, fill="#000000", anchor="start", layer="note", halo=False):
    base = {
        "x": f"{x:.2f}",
        "y": f"{y:.2f}",
        "font-size": FONT_MM,
        "font-family": "sans-serif",
        "text-anchor": anchor,
        "data-layer": layer,
    }
    if halo:
        halo_attrib = dict(base)
        halo_attrib["fill"] = "#ffffff"
        halo_attrib["stroke"] = "#ffffff"
        halo_attrib["stroke-width"] = "0.8"
        halo_element = ET.SubElement(parent, f"{{{SVG_NS}}}text", halo_attrib)
        halo_element.text = text
    attrib = dict(base)
    attrib["fill"] = fill
    element = ET.SubElement(parent, f"{{{SVG_NS}}}text", attrib)
    element.text = text
    return element


def _style(build, entry) -> tuple[str, str]:
    group = build.groups.get(entry.group)
    color = entry.color or (group.color if group else "#e9b48a")
    edge = entry.edge or (group.edge if group else "#000000")
    return color, edge


def _edge_color(build, group_name: str, part_name: str) -> str:
    for entry in build.boxes:
        if entry.name == part_name and entry.group == group_name:
            return _style(build, entry)[1]
    group = build.groups.get(group_name)
    return group.edge if group else "#000000"


def _corners(build):
    points = []
    for entry in build.boxes:
        points.extend(get_shape(entry.part.shape).corners(entry))
    return points
