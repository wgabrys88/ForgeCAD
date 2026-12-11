"""The forge sheet obeys the ISO sheet rules."""

import math
import xml.etree.ElementTree as ET

from forgecad.draw.svg import HIDDEN_DASH, draw_svg
from forgecad.model import Build, Entry, GroupStyle, Material, Part, load_build, save_build, save_part

from paths import BUILD, PART

CHAR_MM = 0.6 * 3.5
FRAME = (20.0, 10.0, 390.0, 277.0)


def test_forge_sheet_obeys_iso_rules(tmp_path):
    build = load_build(BUILD, default_part=PART)
    path = tmp_path / "forge.svg"
    draw_svg(build, path)
    root = ET.parse(path).getroot()
    assert not any("transform" in element.attrib for element in root.iter())
    texts = [element for element in root.iter() if element.tag.endswith("text")]
    assert all(element.attrib.get("font-size") == "3.5" for element in texts)
    scale_hits = sum((element.text or "").count("SCALE 1:5") for element in texts)
    assert scale_hits == 1

    frame = _frame(root)
    assert frame is not None
    assert float(frame.attrib["stroke-width"]) == pytest_approx(0.7)
    x0, y0, width, height = FRAME
    assert _box(frame) == (x0, y0, x0 + width, y0 + height)

    for element in texts:
        left, top, right, bottom = _text_box(element)
        assert left >= x0 - 0.05
        assert right <= x0 + width + 0.05
        assert top >= y0 - 0.05
        assert bottom <= y0 + height + 0.05

    lines = [element for element in root.iter() if element.tag.endswith("line")]
    visible = [line for line in lines if line.attrib.get("data-state") == "visible"]
    hidden = [line for line in lines if line.attrib.get("data-state") == "hidden"]
    assert visible and hidden
    assert all(float(line.attrib["stroke-width"]) == 0.5 and "stroke-dasharray" not in line.attrib for line in visible)
    assert all(
        float(line.attrib["stroke-width"]) == 0.25 and line.attrib.get("stroke-dasharray") == HIDDEN_DASH
        for line in hidden
    )

    title = _layer_box(root, "title")
    legend = _layer_box(root, "legend")
    assert title is not None and legend is not None
    for layer in ("model", "dimension"):
        for element in _layer(root, layer):
            if element.tag.endswith("line"):
                assert not _segment_hits(element, title)
                assert not _segment_hits(element, legend)

    hull = _model_hull(root)
    dimension_lines = [
        element for element in _layer(root, "dimension") if element.tag.endswith("line")
    ]
    assert any(element.attrib.get("data-role") == "dimension" for element in dimension_lines)
    assert any(element.attrib.get("data-role") == "extension" for element in dimension_lines)
    for element in dimension_lines:
        if element.attrib.get("data-role", "dimension") != "dimension":
            continue
        x1, y1 = float(element.attrib["x1"]), float(element.attrib["y1"])
        x2, y2 = float(element.attrib["x2"]), float(element.attrib["y2"])
        assert not _segment_enters_outline(x1, y1, x2, y2, hull)
    dimension_texts = [
        element for element in _layer(root, "dimension") if element.tag.endswith("text")
    ]
    text_boxes = [_text_box(element) for element in dimension_texts]
    for box in text_boxes:
        assert not _box_enters_outline(box, hull)
    for index, box in enumerate(text_boxes):
        for other in text_boxes[index + 1 :]:
            assert not _rects_overlap(box, other)

    assert not any("paint-order" in element.attrib for element in root.iter())
    names = [
        entry.name
        for entry in build.boxes
        if entry.name and (entry.label_at if entry.label_at is not None else "front") != "none"
    ]
    label_texts = [
        element
        for element in texts
        if element.attrib.get("data-layer") == "model" and (element.text or "") in set(names)
    ]
    grouped: dict[str, list] = {}
    for element in label_texts:
        grouped.setdefault(element.text or "", []).append(element)
    for name in names:
        pair = grouped[name]
        assert len(pair) == 2
        assert pair[0].attrib.get("fill") == "#ffffff"
        assert pair[0].attrib.get("stroke") == "#ffffff"
        assert "stroke" not in pair[1].attrib
        assert "paint-order" not in pair[1].attrib
        assert pair[1].attrib.get("fill") not in (None, "#ffffff")

    title_rects = [
        element for element in _layer(root, "title") if element.tag.endswith("rect")
    ]
    assert len(title_rects) == 1
    title_rect = title_rects[0]
    assert abs(float(title_rect.attrib["width"]) - 180.0) < 0.05
    assert abs(float(title_rect.attrib["x"]) - 230.0) < 0.05
    assert float(title_rect.attrib["stroke-width"]) == pytest_approx(0.7)
    field_rules = [
        element
        for element in _layer(root, "title")
        if element.tag.endswith("line") and element.attrib.get("data-role") == "field"
    ]
    assert len(field_rules) >= 4
    assert all(float(element.attrib["stroke-width"]) == pytest_approx(0.25) for element in field_rules)

    part = Part(
        name="long-wall",
        shape="box",
        size=(3000.0, 114.0, 64.0),
        material=Material(name="long-wall", density=2.0857170099160945e-06),
    )
    part_path = tmp_path / "long_wall_part.json"
    build_path = tmp_path / "long_wall.json"
    save_part(part, part_path)
    save_build(
        Build(
            boxes=[
                Entry(name="W", group="W", x=0, y=0, z=0, dx=3000, dy=114, dz=64, part=part)
            ],
            groups={"W": GroupStyle(label="wall", color="#e9a070", edge="#7a2e00")},
            title="Long wall",
            note="Temporary check.",
        ),
        build_path,
    )
    wall_path = tmp_path / "long_wall.svg"
    draw_svg(load_build(build_path, default_part=part_path), wall_path)
    wall_dims = [
        element
        for element in ET.parse(wall_path).getroot().iter()
        if element.tag.endswith("text") and element.attrib.get("data-layer") == "dimension"
    ]
    labels = [element.text or "" for element in wall_dims]
    for size in ("3000", "114", "64"):
        assert size in labels
    wall_boxes = [_text_box(element) for element in wall_dims]
    for index, box in enumerate(wall_boxes):
        for other in wall_boxes[index + 1 :]:
            assert not _rects_overlap(box, other)


def _frame(root):
    x0, y0, width, height = FRAME
    for element in root.iter():
        if not element.tag.endswith("rect"):
            continue
        if element.attrib.get("data-layer") != "frame" and float(element.attrib.get("stroke-width", "0")) != 0.7:
            continue
        box = _box(element)
        if _near(box[0], x0) and _near(box[1], y0) and _near(box[2] - box[0], width) and _near(box[3] - box[1], height):
            return element
    return None


def _layer(root, name):
    return [element for element in root.iter() if element.attrib.get("data-layer") == name]


def _layer_box(root, name):
    boxes = []
    for element in _layer(root, name):
        if element.tag.endswith("text"):
            boxes.append(_text_box(element))
        elif element.tag.endswith("rect") or element.tag.endswith("line"):
            boxes.append(_box(element))
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _text_box(element):
    x = float(element.attrib["x"])
    y = float(element.attrib["y"])
    width = CHAR_MM * len(element.text or "")
    anchor = element.attrib.get("text-anchor", "start")
    if anchor == "middle":
        left, right = x - width / 2.0, x + width / 2.0
    elif anchor == "end":
        left, right = x - width, x
    else:
        left, right = x, x + width
    return (left, y - 3.5, right, y)


def _box(element):
    if element.tag.endswith("line"):
        x1 = float(element.attrib["x1"])
        y1 = float(element.attrib["y1"])
        x2 = float(element.attrib["x2"])
        y2 = float(element.attrib["y2"])
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    x = float(element.attrib.get("x", "0"))
    y = float(element.attrib.get("y", "0"))
    return (x, y, x + float(element.attrib.get("width", "0")), y + float(element.attrib.get("height", "0")))


def _segment_hits(line, box) -> bool:
    x1 = float(line.attrib["x1"])
    y1 = float(line.attrib["y1"])
    x2 = float(line.attrib["x2"])
    y2 = float(line.attrib["y2"])
    return _segment_intersects_rect(x1, y1, x2, y2, box)


def _segment_intersects_rect(x1, y1, x2, y2, box) -> bool:
    left, top, right, bottom = box
    if left <= x1 <= right and top <= y1 <= bottom:
        return True
    if left <= x2 <= right and top <= y2 <= bottom:
        return True
    edges = (
        (left, top, right, top),
        (right, top, right, bottom),
        (right, bottom, left, bottom),
        (left, bottom, left, top),
    )
    return any(_segments_cross(x1, y1, x2, y2, *edge) for edge in edges)


def _segments_cross(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    def side(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    ab_c = side(ax, ay, bx, by, cx, cy)
    ab_d = side(ax, ay, bx, by, dx, dy)
    cd_a = side(cx, cy, dx, dy, ax, ay)
    cd_b = side(cx, cy, dx, dy, bx, by)
    return ab_c * ab_d < 0 and cd_a * cd_b < 0


def _near(got, want) -> bool:
    return abs(got - want) < 0.05


def _model_hull(root):
    points = []
    for element in root.iter():
        if element.attrib.get("data-layer") != "model" or not element.tag.endswith("polygon"):
            continue
        for pair in element.attrib.get("points", "").split():
            x, y = pair.split(",")
            points.append((float(x), float(y)))
    return _convex_hull(points)


def _convex_hull(points):
    unique = sorted({(round(x, 4), round(y, 4)) for x, y in points})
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


def _strictly_inside(point, hull) -> bool:
    if len(hull) < 3:
        return False
    px, py = point
    for index, (ax, ay) in enumerate(hull):
        bx, by = hull[(index + 1) % len(hull)]
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        span = math.hypot(bx - ax, by - ay)
        if span < 1e-12 or cross / span <= 0.05:
            return False
    return True


def _segment_enters_outline(x1, y1, x2, y2, hull) -> bool:
    if _strictly_inside((x1, y1), hull) or _strictly_inside((x2, y2), hull):
        return True
    if _strictly_inside(((x1 + x2) / 2.0, (y1 + y2) / 2.0), hull):
        return True
    for index, (ax, ay) in enumerate(hull):
        bx, by = hull[(index + 1) % len(hull)]
        if _segments_cross(x1, y1, x2, y2, ax, ay, bx, by):
            return True
    return False


def _box_enters_outline(box, hull) -> bool:
    left, top, right, bottom = box
    edges = (
        (left, top, right, top),
        (right, top, right, bottom),
        (right, bottom, left, bottom),
        (left, bottom, left, top),
    )
    return any(_segment_enters_outline(*edge, hull) for edge in edges)


def _rects_overlap(a, b) -> bool:
    return a[0] < b[2] - 0.05 and b[0] < a[2] - 0.05 and a[1] < b[3] - 0.05 and b[1] < a[3] - 0.05


def pytest_approx(value):
    import pytest

    return pytest.approx(value)
