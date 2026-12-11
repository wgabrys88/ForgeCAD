from forgecad.checks import contact_pairs, inside_issues, overlap_issues
from forgecad.model import Entry, load_build, load_part
from forgecad.quat import IDENTITY, from_axis_angle
from forgecad.shapes.box import BoxShape

from paths import BUILD, PART

EXPECTED = {
    frozenset(pair)
    for pair in (
        ("F1", "A1"),
        ("F2", "B1"),
        ("F3", "A2"),
        ("F4", "B2"),
        ("F5", "A3"),
        ("F1", "A1'"),
        ("F2", "B1'"),
        ("F3", "A2'"),
        ("F4", "B2'"),
        ("F5", "A3'"),
        ("C1", "A1"),
        ("C1", "B1"),
        ("C2", "A2"),
        ("C2", "B2"),
        ("C1'", "A1'"),
        ("C1'", "B1'"),
        ("C2'", "A2'"),
        ("C2'", "B2'"),
    )
}


def test_fixture_contacts_are_the_eighteen_pairs_and_nothing_overlaps():
    build = load_build(BUILD, default_part=PART)
    assert contact_pairs(build) == EXPECTED
    assert overlap_issues(build) == []
    assert inside_issues(build) == []


def test_edge_touch_and_point_touch_are_not_contacts():
    part = load_part(PART)
    edge = _build(
        part,
        ("A", 0, 0, 0, 10, 10, 10),
        ("B", 10, 10, 0, 10, 10, 10),
    )
    point = _build(
        part,
        ("A", 0, 0, 0, 10, 10, 10),
        ("B", 10, 10, 10, 10, 10, 10),
    )
    assert contact_pairs(edge) == set()
    assert overlap_issues(edge) == []
    assert contact_pairs(point) == set()
    assert overlap_issues(point) == []


def test_rotated_corners_match_swapped_box_and_yaw_overlaps():
    part = load_part(PART)
    centre = (500.0, 400.0, 300.0)
    yaw = from_axis_angle((0, 0, 1), 90)
    rotated = _entry(part, "R", centre, 230, 114, 64, yaw)
    swapped = _entry(part, "S", centre, 114, 230, 64, IDENTITY)
    shape = BoxShape()
    left = shape.corners(rotated)
    right = shape.corners(swapped)
    for corner in left:
        assert min(_dist(corner, other) for other in right) <= 0.01
    for corner in right:
        assert min(_dist(corner, other) for other in left) <= 0.01

    flat = _entry(part, "Flat", centre, 230, 114, 64, IDENTITY)
    turned = _entry(part, "Turned", centre, 230, 114, 64, from_axis_angle((0, 0, 1), 45))
    issues = overlap_issues(_assemble(flat, turned))
    assert len(issues) == 1
    assert issues[0].startswith("Part Flat overlaps Part Turned by ")
    assert issues[0].endswith(" mm")


def _entry(part, name, centre, dx, dy, dz, rotation):
    return Entry(
        name=name,
        group="G",
        x=centre[0] - dx / 2.0,
        y=centre[1] - dy / 2.0,
        z=centre[2] - dz / 2.0,
        dx=dx,
        dy=dy,
        dz=dz,
        part=part,
        rotation=rotation,
    )


def _build(part, *specs):
    boxes = []
    for name, x, y, z, dx, dy, dz in specs:
        boxes.append(
            Entry(
                name=name,
                group="G",
                x=x,
                y=y,
                z=z,
                dx=dx,
                dy=dy,
                dz=dz,
                part=part,
            )
        )
    return _assemble(*boxes)


def _assemble(*boxes):
    from forgecad.model import Build

    return Build(boxes=list(boxes), groups={})


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
