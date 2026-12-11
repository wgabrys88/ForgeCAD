"""Bounds, mass, centre of gravity, overlap, inside, and contact."""

from __future__ import annotations

import math

from forgecad.quat import conjugate, is_identity, rotate
from forgecad.shapes import get_shape
from forgecad.shapes.solids import tube_hole_relation
from forgecad.vec import add, centre, cross, dot, length, scale, sub

TOL_MM = 0.01

CHECKS: dict[str, object] = {}


def register_check(name: str, fn) -> None:
    CHECKS[name] = fn


def bounds_mm(build) -> tuple[float, float, float]:
    xs, ys, zs = [], [], []
    for entry in build.boxes:
        for x, y, z in get_shape(entry.part.shape).corners(entry):
            xs.append(x)
            ys.append(y)
            zs.append(z)
    if not xs:
        return (0.0, 0.0, 0.0)
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def entry_mass_kg(entry) -> float:
    shape = get_shape(entry.part.shape)
    if hasattr(shape, "mass_kg"):
        return shape.mass_kg(entry)
    volume = shape.volume(entry.part, entry)
    return entry.part.material.density * volume


def total_mass_kg(build) -> float:
    return sum(entry_mass_kg(entry) for entry in build.boxes)


def centre_of_gravity_mm(build) -> tuple[float, float, float]:
    mass = 0.0
    sx = sy = sz = 0.0
    for entry in build.boxes:
        m = entry_mass_kg(entry)
        c = centre(entry)
        mass += m
        sx += m * c[0]
        sy += m * c[1]
        sz += m * c[2]
    if mass == 0.0:
        return (0.0, 0.0, 0.0)
    return (sx / mass, sy / mass, sz / mass)


def overlap_issues(build) -> list[str]:
    issues = []
    boxes = build.boxes
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            kind, depth = _relation(boxes[i], boxes[j])
            if kind == "overlap":
                issues.append(
                    f"Part {boxes[i].name} overlaps Part {boxes[j].name} by {depth:.3f} mm"
                )
    return issues


def inside_issues(build) -> list[str]:
    issues = []
    boxes = build.boxes
    for i, inner in enumerate(boxes):
        corners = get_shape(inner.part.shape).corners(inner)
        for j, outer in enumerate(boxes):
            if i == j:
                continue
            if all(_point_in_closed(outer, point) for point in corners):
                issues.append(f"Part {inner.name} is inside Part {outer.name}")
    return issues


def contact_pairs(build) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    boxes = build.boxes
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            kind, _depth = _relation(boxes[i], boxes[j])
            if kind == "contact":
                pairs.add(frozenset((boxes[i].name, boxes[j].name)))
    return pairs


def _relation(a, b) -> tuple[str, float | None]:
    special = tube_hole_relation(a, b, TOL_MM)
    if special is not None:
        return special
    if is_identity(a.rotation) and is_identity(b.rotation):
        return _aabb_relation(a, b)
    return _sat_relation(a, b)


def _aabb_relation(a, b) -> tuple[str, float | None]:
    gaps = (
        _interval_gap(a.x, a.x + a.dx, b.x, b.x + b.dx),
        _interval_gap(a.y, a.y + a.dy, b.y, b.y + b.dy),
        _interval_gap(a.z, a.z + a.dz, b.z, b.z + b.dz),
    )
    return _classify_gaps(gaps)


def _classify_gaps(gaps: tuple[float, float, float]) -> tuple[str, float | None]:
    if all(gap < -TOL_MM for gap in gaps):
        return ("overlap", -max(gaps))
    in_band = [i for i, gap in enumerate(gaps) if -TOL_MM <= gap <= TOL_MM]
    others = [gaps[i] for i in range(3) if i not in in_band]
    if len(in_band) == 1 and all(gap < 0.0 for gap in others):
        return ("contact", None)
    return ("apart", None)


def _interval_gap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(a0, b0) - min(a1, b1)


def _sat_relation(a, b) -> tuple[str, float | None]:
    axes = _separating_axes(a, b)
    gaps = tuple(_axis_gap(a, b, axis) for axis in axes)
    if any(gap > TOL_MM for gap in gaps):
        return ("apart", None)
    if all(gap < -TOL_MM for gap in gaps):
        return ("overlap", -max(gaps))
    normals = _face_normals(a) + _face_normals(b)
    for normal in normals:
        gap = _axis_gap(a, b, normal)
        if -TOL_MM <= gap <= TOL_MM and _face_contact_area(a, b, normal) > 0.0:
            return ("contact", None)
    return ("apart", None)


def _face_normals(entry) -> list[tuple[float, float, float]]:
    return [rotate(entry.rotation, axis) for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]


def _separating_axes(a, b) -> list[tuple[float, float, float]]:
    na = _face_normals(a)
    nb = _face_normals(b)
    axes = list(na) + list(nb)
    for ua in na:
        for ub in nb:
            crossed = cross(ua, ub)
            if length(crossed) < 1e-9:
                continue
            axes.append(_normalize(crossed))
    return axes


def _axis_gap(a, b, axis) -> float:
    axis = _normalize(axis)
    a0, a1 = _projected_interval(a, axis)
    b0, b1 = _projected_interval(b, axis)
    return _interval_gap(a0, a1, b0, b1)


def _projected_interval(entry, axis) -> tuple[float, float]:
    c = dot(centre(entry), axis)
    hx, hy, hz = entry.dx / 2.0, entry.dy / 2.0, entry.dz / 2.0
    ax, ay, az = _face_normals(entry)
    radius = (
        hx * abs(dot(ax, axis))
        + hy * abs(dot(ay, axis))
        + hz * abs(dot(az, axis))
    )
    return (c - radius, c + radius)


def _point_in_closed(entry, point, tol: float = 1e-6) -> bool:
    local = rotate(conjugate(entry.rotation), sub(point, centre(entry)))
    hx, hy, hz = entry.dx / 2.0, entry.dy / 2.0, entry.dz / 2.0
    return abs(local[0]) <= hx + tol and abs(local[1]) <= hy + tol and abs(local[2]) <= hz + tol


def _face_contact_area(a, b, axis) -> float:
    """Area of the intersection of the two faces that face each other along axis."""
    poly_a = _support_face(a, axis)
    poly_b = _support_face(b, scale(axis, -1.0))
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    normal = _normalize(axis)
    origin = poly_a[0]
    tangent, bitangent = _plane_basis(normal)
    flat_a = [_to_2d(p, origin, tangent, bitangent) for p in poly_a]
    flat_b = [_to_2d(p, origin, tangent, bitangent) for p in poly_b]
    clipped = _convex_intersect(flat_a, flat_b)
    return abs(_polygon_area(clipped))


def _support_face(entry, direction) -> list[tuple[float, float, float]]:
    normals = _face_normals(entry)
    best = max(range(3), key=lambda i: abs(dot(normals[i], direction)))
    sign = 1.0 if dot(normals[best], direction) >= 0.0 else -1.0
    halves = (entry.dx / 2.0, entry.dy / 2.0, entry.dz / 2.0)
    c = centre(entry)
    axes = (0, 1, 2)
    others = [i for i in axes if i != best]
    corners = []
    for s0 in (-1.0, 1.0):
        for s1 in (-1.0, 1.0):
            local = [0.0, 0.0, 0.0]
            local[best] = sign * halves[best]
            local[others[0]] = s0 * halves[others[0]]
            local[others[1]] = s1 * halves[others[1]]
            rotated = rotate(entry.rotation, tuple(local))
            corners.append(add(c, rotated))
    return _order_quad(corners, _normalize(direction))


def _order_quad(corners, normal):
    c = (
        sum(p[0] for p in corners) / len(corners),
        sum(p[1] for p in corners) / len(corners),
        sum(p[2] for p in corners) / len(corners),
    )
    tangent, bitangent = _plane_basis(normal)

    def angle(p):
        d = sub(p, c)
        return math.atan2(dot(d, bitangent), dot(d, tangent))

    return sorted(corners, key=angle)


def _plane_basis(normal):
    normal = _normalize(normal)
    helper = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    tangent = _normalize(cross(helper, normal))
    bitangent = cross(normal, tangent)
    return tangent, bitangent


def _to_2d(point, origin, tangent, bitangent) -> tuple[float, float]:
    d = sub(point, origin)
    return (dot(d, tangent), dot(d, bitangent))


def _convex_intersect(subject, clip):
    output = list(subject)
    if len(clip) < 3:
        return []
    for i in range(len(clip)):
        if not output:
            return []
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        edge = (b[0] - a[0], b[1] - a[1])
        input_list = output
        output = []
        s = input_list[-1]
        for e in input_list:
            if _inside(e, a, edge):
                if not _inside(s, a, edge):
                    output.append(_line_hit(s, e, a, edge))
                output.append(e)
            elif _inside(s, a, edge):
                output.append(_line_hit(s, e, a, edge))
            s = e
    return output


def _inside(point, origin, edge) -> bool:
    return (edge[0] * (point[1] - origin[1]) - edge[1] * (point[0] - origin[0])) >= -1e-9


def _line_hit(s, e, origin, edge) -> tuple[float, float]:
    ds = (e[0] - s[0], e[1] - s[1])
    denom = edge[0] * ds[1] - edge[1] * ds[0]
    if abs(denom) < 1e-15:
        return e
    t = (edge[0] * (origin[1] - s[1]) - edge[1] * (origin[0] - s[0])) / denom
    return (s[0] + t * ds[0], s[1] + t * ds[1])


def _polygon_area(points) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i, p in enumerate(points):
        q = points[(i + 1) % len(points)]
        area += p[0] * q[1] - q[0] * p[1]
    return area * 0.5


def _normalize(a):
    span = length(a)
    if span < 1e-15:
        return (0.0, 0.0, 0.0)
    return (a[0] / span, a[1] / span, a[2] / span)


def _report_bounds(build):
    sx, sy, sz = bounds_mm(build)
    return (f"bounds {sx:.3f} x {sy:.3f} x {sz:.3f} mm", [])


def _report_mass(build):
    return (f"mass {total_mass_kg(build):.6f} kg", [])


def _report_centre(build):
    x, y, z = centre_of_gravity_mm(build)
    return (f"centre {x:.3f} {y:.3f} {z:.3f} mm", [])


def _report_overlap(build):
    issues = overlap_issues(build)
    return ("\n".join([f"overlaps {len(issues)}", *issues]), list(issues))


def _report_inside(build):
    issues = inside_issues(build)
    return ("\n".join([f"inside {len(issues)}", *issues]), list(issues))


def _report_contact(build):
    pairs = contact_pairs(build)
    lines = [f"contacts {len(pairs)}"]
    lines.extend(f"{a} {b}" for a, b in sorted(tuple(sorted(pair)) for pair in pairs))
    return ("\n".join(lines), [])


register_check("bounds", _report_bounds)
register_check("mass", _report_mass)
register_check("centre_of_gravity", _report_centre)
register_check("overlap", _report_overlap)
register_check("inside", _report_inside)
register_check("contact", _report_contact)
