"""Hidden-line splits. The ray test matches fixtures/techdraw3d.py."""

from __future__ import annotations

import math
from dataclasses import dataclass

from forgecad.quat import conjugate, is_identity, rotate
from forgecad.shapes import get_shape
from forgecad.vec import add, centre, scale, sub

EPS = 1e-4
OFFSET_MM = 1e-3
_PARALLEL = 1e-12


@dataclass(frozen=True)
class Segment:
    part: str
    group: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    state: str


def view_direction(elev: float = 35.0, azim: float = -35.0) -> tuple[float, float, float]:
    e = math.radians(elev)
    a = math.radians(azim)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def ray_hits_interior(p, d, bb) -> bool:
    """True if ray p + t*d (t > EPS) passes through the open interior of box bb."""
    lo = bb[:3]
    hi = bb[3:]
    t0 = EPS
    t1 = math.inf
    for k in range(3):
        if abs(d[k]) < _PARALLEL:
            if not (lo[k] + EPS < p[k] < hi[k] - EPS):
                return False
        else:
            a = (lo[k] - p[k]) / d[k]
            c = (hi[k] - p[k]) / d[k]
            if a > c:
                a, c = c, a
            t0 = max(t0, a)
            t1 = min(t1, c)
            if t1 - t0 <= EPS:
                return False
    return t1 - t0 > EPS


def ray_hits_entry(origin, direction, entry) -> bool:
    """Same slab test in the entry's local frame. Identity rotation matches the world box."""
    if is_identity(entry.rotation):
        return ray_hits_interior(
            origin,
            direction,
            (entry.x, entry.y, entry.z, entry.x + entry.dx, entry.y + entry.dy, entry.z + entry.dz),
        )
    local_origin = rotate(conjugate(entry.rotation), sub(origin, centre(entry)))
    local_direction = rotate(conjugate(entry.rotation), direction)
    hx, hy, hz = entry.dx / 2.0, entry.dy / 2.0, entry.dz / 2.0
    return ray_hits_interior(
        local_origin,
        local_direction,
        (-hx, -hy, -hz, hx, hy, hz),
    )


def visible_segments(build, elev: float = 35.0, azim: float = -35.0) -> list[Segment]:
    view = view_direction(elev, azim)
    solids = [entry for entry in build.boxes if not entry.phantom]
    drawn: set[tuple] = set()
    segments: list[Segment] = []
    for entry in build.boxes:
        shape = get_shape(entry.part.shape)
        for start, end in shape.edges(entry):
            key = _edge_key(start, end)
            if key in drawn:
                continue
            drawn.add(key)
            if entry.phantom:
                segments.append(Segment(entry.name, entry.group, start, end, "phantom"))
                continue
            for span_start, span_end, state in _split_edge(start, end, solids, view):
                segments.append(Segment(entry.name, entry.group, span_start, span_end, state))
    return segments


def _split_edge(start, end, solids, view):
    length = _dist(start, end)
    if length < 1e-9:
        return []

    def at(s):
        return (
            start[0] + (end[0] - start[0]) * s,
            start[1] + (end[1] - start[1]) * s,
            start[2] + (end[2] - start[2]) * s,
        )

    def is_visible(point) -> bool:
        origin = add(point, scale(view, OFFSET_MM))
        return not any(ray_hits_entry(origin, view, solid) for solid in solids)

    step = 0.5
    n = max(1, math.ceil(length / step))
    samples = [0.0]
    samples.extend((k + 0.5) / n for k in range(n))
    samples.append(1.0)
    flags = [is_visible(at(s)) for s in samples]

    cuts = [0.0]
    states = []
    i = 0
    while i < len(samples):
        state = flags[i]
        j = i
        while j + 1 < len(samples) and flags[j + 1] == state:
            j += 1
        if j + 1 < len(samples):
            boundary = _refine(samples[j], samples[j + 1], state, at, is_visible)
        else:
            boundary = 1.0
        if boundary - cuts[-1] > 1e-7:
            states.append("visible" if state else "hidden")
            cuts.append(boundary)
        i = j + 1
    spans = []
    for index, state in enumerate(states):
        spans.append((at(cuts[index]), at(cuts[index + 1]), state))
    return spans


def _refine(s0, s1, state0, at, is_visible) -> float:
    left, right = s0, s1
    for _ in range(50):
        mid = (left + right) * 0.5
        if is_visible(at(mid)) == state0:
            left = mid
        else:
            right = mid
    return (left + right) * 0.5


def _edge_key(start, end) -> tuple:
    a = tuple(start)
    b = tuple(end)
    return (a, b) if a <= b else (b, a)


def _dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
