"""Axis-aligned box in its local frame, then rotated about its centre."""

from __future__ import annotations

from forgecad.quat import rotate
from forgecad.vec import add, centre

# Local corner order matches fixtures/techdraw3d.py, before the centre offset.
SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (1, 2, 6, 5),
    (0, 3, 7, 4),
)


class BoxShape:
    id = "box"

    def volume(self, part, entry) -> float:
        return entry.dx * entry.dy * entry.dz

    def corners(self, entry) -> list[tuple[float, float, float]]:
        c = centre(entry)
        hx, hy, hz = entry.dx / 2.0, entry.dy / 2.0, entry.dz / 2.0
        q = entry.rotation
        out = []
        for sx, sy, sz in SIGNS:
            local = (sx * hx, sy * hy, sz * hz)
            rx, ry, rz = rotate(q, local)
            out.append(add(c, (rx, ry, rz)))
        return out

    def edges(self, entry) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
        corners = self.corners(entry)
        return [(corners[i], corners[j]) for i, j in EDGES]

    def faces(self, entry) -> list[list[tuple[float, float, float]]]:
        corners = self.corners(entry)
        return [[corners[i] for i in face] for face in FACES]
