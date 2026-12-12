"""Shapes beyond the plain box."""

from __future__ import annotations

import math

from forgecad.shapes.box import BoxShape

AXES = {"x": 0, "y": 1, "z": 2}


class BoxWithHoleShape(BoxShape):
    id = "box_with_hole"

    def check_size(self, name, size, part, props):
        if sorted(round(v, 2) for v in size) != sorted(round(v, 2) for v in part.size):
            raise ValueError(f"Part {name} size {size} is not a permutation of {part.name} {part.size}")

    def volume(self, part, entry) -> float:
        hole = entry.props["hole"]
        length = (entry.dx, entry.dy, entry.dz)[AXES[hole["axis"]]]
        return entry.dx * entry.dy * entry.dz - math.pi * hole["diameter_mm"] ** 2 / 4.0 * length
