"""Shapes beyond the plain box. Geometry tests use the bounding box, except a tube
through a coaxial modelled hole (exact radial test)."""

from __future__ import annotations

import math

from forgecad.shapes.box import BoxShape

AXES = {"x": 0, "y": 1, "z": 2}


def _permutation(name, size, part):
    if sorted(round(v, 2) for v in size) != sorted(round(v, 2) for v in part.size):
        raise ValueError(f"Part {name} size {size} is not a permutation of {part.name} {part.size}")


class BoxWithHoleShape(BoxShape):
    id = "box_with_hole"

    def check_size(self, name, size, part, props):
        _permutation(name, size, part)

    def volume(self, part, entry) -> float:
        hole = entry.props["hole"]
        length = (entry.dx, entry.dy, entry.dz)[AXES[hole["axis"]]]
        return entry.dx * entry.dy * entry.dz - math.pi * hole["diameter_mm"] ** 2 / 4.0 * length

    def hole_axis(self, entry):
        """(axis index, (p, q) world position of the axis on the other two axes, radius)."""
        hole = entry.props["hole"]
        axis = AXES[hole["axis"]]
        others = [i for i in range(3) if i != axis]
        corner = (entry.x, entry.y, entry.z)
        return axis, tuple(corner[i] + off for i, off in zip(others, hole["offset_mm"])), hole["diameter_mm"] / 2.0


class TubeShape(BoxShape):
    id = "tube"

    def check_size(self, name, size, part, props):
        axis = AXES[props.get("axis", "z")]
        for i in range(3):
            if i != axis and abs(size[i] - part.extra["outer_diameter_mm"]) > 0.01:
                raise ValueError(f"Part {name} cross size must equal the outer diameter")

    def volume(self, part, entry) -> float:
        od = part.extra["outer_diameter_mm"]
        bore = od - 2.0 * part.extra["wall_mm"]
        length = (entry.dx, entry.dy, entry.dz)[AXES[entry.props.get("axis", "z")]]
        return math.pi / 4.0 * (od * od - bore * bore) * length

    def axis_line(self, entry):
        axis = AXES[entry.props.get("axis", "z")]
        c = (entry.x + entry.dx / 2, entry.y + entry.dy / 2, entry.z + entry.dz / 2)
        return axis, tuple(c[i] for i in range(3) if i != axis), entry.part.extra["outer_diameter_mm"] / 2.0


class GranularBedShape(BoxShape):
    id = "granular_bed"

    def check_size(self, name, size, part, props):
        return None

    def mass_kg(self, entry) -> float:
        m = entry.part.material.extra
        return (1.0 - m["voidage"]) * entry.dx * entry.dy * entry.dz * 1e-9 * m["particle_density_kg_m3"]


def tube_hole_relation(a, b, tol):
    """Relation for a tube passing through a coaxial hole, or None when not that case."""
    for tube, holder in ((a, b), (b, a)):
        if tube.part.shape == "tube" and holder.part.shape == "box_with_hole":
            t_axis, t_pos, t_r = TubeShape().axis_line(tube)
            h_axis, h_pos, h_r = BoxWithHoleShape().hole_axis(holder)
            if t_axis == h_axis and all(abs(p - q) <= tol for p, q in zip(t_pos, h_pos)):
                gap = h_r - t_r
                if gap < -tol:
                    return ("overlap", -gap)
                return ("contact", None) if gap <= tol else ("apart", None)
    return None
