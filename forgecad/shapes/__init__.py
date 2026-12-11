"""Shape registry: box, box_with_hole, tube, granular_bed."""

from __future__ import annotations

from forgecad.shapes.box import BoxShape
from forgecad.shapes.solids import BoxWithHoleShape, GranularBedShape, TubeShape

SHAPES: dict[str, BoxShape] = {}


def register_shape(name: str, shape) -> None:
    SHAPES[name] = shape


def get_shape(name: str):
    try:
        return SHAPES[name]
    except KeyError as exc:
        raise ValueError(f"unknown shape {name!r}") from exc


register_shape("box", BoxShape())
register_shape("box_with_hole", BoxWithHoleShape())
register_shape("tube", TubeShape())
register_shape("granular_bed", GranularBedShape())
