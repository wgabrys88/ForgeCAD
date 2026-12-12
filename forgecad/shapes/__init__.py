"""Shape registry: box, box_with_hole."""

from __future__ import annotations

from forgecad.shapes.box import BoxShape
from forgecad.shapes.solids import BoxWithHoleShape

SHAPES: dict[str, BoxShape] = {"box": BoxShape(), "box_with_hole": BoxWithHoleShape()}


def get_shape(name: str):
    return SHAPES[name]
