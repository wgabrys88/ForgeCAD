"""Shape registry. ``box`` is the only shape in this slice."""

from __future__ import annotations

from forgecad.shapes.box import BoxShape

SHAPES: dict[str, BoxShape] = {}


def register_shape(name: str, shape) -> None:
    SHAPES[name] = shape


def get_shape(name: str):
    try:
        return SHAPES[name]
    except KeyError as exc:
        raise ValueError(f"unknown shape {name!r}") from exc


register_shape("box", BoxShape())
