"""Small vector helpers shared by checks, shapes, and the drawing."""

from __future__ import annotations

import math


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, factor: float):
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def length(a) -> float:
    return math.sqrt(dot(a, a))


def centre(entry) -> tuple[float, float, float]:
    return (entry.x + entry.dx / 2.0, entry.y + entry.dy / 2.0, entry.z + entry.dz / 2.0)
