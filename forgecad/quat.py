"""Unit quaternions as (w, x, y, z). Hamilton product, right-handed."""

from __future__ import annotations

import math

IDENTITY = (1.0, 0.0, 0.0, 0.0)
_UNIT_TOL = 1e-6


def as_unit(q) -> tuple[float, float, float, float]:
    values = tuple(float(c) for c in q)
    if len(values) != 4:
        raise ValueError(f"rotation must be [w, x, y, z], got {q!r}")
    norm = math.sqrt(sum(c * c for c in values))
    if abs(norm - 1.0) > _UNIT_TOL:
        raise ValueError(f"rotation is not a unit quaternion: {q!r}")
    if abs(norm - 1.0) > 1e-15:
        return tuple(c / norm for c in values)  # type: ignore[return-value]
    return values  # type: ignore[return-value]


def conjugate(q) -> tuple[float, float, float, float]:
    w, x, y, z = q
    return (w, -x, -y, -z)


def rotate(q, v) -> tuple[float, float, float]:
    """Rotate vector v by unit quaternion q."""
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def is_identity(q, tol: float = 1e-12) -> bool:
    w, x, y, z = q
    return abs(abs(w) - 1.0) <= tol and abs(x) <= tol and abs(y) <= tol and abs(z) <= tol


def from_axis_angle(axis, degrees: float) -> tuple[float, float, float, float]:
    ax, ay, az = axis
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length == 0.0:
        raise ValueError("rotation axis must be non-zero")
    ax, ay, az = ax / length, ay / length, az / length
    half = math.radians(degrees) * 0.5
    s = math.sin(half)
    return (math.cos(half), ax * s, ay * s, az * s)
