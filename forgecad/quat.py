"""Unit quaternions as (w, x, y, z). Hamilton product, right-handed."""

from __future__ import annotations

import math

import numpy as np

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


def mul(q1, q0):
    """Hamilton product q1 * q0. q0 is applied first."""
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    return (w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0, w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
            w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0, w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0)


def yaw(angle):
    """Rotation by angle radians about z."""
    half = angle / 2
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def from_to(a, b):
    """Unit quaternion that rotates vector a onto vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    w = 1.0 + float(np.dot(a, b))
    if w < 1e-8:
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, axis)
        return (0.0, *(axis / np.linalg.norm(axis)))
    quat = np.array([w, *axis])
    return tuple(quat / np.linalg.norm(quat))


def turn(quat, points):
    """Rotate one vector or a row of vectors by a unit quaternion."""
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    if single:
        points = points.reshape(1, 3)
    w, x, y, z = quat
    axis = np.array([x, y, z])
    tangent = 2.0 * np.cross(axis, points)
    out = points + w * tangent + np.cross(axis, tangent)
    return out[0] if single else out
