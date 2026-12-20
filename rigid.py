import math
from dataclasses import dataclass

import bpy
import numpy as np
import warp as wp
from mathutils import Matrix, Quaternion, Vector

from assembly import Part
from settings import FPS, G, Options
from voxel import Canvas


@wp.kernel
def probes(x: wp.array(dtype=wp.vec3), triangles: wp.array(dtype=int), to_mesh: wp.mat44, target: wp.uint64,
           reach: float, skin: float, hits: wp.array(dtype=wp.vec4), points: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    u = wp.vec3(0.0)
    if i < x.shape[0]:
        u = x[i]
    else:
        j = i - x.shape[0]
        base = 3 * (j // 4)
        mode = j % 4
        if mode == 3:
            for k in range(3):
                u += x[triangles[base + k]] / 3.0
        else:
            u = 0.5 * (x[triangles[base + mode]] + x[triangles[base + (mode + 1) % 3]])
    p = wp.transform_point(to_mesh, u)
    query = wp.mesh_query_point_sign_winding_number(target, p, reach)
    hits[i] = wp.vec4(0.0)
    if query.result:
        closest = wp.mesh_eval_position(target, query.face, query.u, query.v)
        offset = p - closest
        sign = query.sign
        depth = skin - sign * wp.length(offset)
        if depth > 0.0:
            n = wp.normalize(offset) * sign
            if wp.length(offset) == 0.0:
                n = wp.mesh_eval_face_normal(target, query.face)
            hits[i] = wp.vec4(n[0], n[1], n[2], depth)
            points[i] = u


@wp.kernel
def deepest(hits: wp.array(dtype=wp.vec4), peak: wp.array(dtype=float)) -> None:
    wp.atomic_max(peak, 0, hits[wp.tid()][3])


@wp.kernel
def deepest_normal(hits: wp.array(dtype=wp.vec4), peak: wp.array(dtype=float),
                   normal: wp.array(dtype=wp.vec3), count: wp.array(dtype=int)) -> None:
    hit = hits[wp.tid()]
    if hit[3] == peak[0]:
        wp.atomic_add(normal, 0, wp.vec3(hit[0], hit[1], hit[2]))
        wp.atomic_add(count, 0, 1)


@wp.kernel
def patch(hits: wp.array(dtype=wp.vec4), points: wp.array(dtype=wp.vec3), peak: wp.array(dtype=float),
          normal: wp.array(dtype=wp.vec3), point: wp.array(dtype=wp.vec3), count: wp.array(dtype=int)) -> None:
    i = wp.tid()
    hit = hits[i]
    if hit[3] >= peak[0] * 0.9 and wp.dot(wp.vec3(hit[0], hit[1], hit[2]), normal[0]) > 0.98:
        wp.atomic_add(point, 0, points[i])
        wp.atomic_add(count, 0, 1)


@dataclass(slots=True)
class Contact:
    point: np.ndarray
    normal: np.ndarray
    depth: float


def inverse(p: Part) -> np.ndarray:
    r = p.pose[:3, :3]
    return r @ np.linalg.inv(p.inertia) @ r.T


def rotate(p: Part, dt: float) -> None:
    p.pose[:3, 3] += p.velocity * dt
    speed = np.linalg.norm(p.spin)
    if speed > 0:
        momentum = np.linalg.solve(inverse(p), p.spin)
        turn = Quaternion(Vector(p.spin / speed), speed * dt)
        q = turn @ Matrix(p.pose[:3, :3]).to_quaternion()
        p.pose[:3, :3] = np.asarray(q.normalized().to_matrix())
        p.spin = inverse(p) @ momentum


def resolve(a: Part, b: Part | None, hit: Contact, movable: set[str], cfg: Options, dt: float) -> None:
    n, point = hit.normal, hit.point
    relative = np.zeros(3)
    effective = np.zeros((3, 3))
    responders = []
    for sign, p in ((1.0, a), (-1.0, b)):
        if p is None:
            continue
        r = point - p.pose[:3, 3]
        relative += sign * (p.velocity + np.cross(p.spin, r))
        if p.obj.name in movable:
            inv = inverse(p)
            cross = np.cross(np.eye(3), r)
            effective += np.eye(3) / p.mass - cross @ inv @ cross
            responders.append((p, sign, r, inv))
    vn = relative @ n
    bounce = cfg.contact["restitution"] if vn < -G * dt else 0.0
    jn = -(1 + bounce) * min(vn, 0.0) / (n @ effective @ n)
    impulse = jn * n
    tangential = relative - n * vn
    slip = np.linalg.norm(tangential)
    if slip > 0:
        t = tangential / slip
        impulse -= t * min(cfg.contact["friction"] * jn, slip / (t @ effective @ t))
    weight = sum(1 / p.mass for p, *_ in responders)
    for p, sign, r, inv in responders:
        p.velocity += sign * impulse / p.mass
        p.spin += sign * inv @ np.cross(r, impulse)
        p.pose[:3, 3] += sign * n * (hit.depth / (weight * p.mass))


class Dynamics:
    def __init__(self, cfg: Options, canvas: Canvas) -> None:
        self.cfg, self.canvas = cfg, canvas
        self.parts, self.grid = canvas.parts, canvas.grid
        self.vertices = [p.rest.numpy().astype(float) for p in self.parts]
        self.last = [np.array(p.obj.matrix_world) for p in self.parts]
        self.held: set[str] = set()
        if cfg.dynamic:
            capacity = max(len(p.rest) + 4 * (len(p.mesh.indices) // 3)
                           for p in self.parts if p.obj.name in cfg.dynamic)
            self.hits = wp.empty(capacity, dtype=wp.vec4)
            self.points = wp.empty(capacity, dtype=wp.vec3)
            self.peak = wp.zeros(1, dtype=float)
            self.normal = wp.zeros(1, dtype=wp.vec3)
            self.point = wp.zeros(1, dtype=wp.vec3)
            self.count = wp.zeros(1, dtype=int)

    def boundary(self, k: int, free: set[str], dt: float) -> None:
        p, g = self.parts[k], self.grid
        lo, hi = p.extent
        if (lo >= g.lo).all() and (hi <= g.hi).all():
            return
        vertices = self.vertices[k] @ p.pose[:3, :3].T + p.pose[:3, 3]
        if (np.ptp(vertices, axis=0) > g.hi - g.lo).any():
            raise ValueError(f"{p.obj.name} cannot fit inside the domain")
        for axis in range(3):
            for sign, limit in ((1.0, g.lo[axis]), (-1.0, g.hi[axis])):
                gap = (vertices[:, axis] - limit) * sign
                if gap.min() < 0:
                    n = sign * np.eye(3)[axis]
                    if p.obj.name in free:
                        support = vertices[gap <= gap.min() + g.h * 0.02].mean(0)
                        resolve(p, None, Contact(support, n, -gap.min()), free, self.cfg, dt)
                    else:
                        p.pose[:3, 3] -= n * gap.min()

    def penetration(self, a: Part, target: int) -> Contact | None:
        b = self.parts[target]
        n = len(a.rest) + 4 * (len(a.mesh.indices) // 3)
        back = self.canvas.pose[target] @ np.linalg.inv(b.pose)
        reach = float(np.linalg.norm(np.ptp(b.extent, axis=0)) + self.grid.h)
        wp.launch(probes, n, [a.rest, a.mesh.indices, wp.mat44(*(back @ a.pose).ravel().tolist()), b.mesh.id,
                              reach, self.cfg.shell / 2, self.hits, self.points])
        self.peak.zero_()
        wp.launch(deepest, n, [self.hits, self.peak])
        depth = float(self.peak.numpy()[0])
        if depth <= 0:
            return None
        self.normal.zero_()
        self.count.zero_()
        wp.launch(deepest_normal, n, [self.hits, self.peak, self.normal, self.count])
        normal = self.normal.numpy()[0] / int(self.count.numpy()[0])
        self.point.zero_()
        self.count.zero_()
        wp.launch(patch, n, [self.hits, self.points, self.peak, self.normal, self.point, self.count])
        count = int(self.count.numpy()[0])
        if count == 0:
            return None
        point = self.point.numpy()[0] / count
        return Contact(a.pose[:3, :3] @ point + a.pose[:3, 3], back[:3, :3].T @ normal, depth)

    def collisions(self, free: set[str], dt: float) -> None:
        for _ in range(self.cfg.contact["iterations"]):
            touched = False
            for i, a in enumerate(self.parts):
                for j in range(i):
                    b = self.parts[j]
                    if a.obj.name not in free and b.obj.name not in free:
                        continue
                    lo, hi = a.extent
                    low, high = b.extent
                    if np.any(np.maximum(lo, low) > np.minimum(hi, high) + self.cfg.shell):
                        continue
                    ab = self.penetration(a, j) if a.obj.name in free else None
                    ba = self.penetration(b, i) if b.obj.name in free else None
                    if ab and (not ba or ab.depth >= ba.depth):
                        resolve(a, b, ab, free, self.cfg, dt)
                    elif ba:
                        resolve(b, a, ba, free, self.cfg, dt)
                    else:
                        continue
                    touched = True
            for i, p in enumerate(self.parts):
                if p.obj.name in free:
                    self.boundary(i, free, dt)
            if not touched:
                break

    def read_drag(self) -> set[str]:
        held = set()
        for i, p in enumerate(self.parts):
            pose = np.asarray(p.obj.matrix_world)
            if not np.array_equal(pose, self.last[i]):
                r = pose[:3, :3]
                if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0:
                    raise ValueError("Only rigid translation and rotation are supported during motion")
                held.add(p.obj.name)
                p.pose = pose.copy()
                self.boundary(i, set(), 1 / FPS)
                p.velocity = (p.pose[:3, 3] - self.canvas.pose[i, :3, 3]) * FPS
                turn = Matrix(r @ self.canvas.pose[i, :3, :3].T).to_quaternion()
                p.spin = np.array(turn.axis) * turn.angle * FPS
            elif p.obj.name in self.held:
                p.spin.fill(0)
                p.velocity.fill(0)
        self.held = held
        return held

    def advance(self, held: set[str]) -> None:
        b = self.canvas.bodies
        free = self.cfg.dynamic - held
        if free:
            impulses, moments = b.impulse.numpy(), b.moment.numpy()
            steps = 1
            for i, p in enumerate(self.parts):
                if p.obj.name in free:
                    speed = np.linalg.norm(p.velocity + impulses[i] / p.mass) + np.linalg.norm(
                        p.spin + inverse(p) @ moments[i]) * np.linalg.norm(np.ptp(p.bounds, axis=0))
                    steps = max(steps, math.ceil((speed + G / FPS) * 3 / (FPS * self.grid.h)))
            dt = 1 / (steps * FPS)
            for _ in range(steps):
                for i, p in enumerate(self.parts):
                    if p.obj.name in free:
                        p.velocity += impulses[i] / (p.mass * steps)
                        p.spin += inverse(p) @ moments[i] / steps
                        p.velocity[2] -= G * dt
                        rotate(p, dt)
                self.collisions(free, dt)
        for i, p in enumerate(self.parts):
            if p.obj.name in free or p.obj.name in held:
                p.obj.matrix_world = Matrix(p.pose)
        bpy.context.view_layer.update()
        self.last = [np.array(p.obj.matrix_world) for p in self.parts]
