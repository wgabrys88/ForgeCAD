from dataclasses import dataclass, field
from itertools import product

import bpy
import numpy as np
import warp as wp
from mathutils import Matrix, Vector

from domain import Domain, Sources
from settings import K, Kind, Material, Options, Region, log, numbers


def link(name: str, data: bpy.types.ID) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array(list(product(*zip(lo, hi))))


def mesh_data(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    mesh = obj.data
    mesh.calc_loop_triangles()
    x = np.empty((len(mesh.vertices), 3), np.float32)
    faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.vertices.foreach_get("co", x.ravel())
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    return x.astype(float), faces


def inertia(x: np.ndarray, faces: np.ndarray, density: float) -> tuple[float, np.ndarray, np.ndarray]:
    origin = (x.max(0) + x.min(0)) / 2
    a, b, c = (x - origin)[faces].transpose(1, 0, 2)
    dm = np.einsum("ij,ij->i", a, np.cross(b, c)) * (density / 6)
    if dm.sum() < 0:
        faces[:, [1, 2]] = faces[:, [2, 1]]
        dm = -dm
    mass = float(dm.sum())
    if mass <= 0:
        raise ValueError("Dynamic meshes require oriented, closed volumes")
    total = a + b + c
    center = dm @ total / (4 * mass)
    moment = sum((p.T * dm) @ p for p in (a, b, c, total)) / 20 - mass * np.outer(center, center)
    tensor = np.eye(3) * moment.trace() - moment
    if np.linalg.eigvalsh(tensor).min() <= 0:
        raise ValueError("Nonphysical inertia tensor")
    return mass, origin + center, tensor


@dataclass(slots=True)
class Part:
    obj: bpy.types.Object
    material: Material | None
    temperature: float
    pose: np.ndarray
    rest: wp.array
    mesh: wp.Mesh
    bounds: np.ndarray
    mass: float
    inertia: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def extent(self) -> np.ndarray:
        p = self.bounds @ self.pose[:3, :3].T + self.pose[:3, 3]
        return np.stack((p.min(0), p.max(0)))

    @classmethod
    def create(cls, obj: bpy.types.Object, mat: Material | None, t: float, dynamic: bool) -> "Part":
        x, faces = mesh_data(obj)
        if dynamic:
            mass, center, tensor = inertia(x, faces, mat.density)
        else:
            mass, center, tensor = 0.0, x.mean(0), np.zeros((3, 3))
            a, b, c = (x - center)[faces].transpose(1, 0, 2)
            edges = {}
            for tri in faces:
                for k in range(3):
                    edge = tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3]))))
                    edges[edge] = edges.get(edge, 0) + 1
            closed = all(count == 2 for count in edges.values())
            if closed and np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
                faces[:, [1, 2]] = faces[:, [2, 1]]
        obj.data.transform(Matrix.Translation(-Vector(center)))
        obj.location = center
        pose = np.eye(4)
        pose[:3, 3] = np.array(obj.location)
        rest = wp.array(x - center, dtype=wp.vec3)
        mesh = wp.Mesh(points=wp.array(x, dtype=wp.vec3), indices=wp.array(faces.ravel(), dtype=int),
                       bvh_constructor="sah", support_winding_number=True)
        return cls(obj, mat, t, pose, rest, mesh, corners(x.min(0) - center, x.max(0) - center), mass, tensor)


def marker(kind: Kind, temp: float, values: str, bounds: np.ndarray, ambient: float) -> Region:
    half = np.ptp(bounds, axis=0) / 2
    row = list(bounds.mean(0))
    params = numbers(values)
    match kind:
        case Kind.JET | Kind.OUTLET:
            if len(params) == 1:
                params = [0, 0, 1, *params]
            dx, dy, dz, value = params
            row.extend([dx, dy, dz, max(half), value])
            if kind == Kind.JET:
                row.append(temp - K)
        case Kind.SPECIES:
            row.extend([max(half), *params])
        case Kind.POROUS | Kind.HEAT:
            row.extend([*half, *params])
            if kind == Kind.HEAT:
                row.append(temp - K)
    return Region.parse(kind, row, ambient - K)


@dataclass(slots=True)
class Assembly:
    parts: list[Part]
    pools: list[Part]
    domain: Domain

    @classmethod
    def load(cls, cfg: Options) -> "Assembly":
        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.wm.obj_import(filepath=str(cfg.mesh), forward_axis="Y", up_axis="Z",
                              use_split_objects=True, use_split_groups=True)
        bpy.context.view_layer.update()
        objects = [o for o in scene.objects if o.type == "MESH" and o.data.polygons]
        if not objects:
            raise ValueError(f"No polygonal geometry in {cfg.mesh}")
        up = Vector(tuple(float(axis == cfg.up_axis) for axis in "XYZ"))
        transform = up.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4() @ Matrix.Scale(cfg.scale, 4)
        for obj in objects:
            obj.data.transform(transform @ obj.matrix_world)
            obj.matrix_world = Matrix.Identity(4)
            obj.data.update()
            obj.select_set(False)
        bpy.context.view_layer.update()
        points = np.array([v for obj in objects for v in obj.bound_box])
        offset = np.zeros(3)
        if cfg.seat:
            offset[:2] = -(points.max(0) + points.min(0))[:2] / 2
            offset[2] = cfg.ground - points[:, 2].min()
        parts, pools = [], []
        names = set()
        for obj in objects:
            bounds = np.asarray(obj.bound_box) + offset
            obj.data.transform(Matrix.Translation(Vector(offset)))
            key, t, name = cfg.material, cfg.temperature, obj.name
            if "@" in name:
                key, raw, name = name.split("@", 2)
                t = float(raw) + K
            if not np.isfinite(t) or t <= 0:
                raise ValueError(obj.name)
            if key in Kind and key != Kind.WATER:
                cfg.regions.append(marker(Kind(key), t, name, bounds, cfg.ambient))
                bpy.data.objects.remove(obj, do_unlink=True)
                continue
            if name in cfg.parts:
                key = cfg.parts[name]
            obj.name = name
            if name in names or obj.name != name:
                raise ValueError(f"Duplicate body name {name}")
            if key.casefold() == Kind.WATER:
                obj.hide_viewport = obj.hide_render = True
                pools.append(Part.create(obj, None, t, False))
            else:
                names.add(name)
                parts.append(Part.create(obj, cfg.materials[key], t, name in cfg.dynamic))
                log.info("%s %s %g C", name, key, t - K)
        if missing := (cfg.dynamic | cfg.parts.keys() | cfg.constraints.keys()) - names - {p.obj.name for p in pools}:
            raise ValueError(f"Unknown bodies {missing}, available {names}")
        if (cfg.dynamic | cfg.constraints.keys()) - names:
            raise ValueError("Water cannot have rigid constraints")
        bpy.context.view_layer.update()
        scene_points = np.vstack([points + offset, *[np.stack((s.center - s.radius, s.center + s.radius))
                                                   for s in cfg.regions]])
        return cls(parts, pools, Domain.build(cfg, scene_points))


def sources(cfg: Options, domain: Domain) -> Sources:
    g = domain.grid
    fields = Sources()
    lookup = np.full(g.size, -1, np.int32)
    groups = []
    for s in cfg.regions:
        if s.kind == Kind.WATER:
            continue
        r = s.radius + g.h
        ids, x = g.cells(s.center - r, s.center + r)
        delta = x - s.center
        if s.kind in (Kind.JET, Kind.OUTLET):
            axial = delta @ s.direction
            radial = np.linalg.norm(delta - axial[:, None] * s.direction, axis=1)
            hit = (np.abs(axial) <= 0.55 * g.h) & (radial <= s.radius[0])
        elif s.kind == Kind.SPECIES:
            hit = np.linalg.norm(delta, axis=1) <= s.radius[0]
        else:
            hit = (np.abs(delta) <= s.radius).all(1)
        if not np.any(hit):
            raise ValueError(f"Unresolved {s.kind} at {s.center}")
        groups.append((s, ids[hit]))
        lookup[ids[hit]] = 0
    count = int((lookup == 0).sum())
    lookup[lookup == 0] = np.arange(count)
    fields.index = wp.array(lookup, dtype=int)
    jets, outlets, heat, porous = [np.zeros((count, n), np.float32) for n in (4, 4, 2, 2)]
    diffusion = []
    injection = np.zeros((sum(s.kind == Kind.SPECIES for s, _ in groups), count), np.float32)
    for s, ids in groups:
        j = lookup[ids]
        match s.kind:
            case Kind.JET:
                jets[j] = [*(s.direction * s.a), s.b]
            case Kind.OUTLET:
                outlets[j] = [*s.direction, s.a]
            case Kind.HEAT:
                heat[j] = [s.a / (len(j) * g.h ** 3), s.b]
            case Kind.POROUS:
                porous[j] = [s.a, s.b]
            case Kind.SPECIES:
                injection[len(diffusion), j] = s.a
                diffusion.append(s.b)
    fields.jet, fields.outlet = (wp.array(a, dtype=wp.vec4) for a in (jets, outlets))
    fields.heat, fields.porous = (wp.array(a, dtype=wp.vec2) for a in (heat, porous))
    fields.injection = wp.array(injection, dtype=float)
    fields.diffusion = wp.array(np.array(diffusion, np.float32), dtype=float)
    return fields
