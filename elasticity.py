from itertools import product

import numpy as np
import warp as wp
import warp.optim.linear as linear

from settings import FACES, K, Material, Options, log
from voxel import Canvas


def element(material: Material, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nu, young = material.poisson, material.young
    mu = young / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    law = np.diag([2 * mu] * 3 + [mu] * 3)
    law[:3, :3] += lam
    signs = np.array(list(product((-1, 1), repeat=3)))
    thermal = material.alpha * np.array([1, 1, 1, 0, 0, 0])
    stiffness, load, stress = np.zeros((24, 24)), np.zeros(24), []
    for xi in signs / np.sqrt(3):
        factors = 1 + signs * xi
        gradients = signs * np.roll(factors, 1, axis=1) * np.roll(factors, 2, axis=1) / (4 * h)
        strain = np.zeros((6, 24))
        for k, (x, y, z) in enumerate(gradients):
            strain[:, 3 * k:3 * k + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        stress.append(law @ strain)
        stiffness += strain.T @ law @ strain * (h ** 3 / 8)
        load += strain.T @ law @ thermal * (h ** 3 / 8)
    return stiffness, load, np.vstack(stress)


@wp.struct
class System:
    dof: wp.array2d(dtype=int)
    cells: wp.array(dtype=int)
    stiffness: wp.array2d(dtype=wp.float64)
    load: wp.array(dtype=wp.float64)
    stress: wp.array2d(dtype=wp.float64)


@wp.kernel
def assemble(s: System, temperature: wp.array(dtype=wp.float64), reference: wp.float64,
             rhs: wp.array(dtype=wp.float64), diagonal: wp.array(dtype=wp.float64)) -> None:
    e, i = wp.tid()
    row = s.dof[e, i]
    if row >= 0:
        wp.atomic_add(rhs, row, s.load[i] * (temperature[s.cells[e]] - reference))
        wp.atomic_add(diagonal, row, s.stiffness[i, i])


@wp.kernel
def multiply(s: System, x: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.float64)) -> None:
    e, i = wp.tid()
    row = s.dof[e, i]
    if row >= 0:
        total = wp.float64(0.0)
        for j in range(24):
            col = s.dof[e, j]
            if col >= 0:
                total += s.stiffness[i, j] * x[col]
        wp.atomic_add(result, row, total)


@wp.kernel
def combine(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64),
            alpha: wp.float64, beta: wp.float64, diagonal: wp.array(dtype=wp.float64), scale: int) -> None:
    i = wp.tid()
    v = alpha * x[i]
    if scale != 0:
        v /= diagonal[i]
    if beta != wp.float64(0.0):
        v += beta * y[i]
    z[i] = v


@wp.kernel
def recover(s: System, x: wp.array(dtype=wp.float64), vm: wp.array(dtype=float)) -> None:
    e = wp.tid()
    peak = float(0.0)
    for k in range(8):
        normal = wp.vec3(0.0)
        shear = wp.vec3(0.0)
        for axis in range(3):
            value = wp.float64(0.0)
            tangential = wp.float64(0.0)
            for j in range(24):
                col = s.dof[e, j]
                if col >= 0:
                    value += s.stress[6 * k + axis, j] * x[col]
                    tangential += s.stress[6 * k + axis + 3, j] * x[col]
            normal[axis] = float(value)
            shear[axis] = float(tangential)
        deviator = normal - wp.vec3((normal[0] + normal[1] + normal[2]) / 3.0)
        peak = wp.max(peak, wp.sqrt(1.5 * wp.dot(deviator, deviator) + 3.0 * wp.dot(shear, shear)))
    vm[s.cells[e]] = peak


class Structure:
    def __init__(self, material: Material, cells: np.ndarray, canvas: Canvas, face: str, pose: np.ndarray) -> None:
        grid = canvas.grid
        coords = np.array(np.unravel_index(cells, grid.shape)).T
        corners = np.array(list(product(range(2), repeat=3)))
        nodes, connectivity = np.unique((coords[:, None, :] + corners).reshape(-1, 3), axis=0, return_inverse=True)
        side = FACES.index(face)
        rest = (grid.lo + nodes * grid.h - pose[:3, 3]) @ pose[:3, :3]
        axis = rest[:, side // 2]
        support = axis.max() if side % 2 else axis.min()
        fixed = np.abs(axis - support) < 0.5 * grid.h
        parent = np.arange(len(nodes))

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        lookup = {tuple(node): i for i, node in enumerate(nodes)}
        for cell in coords:
            ids = [lookup[tuple(cell + corner)] for corner in corners]
            for a, b in zip(ids, ids[1:]):
                parent[root(b)] = root(a)
        groups = {}
        for i in range(len(nodes)):
            groups.setdefault(root(i), []).append(i)
        for members in groups.values():
            if not fixed[members].any():
                pick = members[np.argmin(nodes[members, 2])]
                fixed[pick] = True
                if len(members) > 1:
                    other = members[np.argmax(np.linalg.norm(nodes[members] - nodes[pick], axis=1))]
                    fixed[other] = True
                    third = members[np.argmax(np.abs(np.cross(nodes[other] - nodes[pick],
                                                              nodes[members] - nodes[pick])).sum(1))]
                    fixed[third] = True
        free = np.cumsum(~fixed) - 1
        dof = 3 * free[connectivity.ravel(), None] + np.arange(3)
        dof[fixed[connectivity.ravel()]] = -1
        self.n = 3 * int((~fixed).sum())
        stiffness, load, stress = element(material, grid.h)
        self.s = s = System()
        s.dof = wp.array(dof.reshape(-1, 24), dtype=int)
        s.cells = wp.array(cells, dtype=int)
        s.stiffness, s.load, s.stress = (wp.array(v, dtype=wp.float64) for v in (stiffness, load, stress))
        self.reference = K + material.reference_c
        self.nodes = nodes
        self.fixed = fixed
        self.x, self.rhs, self.diag, self.work = (wp.zeros(self.n, dtype=wp.float64) for _ in range(4))
        self.A, self.M = (linear.LinearOperator((self.n, self.n), wp.float64, self.x.device, fn)
                          for fn in (self.product, self.jacobi))

    def product(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float) -> None:
        self.work.zero_()
        wp.launch(multiply, (len(self.s.cells), 24), [self.s, x, self.work])
        wp.launch(combine, self.n, [self.work, y, z, alpha, beta, self.diag, 0])

    def jacobi(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float) -> None:
        wp.launch(combine, self.n, [x, y, z, alpha, beta, self.diag, 1])

    def solve(self, temperature: wp.array, vm: wp.array) -> None:
        self.rhs.zero_()
        self.diag.zero_()
        wp.launch(assemble, (len(self.s.cells), 24), [self.s, temperature, self.reference, self.rhs, self.diag])
        iterations, error, tolerance = linear.cg(self.A, self.rhs, self.x, M=self.M, tol=1e-6, atol=1e-9, maxiter=self.n)
        if not error <= tolerance:
            raise ArithmeticError(f"Elasticity failed to converge in {iterations} iterations, residual {error}")
        wp.launch(recover, len(self.s.cells), [self.s, self.x, vm])
        log.info("Q1 J-PCG %s iterations, residual %.3g", iterations, error)


class Elasticity:
    def __init__(self, cfg: Options, canvas: Canvas) -> None:
        self.vm = wp.zeros(canvas.grid.size, dtype=float)
        self.structures = []
        owner = canvas.geo.owner.numpy()
        for k, part in enumerate(canvas.parts):
            name = part.obj.name
            if name in cfg.constraints:
                cells = np.flatnonzero(owner == k)
                self.structures.append(Structure(part.material, cells, canvas, cfg.constraints[name], part.pose))
        self.pose = {p.obj.name: p.pose.copy() for p in canvas.parts if p.obj.name in cfg.constraints}

    def solve(self, canvas: Canvas) -> None:
        for body in self.structures:
            body.solve(canvas.state.temperature, self.vm)
        log.info("Peak von Mises %.6g Pa", self.vm.numpy().max())

    def displace(self, canvas: Canvas) -> None:
        grid = canvas.grid
        for body, part in zip(self.structures, [p for p in canvas.parts if p.obj.name in canvas.cfg.constraints]):
            x = body.x.numpy()
            shift = np.zeros((len(body.nodes), 3))
            free = np.cumsum(~body.fixed) - 1
            shift[~body.fixed] = x.reshape(-1, 3)
            lookup = {tuple(node): shift[i] for i, node in enumerate(body.nodes)}
            points = part.mesh.points.numpy()
            rotation = part.pose[:3, :3]
            origin = part.pose[:3, 3]
            local = np.empty_like(points)
            for i, p in enumerate(points):
                node = (p - grid.lo) / grid.h
                base = np.floor(node).astype(int)
                frac = node - base
                shift = np.zeros(3)
                weight = 0.0
                for corner in product(range(2), repeat=3):
                    key = tuple(np.clip(base + corner, 0, grid.shape))
                    if key in lookup:
                        w = float(np.prod(np.where(np.array(corner) == 1, frac, 1.0 - frac)))
                        shift += w * lookup[key]
                        weight += w
                if weight > 0.0:
                    p = p + shift / weight
                local[i] = rotation.T @ (p - origin)
            mesh = part.obj.data
            mesh.vertices.foreach_set("co", local.astype(np.float32).ravel())
            mesh.update()
