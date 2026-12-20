from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
import openvdb
import warp as wp

from assembly import link
from domain import Geometry, Matter, index, inside, locate, pack
from lattice import Air, sample
from surfaces import attribute, material, node
from voxel import Canvas


@wp.kernel
def volume(g: Geometry, m: Matter, density: wp.array(dtype=float), color: wp.array(dtype=wp.vec3),
           emission: wp.array(dtype=wp.vec3)) -> None:
    i = wp.tid()
    smoke = float(0.0)
    steam = float(0.0)
    flame = float(0.0)
    dye = float(0.0)
    temp = float(m.temperature[i])
    if g.owner[i] < 0:
        gas = m.gas[i]
        smoke = 75.0 * gas[2] + 0.6 * gas[1]
        steam = 5.0 * gas[3] * wp.clamp((500.0 - temp) / 140.0, 0.0, 1.0)
        flame = wp.clamp((temp - 780.0) / 1100.0, 0.0, 1.0)
        for s in range(m.tracer.shape[0]):
            dye += m.tracer[s, i]
    total = smoke + steam + dye + flame * 0.08
    density[i] = wp.min(total, 12.0)
    color[i] = (wp.vec3(0.09, 0.08, 0.07) * smoke + wp.vec3(0.88, 0.93, 1.0) * steam
                + wp.vec3(0.02, 0.75, 0.53) * dye + wp.vec3(1.0, 0.31, 0.03) * (0.08 * flame)) / wp.max(total, 1.0e-8)
    emission[i] = wp.vec3(1.0, 0.14 + 0.63 * flame, 0.02 + 0.29 * flame * flame) * (flame * flame * 42.0)


class Plumes:
    def __init__(self, c: Canvas) -> None:
        self.folder = TemporaryDirectory(dir=bpy.app.tempdir)
        self.files: list[Path] = []
        self.serial = 0
        data = bpy.data.volumes.new("Atmosphere")
        mat = material("Atmosphere")
        tree = mat.node_tree
        shader = node(tree, "VolumePrincipled", Density=1.0, Color=attribute(tree, "tint", "Color"),
                      Emission_Strength=1.0, Emission_Color=attribute(tree, "incandescence", "Color"))
        shader.inputs["Density Attribute"].default_value = "density"
        node(tree, "OutputMaterial", Volume=shader.outputs[0])
        data.materials.append(mat)
        self.obj = link("Atmosphere", data)
        self.obj.location = c.grid.lo + c.grid.h * 0.5
        self.obj.hide_select = True
        self.arrays = [wp.empty(c.grid.size, dtype=t) for t in (float, wp.vec3, wp.vec3)]

    def publish(self, c: Canvas, visible: bool) -> None:
        if visible:
            wp.launch(volume, c.grid.size, [c.geo, c.state, *self.arrays])
            density = self.arrays[0].numpy()
            visible = bool(density.any())
        self.obj.hide_render = self.obj.hide_viewport = not visible
        if not visible:
            return
        grids = []
        for i, name in enumerate(("density", "tint", "incandescence")):
            grid = openvdb.FloatGrid() if i == 0 else openvdb.Vec3SGrid()
            data = density if i == 0 else self.arrays[i].numpy()
            grid.copyFromArray(data.reshape((*c.grid.shape, *data.shape[1:])))
            grid.name = name
            grid.transform = openvdb.createLinearTransform(voxelSize=c.grid.h)
            grids.append(grid)
        self.serial += 1
        path = Path(self.folder.name) / f"air-{self.serial}.vdb"
        openvdb.write(str(path), grids=grids)
        self.obj.data.filepath = str(path)
        self.files.append(path)
        if len(self.files) > 3:
            self.files.pop(0).unlink()


@wp.kernel
def trace(g: Geometry, a: Air, seeds: wp.array(dtype=wp.vec3), tracks: wp.array2d(dtype=wp.vec4),
          counts: wp.array(dtype=int)) -> None:
    i = wp.tid()
    x = seeds[i]
    count = int(0)
    for k in range(tracks.shape[1]):
        p = locate(g.box, x)
        if not inside(p, g.box.n):
            break
        if g.owner[index(p, g.box.n)] >= 0:
            break
        u = sample(a, p)
        if wp.length(u) < 1.0e-4:
            break
        tracks[i, k] = pack(x, 1.0)
        count += 1
        mid = locate(g.box, x + wp.normalize(u) * (0.35 * g.box.h))
        if not inside(mid, g.box.n):
            break
        slope = sample(a, mid)
        if wp.length(slope) < 1.0e-4:
            break
        x += wp.normalize(slope) * (0.7 * g.box.h)
    counts[i] = count


class Lines:
    def __init__(self, c: Canvas) -> None:
        g = c.grid
        curve = bpy.data.curves.new("Air paths", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.038 * g.h
        curve.bevel_resolution = 1
        mat = material("Streamlines")
        tree = mat.node_tree
        light = node(tree, "Emission", (0.04, 0.71, 0.96, 1.0), 1.7)
        node(tree, "OutputMaterial", Surface=light.outputs[0])
        curve.materials.append(mat)
        self.obj = link("Streamlines", curve)
        self.obj.hide_select = True
        self.seeds = wp.empty(96, dtype=wp.vec3)
        self.tracks = wp.empty((96, 3 * int(g.shape.max())), dtype=wp.vec4)
        self.counts = wp.empty(96, dtype=int)

    def publish(self, c: Canvas, a: Air, visible: bool) -> None:
        self.obj.hide_render = self.obj.hide_viewport = not visible
        if not visible:
            return
        wind = np.array(a.wind)
        g = c.grid
        if wind.any():
            axis = int(np.argmax(abs(wind)))
            sites = (np.indices((12, 8)).reshape(2, -1).T + 0.5) / [12, 8]
            seeds = np.insert(sites, axis, 0.02 if wind[axis] > 0 else 0.98, axis=1)
        else:
            seeds = (np.indices((6, 4, 4)).reshape(3, -1).T + 0.5) / [6, 4, 4]
        self.seeds.assign((g.lo + seeds * (g.hi - g.lo)).astype(np.float32))
        wp.launch(trace, len(seeds), [c.geo, a, self.seeds, self.tracks, self.counts])
        tracks = self.tracks.numpy()
        splines = self.obj.data.splines
        splines.clear()
        for points, count in zip(tracks, self.counts.numpy()):
            if count > 1:
                line = splines.new("POLY")
                line.points.add(int(count) - 1)
                line.points.foreach_set("co", points[:count].ravel())
