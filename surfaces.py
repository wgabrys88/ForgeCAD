import bpy
import numpy as np
import warp as wp
import warp.geometry

from assembly import Part, link
from domain import DIRECTIONS, Geometry, UNITS, coord, index, inside, locate
from elasticity import Elasticity
from liquid import Liquid
from settings import Options
from voxel import Canvas


def material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    return mat


def node(tree: bpy.types.NodeTree, kind: str, *args: object, **kwargs: object) -> bpy.types.Node:
    n = tree.nodes.new("ShaderNode" + kind)
    for key, value in [*enumerate(args), *kwargs.items()]:
        socket = n.inputs[key.replace("_", " ") if isinstance(key, str) else key]
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value
    return n


def attribute(tree: bpy.types.NodeTree, name: str, output: str) -> bpy.types.NodeSocket:
    attr = node(tree, "Attribute")
    attr.attribute_name = name
    return attr.outputs[output]


def coat(part: Part, original: bpy.types.Material | None) -> bpy.types.Node:
    m = part.material
    if original is None:
        mat = material(part.obj.name)
        tree = mat.node_tree
        base = node(tree, "BsdfPrincipled", Base_Color=(*m.color, 1.0), Metallic=m.metallic, Roughness=0.46)
        output = node(tree, "OutputMaterial", Surface=base.outputs[0])
        part.obj.data.materials.append(mat)
    else:
        mat = original
        tree = mat.node_tree
        output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    surface = output.inputs["Surface"]
    previous = surface.links[0].from_socket
    kelvin = attribute(tree, "Temperature", "Fac")
    color = node(tree, "Blackbody", kelvin)
    gain = node(tree, "MapRange", Value=kelvin, From_Min=780.0, From_Max=2100.0, To_Max=5 * m.emissivity)
    strength = node(tree, "Math", gain.outputs[0], 2.0)
    strength.operation = "POWER"
    glow = node(tree, "Emission", color.outputs[0], strength.outputs[0])
    hot = node(tree, "AddShader", previous, glow.outputs[0])
    stress = node(tree, "Emission", attribute(tree, "Stress", "Color"), 1.0)
    mix = node(tree, "MixShader", 0.0, hot.outputs[0], stress.outputs[0])
    tree.links.new(mix.outputs[0], surface)
    return mix


@wp.kernel
def surface_values(g: Geometry, temperature: wp.array(dtype=wp.float64), stress: wp.array(dtype=float),
                   vertices: wp.array(dtype=wp.vec3), body: int, initial: float, values: wp.array(dtype=wp.vec2)) -> None:
    i = wp.tid()
    p = locate(g.box, vertices[i])
    total = wp.vec2(0.0)
    weight = float(0.0)
    for k in range(27):
        q = p + coord(k, wp.vec3i(3)) - wp.vec3i(1)
        if inside(q, g.box.n):
            j = index(q, g.box.n)
            if g.owner[j] == body:
                vm = float(0.0)
                if stress.shape[0] > 0:
                    vm = stress[j]
                total += wp.vec2(float(temperature[j]), vm)
                weight += 1.0
    if weight > 0.0:
        values[i] = total / weight
    else:
        values[i] = wp.vec2(initial, 0.0)


class Solids:
    def __init__(self, c: Canvas) -> None:
        self.samples, self.mixes = [], []
        self.empty = wp.empty(0, dtype=float)
        for part in c.parts:
            mesh = part.obj.data
            for i, original in enumerate(list(mesh.materials)):
                mesh.materials[i] = original.copy()
            self.mixes.append([coat(part, m) for m in list(mesh.materials)] if mesh.materials else [coat(part, None)])
            mesh.attributes.new("Temperature", "FLOAT", "POINT")
            mesh.color_attributes.new("Stress", "FLOAT_COLOR", "POINT")
            self.samples.append(wp.empty(len(part.rest), dtype=wp.vec2))

    def publish(self, c: Canvas, fea: Elasticity | None, show: bool) -> None:
        stress = fea.vm if fea else self.empty
        for k, part in enumerate(c.parts):
            wp.launch(surface_values, len(part.rest), [c.geo, c.state.temperature, stress, part.mesh.points,
                                                       k, part.temperature, self.samples[k]])
            result = self.samples[k].numpy()
            mesh = part.obj.data
            mesh.attributes["Temperature"].data.foreach_set("value", result[:, 0].copy())
            active = show and part.obj.name in c.cfg.constraints
            for mix in self.mixes[k]:
                mix.inputs[0].default_value = 0.92 if active else 0.0
            if active:
                t = np.clip(result[:, 1] / max(1.0, np.percentile(result[:, 1], 98)), 0, 1)
                colors = np.column_stack((t, 0.15 + 0.75 * (1 - abs(2 * t - 1)), 1 - t, np.ones_like(t)))
                mesh.color_attributes["Stress"].data.foreach_set("color", colors.astype(np.float32).ravel())
            mesh.update()


@wp.kernel
def signed_field(g: Geometry, water: wp.array(dtype=int), field: wp.array3d(dtype=float)) -> None:
    i, j, k = wp.tid()
    p = wp.vec3i(i - 1, j - 1, k - 1)
    value = float(0.5)
    if inside(p, g.box.n):
        cell = index(p, g.box.n)
        value -= float(water[cell]) / float(UNITS)
        if g.owner[cell] >= 0:
            wet = float(0.0)
            for side in range(6):
                q = p + wp.static(DIRECTIONS[side])
                if inside(q, g.box.n):
                    wet = wp.max(wet, float(water[index(q, g.box.n)]) / float(UNITS))
            value -= wet
    field[i, j, k] = value


class WaterSurface:
    def __init__(self, cfg: Options, pool: Liquid) -> None:
        mat = material("Water")
        tree = mat.node_tree
        shader = node(tree, "BsdfPrincipled", Base_Color=(*cfg.liquid["color"], 1.0), Roughness=0.065,
                      IOR=1.333, Alpha=0.72)
        node(tree, "OutputMaterial", Surface=shader.outputs[0])
        mat.surface_render_method = "BLENDED"
        self.mesh = bpy.data.meshes.new("Free surface")
        self.mesh.materials.append(mat)
        self.obj = link("Water", self.mesh)
        self.obj.hide_select = True
        self.pool = pool
        self.field = wp.empty(tuple((pool.grid.shape + 2).tolist()), dtype=float)

    def publish(self, geo: Geometry) -> None:
        g = self.pool.grid
        wp.launch(signed_field, self.field.shape, [geo, self.pool.w.units, self.field])
        vertices, indices = wp.geometry.IsoSurfaceNets.extract(self.field, 0.0, lower=tuple(g.lo - 0.5 * g.h),
                                                              upper=tuple(g.hi + 0.5 * g.h))
        v, f = vertices.numpy(), indices.numpy().reshape(-1, 3)
        self.mesh.clear_geometry()
        if len(f):
            self.mesh.from_pydata(v.tolist(), [], f.tolist())
            self.mesh.shade_smooth()
        self.mesh.update()
