"""Blender meshes from the same shapes and hole axes used by the grid."""

import math

import bmesh
import bpy

from forgecad import config


def clear_objects():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _mesh(entry, rings):
    """Revolve diameter and axial-position pairs, capping single-wall cylinders."""
    n = entry.part.raw["segments"] if entry.part.shape == "tube" else 4
    z = entry.dz / 2000
    if rings:
        xy = [(math.cos(math.tau * i / n), math.sin(math.tau * i / n)) for i in range(n)]
        verts = [(x*d/2000, y*d/2000, k*z) for d, k in rings for x, y in xy]
    else:
        verts = [(x*entry.dx/2000, y*entry.dy/2000, k*z) for k in (-1, 1)
                 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = []
    capped = len(verts) == 2*n
    for a in range(0, n if capped else len(verts), n):
        b = (a + n) % len(verts)
        for i in range(n):
            j = (i + 1) % n
            faces.append((a+i, a+j, b+j, b+i))
    if capped:
        faces.extend([list(reversed(range(n))), list(range(n, 2*n))])
    mesh = bpy.data.meshes.new(entry.name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(entry.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _material(entry, color):
    material = bpy.data.materials.new(entry.name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes["Principled BSDF"]
    raw = entry.part.material.raw
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = raw.get("roughness", 0.8)
    bsdf.inputs["Metallic"].default_value = raw.get("metallic", 0.0)
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "celsius"
    attr.attribute_type = "GEOMETRY"
    add = nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    add.inputs[1].default_value = 273.15
    body = nodes.new("ShaderNodeBlackbody")
    span = nodes.new("ShaderNodeMapRange")
    span.inputs["From Min"].default_value = 150.0
    span.inputs["From Max"].default_value = 1200.0
    span.inputs["To Min"].default_value = 0.0
    span.inputs["To Max"].default_value = 8.0 * (raw.get("emissivity") or 0.0)
    emit = nodes.new("ShaderNodeEmission")
    mix = nodes.new("ShaderNodeAddShader")
    out = nodes["Material Output"]
    links.new(attr.outputs["Fac"], add.inputs[0])
    links.new(add.outputs["Value"], body.inputs["Temperature"])
    links.new(body.outputs["Color"], emit.inputs["Color"])
    links.new(attr.outputs["Fac"], span.inputs["Value"])
    links.new(span.outputs["Result"], emit.inputs["Strength"])
    links.new(bsdf.outputs["BSDF"], mix.inputs[0])
    links.new(emit.outputs["Emission"], mix.inputs[1])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return material


def build_scene(build):
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    for entry in build.boxes:
        rings = ()
        if entry.part.shape == "tube":
            d, b = entry.dx, entry.part.raw["inner_mm"]
            rings = ((d, -1), (d, 1), (b, 1), (b, -1))
        obj = _mesh(entry, rings)
        if entry.part.shape == "porous":
            mesh = bmesh.new()
            mesh.from_mesh(obj.data)
            bmesh.ops.subdivide_edges(mesh, edges=list(mesh.edges), cuts=config.BED_SURFACE_CUTS, use_grid_fill=True)
            mesh.to_mesh(obj.data)
            mesh.free()
        obj.location = tuple(c / 1000 for c in entry.centre)
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = entry.rotation
        group = build.groups.get(entry.group)
        color = (entry.color or (group.color if group else config.DEFAULT_COLOR)).lstrip("#")
        obj.color = (*(int(color[i:i+2], 16) / 255 for i in (0, 2, 4)), 1.0)
        attr = obj.data.color_attributes.new("surface", type="FLOAT_COLOR", domain="POINT")
        obj.data.color_attributes.active_color = attr
        attr.data.foreach_set("color", list(obj.color) * len(attr.data))
        hot = obj.data.attributes.new("celsius", "FLOAT", "POINT")
        hot.data.foreach_set("value", [config.AMBIENT_C] * len(hot.data))
        obj.data.materials.append(_material(entry, obj.color))
    for entry in build.boxes:
        for pipe, diameter in entry.holes:
            cutter = _mesh(pipe, ((diameter, -1), (diameter, 1)))
            cutter.parent = bpy.data.objects[pipe.name]
            cutter.hide_render = True
            cutter.hide_set(True)
            mod = bpy.data.objects[entry.name].modifiers.new("Opening", "BOOLEAN")
            mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", cutter
