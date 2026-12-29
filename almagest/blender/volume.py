# SPDX-License-Identifier: GPL-3.0-or-later
"""Create the volume object of a cube. Main thread only."""

import os

import bpy

from ..core import AlmagestError, cube_process
from . import vdb

CACHE = "almagest_cache"
PACKAGE = __package__.rpartition(".")[0]


def default_folder():
    """Beside a saved .blend file, otherwise the folder from the preferences."""
    if bpy.data.is_saved:
        return "//" + CACHE
    addon = bpy.context.preferences.addons.get(PACKAGE)
    chosen = addon.preferences.cache_folder if addon and addon.preferences else ""
    return chosen or os.path.join(os.path.expanduser("~"), CACHE)


def link_path(path):
    """Relative inside the project folder, so the project can be moved."""
    if bpy.data.is_saved:
        folder = os.path.dirname(os.path.abspath(bpy.data.filepath))
        try:
            if os.path.commonpath([folder, os.path.abspath(path)]) == folder:
                return bpy.path.relpath(path)
        except ValueError:      # another drive
            pass
    return path


def make_material(name, created, strength_value=1.0, palette=None):
    """Pure emission proportional to the stored value: light adds up along the view."""
    mat = bpy.data.materials.new(name)
    created.append((bpy.data.materials, mat))
    tree = mat.node_tree
    tree.nodes.clear()
    value = tree.nodes.new("ShaderNodeAttribute")
    value.attribute_name = vdb.GRID
    strength = tree.nodes.new("ShaderNodeMath")
    strength.name = strength.label = "Strength"
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = strength_value
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.name = "Emission"
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(value.outputs["Fac"], strength.inputs[0])
    tree.links.new(strength.outputs[0], emission.inputs["Strength"])
    tree.links.new(emission.outputs[0], output.inputs["Volume"])
    for i, node in enumerate((value, strength, emission, output)):
        node.location = (i * 200, 0)
    if palette:
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.name = ramp.label = "Color by Value"
        ramp.location = (100, -250)
        stops = ramp.color_ramp.elements
        stops.new(0.5)
        for stop, colour in zip(stops, palette):
            stop.color = (*colour, 1)
        tree.links.new(value.outputs["Fac"], ramp.inputs["Fac"])
        tree.links.new(ramp.outputs["Color"], emission.inputs["Color"])
    return mat


def make_element_material(name, created, elements, strength_value=1.0):
    """The light of every element in its own colour, added up. The same formula as splats.mix."""
    mat = bpy.data.materials.new(name)
    created.append((bpy.data.materials, mat))
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    def value(label, number, y):
        node = nodes.new("ShaderNodeValue")
        node.name = node.label = label
        node.outputs[0].default_value = number
        node.location = (-200, y)
        return node.outputs[0]

    def math(operation, a, b, x, y):
        node = nodes.new("ShaderNodeMath")
        node.operation, node.location = operation, (x, y)
        links.new(a, node.inputs[0])
        if isinstance(b, float):
            node.inputs[1].default_value = b
        else:
            links.new(b, node.inputs[1])
        return node

    def total(sockets, x, y):
        out = sockets[0]
        for socket in sockets[1:]:
            out = math("ADD", out, socket, x, y).outputs[0]
        return out

    master, contrast = value("Strength", strength_value, 400), value("Color Contrast", 1.0, 250)
    light = []
    for i, (element, grid) in enumerate(zip(elements, vdb.grid_names(len(elements)))):
        attribute = nodes.new("ShaderNodeAttribute")
        attribute.attribute_name, attribute.location = grid, (0, -i * 250)
        own = math("MULTIPLY", attribute.outputs["Fac"], float(element["strength"]), 200, -i * 250)
        own.name, own.label = f"Strength {i + 1}", f"{element['name']} Strength"
        light.append(own.outputs[0])
    all_light = total(light, 400, 400)
    shares = [math("DIVIDE", one, all_light, 600, -i * 250).outputs[0] for i, one in enumerate(light)]
    weights = [math("POWER", one, contrast, 800, -i * 250).outputs[0] for i, one in enumerate(shares)]
    all_weights = total(weights, 1000, 250)
    bright = math("MULTIPLY", all_light, master, 600, 400).outputs[0]
    scale = math("DIVIDE", bright, all_weights, 1200, 400).outputs[0]
    shader = None
    for i, (element, weight) in enumerate(zip(elements, weights)):
        emission = nodes.new("ShaderNodeEmission")
        emission.name, emission.label, emission.location = f"Emission {i + 1}", element["name"], (1600, -i * 250)
        emission.inputs["Color"].default_value = (*element["colour"], 1)
        links.new(math("MULTIPLY", weight, scale, 1400, -i * 250).outputs[0], emission.inputs["Strength"])
        if shader is None:
            shader = emission.outputs[0]
        else:
            add = nodes.new("ShaderNodeAddShader")
            add.location = (1800, -i * 250)
            links.new(shader, add.inputs[0])
            links.new(emission.outputs[0], add.inputs[1])
            shader = add.outputs[0]
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (2000, 0)
    links.new(shader, output.inputs["Volume"])
    return mat


def create(context, cube, path, name):
    """Build the object, material and report, or nothing at all."""
    r = cube.report
    created = []
    try:
        volume = bpy.data.volumes.new(name)
        created.append((bpy.data.volumes, volume))
        volume.filepath = link_path(path)
        grids = vdb.grid_names(len(r["elements"])) if "elements" in r else [vdb.GRID]
        if not volume.grids.load() or any(g not in volume.grids for g in grids):
            raise AlmagestError(f"Blender cannot read the VDB file {path}: "
                                f"{volume.grids.error_message or 'the grid is missing'}")
        obj = bpy.data.objects.new(name, volume)
        created.append((bpy.data.objects, obj))
        obj["alm_type"] = "cube"
        obj["alm_label"] = r["label"]
        obj["alm_unit"] = r["unit"]
        obj["alm_stretch"] = r["stretch"]
        obj["alm_low"], obj["alm_high"] = r["limits"]
        obj["alm_report"] = cube_process.to_json(r)
        text = bpy.data.texts.new(f"Almagest Report {name}")
        created.append((bpy.data.texts, text))
        text.write(cube_process.to_text(r))
        title, strength = f"Almagest {name}", r.get("strength", 1.0)
        volume.materials.append(make_element_material(title, created, r["elements"], strength) if "elements" in r
                                else make_material(title, created, strength, r.get("palette")))
        obj.location = r.get("location", (0, 0, 0))
        context.collection.objects.link(obj)
    except BaseException:
        for collection, block in reversed(created):
            collection.remove(block)
        raise
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj
