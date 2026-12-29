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


def make_material(name, created):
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
    strength.inputs[1].default_value = 1.0
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.name = "Emission"
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(value.outputs["Fac"], strength.inputs[0])
    tree.links.new(strength.outputs[0], emission.inputs["Strength"])
    tree.links.new(emission.outputs[0], output.inputs["Volume"])
    for i, node in enumerate((value, strength, emission, output)):
        node.location = (i * 200, 0)
    return mat


def create(context, cube, path, name):
    """Build the object, material and report, or nothing at all."""
    r = cube.report
    created = []
    try:
        volume = bpy.data.volumes.new(name)
        created.append((bpy.data.volumes, volume))
        volume.filepath = link_path(path)
        if not volume.grids.load() or vdb.GRID not in volume.grids:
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
        volume.materials.append(make_material(f"Almagest {name}", created))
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
