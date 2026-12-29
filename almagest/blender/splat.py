# SPDX-License-Identifier: GPL-3.0-or-later
"""Gaussian splat objects and the PLY export. Splat objects need Blender 5.3."""

import json
import os

import bpy
import numpy as np
from bpy.props import (CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty,
                       StringProperty)
from bpy_extras.io_utils import ExportHelper

from ..core import AlmagestError, cube_process, splats
from . import vdb

TYPE = "cube_splats"
WHITE, BLUE, RED = (1.0, 1.0, 1.0), (0.05, 0.25, 1.0), (1.0, 0.08, 0.03)


def supported():
    """Blender 5.2 has no splats."""
    return "type" in bpy.types.PointCloud.bl_rna.properties


def _engine(scene):
    """Only Cycles needs the correction for faint splats."""
    return "CYCLES" if scene.render.engine == "CYCLES" else "OTHER"


@bpy.app.handlers.persistent
def follow_engine(scene, *_):
    """Fit the splats of a scene to its render engine."""
    for obj in scene.objects:
        if obj.get("alm_type") == TYPE and obj["alm_engine"] != _engine(scene) and obj.is_editable:
            obj["alm_engine"] = _engine(scene)
            _refresh(obj)


def _engine_changed():
    follow_engine(bpy.context.scene)


_OWNER = object()


@bpy.app.handlers.persistent
def _subscribe(*_):
    """Loading a file ends the subscription, so this also runs after every load."""
    bpy.msgbus.clear_by_owner(_OWNER)
    bpy.msgbus.subscribe_rna(key=(bpy.types.RenderSettings, "engine"), owner=_OWNER, args=(), notify=_engine_changed)


def _write(cloud, name, kind, field, values):
    layer = cloud.attributes.get(name) or cloud.attributes.new(name, kind, "POINT")
    layer.data.foreach_set(field, np.ascontiguousarray(values, dtype=np.float32).ravel())


def _read(cloud, name, field, width=1):
    out = np.empty(len(cloud.points) * width, np.float32)
    cloud.attributes[name].data.foreach_get(field, out)
    return out.reshape(-1, width) if width > 1 else out


def _channel_names(r):
    return [f"alm_value_{i + 1}" for i in range(len(r["elements"]))]


def _along(positions, r):
    """0 to 1 from the first to the last channel."""
    if not r["spectral"]:
        return np.zeros(len(positions))
    axis = "XYZ".index(r["spectral"]["axis"])
    return np.clip(positions[:, axis] / (r["pixel_size"][axis] * r["source_shape"][axis]) + 0.5, 0, 1)


def look(cloud, r, depth_factor, settings):
    """``(opacity, linear colour)`` of every splat."""
    if "elements" in r:
        light, rgb = splats.mix([_read(cloud, name, "value") for name in _channel_names(r)],
                                [e.strength for e in settings.elements], [e.color for e in settings.elements], settings.contrast)
        return splats.alpha(light, depth_factor, settings.strength), rgb
    positions, values = _read(cloud, "position", "vector", 3), _read(cloud, "alm_value", "value")
    rgb = splats.colours(settings.color_by, values, _along(positions, r),
                         settings.color, settings.low, settings.middle, settings.high)
    return splats.alpha(values, depth_factor, settings.strength), rgb


def _refresh(obj):
    cloud = obj.data
    opacity, rgb = look(cloud, json.loads(obj["alm_report"]), obj["alm_depth_factor"], obj.almagest_splats)
    base = np.empty((len(opacity), 4), np.float32)
    base[:, :3] = splats.base_colour(rgb)
    cutoff = splats.BLENDER_CUTOFF if obj["alm_engine"] == "CYCLES" else 0
    base[:, 3] = np.minimum(opacity + cutoff, splats.MAX_ALPHA)
    _write(cloud, "radiance:base", "FLOAT4", "vector", base)
    cloud.update_tag()


def _changed(self, _context):
    obj = self.id_data
    if obj.get("alm_type") == TYPE and "alm_value" in obj.data.attributes:
        _refresh(obj)


class AlmagestElement(bpy.types.PropertyGroup):
    """One of the values that add up to an object with several colours."""
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=10.0, update=_changed)
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1, default=WHITE, update=_changed)


class AlmagestSplats(bpy.types.PropertyGroup):
    elements: CollectionProperty(type=AlmagestElement)
    contrast: FloatProperty(name="Color Contrast", default=1.0, min=1.0, soft_max=6.0, update=_changed,
                            description="1 mixes the colours by the light of each element. Higher values favour the "
                                        "strongest element. The brightness stays the same")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=10.0, update=_changed,
                            description="Light per Blender unit, as in the material of a volume")
    color_by: EnumProperty(name="Color By", default=splats.SINGLE, update=_changed, items=[
        (splats.SINGLE, "Single Color", "Every splat has the same colour"),
        (splats.VALUE, "Value", "From the faintest to the brightest voxels"),
        (splats.SPECTRAL, "Velocity", "Along the spectral axis, from the first to the last channel")])
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1, default=WHITE, update=_changed)
    low: FloatVectorProperty(name="Low", subtype="COLOR", size=3, min=0, max=1, default=BLUE, update=_changed)
    middle: FloatVectorProperty(name="Middle", subtype="COLOR", size=3, min=0, max=1, default=WHITE, update=_changed)
    high: FloatVectorProperty(name="High", subtype="COLOR", size=3, min=0, max=1, default=RED, update=_changed)


def create(context, cube, result, name):
    """Build the splat object and its report, or nothing at all."""
    r, n = cube.report, len(result.values)
    created = []
    try:
        cloud = bpy.data.pointclouds.new(name)
        created.append((bpy.data.pointclouds, cloud))
        cloud.resize(n)
        cloud.type = "GAUSSIAN_SPLAT"
        _write(cloud, "position", "FLOAT_VECTOR", "vector", splats.spread(result.positions, result.cell)
               if result.regular else result.positions)
        _write(cloud, "scale", "FLOAT_VECTOR", "vector", np.full((n, 3), result.sigma))
        _write(cloud, "rotation", "QUATERNION", "value", np.tile((1.0, 0.0, 0.0, 0.0), (n, 1)))
        _write(cloud, "alm_value", "FLOAT", "value", result.values)
        if "elements" in r:
            for channel, values in zip(_channel_names(r), result.channels):
                _write(cloud, channel, "FLOAT", "value", values)
        obj = bpy.data.objects.new(name, cloud)
        created.append((bpy.data.objects, obj))
        obj["alm_label"], obj["alm_unit"], obj["alm_stretch"] = r["label"], r["unit"], r["stretch"]
        obj["alm_low"], obj["alm_high"] = r["limits"]
        obj["alm_sigma"], obj["alm_depth_factor"] = result.sigma, result.depth_factor
        obj["alm_report"] = cube_process.to_json(r)
        obj["alm_engine"] = _engine(context.scene)
        if splats.red_end_is_first(r["spectral"]):
            obj.almagest_splats.low, obj.almagest_splats.high = RED, BLUE
        obj.almagest_splats.strength = r.get("strength", 1.0)
        if "palette" in r:
            settings = obj.almagest_splats
            settings.low, settings.middle, settings.high = r["palette"]
            settings.color_by = splats.VALUE
        for element in r.get("elements", ()):
            item = obj.almagest_splats.elements.add()
            item.name = element["name"]
            item.strength, item.color = element["strength"], element["colour"]
        obj["alm_type"] = TYPE          # from here on, a changed setting updates the splats
        _refresh(obj)
        text = bpy.data.texts.new(f"Almagest Report {name}")
        created.append((bpy.data.texts, text))
        text.write(cube_process.to_text(r))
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


def _plain_look(made, nodes):
    """Opacity and colour from the material of a volume."""
    strength = nodes["Strength"].inputs[1].default_value if "Strength" in nodes else 1.0
    rgb = np.array(nodes["Emission"].inputs["Color"].default_value if "Emission" in nodes else WHITE)[:3]
    if "Color by Value" in nodes:
        ramp = nodes["Color by Value"].color_ramp
        table = np.array([ramp.evaluate(i / 255)[:3] for i in range(256)])
        rgb = np.stack([np.interp(made.values, np.linspace(0, 1, 256), c) for c in table.T], 1)
    return splats.alpha(made.values, made.depth_factor, strength), rgb


def _element_look(made, nodes, r):
    strengths, colours = [], []
    for i, element in enumerate(r["elements"], 1):
        strength, emission = nodes.get(f"Strength {i}"), nodes.get(f"Emission {i}")
        strengths.append(strength.inputs[1].default_value if strength else element["strength"])
        colours.append(emission.inputs["Color"].default_value[:3] if emission else element["colour"])
    contrast = nodes["Color Contrast"].outputs[0].default_value if "Color Contrast" in nodes else 1.0
    light, rgb = splats.mix(made.channels, strengths, colours, contrast)
    master = nodes["Strength"].outputs[0].default_value if "Strength" in nodes else r.get("strength", 1.0)
    return splats.alpha(light, made.depth_factor, master), rgb


class ALMAGEST_OT_export_splats(bpy.types.Operator, ExportHelper):
    bl_idname = "almagest.export_splats"
    bl_label = "Export Splats (.ply)"
    bl_description = "Save the selected cube as Gaussian splats, for other programs and web viewers"

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})
    splat_budget: FloatProperty(name="Splat Budget (millions)", default=splats.DEFAULT_BUDGET / 1e6, min=0.001,
                                soft_max=5, precision=2, description="For a volume: the most splats it may become")

    @classmethod
    def poll(cls, context):
        return context.object and context.object.get("alm_type") in ("cube", TYPE)

    def execute(self, context):
        obj, path = context.object, bpy.path.abspath(self.filepath)
        r = json.loads(obj["alm_report"])
        try:
            if obj["alm_type"] == TYPE:
                positions = _read(obj.data, "position", "vector", 3)
                sigma, kept = obj["alm_sigma"], r["splats"]["light_kept"]
                opacity, rgb = look(obj.data, r, obj["alm_depth_factor"], obj.almagest_splats)
            else:
                made = splats.from_values(*vdb.read(bpy.path.abspath(obj.data.filepath)),
                                          max(1, int(self.splat_budget * 1e6)))
                positions = splats.spread(made.positions, made.cell)
                sigma, kept = made.sigma, made.report["light_kept"]
                material = obj.active_material
                nodes = material.node_tree.nodes if material and material.node_tree else {}
                if "elements" in r:
                    opacity, rgb = _element_look(made, nodes, r)
                else:
                    opacity, rgb = _plain_look(made, nodes)
            comments = ["Made with Almagest from " + r["file"], r["label"], f"Light kept: {kept:.1%}"]
            if r["spectral"]:
                comments.append(f"{r['spectral']['axis']} is spectral, not physical depth")
            if "location" in r:
                comments.append("Centred on the object. Its place in the scene, in Blender units: "
                                + " ".join(f"{v:g}" for v in r["location"]))
            part = path + ".part"
            try:
                splats.write_ply(part, positions, opacity, sigma, rgb, comments)
                os.replace(part, path)
            finally:
                if os.path.exists(part):
                    os.remove(part)
        except (AlmagestError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {len(positions):,} splats with {kept:.1%} of the light: {path}")
        return {"FINISHED"}


_classes = (AlmagestElement, AlmagestSplats, ALMAGEST_OT_export_splats)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.almagest_splats = PointerProperty(type=AlmagestSplats)
    bpy.app.handlers.render_init.append(follow_engine)
    bpy.app.handlers.load_post.append(_subscribe)
    _subscribe()


def unregister():
    bpy.msgbus.clear_by_owner(_OWNER)
    bpy.app.handlers.load_post.remove(_subscribe)
    bpy.app.handlers.render_init.remove(follow_engine)
    del bpy.types.Object.almagest_splats
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
