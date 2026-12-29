# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os

import bpy

from . import nodes_stars, splat, volume


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Almagest"


class ALMAGEST_PT_gaia(_Panel, bpy.types.Panel):
    bl_label = "Gaia"

    def draw(self, context):
        self.layout.operator("almagest.open_gaia", icon="IMPORT")


class ALMAGEST_PT_query(_Panel, bpy.types.Panel):
    bl_label = "Archive Query"
    bl_parent_id = "ALMAGEST_PT_gaia"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        settings = context.window_manager.almagest
        for name in ("release", "g_limit", "snr_min"):
            layout.prop(settings, name)
        if settings.release == "DR4":
            layout.prop(settings, "check_known_issue")
        layout.operator("almagest.copy_adql", icon="COPYDOWN")


class ALMAGEST_PT_stars(_Panel, bpy.types.Panel):
    bl_label = "Selected Stars"

    @classmethod
    def poll(cls, context):
        return context.object and context.object.get("alm_type") == "gaia"

    def draw(self, context):
        layout, obj = self.layout, context.object
        rows = json.loads(obj["alm_report"])["rows"]
        col = layout.column(align=True)
        col.label(text=f"{rows['imported']:,} stars, {rows['excluded']:,} rows excluded")
        col.label(text=f"{obj['alm_release']}, {obj['alm_ref_epoch']}, {obj['alm_frame']}")
        col.label(text=f"1 pc = {obj['alm_units_per_parsec']:g} units")
        layout.operator("almagest.show_report", icon="TEXT")
        mod = obj.modifiers.get(nodes_stars.MODIFIER)
        if mod and mod.type == "NODES" and mod.node_group and mod.node_group.get("alm_type") == nodes_stars.GROUP:
            layout.use_property_split = True
            layout.use_property_decorate = False
            mode = nodes_stars.modifier_input(mod, "Mode")
            layout.prop(mode, "value", text="Mode")
            screen = mode.value == nodes_stars.SCREEN
            for name in ("Exposure", "Star Size" if screen else "Star Radius", "Magnitude Limit"):
                layout.prop(nodes_stars.modifier_input(mod, name), "value", text=name)
            if not screen:
                box = layout.box().column(align=True)
                box.label(text="Stars smaller than a pixel", icon="ERROR")
                box.label(text="render noisy in this mode.")
        camera = context.scene.camera
        if not camera:
            layout.label(text="No scene camera: sized as seen from the Sun", icon="INFO")
        elif camera.type == "CAMERA":
            far = obj["alm_farthest"] * max(obj.matrix_world.to_scale())
            reach = far + (camera.matrix_world.translation - obj.matrix_world.translation).length
            if camera.data.clip_end < reach:
                box = layout.box().column(align=True)
                box.label(text="The camera may cut off far stars.", icon="ERROR")
                box.label(text=f"Its clip end is {camera.data.clip_end:g}; {reach:.4g} shows all.")


class ALMAGEST_PT_cubes(_Panel, bpy.types.Panel):
    bl_label = "FITS Cubes"

    def draw(self, context):
        self.layout.operator("almagest.open_cube", icon="IMPORT")


class ALMAGEST_PT_region(_Panel, bpy.types.Panel):
    bl_label = "Regions of Space"

    def draw(self, context):
        self.layout.operator("almagest.import_region", icon="IMPORT")


class ALMAGEST_PT_nebulae(_Panel, bpy.types.Panel):
    bl_label = "Nebulae"

    def draw(self, context):
        self.layout.operator("almagest.open_elements", icon="IMPORT")
        self.layout.operator("almagest.open_points", icon="IMPORT")


class ALMAGEST_PT_cube(_Panel, bpy.types.Panel):
    bl_label = "Selected Object"

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj and (obj.type, obj.get("alm_type")) in (("VOLUME", "cube"), ("POINTCLOUD", splat.TYPE))

    def draw(self, context):
        layout, obj = self.layout, context.object
        r = json.loads(obj["alm_report"])
        col = layout.column(align=True)
        col.label(text=r["label"][0].upper() + r["label"][1:])
        if r.get("region"):
            region = r["region"]
            col.label(text=f"{region['distance']:g} pc away, {region['size']:g} pc wide")
            col.label(text=f"1 pc = {region['units_per_parsec']:g} units, {region['frame']} axes")
        if r["spectral"]:
            col.label(text=f"{r['spectral']['axis']} is not physical depth", icon="INFO")
        for e in r.get("elements", [{"name": "", "limits": r["limits"], "unit": r["unit"]}]):
            name = f"{e['name']}: " if e["name"] else ""
            col.label(text=f"{name}0 to 1 = {e['limits'][0]:g} to {e['limits'][1]:g} {e['unit'] or '(no unit)'}")
        col.label(text=f"Stretch: {r['stretch'].lower()}")
        if r["sky"]:
            col.label(text=f"{r['sky']['east_name']} increases to {r['sky']['east_towards']}")
        if "splats" in r:
            col.label(text=f"{r['splats']['cells']['splats']:,} splats, {r['splats']['light_kept']:.1%} of the light")
        layout.operator("almagest.show_report", icon="TEXT")
        layout.operator("almagest.export_splats", icon="EXPORT")
        if "splats" in r:
            self.draw_splats(context, r)
            return
        material = obj.active_material
        nodes = material.node_tree.nodes if material and material.node_tree else {}
        layout.use_property_split = True
        layout.use_property_decorate = False
        if "Strength" in nodes and nodes["Strength"].type == "MATH":
            layout.prop(nodes["Strength"].inputs[1], "default_value", text="Strength")
        elif "Strength" in nodes and nodes["Strength"].type == "VALUE":
            layout.prop(nodes["Strength"].outputs[0], "default_value", text="Strength")
        if "elements" in r and "Color Contrast" in nodes and nodes["Color Contrast"].type == "VALUE":
            layout.prop(nodes["Color Contrast"].outputs[0], "default_value", text="Color Contrast")
        for i, element in enumerate(r.get("elements", ()), 1):
            strength, emission = nodes.get(f"Strength {i}"), nodes.get(f"Emission {i}")
            if strength and emission:
                col = layout.column(align=True)
                col.prop(emission.inputs["Color"], "default_value", text=element["name"])
                col.prop(strength.inputs[1], "default_value", text="Strength")
        if "Color by Value" in nodes and nodes["Color by Value"].type == "VALTORGB":
            layout.template_color_ramp(nodes["Color by Value"], "color_ramp", expand=False)
        elif "Emission" in nodes and nodes["Emission"].type == "EMISSION":
            layout.prop(nodes["Emission"].inputs["Color"], "default_value", text="Color")
        layout.prop(obj.data, "filepath", text="VDB")
        if not os.path.isfile(bpy.path.abspath(obj.data.filepath)):
            layout.label(text="The VDB file is missing.", icon="ERROR")
        elif not obj.data.filepath.startswith("//" + volume.CACHE):
            layout.operator("almagest.collect_vdb", icon="FILE_FOLDER")

    def draw_splats(self, context, r):
        layout, settings = self.layout, context.object.almagest_splats
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(settings, "strength")
        if settings.elements:
            layout.prop(settings, "contrast")
        for element in settings.elements:
            col = layout.column(align=True)
            col.prop(element, "color", text=element.name)
            col.prop(element, "strength")
        if not settings.elements:
            self.draw_colours(layout, settings, r)
        camera = context.scene.camera
        if camera and camera.type == "CAMERA" and camera.data.type == "ORTHO":
            box = layout.box().column(align=True)
            box.label(text="Cycles can show splats black when an", icon="ERROR")
            box.label(text="orthographic camera looks exactly along an axis.")

    def draw_colours(self, layout, settings, r):
        layout.prop(settings, "color_by")
        if settings.color_by == "SINGLE":
            layout.prop(settings, "color")
        else:
            first, last = "Faint", "Bright"
            if settings.color_by == "SPECTRAL":
                spectral = r["spectral"]
                if not spectral or spectral["first"] is None:
                    layout.label(text="This cube has no spectral axis.", icon="ERROR")
                    return
                first, last = (f"{spectral[end]:.4g} {spectral['unit']}" for end in ("first", "last"))
            col = layout.column(align=True)
            col.prop(settings, "low", text=first)
            col.prop(settings, "middle", text="Middle")
            col.prop(settings, "high", text=last)


_classes = (ALMAGEST_PT_gaia, ALMAGEST_PT_query, ALMAGEST_PT_stars, ALMAGEST_PT_cubes, ALMAGEST_PT_region,
            ALMAGEST_PT_nebulae, ALMAGEST_PT_cube)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
