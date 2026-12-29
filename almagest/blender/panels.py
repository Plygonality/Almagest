# SPDX-License-Identifier: GPL-3.0-or-later
import json

import bpy

from . import nodes_stars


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


_classes = (ALMAGEST_PT_gaia, ALMAGEST_PT_query, ALMAGEST_PT_stars)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
