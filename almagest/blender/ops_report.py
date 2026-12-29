# SPDX-License-Identifier: GPL-3.0-or-later
"""Show and save the import report of the active object."""

import json
import textwrap

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ExportHelper

from ..core import cube_process, report

# How to write each kind of report.
_FORMATS = {"gaia": report, "cube": cube_process, "cube_splats": cube_process}


def _active_report(context):
    obj = context.object
    return obj.get("alm_report") if obj and obj.get("alm_type") in _FORMATS else None


class ALMAGEST_OT_show_report(bpy.types.Operator):
    bl_idname = "almagest.show_report"
    bl_label = "Import Report"
    bl_description = "Show what was imported, excluded and assumed"

    @classmethod
    def poll(cls, context):
        return _active_report(context) is not None

    def invoke(self, context, event):
        self._data = json.loads(_active_report(context))
        return context.window_manager.invoke_popup(self, width=520)

    def draw(self, context):
        """The main facts. Everything is in the saved text."""
        r, layout = self._data, self.layout
        cube = "rows" not in r

        def counts(title, items):
            if not items:
                return
            col = layout.column(align=True)
            col.label(text=title)
            for label, n in items.items():
                split = col.split(factor=0.18)
                number = split.row()
                number.alignment = "RIGHT"
                number.label(text=f"{n:,}")
                split.label(text=label)

        if cube:
            col = layout.column(align=True)
            col.label(text=f"{r['file']}: {r['label']}", icon="TEXT")
            for label, value in cube_process.facts(r)[0 if "facts" in r else 3:]:
                split = col.split(factor=0.3)
                split.label(text=label)
                split.label(text=value)
            for title, items in cube_process.count_sections(r):
                counts(title, items)
            col = layout.column(align=True)
            for note in r["notes"]:
                for i, line in enumerate(textwrap.wrap(note, 85)):
                    col.label(text=line, icon="INFO" if i == 0 else "BLANK1")
        else:
            layout.label(text=f"{r['file']}: {r['release']}, {r['frame']}", icon="TEXT")
            counts("Rows", r["rows"])
            for key, title, _note in report.SECTIONS:
                counts(title, r[key])
        for warning in r["warnings"]:
            layout.label(text=warning, icon="ERROR")
        if not cube:
            layout.label(text="Luminosity is relative, G band, not bolometric.")
        layout.operator("almagest.save_report", icon="FILE_TICK")

    def execute(self, context):
        return {"FINISHED"}


class ALMAGEST_OT_save_report(bpy.types.Operator, ExportHelper):
    bl_idname = "almagest.save_report"
    bl_label = "Save Report"
    bl_description = "Save the import report as text, or as JSON if the name ends in .json"

    filename_ext = ".txt"
    check_extension = None
    filter_glob: StringProperty(default="*.txt;*.json", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _active_report(context) is not None

    def execute(self, context):
        data = json.loads(_active_report(context))
        path, form = bpy.path.abspath(self.filepath), _FORMATS[context.object["alm_type"]]
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(form.to_json(data) if path.lower().endswith(".json") else form.to_text(data))
        except OSError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Report saved: {path}")
        return {"FINISHED"}


_classes = (ALMAGEST_OT_show_report, ALMAGEST_OT_save_report)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
