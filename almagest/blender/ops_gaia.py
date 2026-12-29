# SPDX-License-Identifier: GPL-3.0-or-later
"""Gaia import and query operators."""

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core import AlmagestError, adql, catalog_io, columns, pipeline
from . import pointcloud
from .jobs import JobOperator

_names = []         # columns of the file shown in the dialog, for the search boxes


def _search(_self, _context, text):
    return [n for n in _names if text.lower() in n.lower()]


def _remap(self, _context):
    """The user chose a release: fill in its column names again."""
    release = self.release if self.release != "AUTO" else self.detected
    mapping = columns.build_mapping(_names, release)
    for role in columns.ROLES:
        setattr(self, "col_" + role, mapping.get(role, ""))


class ALMAGEST_OT_open_gaia(bpy.types.Operator, ImportHelper):
    bl_idname = "almagest.open_gaia"
    bl_label = "Import Gaia Catalogue"
    bl_description = "Import a Gaia CSV, ECSV, VOTable or FITS table as stars"

    filter_glob: StringProperty(default="*.csv;*.gz;*.ecsv;*.vot;*.xml;*.votable;*.fits;*.fit", options={"HIDDEN"})

    def execute(self, context):
        bpy.ops.almagest.import_gaia("INVOKE_DEFAULT", filepath=self.filepath)
        return {"FINISHED"}


class ALMAGEST_OT_import_gaia(JobOperator, bpy.types.Operator):
    bl_idname = "almagest.import_gaia"
    bl_label = "Import Gaia Catalogue"
    bl_description = "Import a Gaia catalogue as a point cloud with real 3D positions"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(name="File", subtype="FILE_PATH", options={"SKIP_SAVE"})
    release: EnumProperty(name="Release", update=_remap, options={"SKIP_SAVE"}, items=[
        ("AUTO", "Detect", "Use the release recognised from the column names or the epoch"),
        ("DR3", "Gaia DR3", ""), ("DR4", "Gaia DR4", ""), ("UNKNOWN", "Other", "Map the columns by hand")])
    snr_min: FloatProperty(name="Parallax S/N Limit", default=10.0, min=0.0, soft_max=100.0,
                           description="Exclude stars whose corrected parallax / error is lower. 0 turns this off")
    parallax_constant: FloatProperty(
        name="Parallax Constant (mas)", default=0.0, soft_min=-0.1, soft_max=0.1, precision=4,
        description="Subtracted from every parallax. Only used when the file has no bias column")
    distance_fallback: BoolProperty(
        name="Use Catalogue Distance if Parallax Fails", default=False,
        description="Use distance_gspphot for stars that would otherwise be excluded. They are flagged")
    extinction_correction: BoolProperty(name="Correct for Extinction", default=True,
                                        description="Remove the dimming by interstellar dust (A_G)")
    frame: EnumProperty(name="Frame", items=[("ICRS", "ICRS", "Equatorial: +X to RA 0, +Z to the north celestial pole"),
                                             ("GALACTIC", "Galactic", "+X to the Galactic centre, +Z to the north Galactic pole")])
    units_per_parsec: FloatProperty(name="Units per Parsec", default=1.0, min=1e-9, soft_min=0.001, soft_max=1000,
                                    precision=4, description="Blender units per parsec")
    detected: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    detected_why: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    show_columns: BoolProperty(name="Columns", default=True, options={"HIDDEN"})
    use_columns: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    __annotations__.update({"col_" + role: StringProperty(name=label, search=_search, options={"SKIP_SAVE"})
                            for role, (label, _unit) in columns.ROLES.items()})

    # ------------------------------------------------------------- dialog
    def invoke(self, context, event):
        try:
            info = catalog_io.inspect(bpy.path.abspath(self.filepath))
        except (AlmagestError, OSError, ValueError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        _names[:] = info.names
        self.detected, self.detected_why = columns.detect_release(info.names, info.ref_epoch)
        self.release = "AUTO"
        _remap(self, context)
        self.use_columns = True
        self.interactive = True
        return context.window_manager.invoke_props_dialog(self, width=480, confirm_text="Import")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.label(text=os.path.basename(self.filepath), icon="FILE")
        found = "not recognised" if self.detected == columns.UNKNOWN else "Gaia " + self.detected
        layout.label(text=f"Detected: {found} ({self.detected_why})",
                     icon="QUESTION" if self.detected == columns.UNKNOWN else "CHECKMARK")
        layout.prop(self, "release")
        col = layout.column(align=True)
        for name in ("snr_min", "parallax_constant", "distance_fallback", "extinction_correction"):
            row = col.row()
            row.active = name != "parallax_constant" or not self.col_parallax_bias
            row.prop(self, name)
        col = layout.column(align=True)
        col.prop(self, "frame")
        col.prop(self, "units_per_parsec")
        # Not layout.panel(): Blender 5.2.6 crashes on it in a dialog opened
        # without an active region, as can happen after the file browser.
        row = layout.row()
        row.use_property_split = False
        row.alignment = "LEFT"
        row.prop(self, "show_columns", icon="DOWNARROW_HLT" if self.show_columns else "RIGHTARROW", emboss=False)
        if self.show_columns:
            col = layout.column(align=True)
            for role in columns.ROLES:
                needed = role in ("ra", "dec") or (role == "parallax" and not self.col_distance)
                row = col.row()
                row.alert = needed and not getattr(self, "col_" + role)
                row.prop(self, "col_" + role)

    # ------------------------------------------------------------- import
    def _options(self):
        release = self.release if self.release != "AUTO" else None
        return pipeline.Options(
            release=release,
            overrides={r: getattr(self, "col_" + r) for r in columns.ROLES
                       if self.use_columns or getattr(self, "col_" + r)},
            snr_min=self.snr_min, parallax_constant=self.parallax_constant,
            distance_fallback=self.distance_fallback, extinction_correction=self.extinction_correction,
            frame=self.frame, units_per_parsec=self.units_per_parsec)

    def execute(self, context):
        path, options = bpy.path.abspath(self.filepath), self._options()

        def work(progress, cancelled):
            return pipeline.import_catalogue(path, options, progress, cancelled)

        return self.run_job(context, work)

    def build(self, context, stars):
        name = os.path.basename(self.filepath)
        for ending in (".gz", ".csv", ".ecsv", ".vot", ".xml", ".votable", ".fits", ".fit"):
            name = name[:-len(ending)] if name.lower().endswith(ending) else name
        try:
            pointcloud.create(context, stars, name or "Gaia")
        except AlmagestError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        rows = stars.report["rows"]
        self.report({"WARNING"} if stars.report["warnings"] else {"INFO"},
                    f"Imported {rows['imported']:,} of {rows['read']:,} rows; {rows['excluded']:,} excluded")
        return {"FINISHED"}


class ALMAGEST_OT_copy_adql(bpy.types.Operator):
    bl_idname = "almagest.copy_adql"
    bl_label = "Copy ADQL"
    bl_description = "Copy a Gaia archive query with the columns Almagest uses. Nothing is sent"

    def execute(self, context):
        s = context.window_manager.almagest
        context.window_manager.clipboard = adql.build_query(s.release, s.g_limit, s.snr_min, s.check_known_issue)
        self.report({"INFO"}, "Query copied. Paste it in the ADQL form of the Gaia archive")
        return {"FINISHED"}


class ALMAGEST_PG_query(bpy.types.PropertyGroup):
    release: EnumProperty(name="Release", items=[("DR4", "Gaia DR4", ""), ("DR3", "Gaia DR3", "")])
    g_limit: FloatProperty(name="G Magnitude Limit", default=8.0, soft_min=3, soft_max=21,
                           description="Only stars at least this bright")
    snr_min: FloatProperty(name="Parallax S/N Limit", default=10.0, min=0, soft_max=100,
                           description="Uses the uncorrected parallax, so it can differ slightly from the import limit")
    check_known_issue: BoolProperty(
        name="Mark Wrong Temperatures", default=False,
        description="DR4: join a second table to mark the 71,213 sources that ESA lists with wrong temperature and "
                    "extinction. The query is slower")


def _menu(self, _context):
    self.layout.operator(ALMAGEST_OT_open_gaia.bl_idname, text="Gaia Catalogue (Almagest)")


_classes = (ALMAGEST_OT_open_gaia, ALMAGEST_OT_import_gaia, ALMAGEST_OT_copy_adql, ALMAGEST_PG_query)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.almagest = bpy.props.PointerProperty(type=ALMAGEST_PG_query)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    del bpy.types.WindowManager.almagest
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
