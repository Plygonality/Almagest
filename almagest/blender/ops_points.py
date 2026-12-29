# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a table of measured 3D points as splats or as a volume."""

import os

import bpy
from bpy.props import CollectionProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core import AlmagestError, points
from . import volume
from .importing import OutputSettings, splat_budget, start
from .jobs import JobOperator
from .ops_cube import _stem

_table = {"key": None, "table": None, "error": ""}       # of the files shown in the dialog


def _inspect(paths):
    key = tuple(paths)
    if _table["key"] != key:
        _table.update(key=key, table=None, error="")
        try:
            _table["table"] = points.inspect([bpy.path.abspath(p) for p in paths])
        except (AlmagestError, OSError, ValueError) as e:
            _table["error"] = str(e)
    return _table["table"]


def _search(self, _context, text):
    table = _inspect(self.files.split("\n"))
    return [n for n in table.names if text.lower() in n.lower()] if table else []


def _column(name, description=""):
    return StringProperty(name=name, search=_search, options={"SKIP_SAVE"}, description=description)


class ALMAGEST_OT_open_points(bpy.types.Operator, ImportHelper):
    bl_idname = "almagest.open_points"
    bl_label = "Import 3D Points"
    bl_description = ("Import a table with 3D positions and measured values. Select several files together when each "
                      "holds another value of the same points")

    filter_glob: StringProperty(default="*.csv;*.ecsv;*.vot;*.xml;*.fits;*.fit;*.fts;*.gz", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] or [self.filepath]
        bpy.ops.almagest.import_points("INVOKE_DEFAULT", files="\n".join(paths))
        return {"FINISHED"}


class ALMAGEST_OT_import_points(OutputSettings, JobOperator, bpy.types.Operator):
    bl_idname = "almagest.import_points"
    bl_label = "Import 3D Points"
    bl_description = "Import a table with 3D positions and one to three measured values"
    bl_options = {"UNDO"}

    message: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    files: StringProperty(name="Files", options={"HIDDEN", "SKIP_SAVE"}, description="One path per line")
    mode: EnumProperty(name="Positions", options={"SKIP_SAVE"}, items=[
        ("XYZ", "X, Y, Z", "Three lengths in one unit"),
        ("SKY", "Sky and Distance", "Right ascension, declination and distance (ICRS)")])
    x: _column("X")
    y: _column("Y")
    z: _column("Z")
    meaning: EnumProperty(name="Values Are", options={"SKIP_SAVE"}, items=[
        ("BRIGHTNESS", "Brightness", "Every column is the brightness of one element"),
        ("RATIOS", "Total and Ratios", "Value 1 is the total of all elements. Values 2 and 3 are the ratio of "
                                       "element 2 and 3 to element 1")])
    value_1: _column("Value 1")
    value_2: _column("Value 2", "Optional")
    value_3: _column("Value 3", "Optional")
    name_1: StringProperty(name="Name 1", options={"SKIP_SAVE"}, description="Such as Hydrogen")
    name_2: StringProperty(name="Name 2", options={"SKIP_SAVE"})
    name_3: StringProperty(name="Name 3", options={"SKIP_SAVE"})
    size: FloatProperty(name="Size", default=2.0, min=1e-6, soft_max=100,
                        description="Blender units along the longest axis")
    units_per_parsec: FloatProperty(name="Units per Parsec", default=1.0, min=1e-9, soft_min=0.001, soft_max=1000,
                                    precision=4, description="Blender units per parsec, the same as for your stars")
    frame: EnumProperty(name="Frame", items=[("ICRS", "ICRS", "Equatorial axes, the default of the star import"),
                                             ("GALACTIC", "Galactic", "Galactic axes")])
    point_size: FloatProperty(name="Point Size", default=1.0, min=0.01, soft_max=10, options={"SKIP_SAVE"},
                              description="1 is the usual distance between two points. The table does not hold a size")
    voxel_budget: FloatProperty(name="Voxel Budget (millions)", default=points.DEFAULT_BUDGET / 1e6, min=0.001,
                                soft_max=200, precision=1, description="The most voxels, for each value")
    high_percentile: FloatProperty(name="High Percentile", default=points.Options.high_percentile, min=0, max=100,
                                   precision=2, description="Values above this percentile are stored as 1")

    # ------------------------------------------------------------- dialog
    def invoke(self, context, event):
        _table["key"] = None                            # the file may have changed
        table = _inspect(self.files.split("\n"))
        if not table:
            self.report({"ERROR"}, _table["error"])
            return {"CANCELLED"}
        if not (self.x or self.y or self.z):
            self.mode, self.x, self.y, self.z = points.guess(table)
            stars = next((o for o in context.scene.objects if o.get("alm_type") == "gaia"), None)
            if stars:
                self.units_per_parsec, self.frame = stars["alm_units_per_parsec"], stars["alm_frame"]
        self.folder = self.folder or volume.default_folder()
        self.interactive = True
        return context.window_manager.invoke_props_dialog(self, width=480, confirm_text="Import")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        if self.message:
            for i in range(0, len(self.message), 75):
                layout.label(text=self.message[i:i + 75], icon="ERROR" if i == 0 else "BLANK1")
        layout.label(text=", ".join(os.path.basename(f) for f in self.files.split("\n"))[:75], icon="FILE")
        layout.row().prop(self, "mode", expand=True)
        col = layout.column(align=True)
        sky = self.mode == "SKY"
        for name, label in zip("xyz", ("Right Ascension", "Declination", "Distance") if sky else "XYZ"):
            row = col.row()
            row.alert = not getattr(self, name)
            row.prop(self, name, text=label)
        layout.prop(self, "meaning")
        for i in (1, 2, 3):
            col = layout.column(align=True)
            row = col.row()
            row.alert = i == 1 and not self.value_1
            row.prop(self, f"value_{i}")
            if getattr(self, f"value_{i}"):
                col.prop(self, f"name_{i}", text="Name")
        col = layout.column(align=True)
        if sky:
            col.prop(self, "units_per_parsec")
            col.prop(self, "frame")
        else:
            col.prop(self, "size")
        col.prop(self, "point_size")
        self.draw_output(layout, voxel_budget=False)
        col = layout.column(align=True)
        col.prop(self, "stretch")
        col.prop(self, "high_percentile")
        if self.output == "VOLUME":
            layout.prop(self, "folder")

    # ------------------------------------------------------------- import
    def execute(self, context):
        chosen = [i for i in (1, 2, 3) if getattr(self, f"value_{i}")]
        missing = [label for label, name in (("X", self.x), ("Y", self.y), ("Z", self.z)) if not name]
        if not chosen:
            missing.append("Value 1")
        if self.interactive and missing:                # ask again instead of losing the settings
            kept = {name: getattr(self, name) for name in self.properties.bl_rna.properties.keys()
                    if name not in ("rna_type", "message")}
            bpy.ops.almagest.import_points("INVOKE_DEFAULT", **kept, message="Choose a column for " + ", ".join(missing))
            return {"CANCELLED"}
        paths, as_splats, budget = self.files.split("\n"), self.output == "SPLATS", splat_budget(self)
        paths = [bpy.path.abspath(p) for p in paths if p]
        options = points.Options(
            mode=self.mode, x=self.x, y=self.y, z=self.z, values=tuple(getattr(self, f"value_{i}") for i in chosen),
            names=tuple(getattr(self, f"name_{i}") for i in chosen), meaning=self.meaning, size=self.size,
            units_per_parsec=self.units_per_parsec, frame=self.frame, stretch=self.stretch,
            high_percentile=self.high_percentile, point_size=self.point_size,
            voxel_budget=max(27, int(self.voxel_budget * 1e6)))
        return start(self, context, lambda progress, cancelled: points.import_points(
            paths, options, as_splats, budget, progress, cancelled), self._name(paths))

    def _name(self, paths):
        """After the file with the positions. Several files show their columns as 'file: column'."""
        home = [p for p in paths if self.x.startswith(os.path.basename(p).split(".")[0] + ": ")]
        return _stem((home or paths or ["Points"])[0])


def _menu(self, _context):
    self.layout.operator(ALMAGEST_OT_open_points.bl_idname, text="3D Points (Almagest)")


_classes = (ALMAGEST_OT_open_points, ALMAGEST_OT_import_points)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
