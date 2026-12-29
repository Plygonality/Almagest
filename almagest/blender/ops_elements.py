# SPDX-License-Identifier: GPL-3.0-or-later
"""Import up to three cubes or lines as one object, with a colour for each."""

import os

import bpy
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core import AlmagestError, cube_io, elements
from . import volume
from .importing import OutputSettings, start
from .jobs import JobOperator
from .ops_cube import _stem

_infos = {}         # cube_io.FileInfo per (path, time of change), for the dialog


def _inspect(path):
    path = bpy.path.abspath(path)
    try:
        key = (path, os.path.getmtime(path))
        if key not in _infos:
            _infos[key] = cube_io.inspect(path)
        return _infos[key], ""
    except (AlmagestError, OSError, ValueError) as e:
        return None, str(e)


class ALMAGEST_OT_open_elements(bpy.types.Operator, ImportHelper):
    bl_idname = "almagest.open_elements"
    bl_label = "Import by Element"
    bl_description = ("Combine up to three FITS cubes of one object, each in its own colour. Select them together, "
                      "or select one cube that holds several lines")

    filter_glob: StringProperty(default="*.fits;*.fit;*.fts;*.gz;*.fz", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] or [self.filepath]
        if len(paths) > elements.MOST:
            self.report({"ERROR"}, f"Choose at most {elements.MOST} files")
            return {"CANCELLED"}
        settings = {f"file_{i}": path for i, path in enumerate(paths, 1)}
        settings |= {f"name_{i}": _stem(path) for i, path in enumerate(paths, 1)}
        bpy.ops.almagest.import_elements("INVOKE_DEFAULT", count=len(paths), **settings)
        return {"FINISHED"}


def _element_properties(i):
    """The properties of element i, as annotations."""
    return {
        f"file_{i}": StringProperty(name="File", options={"SKIP_SAVE"}, description="Empty: the file of element 1"),
        f"name_{i}": StringProperty(name="Name", options={"SKIP_SAVE"}, description="Such as Hydrogen, or [N II]"),
        f"hdu_{i}": IntProperty(name="HDU", default=-1, min=-1, options={"SKIP_SAVE"},
                                description="Index of the image in the file. -1: the only cube"),
        f"rest_{i}": StringProperty(
            name="Rest Value", options={"SKIP_SAVE"},
            description="Rest wavelength or frequency of the line with its unit, such as 6562.8 Angstrom. "
                        "Needed for a cube along wavelength. Empty: from the file"),
        f"color_{i}": FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1,
                                          default=elements.COLOURS[i - 1]),
    }


class ALMAGEST_OT_import_elements(OutputSettings, JobOperator, bpy.types.Operator):
    bl_idname = "almagest.import_elements"
    bl_label = "Import by Element"
    bl_description = "Combine up to three cubes or lines of one object, each in its own colour"
    bl_options = {"UNDO"}

    message: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    count: IntProperty(name="Elements", default=1, min=1, max=elements.MOST, options={"SKIP_SAVE"},
                       description="Raise this to take several lines from one cube")
    use_velocity: BoolProperty(name="Velocity Range", default=False, options={"SKIP_SAVE"},
                               description="Use only a part of the cube, such as the surroundings of one line")
    velocity_low: FloatProperty(name="From (km/s)", default=-300, options={"SKIP_SAVE"})
    velocity_high: FloatProperty(name="To (km/s)", default=300, options={"SKIP_SAVE"})
    voxel_budget: FloatProperty(name="Voxel Budget (millions)", default=elements.Options.voxel_budget / 1e6, min=0.001,
                                soft_max=200, precision=1, description="For each element")
    low_percentile: FloatProperty(name="Low Percentile", default=elements.Options.low_percentile, min=0, max=100,
                                  precision=2, description="Values below this percentile are stored as 0")
    high_percentile: FloatProperty(name="High Percentile", default=elements.Options.high_percentile, min=0, max=100,
                                   precision=2, description="Values above this percentile are stored as 1")
    common_scale: BoolProperty(name="One Range for All", default=False,
                               description="Keeps the real ratio between the elements. Needs cubes with one unit")
    size: FloatProperty(name="Size", default=2.0, min=1e-6, soft_max=100,
                        description="Blender units along the longest axis with a known scale")
    depth: FloatProperty(name="Depth", default=0.0, min=0.0, soft_max=100, options={"SKIP_SAVE"},
                         description="Blender units along the velocity axis. The file cannot give this: "
                                     "it is your choice, not a physical size")
    for _i in range(1, elements.MOST + 1):
        __annotations__.update(_element_properties(_i))
    del _i

    # ------------------------------------------------------------- dialog
    def invoke(self, context, event):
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
        layout.prop(self, "count")
        for i in range(1, self.count + 1):
            box = layout.box()
            path = getattr(self, f"file_{i}") or self.file_1
            box.label(text=os.path.basename(path), icon="FILE")
            col = box.column(align=True)
            col.prop(self, f"name_{i}")
            col.prop(self, f"color_{i}")
            info, error = _inspect(path)
            if info is None or not info.cubes:
                box.label(text=error[:75] or "This file has no cube.", icon="ERROR")
                continue
            hdu = getattr(self, f"hdu_{i}")
            if len(info.cubes) > 1:
                col.prop(self, f"hdu_{i}")
                col.label(text="Cubes: " + ", ".join(f"{h.index} {h.name}" for h in info.cubes)[:65])
            cube = next((h for h in info.cubes if h.index == hdu), info.cubes[0] if len(info.cubes) == 1 else None)
            if cube is None:
                col.label(text="Choose the HDU.", icon="ERROR")
            elif elements.uses_rest(cube):
                row = col.row()
                row.alert = elements.needs_rest(cube) and not getattr(self, f"rest_{i}").strip()
                row.prop(self, f"rest_{i}")
        layout.prop(self, "use_velocity")
        if self.use_velocity:
            col = layout.column(align=True)
            col.prop(self, "velocity_low")
            col.prop(self, "velocity_high")
        self.draw_output(layout)
        col = layout.column(align=True)
        for name in ("stretch", "low_percentile", "high_percentile", "common_scale"):
            col.prop(self, name)
        col = layout.column(align=True)
        col.prop(self, "size")
        row = col.row()
        row.alert = self.depth <= 0
        row.prop(self, "depth", text="Z Depth")
        layout.label(text="Z is velocity, not physical depth. Set its depth yourself.",
                     icon="ERROR" if self.depth <= 0 else "INFO")
        if self.output == "VOLUME":
            layout.prop(self, "folder")

    # ------------------------------------------------------------- import
    def _elements(self):
        made = []
        for i in range(1, self.count + 1):
            path = getattr(self, f"file_{i}") or self.file_1
            if not path:
                raise AlmagestError("Choose a FITS file.")
            hdu = getattr(self, f"hdu_{i}")
            made.append(elements.Element(
                path=bpy.path.abspath(path), name=getattr(self, f"name_{i}"), hdu=hdu if hdu >= 0 else None,
                rest=getattr(self, f"rest_{i}"), colour=tuple(getattr(self, f"color_{i}"))))
        return made

    def execute(self, context):
        options = elements.Options(
            velocity=(self.velocity_low, self.velocity_high) if self.use_velocity else None,
            voxel_budget=max(1, int(self.voxel_budget * 1e6)), stretch=self.stretch,
            low_percentile=self.low_percentile, high_percentile=self.high_percentile,
            common_scale=self.common_scale, size=self.size, depth=self.depth or None)
        try:
            items = self._elements()
            if self.interactive:
                elements.check(items, options)
        except (AlmagestError, OSError) as e:
            if not self.interactive:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            # Ask again with the same settings, instead of losing them with an error.
            kept = {name: getattr(self, name) for name in self.properties.bl_rna.properties.keys()
                    if name not in ("rna_type", "message")}
            kept = {name: tuple(v) if name.startswith("color_") else v for name, v in kept.items()}
            bpy.ops.almagest.import_elements("INVOKE_DEFAULT", **kept | {"message": str(e)})
            return {"CANCELLED"}
        return start(self, context, lambda progress, cancelled: elements.combine(items, options, progress, cancelled),
                     _stem(items[0].path) + " elements")


def _menu(self, _context):
    self.layout.operator(ALMAGEST_OT_open_elements.bl_idname, text="FITS Cubes by Element (Almagest)")


_classes = (ALMAGEST_OT_open_elements, ALMAGEST_OT_import_elements)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
