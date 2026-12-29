# SPDX-License-Identifier: GPL-3.0-or-later
"""FITS cube import operators and the cache folder preference."""

import os
import shutil

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core import AlmagestError, cube_io, cube_process, cube_wcs, splats
from . import splat, vdb, volume
from .jobs import JobOperator

_dialog = {"info": None, "items": [], "key": None, "preview": None}    # the file shown in the dialog


def _hdu_items(_self, _context):
    return _dialog["items"]


def _stem(path):
    name = os.path.basename(path)
    for ending in (".gz", ".fits", ".fit", ".fts", ".csv", ".ecsv", ".vot", ".xml"):
        name = name[:-len(ending)] if name.lower().endswith(ending) else name
    return name or "Cube"


class ALMAGEST_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = volume.PACKAGE

    dust_map: StringProperty(
        name="3D Dust Map", subtype="FILE_PATH",
        description="mean_and_std_healpix.fits from doi.org/10.5281/zenodo.10658339. You download it once yourself")
    cache_folder: StringProperty(
        name="VDB Folder", subtype="DIR_PATH",
        description="Where cubes are stored while the .blend file is not saved. Empty: almagest_cache in your home folder")

    def draw(self, _context):
        self.layout.prop(self, "dust_map")
        self.layout.prop(self, "cache_folder")
        self.layout.label(text="Saved .blend files use the folder almagest_cache beside the file.")


class ALMAGEST_OT_open_cube(bpy.types.Operator, ImportHelper):
    bl_idname = "almagest.open_cube"
    bl_label = "Import FITS Cube"
    bl_description = "Import a 3D image from a FITS file as a volume or as Gaussian splats"

    filter_glob: StringProperty(default="*.fits;*.fit;*.fts;*.gz;*.fz", options={"HIDDEN"})

    def execute(self, context):
        bpy.ops.almagest.import_cube("INVOKE_DEFAULT", filepath=self.filepath)
        return {"FINISHED"}


class ALMAGEST_OT_import_cube(JobOperator, bpy.types.Operator):
    bl_idname = "almagest.import_cube"
    bl_label = "Import FITS Cube"
    bl_description = "Import a FITS cube as a volume or as Gaussian splats"
    # Not REGISTER: each change in Adjust Last Operation would write another VDB file.
    bl_options = {"UNDO"}

    filepath: StringProperty(name="File", subtype="FILE_PATH", options={"SKIP_SAVE"})
    hdu: IntProperty(name="HDU", default=-1, min=-1, options={"SKIP_SAVE"},
                     description="Index of the image in the file. -1: the only cube")
    hdu_item: EnumProperty(name="Image", items=_hdu_items, options={"SKIP_SAVE"})
    output: EnumProperty(name="Create", items=[
        ("VOLUME", "Volume", "An OpenVDB volume. Bright parts keep adding up"),
        ("SPLATS", "Gaussian Splats", "Round splats, calculated from the values. Needs Blender 5.3 or newer")])
    splat_budget: FloatProperty(
        name="Splat Budget (millions)", default=splats.DEFAULT_BUDGET / 1e6, min=0.001, soft_max=5, precision=2,
        description="The most splats to make. More splats show finer detail")
    voxel_budget: FloatProperty(
        name="Voxel Budget (millions)", default=cube_process.DEFAULT_BUDGET / 1e6, min=0.001, soft_max=1000, precision=1,
        description="Larger cubes are reduced by averaging blocks of voxels")
    stretch: EnumProperty(name="Stretch", items=[("LINEAR", "Linear", "Stored value proportional to the original"),
                                                 ("LOG", "Log", "log(1000 x + 1) / log(1001)"),
                                                 ("ASINH", "Asinh", "asinh(10 x) / asinh(10)")])
    low_percentile: FloatProperty(name="Low Percentile", default=1.0, min=0, max=100, precision=2,
                                  description="Values below this percentile are stored as 0")
    high_percentile: FloatProperty(name="High Percentile", default=99.9, min=0, max=100, precision=2,
                                   description="Values above this percentile are stored as 1")
    size: FloatProperty(name="Size", default=2.0, min=1e-6, soft_max=100,
                        description="Blender units along the longest axis with a known scale")
    depth: FloatProperty(name="Depth", default=0.0, min=0.0, soft_max=100, options={"SKIP_SAVE"},
                         description="Blender units along the spectral or unknown axis. The file cannot give this: "
                                     "it is your choice, not a physical size")
    folder: StringProperty(name="VDB Folder", subtype="DIR_PATH", options={"SKIP_SAVE"},
                           description="Where the VDB file is stored. The .blend file links to it")

    # ------------------------------------------------------------- dialog
    def invoke(self, context, event):
        context.window.cursor_set("WAIT")
        try:
            info = cube_io.inspect(bpy.path.abspath(self.filepath))
            if not info.cubes:
                cube_io.select(info, None)
        except (AlmagestError, OSError, ValueError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            context.window.cursor_set("DEFAULT")
        _dialog.update(info=info, key=None, items=[
            (str(h.index), f"{h.index}: {h.name or 'unnamed'}, {' x '.join(map(str, h.shape))}"
             + (f", {h.unit}" if h.unit else ""), "", h.index) for h in info.cubes])
        choices = [item[0] for item in _dialog["items"]]
        self.hdu_item = str(self.hdu) if str(self.hdu) in choices else choices[0]
        self.folder = self.folder or volume.default_folder()
        self.interactive = True
        return context.window_manager.invoke_props_dialog(self, width=480, confirm_text="Import")

    def _preview(self):
        """Axes and plan of the chosen image, kept between redraws."""
        key = (_dialog["info"].path, self.hdu_item, self.voxel_budget)
        if _dialog["key"] != key:
            hdu = _dialog["info"].hdus[int(self.hdu_item)]
            _dialog.update(key=key, preview=cube_process.preview(hdu, self._options()))
        return _dialog["preview"]

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.label(text=os.path.basename(self.filepath), icon="FILE")
        layout.prop(self, "hdu_item")
        layout.row().prop(self, "output", expand=True)
        as_splats = self.output == "SPLATS"
        if as_splats and not splat.supported():
            layout.label(text="Splats need Blender 5.3. Here you can import a volume and export it as .ply.", icon="ERROR")
        hidden = len(_dialog["info"].hdus) - len(_dialog["items"])
        if hidden:
            layout.label(text=f"{hidden} other HDU(s) are not cubes.", icon="INFO")
        axes, plan = self._preview()
        box = layout.box().column(align=True)
        box.label(text=axes.label[0].upper() + axes.label[1:])
        size = " x ".join(map(str, plan.shape))
        box.label(text=f"Volume: {size}" + (f", averaged {' x '.join(map(str, plan.blocks))}"
                                            if max(plan.blocks) > 1 else ", full resolution"))
        # OpenVDB makes its own copy of the result while writing.
        memory = (plan.peak_bytes + plan.result_bytes) / 1e6
        box.label(text=f"Memory: about {memory:,.0f} MB" + (
            "" if as_splats else f". VDB file: up to {plan.result_bytes / 1e6:,.0f} MB"))
        if axes.sky:
            box.label(text=f"{axes.sky['east_name']} increases towards {axes.sky['east_towards']}")
        else:
            box.label(text="No sky coordinates: pixel space")
        layout.prop(self, "voxel_budget")
        if as_splats:
            layout.prop(self, "splat_budget")
        col = layout.column(align=True)
        for name in ("stretch", "low_percentile", "high_percentile"):
            col.prop(self, name)
        col = layout.column(align=True)
        col.prop(self, "size")
        if axes.free_axis is not None:
            axis = cube_wcs.AXES[axes.free_axis]
            row = col.row()
            row.alert = self.depth <= 0
            row.prop(self, "depth", text=f"{axis} Depth")
            what = "spectral" if axes.kinds[axes.free_axis] == cube_wcs.SPECTRAL else "of an unknown kind"
            layout.label(text=f"{axis} is {what}, not physical depth. Set its depth yourself.",
                         icon="ERROR" if self.depth <= 0 else "INFO")
        if not as_splats:
            layout.prop(self, "folder")

    # ------------------------------------------------------------- import
    def _options(self):
        hdu = int(self.hdu_item) if self.interactive else self.hdu
        return cube_process.Options(
            hdu=hdu if hdu >= 0 else None, voxel_budget=max(1, int(self.voxel_budget * 1e6)), stretch=self.stretch,
            low_percentile=self.low_percentile, high_percentile=self.high_percentile, size=self.size,
            depth=self.depth or None)

    def execute(self, context):
        if self.interactive and self.depth <= 0 and self._preview()[0].free_axis is not None:
            # Ask again with the same settings, instead of losing them with an error.
            bpy.ops.almagest.import_cube(
                "INVOKE_DEFAULT", filepath=self.filepath, hdu=int(self.hdu_item), folder=self.folder,
                **{name: getattr(self, name) for name in ("output", "splat_budget", "voxel_budget", "stretch",
                                                          "low_percentile", "high_percentile", "size")})
            return {"CANCELLED"}
        as_splats, budget = self.output == "SPLATS", max(1, int(self.splat_budget * 1e6))
        if as_splats and not splat.supported():
            self.report({"ERROR"}, "Gaussian splats need Blender 5.3 or newer. Import a volume and export it as .ply")
            return {"CANCELLED"}
        path, options = bpy.path.abspath(self.filepath), self._options()
        folder = os.path.abspath(bpy.path.abspath(self.folder or volume.default_folder()))
        stem = _stem(path)

        def work(progress, cancelled):
            cube = cube_process.import_cube(path, options, lambda stage, f: progress(f, stage), cancelled)
            if as_splats:
                made = splats.from_cube(cube, budget, lambda stage, f: progress(f, stage), cancelled)
                cube.values = None      # no longer needed
                return cube, made
            progress(1.0, "Writing VDB")
            return cube, vdb.write(cube, folder, f"{stem}_hdu{cube.report['hdu']}", cancelled)

        return self.run_job(context, work)

    def discard(self, result):
        _cube, path = result
        if not isinstance(path, str):
            return          # splats write no file
        if os.path.exists(path):
            os.remove(path)
        vdb.remove_empty(os.path.dirname(path))

    def build(self, context, result):
        cube, path = result
        name = _stem(self.filepath)
        if cube.report["label"].startswith("position-position-velocity"):
            name += " PPV"
        r = cube.report
        bad = sum(r["invalid"].values())
        if not isinstance(path, str):
            splat.create(context, cube, path, name)
            self.report({"WARNING"} if r["warnings"] else {"INFO"},
                        f"Made {len(path.values):,} splats with {r['splats']['light_kept']:.1%} of the light; "
                        f"{bad:,} invalid source voxels")
            return {"FINISHED"}
        try:
            volume.create(context, cube, path, name)
        except AlmagestError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"WARNING"} if r["warnings"] else {"INFO"},
                    f"Imported {' x '.join(map(str, r['shape']))} voxels; {bad:,} invalid source voxels. VDB: {path}")
        return {"FINISHED"}


class ALMAGEST_OT_collect_vdb(bpy.types.Operator):
    bl_idname = "almagest.collect_vdb"
    bl_label = "Copy VDB to Project"
    bl_description = "Copy the VDB file to almagest_cache beside the .blend file and link to the copy"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return bpy.data.is_saved and obj and obj.type == "VOLUME" and obj.get("alm_type") == "cube"

    def execute(self, context):
        data = context.object.data
        source = bpy.path.abspath(data.filepath)
        folder = bpy.path.abspath("//" + volume.CACHE)
        try:
            if not os.path.isfile(source):
                raise AlmagestError(f"The VDB file is missing: {source}")
            os.makedirs(folder, exist_ok=True)
            target = vdb.free_name(folder, os.path.splitext(os.path.basename(source))[0])
            shutil.copyfile(source, target)
        except (AlmagestError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        data.filepath = volume.link_path(target)
        self.report({"INFO"}, f"Copied to {target}. The original file is still there")
        return {"FINISHED"}


def _menu(self, _context):
    self.layout.operator(ALMAGEST_OT_open_cube.bl_idname, text="FITS Cube (Almagest)")


_classes = (ALMAGEST_AP_preferences, ALMAGEST_OT_open_cube, ALMAGEST_OT_import_cube, ALMAGEST_OT_collect_vdb)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
