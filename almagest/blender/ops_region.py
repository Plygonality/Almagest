# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a region of the 3D dust map."""

import os

import bpy
from bpy.props import EnumProperty, FloatProperty, StringProperty

from ..core import AlmagestError, dust
from . import volume
from .importing import OutputSettings, start
from .jobs import JobOperator

_clouds = {f"{c['name']}, {c['distance']:.0f} pc": c for c in dust.clouds()}
_map = {"key": None, "map": None, "error": ""}       # of the file shown in the dialog


def _preferences():
    addon = bpy.context.preferences.addons.get(volume.PACKAGE)
    return addon.preferences if addon else None


def _inspect(path):
    path = bpy.path.abspath(path)
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        key = (path, None)
    if _map["key"] != key:
        _map.update(key=key, map=None, error="")
        try:
            _map["map"] = dust.inspect(path)
        except (AlmagestError, OSError) as e:
            _map["error"] = str(e)
    return _map["map"]


def _search(self, _context, text):
    """Clouds inside the chosen map."""
    found = _inspect(self.filepath) if self.filepath else None
    near, far = found.reach if found else (0, float("inf"))
    return [n for n, c in _clouds.items() if text.lower() in n.lower() and near <= c["distance"] <= far]


def _choose(self, _context):
    cloud = _clouds.get(self.cloud)
    if cloud:
        self.l, self.b, self.distance, self.size = (cloud[k] for k in ("l", "b", "distance", "size"))


class ALMAGEST_OT_import_region(OutputSettings, JobOperator, bpy.types.Operator):
    bl_idname = "almagest.import_region"
    bl_label = "Import Region of Space"
    bl_description = "Import the dust clouds of a region at their real distance, from a 3D map based on Gaia"
    bl_options = {"UNDO"}

    filepath: StringProperty(name="Dust Map", subtype="FILE_PATH", options={"SKIP_SAVE"},
                             description="mean_and_std_healpix.fits from doi.org/10.5281/zenodo.10658339")
    cloud: StringProperty(name="Cloud", search=_search, update=_choose, options={"SKIP_SAVE"},
                          description="Choose a known cloud, or leave empty and enter a position")
    l: FloatProperty(name="Galactic Longitude", default=0, min=-360, max=360, precision=2, description="Degrees")
    b: FloatProperty(name="Galactic Latitude", default=0, min=-90, max=90, precision=2, description="Degrees")
    distance: FloatProperty(name="Distance (pc)", default=400, min=0, soft_max=2000, precision=1,
                            description="From the Sun, in parsec. 1 parsec is 3.26 light-years")
    size: FloatProperty(name="Size (pc)", default=60, min=0.1, soft_max=1000, precision=1,
                        description="Edge of the box, in parsec")
    frame: EnumProperty(name="Frame", items=[("ICRS", "ICRS", "Equatorial axes, the default of the star import"),
                                             ("GALACTIC", "Galactic", "Galactic axes")])
    units_per_parsec: FloatProperty(name="Units per Parsec", default=1.0, min=1e-9, soft_min=0.001, soft_max=1000,
                                    precision=4, description="Blender units per parsec, the same as for your stars")
    voxel_budget: FloatProperty(
        name="Voxel Budget (millions)", default=dust.DEFAULT_BUDGET / 1e6, min=0.001, soft_max=200, precision=1,
        description="Fewer voxels are used when the map has no finer detail")
    low_percentile: FloatProperty(name="Low Percentile", default=dust.Options.low_percentile, min=0, max=100, precision=2,
                                  description="Thinner dust than this is stored as 0. Lower values show the thin dust "
                                              "between the clouds, and with it the edges of the box")
    high_percentile: FloatProperty(name="High Percentile", default=dust.Options.high_percentile, min=0, max=100,
                                   precision=2, description="Denser dust than this is stored as 1")

    # ------------------------------------------------------------- dialog
    def invoke(self, context, event):
        preferences = _preferences()
        self.filepath = self.filepath or (preferences.dust_map if preferences else "")
        self.folder = self.folder or volume.default_folder()
        stars = next((o for o in context.scene.objects if o.get("alm_type") == "gaia"), None)
        if stars:                                       # so that stars and dust fit together
            self.units_per_parsec, self.frame = stars["alm_units_per_parsec"], stars["alm_frame"]
        self.interactive = True
        return context.window_manager.invoke_props_dialog(self, width=480, confirm_text="Import")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "filepath")
        found = _inspect(self.filepath) if self.filepath else None
        if not found:
            box = layout.box().column(align=True)
            for line in ([_map["error"][:75]] if self.filepath else []) + [
                    "Download mean_and_std_healpix.fits (3.25 GB) once, from",
                    "doi.org/10.5281/zenodo.10658339, and choose it here."]:
                box.label(text=line)
        layout.prop(self, "cloud", icon="VIEWZOOM")
        col = layout.column(align=True)
        for name in ("l", "b", "distance", "size"):
            col.prop(self, name)
        cloud = _clouds.get(self.cloud)
        box = layout.box().column(align=True)
        if cloud:
            box.label(text=f"{cloud['sightlines']:.0f} measured distance(s): {cloud['nearest']:.0f} to "
                           f"{cloud['farthest']:.0f} pc (Zucker et al. 2020)")
        box.label(text=f"{self.distance * dust.LIGHT_YEARS:,.0f} light-years away, "
                       f"{self.size * dust.LIGHT_YEARS:,.0f} light-years wide")
        if found:
            try:
                plan = dust.plan(found, self._options())
                box.label(text=f"{plan.voxels} x {plan.voxels} x {plan.voxels} voxels of {plan.voxel:.2g} pc. "
                               f"The map shows detail of about {plan.map_pixel:.2g} pc here")
            except AlmagestError as e:
                box.label(text=str(e), icon="ERROR")
        col = layout.column(align=True)
        col.prop(self, "frame")
        col.prop(self, "units_per_parsec")
        self.draw_output(layout)
        col = layout.column(align=True)
        for name in ("stretch", "low_percentile", "high_percentile"):
            col.prop(self, name)
        if self.output == "VOLUME":
            layout.prop(self, "folder")

    # ------------------------------------------------------------- import
    def _name(self):
        cloud = _clouds.get(self.cloud)
        moved = cloud and any(abs(getattr(self, k) - cloud[k]) > 1e-3 for k in ("l", "b", "distance"))
        return cloud["name"] if cloud and not moved else f"l{self.l:g} b{self.b:g} {self.distance:g} pc"

    def _options(self):
        return dust.Options(
            name=self._name(), l=self.l, b=self.b, distance=self.distance, size=self.size, frame=self.frame,
            units_per_parsec=self.units_per_parsec, voxel_budget=max(1, int(self.voxel_budget * 1e6)),
            stretch=self.stretch, low_percentile=self.low_percentile, high_percentile=self.high_percentile)

    def execute(self, context):
        if self.cloud and self.cloud not in _clouds:
            self.report({"ERROR"}, f"'{self.cloud}' is not in the list. Choose a cloud, or clear the field")
            return {"CANCELLED"}
        if not self.filepath:
            self.report({"ERROR"}, "Choose the dust map file first: mean_and_std_healpix.fits from "
                                   "doi.org/10.5281/zenodo.10658339")
            return {"CANCELLED"}
        path, preferences = bpy.path.abspath(self.filepath), _preferences()
        if preferences and self.interactive and _inspect(path):
            preferences.dust_map = path
        options = self._options()
        return start(self, context, lambda progress, cancelled: dust.import_region(path, options, progress, cancelled),
                     options.name)


def _menu(self, _context):
    self.layout.operator(ALMAGEST_OT_import_region.bl_idname, text="Region of Space (Almagest)")


def register():
    bpy.utils.register_class(ALMAGEST_OT_import_region)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    bpy.utils.unregister_class(ALMAGEST_OT_import_region)
