# SPDX-License-Identifier: GPL-3.0-or-later
"""What the imports of regions, elements and points share: the choice of a volume or splats."""

import os

import bpy
from bpy.props import EnumProperty, FloatProperty, StringProperty

from ..core import AlmagestError, splats
from . import splat, vdb, volume

STRETCHES = [("LINEAR", "Linear", "Stored value proportional to the original"),
             ("LOG", "Log", "log(1000 x + 1) / log(1001)"), ("ASINH", "Asinh", "asinh(10 x) / asinh(10)")]


class OutputSettings:
    """Mixin with the properties of the result."""
    output: EnumProperty(name="Create", items=[
        ("VOLUME", "Volume", "An OpenVDB volume. Bright parts keep adding up"),
        ("SPLATS", "Gaussian Splats", "Round splats, calculated from the values. Needs Blender 5.3 or newer")])
    splat_budget: FloatProperty(
        name="Splat Budget (millions)", default=splats.DEFAULT_BUDGET / 1e6, min=0.001, soft_max=5, precision=2,
        description="The most splats to make. More splats show finer detail")
    stretch: EnumProperty(name="Stretch", default="ASINH", items=STRETCHES)
    folder: StringProperty(name="VDB Folder", subtype="DIR_PATH", options={"SKIP_SAVE"},
                           description="Where the VDB file is stored. The .blend file links to it")

    def draw_output(self, layout, voxel_budget=True):
        layout.row().prop(self, "output", expand=True)
        if self.output == "SPLATS":
            if not splat.supported():
                layout.label(text="Splats need Blender 5.3. Here you can import a volume and export it as .ply.",
                             icon="ERROR")
            layout.prop(self, "splat_budget")
        if voxel_budget or self.output == "VOLUME":
            layout.prop(self, "voxel_budget")

    def discard(self, result):
        path = result[2]
        if isinstance(path, str):
            if os.path.exists(path):
                os.remove(path)
            vdb.remove_empty(os.path.dirname(path))

    def build(self, context, result):
        return finish(self, context, result)


def splat_budget(operator):
    return max(1, int(operator.splat_budget * 1e6))


def start(operator, context, make, stem):
    """Run ``make(progress, cancelled)`` and turn its Cube into a file or splats.

    It may also return ``(cube, splats)`` when it makes the splats itself.
    """
    as_splats, budget = operator.output == "SPLATS", splat_budget(operator)
    if as_splats and not splat.supported():
        operator.report({"ERROR"}, "Gaussian splats need Blender 5.3 or newer. Import a volume and export it as .ply")
        return {"CANCELLED"}
    folder = os.path.abspath(bpy.path.abspath(operator.folder or volume.default_folder()))
    stem = "".join(c if c.isalnum() or c in "-_. " else "_" for c in stem).strip(" .") or "Almagest"

    def work(progress, cancelled):
        def stage(text, fraction):
            progress(fraction, text)

        cube = make(stage, cancelled)
        if isinstance(cube, tuple):
            cube, made = cube
            if as_splats:
                return stem, cube, made
        elif as_splats:
            made = splats.from_cube(cube, budget, stage, cancelled)
            cube.values = None
            return stem, cube, made
        progress(1.0, "Writing VDB")
        return stem, cube, vdb.write(cube, folder, stem, cancelled)

    return operator.run_job(context, work)


def finish(operator, context, result):
    stem, cube, made = result
    r = cube.report
    level = {"WARNING"} if r["warnings"] else {"INFO"}
    try:
        if isinstance(made, str):
            volume.create(context, cube, made, stem)
            operator.report(level, f"Imported {stem}: {' x '.join(map(str, r['shape']))} voxels. VDB: {made}")
        else:
            splat.create(context, cube, made, stem)
            operator.report(level, f"Imported {stem}: {len(made.values):,} splats with "
                                   f"{r['splats']['light_kept']:.1%} of the light")
    except AlmagestError as e:
        operator.report({"ERROR"}, str(e))
        return {"CANCELLED"}
    return {"FINISHED"}
