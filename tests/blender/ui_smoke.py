"""Drive the real interface: dialog, background import, undo, cancel.

Needs a display. Run with: python run_tests.py PATH_TO_BLENDER --ui
Set ALMAGEST_SHOTS to a folder and ALMAGEST_SHOT_COMMAND to a program that takes
a file name to also save screenshots.
"""

import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="almagest_ui_"))
SHOTS = os.environ.get("ALMAGEST_SHOTS")
state = {}


def synthetic(name, n):
    path = TMP / name
    rng = np.random.default_rng(0)
    columns = np.stack([rng.uniform(0, 360, n), rng.uniform(-90, 90, n), rng.uniform(5, 50, n), np.full(n, .05),
                        rng.uniform(3, 9, n), rng.uniform(3000, 12000, n)], axis=1)
    np.savetxt(path, columns, "%.6f", ",", header="ra,dec,parallax,parallax_error,phot_g_mean_mag,teff", comments="")
    return str(path)


def shot(name):
    if SHOTS:
        subprocess.run([*os.environ["ALMAGEST_SHOT_COMMAND"].split(), str(Path(SHOTS) / f"{name}.png")], check=True)


def key(kind):
    window = bpy.context.window_manager.windows[0]
    window.event_simulate(type=kind, value="PRESS")
    window.event_simulate(type=kind, value="RELEASE")


def data():
    return (sorted(o.name for o in bpy.data.objects), len(bpy.data.pointclouds), len(bpy.data.node_groups),
            len(bpy.data.volumes))


def cube():
    """A synthetic position-position-velocity cube: a tilted ring."""
    from astropy.io import fits
    z, y, x = np.mgrid[-1:1:64j, -1:1:96j, -1:1:96j]
    data = np.exp(-((np.hypot(x, y * 1.4) - .6)**2 + (z - .7 * x)**2) / .01) + np.random.default_rng(1).normal(0, .02, x.shape)
    hdu = fits.PrimaryHDU(data.astype("f4"))
    hdu.header.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CTYPE3="VRAD", CUNIT3="km/s", CRVAL1=80., CRVAL2=10.,
                      CRPIX1=48.5, CRPIX2=48.5, CDELT1=-.001, CDELT2=.001, CDELT3=.5, BUNIT="K")
    path = TMP / "synthetic ring.fits"
    hdu.writeto(path)
    return str(path)


def script():
    """Each yield waits that many seconds so Blender can handle events and redraw."""
    area = next(a for a in bpy.context.window_manager.windows[0].screen.areas if a.type == "VIEW_3D")
    area.spaces[0].show_region_ui = True
    area.spaces[0].clip_end = 20000
    bpy.ops.ed.undo_push(message="start")
    before = data()
    small = os.environ.get("ALMAGEST_UI_FILE") or synthetic("small.csv", 2000)
    bpy.ops.almagest.open_gaia("EXEC_DEFAULT", filepath=small)
    yield 1.5
    shot("dialog")
    key("RET")
    yield 3
    shot("report")
    assert data()[1] == before[1] + 1, "the import did not finish"
    key("ESC")
    yield 0.5
    next(r for r in area.regions if r.type == "UI").active_panel_category = "Almagest"
    yield 1
    shot("sidebar")
    bpy.ops.ed.undo()
    yield 0.5
    assert data() == before, "one undo did not remove the import"
    bpy.ops.almagest.open_gaia("EXEC_DEFAULT", filepath=synthetic("large.csv", 1_500_000))
    yield 1.5
    key("RET")
    yield 1
    shot("progress")
    key("ESC")
    yield 6
    assert data() == before, "cancelling left data behind"

    # Cubes. Without a depth, Import must only open the dialog again.
    ops, path, folder = bpy.ops.almagest, cube(), str(TMP / "vdb")
    ops.open_cube("EXEC_DEFAULT", filepath=path)
    yield 1.5
    key("RET")
    yield 1.5
    shot("cube_dialog")
    assert data() == before and not Path(folder).exists(), "a cube was imported without a depth"
    key("ESC")
    yield 0.5
    assert data() == before, "closing the dialog left data behind"
    ops.import_cube("INVOKE_DEFAULT", filepath=path, depth=2.0, folder=folder)
    yield 1.5
    key("RET")
    yield 3
    assert data()[3] == before[3] + 1, "the cube import did not finish"
    shot("cube_report")
    key("ESC")
    yield 0.5
    next(r for r in area.regions if r.type == "UI").active_panel_category = "Almagest"
    if SHOTS:
        area.spaces[0].shading.type = "RENDERED"
    yield 3
    shot("cube_sidebar")
    area.spaces[0].shading.type = "SOLID"
    bpy.ops.ed.undo()
    yield 0.5
    assert data() == before, "one undo did not remove the cube"

    if "type" not in bpy.types.PointCloud.bl_rna.properties:
        return                                          # Blender 5.2 has no splats
    ops.import_cube("INVOKE_DEFAULT", filepath=path, depth=2.0, folder=folder, output="SPLATS")
    yield 1.5
    shot("splat_dialog")
    key("RET")
    yield 3
    assert data()[1] == before[1] + 1 and data()[3] == before[3], "the splat import did not finish"
    key("ESC")
    yield 0.5
    obj = bpy.context.object
    obj.almagest_splats.color_by = "SPECTRAL"
    for engine, expected in (("CYCLES", "CYCLES"), ("BLENDER_EEVEE", "OTHER")):
        bpy.context.scene.render.engine = engine
        yield 0.5
        assert obj["alm_engine"] == expected, "the splats did not follow the render engine"
    next(r for r in area.regions if r.type == "UI").active_panel_category = "Almagest"
    yield 1
    shot("splat_sidebar")


def step():
    try:
        window = bpy.context.window_manager.windows[0]
        area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
        with bpy.context.temp_override(window=window, area=area):
            return next(state["script"])
    except StopIteration:
        print("UI test passed", flush=True)
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


bpy.context.preferences.view.show_splash = False
state["script"] = script()
bpy.app.timers.register(step, first_interval=2)
