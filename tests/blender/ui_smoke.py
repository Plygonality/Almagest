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


def shell():
    """Synthetic points with two values."""
    p = np.random.default_rng(3).normal(size=(3000, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    path = TMP / "synthetic shell.csv"
    np.savetxt(path, np.column_stack([p, p[:, 0] < 0, p[:, 0] >= 0]), "%.6f", ",", header="x,y,z,a,b", comments="")
    return str(path)


def until(condition, seconds=30):
    """Wait for the result of a background import, and then for the interface to show it."""
    for _ in range(seconds * 5):
        if condition():
            break
        yield 0.2
    yield 1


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
    yield from until(lambda: data()[1] > before[1])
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
    yield from until(lambda: data()[3] > before[3])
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

    # Elements: without a depth the dialog must open again.
    ops.open_elements("EXEC_DEFAULT", filepath=path)
    yield 1.5
    shot("elements_dialog")
    key("RET")
    yield 1.5
    shot("elements_dialog_again")
    assert data() == before, "elements were imported without a depth"
    key("ESC")
    yield 0.5
    ops.import_elements("INVOKE_DEFAULT", file_1=path, name_1="Hydrogen", name_2="Other", count=2, depth=2.0,
                        folder=folder)
    yield 1.5
    key("RET")
    yield from until(lambda: data()[3] > before[3])
    assert data()[3] == before[3] + 1, "the import by element did not finish"
    shot("elements_report")
    key("ESC")
    yield 0.5
    next(r for r in area.regions if r.type == "UI").active_panel_category = "Almagest"
    yield 1
    shot("elements_sidebar")
    bpy.ops.ed.undo()
    yield 0.5
    assert data() == before, "one undo did not remove the elements"

    # Points: without a value column the dialog must open again.
    ops.open_points("EXEC_DEFAULT", filepath=shell())
    yield 1.5
    shot("points_dialog")
    key("RET")
    yield 1.5
    assert data() == before, "points were imported without a value"
    key("ESC")
    yield 0.5
    ops.import_points("INVOKE_DEFAULT", files=shell(), value_1="a", value_2="b", folder=folder)
    yield 1.5
    shot("points_dialog_filled")
    key("RET")
    yield from until(lambda: data()[3] > before[3])
    assert data()[3] == before[3] + 1, "the point import did not finish"
    key("ESC")
    yield 0.5
    bpy.ops.ed.undo()
    yield 0.5
    assert data() == before, "one undo did not remove the points"

    # Regions. Without a map, the dialog tells where to get it.
    ops.import_region("INVOKE_DEFAULT")
    yield 1.5
    shot("region_dialog")
    key("ESC")
    yield 0.5
    assert data() == before, "closing the region dialog left data behind"

    if "type" not in bpy.types.PointCloud.bl_rna.properties:
        return                                          # Blender 5.2 has no splats
    ops.import_cube("INVOKE_DEFAULT", filepath=path, depth=2.0, folder=folder, output="SPLATS")
    yield 1.5
    shot("splat_dialog")
    key("RET")
    yield from until(lambda: data()[1] > before[1])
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
