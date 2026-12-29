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
    return sorted(o.name for o in bpy.data.objects), len(bpy.data.pointclouds), len(bpy.data.node_groups)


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
