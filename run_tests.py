"""Run every test: core, build and validate, then headless Blender with the built zip.

    python run_tests.py PATH_TO_BLENDER [--ui]

--ui also opens a Blender window and drives the real interface; leave the mouse
and keyboard alone for about 20 seconds.
Use Python 3.13 with tests/requirements.txt installed. Blender runs with a
temporary profile, so your own preferences and extensions are not touched.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLATFORM = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


def main(blender, ui=False):
    sys.path.insert(0, str(ROOT / "tools"))
    from build import build
    step = lambda *command, **kw: subprocess.run([str(c) for c in command], cwd=ROOT, check=True, **kw)
    step(sys.executable, "-m", "pytest", "tests/core", "-q")
    zips = build(blender)
    package = next(z for z in zips if PLATFORM in z.name)
    with tempfile.TemporaryDirectory(prefix="almagest_profile_", ignore_cleanup_errors=True) as profile:
        env = os.environ | {"BLENDER_USER_RESOURCES": profile}
        step(blender, "--factory-startup", "--command", "extension", "install-file", "-r", "user_default",
             "--enable", package, env=env)
        # A normal start of this clean profile must find the extension enabled.
        step(blender, "--background", "--python-exit-code", "1", "--python-expr",
             "import bpy; assert 'bl_ext.user_default.almagest' in bpy.context.preferences.addons; "
             "assert hasattr(bpy.types, 'ALMAGEST_PT_gaia')", env=env)
        # --factory-startup ignores the saved "enabled" state, so enable it here.
        step(blender, "--background", "--factory-startup", "--python-exit-code", "1", "--addons",
             "bl_ext.user_default.almagest", "--python", ROOT / "tests" / "blender" / "run_in_blender.py", env=env)
        if ui:
            step(blender, "--factory-startup", "--enable-event-simulate", "--addons",
                 "bl_ext.user_default.almagest", "--python", ROOT / "tests" / "blender" / "ui_smoke.py", env=env)
    print("All tests passed.")


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--ui"]
    if len(arguments) != 1:
        raise SystemExit(__doc__)
    try:
        main(arguments[0], "--ui" in sys.argv)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"FAILED: {' '.join(e.cmd)}")
