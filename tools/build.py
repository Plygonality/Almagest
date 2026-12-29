"""Fetch the wheels, validate, and build one zip per platform into build/."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(blender):
    subprocess.run([sys.executable, ROOT / "tools" / "fetch_wheels.py"], check=True)
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    for old in out.glob("almagest-*.zip"):
        old.unlink()
    extension = [blender, "--factory-startup", "--command", "extension"]
    subprocess.run([*extension, "build", "--split-platforms", "--source-dir", ROOT / "almagest",
                    "--output-dir", out], check=True)
    zips = sorted(out.glob("almagest-*.zip"))
    for path in zips:
        subprocess.run([*extension, "validate", path], check=True)
    return zips


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/build.py PATH_TO_BLENDER")
    build(sys.argv[1])
