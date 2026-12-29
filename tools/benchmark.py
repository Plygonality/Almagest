"""Time full imports in Blender, with synthetic data.

    python tools/benchmark.py PATH_TO_BLENDER

Needs a built zip (tools/build.py). Each case runs in a fresh Blender with a
temporary profile. "Peak" is the peak memory of the whole Blender process;
"added" is how much of it the import caused.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STARS = (10_000, 100_000, 1_000_000)
CUBES = (128, 256, 512)
COLUMNS = ("source_id,ra,dec,parallax,parallax_error,distance_gspphot,phot_g_mean_mag,bp_rp,ruwe,ref_epoch,"
           "tentative_parallax_bias,teff,logg,mh,ag,ebpminrp,astrometry_origin,ap_origin")

INSIDE = r'''
import json, os, sys, time
import bpy

def peak():
    if sys.platform == "darwin":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.name != "nt":
        return int(next(l for l in open("/proc/self/status") if l.startswith("VmHWM")).split()[1]) * 1024
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(f"f{i}", ctypes.c_size_t) for i in range(8)]
    c = Counters(cb=ctypes.sizeof(Counters))
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.f0

path, folder = sys.argv[-2:]
before, start = peak(), time.perf_counter()
if path.endswith(".csv"):
    bpy.ops.almagest.import_gaia(filepath=path)
    size = len(bpy.context.object.data.points)
else:
    bpy.ops.almagest.import_cube(filepath=path, folder=folder, voxel_budget=1000)
    size = json.loads(bpy.context.object["alm_report"])["shape"]
    assert bpy.context.object.data.grids["density"].load()
seconds = time.perf_counter() - start
print("RESULT" + json.dumps([seconds, before, peak(), size]))
'''


def write_stars(path, n):
    """Synthetic DR4 rows; every row passes the import filters."""
    rng = np.random.default_rng(n)
    with open(path, "w", encoding="ascii") as f:
        f.write(COLUMNS + "\n")
        for start in range(0, n, 100_000):
            m = min(100_000, n - start)
            r = rng.random((m, 14)).tolist()
            f.writelines(
                f"{4_000_000_000_000_000_001 + (start + i) * 977},{a * 360:.12f},{b * 180 - 90:.12f},{1 + c * 9:.6f},"
                f"{.01 + d * .05:.6f},{100 + e * 900:.3f},{5 + g * 10:.6f},{h * 2:.6f},{.8 + j * .5:.4f},2017.5,"
                f"{-k * .05:.6f},{3500 + l * 8000:.1f},{1 + o * 4:.4f},{-p:.4f},{q:.4f},{q / 2:.4f},gaia_source,gspphot\n"
                for i, (a, b, c, d, e, g, h, j, k, l, o, p, q, _) in enumerate(r))


def main(blender):
    package = next((ROOT / "build").glob(f"almagest-*{dict(win32='windows', darwin='macos').get(sys.platform, 'linux')}*.zip"), None)
    if not package:
        raise SystemExit("Build first: python tools/build.py PATH_TO_BLENDER")
    from astropy.io import fits
    print(f"{platform.system()} {platform.release()}, {os.cpu_count()} CPU threads, {platform.processor()}\n")
    print(f"{'Synthetic input':<22}{'File':>9}{'Time':>9}{'Added':>10}{'Peak':>10}")
    with tempfile.TemporaryDirectory(prefix="almagest_bench_", ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        env = os.environ | {"BLENDER_USER_RESOURCES": str(folder / "profile")}
        subprocess.run([blender, "--factory-startup", "--command", "extension", "install-file", "-r", "user_default",
                        "--enable", package], check=True, env=env, capture_output=True)
        script = folder / "inside.py"
        script.write_text(INSIDE)
        for kind, size in [("stars", n) for n in STARS] + [("cube", n) for n in CUBES]:
            path = folder / ("stars.csv" if kind == "stars" else "cube.fits")
            if kind == "stars":
                write_stars(path, size)
            else:
                data = np.random.default_rng(size).gamma(1.0, 1.0, (size,) * 3).astype(">f4")
                fits.PrimaryHDU(data).writeto(path, overwrite=True)
                del data
            out = subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1", "--addons",
                                  "bl_ext.user_default.almagest", "--python", script, "--", path, folder / "vdb"],
                                 env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT")), None)
            if out.returncode or not line:
                raise SystemExit(out.stdout[-3000:] + out.stderr[-3000:])
            seconds, before, peak, result = json.loads(line[6:])
            if result != (size if kind == "stars" else [size] * 3):
                raise SystemExit(f"Wrong result size: {result}")
            name = f"{size:,} stars, CSV" if kind == "stars" else f"{size}^3 cube, FITS"
            print(f"{name:<22}{path.stat().st_size / 1e6:>6.0f} MB{seconds:>7.1f} s{(peak - before) / 1e6:>7,.0f} MB"
                  f"{peak / 1e6:>7,.0f} MB", flush=True)
            path.unlink()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
