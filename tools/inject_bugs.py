"""Prove that the tests work: put known bugs into copies of the code.

    python tools/inject_bugs.py PATH_TO_BLENDER

Each bug must make at least one test fail. Your own files are never changed.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# name: (file, correct code, bug)
BUGS = {
    "bias added instead of subtracted": (
        "core/astrometry.py", "parallax - np.where(null, 0.0, bias)", "parallax + np.where(null, 0.0, bias)"),
    "FITS axes not reversed": (
        "core/cube_process.py", "        return self.out\n",
        "        return np.ascontiguousarray(self.out.transpose(2, 1, 0))\n"),
    "inverse-square falloff applied twice": (
        "blender/nodes_stars.py", "pick(6, seen, luminosity)", "pick(6, seen, seen)"),
    "splat light not matched to the cell": (
        "core/splats.py", "/ (2 * np.pi * self.sigma**2)", "/ (np.pi * self.sigma**2)"),
    "falling velocities read as rising": (
        "core/elements.py", "rising = own[-1] > own[0]", "rising = True"),
    "larger voxels make points brighter": (
        "core/points.py", " * (cell / voxel)**3", ""),
    "dust map interpolated backwards": (
        "core/healpix.py", "weights[2 * k + 1] = 1 - f, f", "weights[2 * k + 1] = f, 1 - f"),
    "source_id stored as float": (
        "core/source_id.py", "ids.astype(np.int64).view(np.uint64)",
        "ids.astype(np.float64).astype(np.int64).view(np.uint64)"),
}


def run(name, blender, folder):
    copy = Path(folder) / re.sub(r"\W+", "_", name)
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "build", "__pycache__", ".pytest_cache"))
    if name in BUGS:
        file, correct, bug = BUGS[name]
        path = copy / "almagest" / file
        text = path.read_text(encoding="utf-8")
        if text.count(correct) != 1:
            raise SystemExit(f"Update tools/inject_bugs.py: '{correct}' is not in {file} exactly once.")
        path.write_text(text.replace(correct, bug), encoding="utf-8")
    # The core tests first; run_tests.py stops there if they fail.
    result = subprocess.run([sys.executable, copy / "run_tests.py", blender], capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    failed = re.findall(r"^FAILED (?:\S+::)?(test_\S+)", result.stdout, re.M)
    return result.returncode, failed, result.stdout + result.stderr


def main(blender):
    names = ["no bug", *BUGS]
    with tempfile.TemporaryDirectory(prefix="almagest_bugs_", ignore_cleanup_errors=True) as folder, \
            ThreadPoolExecutor(3) as pool:
        results = dict(zip(names, pool.map(lambda n: run(n, blender, folder), names)))
    code, failed, output = results.pop("no bug")
    if code:
        raise SystemExit(f"The tests already fail without a bug:\n{output[-3000:]}")
    print("no bug: all tests pass")
    survived = []
    for name, (code, failed, output) in results.items():
        # A crash or a failed build is not a test that caught the bug.
        if not failed:
            survived.append(name)
            print(output[-2000:])
        print(f"{name}: {'caught by ' + str(len(failed)) + ' tests: ' + ', '.join(failed) if failed else 'NOT CAUGHT'}")
    raise SystemExit(1 if survived else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
