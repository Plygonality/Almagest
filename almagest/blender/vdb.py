# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a cube as an OpenVDB file. No bpy here: this runs in a worker thread."""

import json
import os
import shutil

import numpy as np

from ..core import AlmagestError, Cancelled

GRID = "density"
DISK_MARGIN = 50 * 1024 * 1024


def free_name(folder, stem):
    """A new file name: other scenes may still use an existing one."""
    for i in range(10000):
        path = os.path.join(folder, f"{stem}_{i:03}.vdb" if i else f"{stem}.vdb")
        if not os.path.exists(path):
            return path
    raise AlmagestError(f"Too many VDB files named '{stem}' in {folder}.")


def grid_names(count):
    return [f"element_{i + 1}" for i in range(count)]


def make_grids(cube):
    if cube.values.ndim == 3:
        return [make_grid(cube, cube.values, GRID)]
    return [make_grid(cube, v, name) for v, name in zip(cube.values, grid_names(len(cube.values)))]


def make_grid(cube, values, name):
    import openvdb
    grid = openvdb.FloatGrid(0.0)
    # Zeros become empty space. OpenVDB silently misplaces voxels of a non-contiguous array.
    grid.copyFromArray(np.ascontiguousarray(values, dtype=np.float32))
    (sx, sy, sz), (x, y, z) = cube.grid.voxel_size, cube.grid.origin
    grid.transform = openvdb.createLinearTransform([[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [x, y, z, 1]])
    grid.name = name
    grid.gridClass = openvdb.GridClass.FOG_VOLUME
    r = cube.report
    grid.updateMetadata({
        "alm_label": r["label"], "alm_unit": r["unit"], "alm_stretch": r["stretch"],
        "alm_low": r["limits"][0], "alm_high": r["limits"][1],
        "alm_source_min": r["source_range"][0], "alm_source_max": r["source_range"][1],
        "alm_report": json.dumps(r, ensure_ascii=True)})
    return grid


def read(path):
    """``(values, voxel size, origin)`` of a file that write() made."""
    import openvdb
    try:
        grids = {g.name: g for g in openvdb.readAll(path)[0]}
        grid = grids.get(GRID) or grids[grid_names(1)[0]]
    except Exception as e:
        raise AlmagestError(f"Cannot read the VDB file {path}: {e}") from e
    r = json.loads(grid["alm_report"])
    parts = [grid] if GRID in grids else [grids[name] for name in grid_names(len(r["elements"]))]
    values = np.zeros((len(parts), *r["shape"]), np.float32)
    for part, out in zip(parts, values):
        part.copyToArray(out)
    values = values[0] if GRID in grids else values
    origin = grid.transform.indexToWorld((0, 0, 0))
    corner = grid.transform.indexToWorld((1, 1, 1))
    return values, tuple(b - a for a, b in zip(origin, corner)), tuple(origin)


def write(cube, folder, stem, cancelled=lambda: False):
    """Write a new file and return its path. A failure leaves no file behind."""
    import openvdb

    def check():
        if cancelled():
            raise Cancelled()

    new_folder = not os.path.isdir(folder)
    part = None
    try:
        os.makedirs(folder, exist_ok=True)
        needed, free = cube.values.nbytes + DISK_MARGIN, shutil.disk_usage(folder).free
        if free < needed:
            raise AlmagestError(f"Not enough disk space for the VDB file in {folder}: up to {needed / 1e9:.1f} GB "
                                f"needed, {free / 1e9:.1f} GB free.")
        path = free_name(folder, stem)
        part = path + ".part"
        grids = make_grids(cube)
        check()
        try:
            openvdb.write(part, grids=grids)
        except Exception as e:                  # openvdb raises its own C++ exception types
            raise AlmagestError(f"Cannot write the VDB file in {folder}: {e}") from e
        check()
        os.replace(part, path)
        return path
    except BaseException as e:
        if part and os.path.exists(part):
            os.remove(part)
        if new_folder:
            remove_empty(folder)
        if isinstance(e, OSError):
            raise AlmagestError(f"Cannot write to {folder}: {e}") from e
        raise


def remove_empty(folder):
    try:
        os.rmdir(folder)
    except OSError:
        pass            # not empty, or never made
