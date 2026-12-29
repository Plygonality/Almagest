# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a table of 3D points with one to three measured values, as splats or as a volume.

The points keep their measured positions. A point becomes one splat, or is added to one voxel.
"""

import os
from dataclasses import dataclass

import numpy as np

from . import AlmagestError, Cancelled, astrometry, catalog_io, cube_process, elements, splats

XYZ, SKY = "XYZ", "SKY"
BRIGHTNESS, RATIOS = "BRIGHTNESS", "RATIOS"
PEAK = 0.3                      # opacity of the brightest points at strength 1: our choice
DEFAULT_BUDGET = 2**25


@dataclass
class Table:
    paths: list
    names: list                 # every column, as shown to the user
    where: dict                 # name: (file number, column name or index)
    units: dict
    infos: list                 # one catalog_io.FileInfo per file, or None for a FITS image


@dataclass
class Options:
    mode: str = XYZ
    x: str = ""                 # or right ascension
    y: str = ""                 # or declination
    z: str = ""                 # or distance
    values: tuple = ()          # one to three columns
    names: tuple = ()           # of the elements
    meaning: str = BRIGHTNESS   # RATIOS: total, then second/first and third/first
    size: float = 2.0           # XYZ: Blender units along the longest axis
    units_per_parsec: float = 1.0
    frame: str = "ICRS"
    stretch: str = "ASINH"
    high_percentile: float = 99.0
    point_size: float = 1.0     # times the usual distance between points
    voxel_budget: int = DEFAULT_BUDGET


# ------------------------------------------------------------------- columns

def _image_columns(path):
    """A FITS image of n rows and a few numbers per row, or None if the file is something else."""
    from astropy.io import fits
    if catalog_io._sniff(path) != "FITS":
        return None
    with fits.open(path) as hdul:
        if catalog_io._fits_tables(hdul):
            return None
        h = hdul[0].header
        if h["NAXIS"] == 2 and 4 <= h["NAXIS1"] <= 64 and h["NAXIS2"] > h["NAXIS1"]:
            return int(h["NAXIS1"])
    return None


def inspect(paths):
    """List the columns of one or more files that describe the same points."""
    if not paths:
        raise AlmagestError("Choose a file.")
    table = Table(list(paths), [], {}, {}, [])
    stems = [os.path.basename(p).split(".")[0] for p in paths]
    for i, path in enumerate(paths):
        if not os.path.isfile(path):
            raise AlmagestError(f"File not found: {path}")
        count = _image_columns(path)
        if count:
            table.infos.append(None)
            columns, units = [(f"column {k + 1}", k) for k in range(count)], {}
        else:
            info = catalog_io.inspect(path)
            table.infos.append(info)
            columns, units = [(n, n) for n in info.names], info.units
        for name, key in columns:
            shown = f"{stems[i]}: {name}" if len(paths) > 1 else name
            if shown in table.where:
                raise AlmagestError(f"Two files have the same name: {stems[i]}.")
            table.names.append(shown)
            table.where[shown] = (i, key)
            if name in units:
                table.units[shown] = units[name]
    return table


def guess(table):
    """Columns with an obvious name: ``(mode, x, y, z)``. Never a guess from the order."""
    first = {}
    for shown, (i, key) in table.where.items():
        if i == 0 and isinstance(key, str):
            first.setdefault(key.lower(), shown)

    def find(*names):
        return next((first[n] for n in names if n in first), "")

    xyz = [find("x", "x_pc"), find("y", "y_pc"), find("z", "z_pc")]
    sky = [find("ra", "raj2000", "ra_icrs"), find("dec", "dej2000", "de_icrs", "decj2000"),
           find("distance", "dist", "distance_pc", "d")]
    return (SKY, *sky) if all(sky) and not all(xyz) else (XYZ, *xyz)


def _load(table, wanted, progress, cancelled):
    """``{shown name: float64 array}``; the files must agree on the points."""
    from astropy.io import fits
    out, rows = {}, None
    home = table.where[wanted[0]][0]    # the file with the positions goes first, to compare the others with it
    for i in sorted(range(len(table.paths)), key=lambda i: i != home):
        path, info = table.paths[i], table.infos[i]
        mine = {shown: table.where[shown][1] for shown in wanted if table.where[shown][0] == i}
        same = {}                       # position columns of the home file that this file has as well
        if i != home and mine:
            for shown in wanted[:3]:
                j, key = table.where[shown]
                twin = next((s for s, w in table.where.items() if w == (i, key)), None)
                if j == home and twin:
                    same[twin] = shown
                    mine[twin] = key
        if not mine:
            continue
        if info is None:
            with fits.open(path) as hdul:
                data = np.asarray(hdul[0].data)
            got = {shown: data[:, k].astype(np.float64) for shown, k in mine.items()}
        else:
            got = catalog_io.load(info, mine, progress, cancelled)
        if cancelled():
            raise Cancelled()
        n = len(next(iter(got.values())))
        if rows is not None and n != rows:
            raise AlmagestError(f"The files do not describe the same points: {rows:,} and {n:,} rows.")
        rows = n
        for twin, shown in same.items():
            if not np.array_equal(got[twin], out[shown], equal_nan=True):
                raise AlmagestError(f"The files do not describe the same points: '{twin}' and '{shown}' differ.")
        out.update({k: v for k, v in got.items() if k in wanted})
    return out


def spacing(positions, sample=400, seed=0):
    """Median distance from a point to its nearest neighbour, from a fixed random sample."""
    n = len(positions)
    if n < 2:
        return 0.0
    chosen = np.random.default_rng(seed).choice(n, min(sample, n), replace=False)
    nearest = np.empty(len(chosen))
    p = positions.astype(np.float64)
    for k, i in enumerate(chosen):
        d2 = ((p - p[i])**2).sum(1)
        d2[d2 == 0] = np.inf            # itself, and points at exactly the same place
        nearest[k] = d2.min()
    nearest = np.sqrt(nearest[np.isfinite(nearest)])
    return float(np.median(nearest)) if len(nearest) else 0.0


# ------------------------------------------------------------------- import

def import_points(paths, options, as_splats, budget=splats.DEFAULT_BUDGET, progress=lambda *_: None,
                  cancelled=lambda: False):
    """Return ``(cube, splats or None)``. The cube holds the voxels, or only the report."""
    if options.stretch not in cube_process.STRETCHES:
        raise AlmagestError(f"Unknown stretch '{options.stretch}'.")
    table = inspect(paths)
    chosen = [v for v in options.values if v]
    labels = ("X", "Y", "Z") if options.mode == XYZ else ("Right ascension", "Declination", "Distance")
    for label, name in zip(labels, (options.x, options.y, options.z)):
        if not name:
            raise AlmagestError(f"Choose the column for {label}.")
    if not 1 <= len(chosen) <= elements.MOST:
        raise AlmagestError(f"Choose one to {elements.MOST} value columns.")
    if options.meaning == RATIOS and len(chosen) < 2:
        raise AlmagestError("Ratios need the total and at least one ratio column.")
    wanted = [options.x, options.y, options.z, *chosen]
    for name in wanted:
        if name not in table.where:
            raise AlmagestError(f"Column '{name}' is not in the file.")
    if len(set(wanted)) < len(wanted):
        raise AlmagestError("The same column is chosen twice.")
    for number, name in ((options.size, "size"), (options.units_per_parsec, "units per parsec"),
                         (options.point_size, "point size")):
        if not (np.isfinite(number) and number > 0):
            raise AlmagestError(f"The {name} must be larger than 0.")
    progress("Reading table", 0.0)
    data = _load(table, wanted, lambda f: progress("Reading table", f), cancelled)
    p, values = np.stack([data[c] for c in wanted[:3]], 1), np.stack([data[c] for c in chosen])

    # Which rows can be used. One reason per row.
    excluded, keep = {}, np.ones(len(p), bool)

    def drop(bad, reason):
        n = int(np.count_nonzero(bad & keep))
        if n:
            excluded[reason] = n
        keep[bad] = False

    drop(~np.isfinite(p).all(1), "position missing")
    if options.mode == SKY:
        drop(p[:, 2] <= 0, "distance zero or negative")
        drop(np.abs(p[:, 1]) > 90, "declination outside -90 to 90")
    drop(~np.isfinite(values).all(0), "value missing")
    if options.meaning == RATIOS:
        drop((values < 0).any(0), "total or ratio negative")
    total_rows, p, values = len(p), p[keep], values[:, keep]
    if not len(p):
        raise AlmagestError("No points left. " + "; ".join(f"{n:,} rows: {r}" for r, n in excluded.items()) + ".")

    notes, problems = [], []
    names = [(options.names[i].strip() if i < len(options.names) else "") or f"Element {i + 1}"
             for i in range(len(chosen))]
    if options.meaning == RATIOS:
        parts = np.concatenate([np.ones((1, len(p))), values[1:]])
        values = values[0] * parts / parts.sum(0)
        notes.append(f"{chosen[0]} is read as the total of all elements, and the other columns as their ratio to "
                     f"{names[0]}. The brightness of each element is calculated from that.")

    # Place
    if options.mode == SKY:
        factor = [_to(table.units.get(c), u, c) for c, u in zip(wanted[:3], ("deg", "deg", "pc"))]
        ra, dec, d = (p * factor).T
        xyz = astrometry.icrs_to_xyz(ra, dec, d)
        if options.frame == "GALACTIC":
            xyz = astrometry.icrs_to_galactic_xyz(xyz)
        scale = options.units_per_parsec
    else:
        xyz, extent = p, np.ptp(p, axis=0).max()
        if extent <= 0:
            raise AlmagestError("All points are at the same place.")
        scale = options.size / extent
    middle = (xyz.min(0) + xyz.max(0)) / 2
    local = ((xyz - middle) * scale).astype(np.float32)
    location = [float(v) for v in middle * scale] if options.mode == SKY else None
    progress("Measuring spacing", 0.0)
    near = spacing(local)
    if near == 0:
        near = max(options.size, 1e-3) / 100
        problems.append("The distance between points could not be measured, so their size is a guess.")
    cell = near * options.point_size
    if cancelled():
        raise Cancelled()

    # Brightness: 0 stays 0, and all elements share one scale when they come from one total.
    negative = [int(np.count_nonzero(v < 0)) for v in values]
    values = np.maximum(values, 0)
    highs = [float(np.percentile(v[v > 0], options.high_percentile)) if (v > 0).any() else 0.0 for v in values]
    if options.meaning == RATIOS:
        highs = [max(highs)] * len(highs)
    if not any(highs):
        raise AlmagestError("Every value is zero or negative.")
    above = [int(np.count_nonzero(v > h)) if h else 0 for v, h in zip(values, highs)]
    values = np.stack([cube_process.stretch(np.clip(v / h, 0, 1), options.stretch) if h else v * 0
                       for v, h in zip(values, highs)]).astype(np.float32)
    dark = int(np.count_nonzero(values.sum(0) == 0))

    result, cube_values, grid, shape = None, None, None, None
    # Strength 1 gives the brightest points the opacity PEAK.
    k = splats.SIGMA * cell
    strength = -np.log1p(-PEAK) / (cell**3 / (2 * np.pi * k**2))
    light = float(values.sum(dtype=np.float64))
    if as_splats:
        total = values.sum(0)
        order = np.argsort(-total, kind="stable")[:min(budget, len(total) - dark)]
        order.sort()
        result = splats.Splats(local[order], total[order], (cell,) * 3, {}, values[:, order], regular=False)
        cells = {"total": len(total), "splats": len(order), "too faint for the budget, left out":
                 len(total) - dark - len(order), "without light": dark}
        result.report = {"cells": cells, "cell_size": [cell] * 3, "sigma": result.sigma, "budget": budget,
                         "light_kept": float(total[order].sum(dtype=np.float64)) / light}
        notes.append("Every splat is one point of the table, at its measured position.")
        shape = [len(order)]
    else:
        voxel = max(cell, _fit(np.ptp(local, axis=0), options.voxel_budget))
        size = np.maximum(np.ceil(np.ptp(local, axis=0) / voxel).astype(int) + 3, 3)
        origin = -(size - 1) / 2 * voxel
        index = np.rint((local - origin) / voxel).astype(np.int64)
        flat = np.ravel_multi_index(tuple(index.T), tuple(size))
        # The light of a point fills one voxel: a larger voxel gets a lower density.
        cube_values = np.stack([np.bincount(flat, v, int(size.prod())).reshape(size) * (cell / voxel)**3
                                for v in values.astype(np.float64)]).astype(np.float32)
        grid = cube_process.Grid(tuple(map(int, size)), (1, 1, 1), (voxel,) * 3)
        notes.append("Every voxel holds the sum of the points inside it. This moves a point by at most half a voxel.")
        shape = [int(n) for n in size]
    notes += ["The size of a point is chosen from the distance between the points. It is not measured.",
              "The colours stand for the values. They are chosen, not what the eye would see."]

    facts = [("File", ", ".join(os.path.basename(f) for f in paths)),
             *((label, name) for label, name in zip(labels, wanted[:3]))]
    if options.mode == SKY:
        facts += [("Axes", options.frame), ("Units per parsec", f"{scale:g}")]
    else:
        facts.append(("Scale", f"1 unit in the file = {scale:.6g} Blender units"))
    facts += [("Distance between points", f"{near:.4g} Blender units, median"), ("Stretch", options.stretch.lower()),
              ("High percentile", f"{options.high_percentile:g}")]
    if not as_splats:
        facts.append(("Voxels", f"{cube_process._size(shape)}, {voxel:.4g} Blender units each"))
    sections = [("Rows", {"read": total_rows, "used": len(p), **excluded})]
    if total_rows != len(p) + sum(excluded.values()):
        raise AlmagestError("Internal error: the rows do not add up.")
    described = []
    for i, (name, column, high) in enumerate(zip(names, chosen, highs)):
        facts.append((name, f"{column}, 0 to 1 means 0 to {high:g}"))
        sections.append((name, {"negative, set to 0": negative[i], "clipped to the upper limit": above[i]}))
        described.append({"name": name, "colour": elements.COLOURS[i], "strength": 1.0, "limits": [0.0, high],
                          "unit": table.units.get(column, ""), "rest": ""})
    report = {
        "report_version": cube_process.REPORT_VERSION, "kind": "points", "title": "ALMAGEST POINTS IMPORT REPORT",
        "file": os.path.basename(paths[table.where[options.x][0]]), "label": "3D point table", "unit": table.units.get(chosen[0], ""),
        "facts": facts, "counts": sections, "shape": shape, "stretch": options.stretch,
        "percentiles": [0, options.high_percentile], "limits": [0.0, highs[0]], "source_range": [0.0, highs[0]],
        "strength": strength, "sky": None, "spectral": None, "notes": notes, "warnings": problems}
    if len(described) > 1:
        report["elements"] = described
    if location:
        report["location"] = location
    if result:
        report["splats"] = result.report
        report["notes"].append(splats.LEVEL_NOTE)
    if len(described) == 1:             # one value: colours as for any cube
        if result:
            result.channels = None
        else:
            cube_values = cube_values[0]
    return cube_process.Cube(cube_values, grid, None, report), result


def _fit(extent, budget):
    """The voxel size at which a box of this extent, with its margin, uses the budget."""
    if budget < 27:
        raise AlmagestError("The voxel budget must be at least 27.")
    low, high = 0.0, float(extent.max()) or 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if np.prod(np.ceil(extent / middle) + 3) > budget:
            low = middle
        else:
            high = middle
    return high


def _to(unit, target, name):
    from astropy import units as u
    if not unit:
        return 1.0
    try:
        return float(u.Unit(unit).to(u.Unit(target)))
    except (ValueError, TypeError) as e:
        raise AlmagestError(f"Column '{name}' has unit '{unit}', which cannot be converted to {target}.") from e
