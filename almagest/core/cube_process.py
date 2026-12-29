# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduce, stretch and place a cube.

The result array is indexed [x, y, z] = [NAXIS1, NAXIS2, NAXIS3] of the kept
axes, C-contiguous, float32, ready for openvdb.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

from . import AlmagestError, Cancelled, cube_io, cube_wcs

DEFAULT_BUDGET = 2**26          # voxels; 256 MB as float32
STRETCHES = ("LINEAR", "LOG", "ASINH")
LOG_A = 1000.0
ASINH_A = 0.1
REPORT_VERSION = 1


@dataclass
class Options:
    hdu: int = None             # needed when the file has several cubes
    voxel_budget: int = DEFAULT_BUDGET
    blocks: tuple = None        # (x, y, z) source voxels per output voxel; None: from the budget
    stretch: str = "LINEAR"
    low_percentile: float = 1.0
    high_percentile: float = 99.9
    size: float = 2.0           # Blender units along the longest axis that has a known scale
    depth: float = None         # Blender units along a spectral or unknown axis; required if there is one


@dataclass
class Plan:
    """What an import will cost, from the header alone."""
    source_shape: tuple
    source_bytes: int
    blocks: tuple
    shape: tuple
    result_bytes: int
    peak_bytes: int


@dataclass
class Grid:
    """Puts voxel centres in object space. The cube is centred on the origin."""
    source_shape: tuple
    blocks: tuple
    pixel_size: tuple           # Blender units per source pixel

    @property
    def voxel_size(self):
        return tuple(s * b for s, b in zip(self.pixel_size, self.blocks))

    @property
    def origin(self):
        """Centre of output voxel (0, 0, 0)."""
        return tuple(((b - 1) / 2 - (n - 1) / 2) * s
                     for n, b, s in zip(self.source_shape, self.blocks, self.pixel_size))

    def position(self, fits_pixel):
        """Position of a FITS pixel coordinate; the first pixel is (1, 1, 1)."""
        return tuple((p - 1 - (n - 1) / 2) * s
                     for p, n, s in zip(fits_pixel, self.source_shape, self.pixel_size))


@dataclass
class Cube:
    values: np.ndarray          # 0 to 1; 0 is also the background
    grid: Grid
    axes: cube_wcs.Axes
    report: dict


# ----------------------------------------------------------------- planning

def _reduced(shape, blocks):
    return tuple(-(-n // b) for n, b in zip(shape, blocks))


def choose_blocks(shape, budget, free_axis=None):
    """Smallest blocks that fit the budget.

    Axes with a common scale shrink together, so their voxels keep their
    proportions. A free (spectral) axis shrinks on its own; the longer group goes first.
    """
    if budget < 1:
        raise AlmagestError("The voxel budget must be at least 1.")
    groups = [[i for i in range(3) if i != free_axis]] + ([[free_axis]] if free_axis is not None else [])
    blocks = [1, 1, 1]
    while np.prod(_reduced(shape, blocks), dtype=object) > budget:
        out = _reduced(shape, blocks)
        for i in max(groups, key=lambda g: max(out[j] for j in g)):
            blocks[i] = min(blocks[i] + 1, shape[i])
    return tuple(blocks)


def make_plan(hdu_info, options, free_axis=None):
    shape = hdu_info.volume_shape
    if options.blocks is not None:
        if len(options.blocks) != 3 or any(int(b) != b or b < 1 for b in options.blocks):
            raise AlmagestError("Block sizes must be three whole numbers of at least 1.")
        blocks = tuple(min(int(b), n) for b, n in zip(options.blocks, shape))
    else:
        blocks = choose_blocks(shape, options.voxel_budget, free_axis)
    out = _reduced(shape, blocks)
    voxels = int(np.prod(out, dtype=object))
    slab = cube_io.slab_planes(hdu_info) * shape[0] * shape[1]
    # One slab raw and one scaled (up to 8 bytes), a few float64 planes, the
    # result, and the copy that the percentiles need.
    peak = slab * (abs(hdu_info.bitpix) // 8 + 8) + 40 * shape[0] * shape[1] + 8 * voxels
    return Plan(shape, hdu_info.source_bytes, blocks, out, 4 * voxels, peak)


def preview(hdu_info, options):
    """Axes and plan from the headers alone, before anything is loaded."""
    axes = cube_wcs.describe(hdu_info.header, hdu_info.shape, hdu_info.keep)
    return axes, make_plan(hdu_info, options, axes.free_axis)


def make_grid(plan, axes, options):
    if not (np.isfinite(options.size) and options.size > 0):
        raise AlmagestError("The size must be larger than 0.")
    free = axes.free_axis
    lengths = [n * s for n, s in zip(plan.source_shape, axes.sizes) if s is not None]
    scale = options.size / max(lengths)
    pixel = [s * scale if s is not None else None for s in axes.sizes]
    if free is not None:
        if options.depth is None or not (np.isfinite(options.depth) and options.depth > 0):
            what = "spectral" if axes.kinds[free] == cube_wcs.SPECTRAL else "of an unknown kind"
            raise AlmagestError(f"The {cube_wcs.AXES[free]} axis is {what}, so the file gives no physical length "
                                "for it. Set its depth in Blender units.")
        pixel[free] = options.depth / plan.source_shape[free]
    return Grid(plan.source_shape, plan.blocks, tuple(pixel))


# ---------------------------------------------------------------- averaging

class BlockAverager:
    """Mean of the finite voxels in each block; NaN where a block has none.

    Planes are always added one by one in the same order, so the result does not
    depend on how the cube was cut into slabs, not even in the last bit.
    """

    def __init__(self, shape, blocks):
        self.shape, self.blocks = shape, blocks
        self.out = np.empty(_reduced(shape, blocks), dtype=np.float32)
        self.starts = [np.arange(0, n, b) for n, b in zip(shape[:2], blocks[:2])]
        self.next_plane = 0
        self.not_a_number = self.infinite = 0
        self.low, self.high = np.inf, -np.inf               # of the valid source voxels
        self._clear()

    def _clear(self):
        size = (self.out.shape[1], self.out.shape[0])
        self.total, self.count = np.zeros(size), np.zeros(size, dtype=np.int64)

    def _blocks(self, plane):
        for axis, starts, block in ((1, self.starts[0], self.blocks[0]), (0, self.starts[1], self.blocks[1])):
            if block > 1:
                plane = np.add.reduceat(plane, starts, axis=axis)
        return plane

    def add(self, first_plane, slab):
        nx, ny, nz = self.shape
        if first_plane != self.next_plane or slab.shape[1:] != (ny, nx):
            raise AlmagestError("Internal error: the cube was read out of order.")
        for raw in slab:
            plane = raw.astype(np.float64)
            valid = np.isfinite(plane)
            good = int(np.count_nonzero(valid))
            if good < plane.size:
                nan = int(np.count_nonzero(np.isnan(plane)))
                self.not_a_number += nan
                self.infinite += plane.size - good - nan
                if good:
                    self.low = min(self.low, float(plane[valid].min()))
                    self.high = max(self.high, float(plane[valid].max()))
                plane[~valid] = 0.0
            else:
                self.low, self.high = min(self.low, float(plane.min())), max(self.high, float(plane.max()))
            self.total += self._blocks(plane)
            self.count += self._blocks(valid.astype(np.int64))
            self.next_plane += 1
            if self.next_plane % self.blocks[2] == 0 or self.next_plane == nz:
                with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
                    mean = self.total / self.count
                    # [y, x] to [x, y]: FITS axis 1 becomes X.
                    self.out[:, :, (self.next_plane - 1) // self.blocks[2]] = mean.T
                self._clear()

    def result(self):
        if self.next_plane != self.shape[2]:
            raise AlmagestError("Internal error: the cube was not read completely.")
        if self.low > self.high:
            raise AlmagestError("The cube has no valid voxels: every value is blank, NaN or infinite.")
        largest = max(abs(self.low), abs(self.high))
        limits = np.finfo(np.float32)
        if largest > float(limits.max) or 0 < largest < float(limits.tiny) * 1e6:
            raise AlmagestError(f"The values (largest {largest:g}) do not fit in 32-bit numbers. "
                                "Rescale the cube to another unit first.")
        return self.out


# --------------------------------------------------------------- stretching

def stretch(x, kind):
    """Map 0..1 to 0..1. Same formulas and constants as astropy.visualization
    LogStretch(a=1000) and AsinhStretch(a=0.1)."""
    if kind == "LINEAR":
        return x
    if kind == "LOG":
        return np.log1p(LOG_A * x) / np.log1p(LOG_A)
    if kind == "ASINH":
        return np.arcsinh(x / ASINH_A) / np.arcsinh(1 / ASINH_A)
    raise AlmagestError(f"Unknown stretch '{kind}'.")


def unstretch(y, kind):
    if kind == "LINEAR":
        return y
    if kind == "LOG":
        return np.expm1(y * np.log1p(LOG_A)) / LOG_A
    if kind == "ASINH":
        return ASINH_A * np.sinh(y * np.arcsinh(1 / ASINH_A))
    raise AlmagestError(f"Unknown stretch '{kind}'.")


def original_values(stored, low, high, kind):
    """Undo the stretch. Stored 0 and 1 are only bounds: values beyond the limits were clipped."""
    return low + unstretch(np.asarray(stored, dtype=np.float64), kind) * (high - low)


def find_limits(values, low_percentile, high_percentile):
    """Return ``(low, high, warnings)`` from the finite values."""
    if not 0 <= low_percentile < high_percentile <= 100:
        raise AlmagestError("The percentiles must satisfy 0 <= low < high <= 100.")
    finite = values[np.isfinite(values)]
    low, high = (float(v) for v in np.percentile(finite, (low_percentile, high_percentile), overwrite_input=True))
    if high > low:
        return low, high, []
    low, high = float(finite.min()), float(finite.max())
    if high > low:
        return low, high, ["Both percentiles have the same value, so the full range is used instead."]
    return low, high, ["Every valid voxel has the same value. They are all stored as 1."]


def apply_stretch(values, low, high, kind):
    """Stretch in place, invalid voxels to 0. Return counts of the output voxels."""
    counts = dict.fromkeys(("empty", "below", "above"), 0)
    for part in values:                                     # one X layer at a time, to save memory
        x = part.astype(np.float64)
        empty = ~np.isfinite(x)
        x[empty] = low
        counts["empty"] += int(np.count_nonzero(empty))
        counts["below"] += int(np.count_nonzero(x < low))
        counts["above"] += int(np.count_nonzero(x > high))
        if high > low:
            x = stretch(np.clip((x - low) / (high - low), 0, 1), kind)
        else:
            x[:] = 1.0
        x[empty] = 0.0
        part[...] = x
    return counts


# ------------------------------------------------------------------- report

def reconcile(report):
    source, out = report["source_voxels"], report["output_voxels"]
    if source["total"] != source["valid"] + sum(report["invalid"].values()):
        raise AlmagestError("Internal error: the source voxels do not add up.")
    if out["total"] != out["with data"] + out["empty, set to background"]:
        raise AlmagestError("Internal error: the output voxels do not add up.")


def to_json(report):
    return json.dumps(report, indent=2, ensure_ascii=False)


def _size(shape):
    return " x ".join(map(str, shape))


def facts(r):
    """``[(label, text)]`` for the report. Other kinds of import bring their own."""
    return (list(map(tuple, r["facts"])) if "facts" in r else _cube_facts(r)) + _splat_facts(r)


def _cube_facts(r):
    unit = f" {r['unit']}" if r["unit"] else ""
    rows = [("File", r["file"]), ("HDU", f"{r['hdu']} {r['hdu_name']}".strip()), ("Type", r["label"]),
            ("Unit", r["unit"] or "not given"), ("FITS axes to X, Y, Z", ", ".join(map(str, r["fits_axes"]))),
            ("Source size", _size(r["source_shape"])), ("Volume size", _size(r["shape"])),
            ("Averaged blocks", _size(r["blocks"])),
            ("Source range", f"{r['source_range'][0]:g} to {r['source_range'][1]:g}{unit}"),
            ("Stretch", r["stretch"].lower()),
            ("Percentiles", f"{r['percentiles'][0]:g} to {r['percentiles'][1]:g}"),
            ("Stored 0 to 1 means", f"{r['limits'][0]:g} to {r['limits'][1]:g}{unit}"),
            ("Pixel size", ", ".join(f"{s:g}" for s in r["pixel_size"]) + " Blender units")]
    sky, spectral = r["sky"], r["spectral"]
    if sky:
        rows += [("Centre", "{:.6f}, {:.6f} deg".format(*sky["centre_deg"]) + f" ({sky['frame']})"),
                 ("Sky pixel", "{:g} x {:g} arcsec, at the centre".format(*sky["pixel_arcsec"])),
                 (f"{sky['east_name']} increases", f"towards {sky['east_towards']}"),
                 ("North", f"towards {sky['north_towards']}"),
                 ("As on the sky", f"seen from {sky['as_on_the_sky_from']}, mirrored from the other side")]
    if spectral and spectral["first"] is not None:
        rows.append((f"{spectral['axis']} axis", f"{spectral['name'] or 'spectral'}, {spectral['first']:g} to "
                                                 f"{spectral['last']:g} {spectral['unit']}".rstrip()))
    return rows


def _splat_facts(r):
    rows = []
    if "splats" in r:
        s = r["splats"]
        rows += [("Gaussian splats", f"{s['cells']['splats']:,}, calculated from the values"),
                 ("Splat cell", ", ".join(f"{c:g}" for c in s["cell_size"]) + " Blender units"),
                 ("Splat size (sigma)", f"{s['sigma']:g} Blender units"),
                 ("Light kept", f"{s['light_kept']:.1%} of the volume's")]
    return rows


def count_sections(r):
    """``[(title, {label: count})]`` for the report."""
    rows = list(map(tuple, r["counts"])) if "counts" in r else [
        ("Source voxels", {**r["source_voxels"], **r["invalid"]}), ("Volume voxels", r["output_voxels"])]
    if "splats" in r:
        rows.append(("Splat cells", r["splats"]["cells"]))
    return rows


def to_text(r):
    title = r.get("title", "ALMAGEST CUBE IMPORT REPORT")
    lines = [title, "=" * len(title), ""]
    lines += [f"{label + ':':<24}{value}" for label, value in facts(r)]
    for title, counts in count_sections(r):
        lines += ["", title] + [f"  {n:>16,}  {label}" for label, n in counts.items()]
    for title, texts in (("Notes", r["notes"]), ("Warnings", r["warnings"])):
        if texts:
            lines += ["", title] + [f"  - {t}" for t in texts]
    return "\n".join(lines + [""])


# ------------------------------------------------------------------- import

def import_cube(path, options=None, progress=lambda *_: None, cancelled=lambda: False, temp_dir=None, planes=None):
    """Read, reduce, stretch and place one cube.

    progress(stage, fraction). planes: planes per slab, only for tests.
    """
    options = options or Options()
    if options.stretch not in STRETCHES:
        raise AlmagestError(f"Unknown stretch '{options.stretch}'.")
    if not 0 <= options.low_percentile < options.high_percentile <= 100:
        raise AlmagestError("The percentiles must satisfy 0 <= low < high <= 100.")

    def check():
        if cancelled():
            raise Cancelled()

    progress("Reading headers", 0.0)
    info = cube_io.inspect(path)
    hdu = cube_io.select(info, options.hdu)
    with cube_io.plain_file(info, lambda f: progress("Decompressing", f), cancelled, temp_dir) as plain:
        with cube_io.open_cube(plain, hdu, planes) as (header, hdul, slabs):
            axes = cube_wcs.describe(header, hdu.shape, hdu.keep, hdul)
            plan = make_plan(hdu, options, axes.free_axis)
            grid = make_grid(plan, axes, options)
            averager = BlockAverager(plan.source_shape, plan.blocks)
            for z, slab in slabs():
                check()
                averager.add(z, slab)
                progress("Reading cube", averager.next_plane / plan.source_shape[2])
            bad_blank = hdu.bitpix < 0 and not hdu.compressed and "BLANK" in header
    check()
    values = averager.result()
    progress("Stretching", 0.0)
    low, high, warnings = find_limits(values, options.low_percentile, options.high_percentile)
    check()
    counts = apply_stretch(values, low, high, options.stretch)

    if bad_blank:
        warnings.append("BLANK is only valid for integer images, so it is ignored here.")
    if 1 in plan.source_shape:
        warnings.append("The cube is only one voxel thick along an axis.")
    notes = list(axes.notes)
    if len(hdu.shape) == 4:
        dropped = next(i for i in range(4) if i not in hdu.keep) + 1
        notes.append(f"FITS axis {dropped} has length 1 and was dropped.")
    if max(plan.blocks) > 1:
        notes.append("Each volume voxel is the mean of the valid source voxels in its block.")
        if any(n % b for n, b in zip(plan.source_shape, plan.blocks)):
            notes.append("The blocks do not divide the cube evenly, so the last block on an axis is smaller.")
    total = int(np.prod(plan.source_shape, dtype=object))
    invalid = {"blank" if hdu.bitpix > 0 else "NaN": averager.not_a_number, "infinite": averager.infinite}
    report = {
        "report_version": REPORT_VERSION, "file": os.path.basename(path), "hdu": hdu.index, "hdu_name": hdu.name,
        "label": axes.label, "unit": hdu.unit, "fits_axes": [i + 1 for i in hdu.keep],
        "axis_names": list(axes.names), "source_shape": list(plan.source_shape), "shape": list(plan.shape),
        "blocks": list(plan.blocks), "source_range": [averager.low, averager.high],
        "stretch": options.stretch, "percentiles": [options.low_percentile, options.high_percentile],
        "limits": [low, high], "pixel_size": list(grid.pixel_size), "sky": axes.sky, "spectral": axes.spectral,
        "source_voxels": {"total": total, "valid": total - sum(invalid.values())}, "invalid": invalid,
        "output_voxels": {"total": values.size, "with data": values.size - counts["empty"],
                          "empty, set to background": counts["empty"],
                          "clipped to the lower limit": counts["below"],
                          "clipped to the upper limit": counts["above"]},
        "notes": notes, "warnings": warnings}
    reconcile(report)
    progress("Stretching", 1.0)
    return Cube(values, grid, axes, report)
