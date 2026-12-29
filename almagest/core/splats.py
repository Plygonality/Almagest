# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a cube into Gaussian splats, calculated from the values. Nothing is trained.

The volume emits light: a view ray collects tau = strength * sum(value * length).
A splat is drawn as alpha * exp(-r^2 / (2 sigma^2)), and overlapping splats of one
colour give colour * (1 - product(1 - alpha)). With alpha = 1 - exp(-peak), where
peak is the tau through the centre of the splat, that is close to
colour * (1 - exp(-tau)): equal to the volume where it is faint, levelling off
where it is bright, and the same from every side. With several colours, the ones in
front count more.

A splat has one opacity for all directions. A stretched splat would therefore
collect a different amount of light from each side, so all splats here are round.
Long voxels are first cut into about cubic cells.
"""

from dataclasses import dataclass

import numpy as np

from . import AlmagestError, Cancelled

DEFAULT_BUDGET = 500_000
SIGMA = 0.6                 # in cell sizes: the sum of a filled region then varies by about 1%
KEEP = 0.99                 # share of the light that must stay; the faintest cells go first
SH_C0 = 0.28209479177387814  # spherical harmonic of degree 0
MAX_ALPHA = 0.9999
# Cycles in Blender 5.3 cuts a splat off where its opacity drops below this, so a splat of opacity a
# loses the part BLENDER_CUTOFF / a of its light. Adding the cutoff gives back exactly that.
# Measured in 5.3.1; tests/blender/run_in_blender.py checks it.
BLENDER_CUTOFF = 0.01
SPREAD = 0.5            # largest offset, in cells: less leaves visible lines between faint splats
LEVEL_NOTE = ("Splats level off where the volume keeps getting brighter: "
              "they show 1 - exp(-light) instead of the light itself.")
SINGLE, VALUE, SPECTRAL = "SINGLE", "VALUE", "SPECTRAL"


@dataclass
class Splats:
    positions: np.ndarray   # (n, 3) float32, object space
    values: np.ndarray      # (n,) float32, mean stored value of the cell, 0 to 1
    cell: tuple             # size of a cell in Blender units
    report: dict
    channels: np.ndarray = None     # (elements, n) float32: the parts that add up to values, or None
    regular: bool = True            # on a grid, so spread() is needed

    @property
    def sigma(self):
        return SIGMA * float(np.prod(self.cell)) ** (1 / 3)

    @property
    def depth_factor(self):
        """tau through the centre of a splat, per unit of value and strength."""
        return float(np.prod(self.cell)) / (2 * np.pi * self.sigma**2)


def alpha(values, depth_factor, strength):
    return np.minimum(-np.expm1(-np.asarray(values, np.float64) * depth_factor * strength), MAX_ALPHA)


def spread(positions, cell):
    """Move every splat by up to SPREAD of a cell, always in the same way.

    EEVEE draws the same random number for splats that lie in one plane, so a regular grid
    seen straight on loses half its light. Uneven positions prevent that.
    """
    offsets = np.random.default_rng(0).uniform(-SPREAD, SPREAD, np.shape(positions))
    return positions + offsets * np.asarray(cell)


def red_end_is_first(spectral):
    """Whether the first channel is the redshifted end. Codes: Greisen et al. 2006, table 1."""
    if not spectral or spectral["first"] is None:
        return False
    rising = spectral["last"] > spectral["first"]
    blue_when_high = spectral["name"][:4].upper() in ("FREQ", "ENER", "WAVN")
    return rising if blue_when_high else not rising


def colours(mode, values, depth, single, low, middle, high):
    """Linear RGB per splat. depth: position along the spectral axis, 0 to 1."""
    if mode == SINGLE:
        return np.broadcast_to(np.asarray(single, np.float64)[:3], (len(values), 3))
    x = np.asarray(values if mode == VALUE else depth, np.float64)
    return np.stack([np.interp(x, (0, 0.5, 1), c) for c in zip(low[:3], middle[:3], high[:3])], axis=1)


def base_colour(linear_rgb):
    """Degree 0 coefficients: splats store sRGB, not linear colour."""
    c = np.clip(np.asarray(linear_rgb, np.float64)[..., :3], 0, None)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (srgb - 0.5) / SH_C0


def _cells(voxel, step):
    """(blocks, cuts) per axis for cells of about step: average small voxels, cut long ones."""
    blocks = tuple(max(1, round(step / s)) for s in voxel)
    cuts = tuple(max(1, round(s * b / step)) for s, b in zip(voxel, blocks))
    return blocks, cuts


def _reduce(values, blocks):
    """Sum of each block divided by the full block size, so the light stays the same at the edge."""
    out = values
    for axis, b in enumerate(blocks):
        if b > 1:
            out = np.add.reduceat(out, np.arange(0, out.shape[axis], b), axis=axis, dtype=np.float32) / b
    return out


def _cut(values, cuts):
    """Linear interpolation inside long voxels. The sum of the values times the cell size is unchanged."""
    out = values
    for axis, n in enumerate(cuts):
        if n == 1:
            continue
        v = np.moveaxis(out, axis, 0)
        before, after = np.concatenate([v[:1], v[:-1]]), np.concatenate([v[1:], v[-1:]])
        fine = np.empty((len(v) * n, *v.shape[1:]), np.float32)
        for j in range(n):
            t = (j + 0.5) / n - 0.5
            fine[j::n] = v * (1 - abs(t)) + (after if t > 0 else before) * abs(t)
        out = np.moveaxis(fine, 0, axis)
    return out


def _threshold(values, keep):
    """The value from which on cells are kept, and how many there are."""
    v = np.sort(values[values > 0])[::-1]
    if not len(v):
        raise AlmagestError("Every voxel is 0 after the stretch, so there is nothing to make splats of.")
    n = int(np.searchsorted(np.cumsum(v, dtype=np.float64), keep * v.sum(dtype=np.float64))) + 1
    return v[min(n, len(v)) - 1], min(n, len(v))


def mix(channels, strengths, element_colours, contrast=1.0):
    """``(light, linear RGB)`` of splats that hold several elements. The light still needs the depth factor.

    contrast 1 mixes the colours by the light of each element. More favours the strongest element, for
    the colour only.
    """
    parts = np.asarray(channels, np.float64) * np.asarray(strengths, np.float64)[:, None]
    light = parts.sum(0)
    share = (parts / np.where(light > 0, light, 1))**contrast
    share /= np.where(light > 0, share.sum(0), 1)
    return light, np.where(light > 0, share, 0).T @ np.asarray(element_colours, np.float64)[:, :3]


def from_values(values, voxel, origin, budget=DEFAULT_BUDGET, keep=KEEP, progress=lambda *_: None,
                cancelled=lambda: False):
    """The finest round splats that stay within the budget and keep the light.

    values: [x, y, z], or [element, x, y, z]. The sum of the elements decides which cells are kept.
    """
    elements = values if values.ndim == 4 else None
    if elements is not None:
        values = elements.sum(0, dtype=np.float32)
    if budget < 1:
        raise AlmagestError("The splat budget must be at least 1.")
    step, tries = min(voxel), 0
    while True:
        if cancelled():
            raise Cancelled()
        tries += 1
        progress("Making splats", min(0.9, tries / 10))
        blocks, cuts = _cells(voxel, step)
        coarse = _reduce(values, blocks)
        count = _threshold(coarse, keep)[1] * int(np.prod(cuts))
        if count <= budget * 1.5 or coarse.size == 1:       # cutting changes the count a little, so look exactly
            fine = _cut(coarse, cuts)
            limit, _n = _threshold(fine, keep)
            kept = fine >= limit
            count = int(np.count_nonzero(kept))
            if count <= budget or coarse.size == 1:
                break
        # Three dimensions at most: this never skips a size that would fit a filled cube.
        step = max(step * min((count / budget) ** (1 / 3), 2.0), step * 1.05)
    index = np.argwhere(kept)
    cell = tuple(s * b / c for s, b, c in zip(voxel, blocks, cuts))
    first = [o - s / 2 + c / 2 for o, s, c in zip(origin, voxel, cell)]
    positions = (index * np.array(cell) + np.array(first)).astype(np.float32)
    chosen = fine[kept]
    volume = float(np.prod(cell))
    total = float(values.sum(dtype=np.float64) * np.prod(voxel))
    light = float(chosen.sum(dtype=np.float64)) * volume
    cells = {"total": int(fine.size), "splats": count, "too faint, left out": int(np.count_nonzero(fine > 0)) - count,
             "empty": int(np.count_nonzero(fine <= 0))}
    if cells["total"] != count + cells["too faint, left out"] + cells["empty"]:
        raise AlmagestError("Internal error: the splat cells do not add up.")
    result = Splats(positions, chosen, cell, {})
    if elements is not None:
        result.channels = np.stack([_cut(_reduce(e, blocks), cuts)[kept] for e in elements])
    result.report = {"cells": cells, "cell_size": list(cell), "sigma": result.sigma, "light_kept": light / total,
                     "budget": budget}
    return result


def from_cube(cube, budget=DEFAULT_BUDGET, progress=lambda *_: None, cancelled=lambda: False):
    """Splats of an imported cube. Their numbers are added to the cube's report."""
    result = from_values(cube.values, cube.grid.voxel_size, cube.grid.origin, budget, KEEP, progress, cancelled)
    cube.report["splats"] = result.report
    cube.report["notes"].append(LEVEL_NOTE)
    cube.report["notes"].append(f"Every splat is moved by up to {SPREAD:g} of a cell in a fixed pattern, "
                                "so that no light is lost when the grid is seen straight on.")
    return result


PLY_FIELDS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def write_ply(path, positions, opacity, sigma, linear_rgb, comments=()):
    """The usual 3D Gaussian splatting PLY: logit opacity, log scale, w x y z rotation."""
    a = np.clip(np.asarray(opacity, np.float64), 1e-6, MAX_ALPHA)
    rows = np.zeros((len(positions), len(PLY_FIELDS)), "<f4")
    rows[:, 0:3] = positions
    rows[:, 6:9] = base_colour(linear_rgb)
    rows[:, 9] = np.log(a / (1 - a))
    rows[:, 10:13] = np.log(sigma)
    rows[:, 13] = 1
    lines = ["ply", "format binary_little_endian 1.0"]
    lines += [f"comment {c}".encode("ascii", "replace").decode().replace("\n", " ") for c in comments]
    lines += [f"element vertex {len(rows)}"] + [f"property float {f}" for f in PLY_FIELDS] + ["end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(lines).encode("ascii"))
        f.write(rows.tobytes())
