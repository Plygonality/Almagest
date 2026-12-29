# SPDX-License-Identifier: GPL-3.0-or-later
"""Cut a region of space out of the 3D dust map of Edenhofer et al. 2024.

The map (https://doi.org/10.5281/zenodo.10658339, CC BY 4.0) stores the dust density on HEALPix
spheres around the Sun. The user downloads the file; nothing is downloaded here. The density
between the pixels is found as in the authors' own script interp2box.py: linear in the logarithm
of the density, over the four nearest pixels on the sky and then between two spheres.
"""

import csv
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import AlmagestError, Cancelled, astrometry, cube_process, healpix

DEFAULT_BUDGET = 2**24
LIGHT_YEARS = 3.261563777       # per parsec: IAU 2015 parsec and the Julian light year
CHUNK = 2**18
LABEL = "3D dust map"
PALETTE = [[0.25, 0.03, 0.02], [1.0, 0.25, 0.08], [1.0, 0.85, 0.6]]     # thin to dense, linear RGB: our choice


@dataclass
class DustMap:
    path: str
    nside: int
    radii: np.ndarray           # pc, centres of the spheres
    offset: int                 # of the density in the file
    unit: str

    @property
    def reach(self):
        return float(self.radii[0]), float(self.radii[-1])


@dataclass
class Options:
    name: str = "Region"
    l: float = 0.0              # Galactic coordinates of the centre, degrees
    b: float = 0.0
    distance: float = 400.0     # pc
    size: float = 60.0          # pc, edge of the box
    frame: str = "ICRS"         # axes of the box: ICRS or GALACTIC, as for the stars
    units_per_parsec: float = 1.0
    voxel_budget: int = DEFAULT_BUDGET
    stretch: str = "ASINH"
    low_percentile: float = 80.0
    high_percentile: float = 99.95


@dataclass
class Plan:
    voxels: int                 # along each edge
    voxel: float                # pc
    map_pixel: float            # pc, at the centre
    inside: float = field(default=1.0)


def clouds():
    """Rows of the bundled cloud list, sorted by name."""
    with open(Path(__file__).parent / "data" / "clouds.csv", encoding="utf-8", newline="") as f:
        return [{k: v if k == "name" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def inspect(path):
    """Check the file from its headers and return a DustMap."""
    from astropy.io import fits
    if not os.path.isfile(path):
        raise AlmagestError(f"File not found: {path}")
    wrong = ("This is not the dust map that Almagest reads. Download mean_and_std_healpix.fits from "
             "https://doi.org/10.5281/zenodo.10658339")
    with open(path, "rb") as f:
        if f.read(9) != b"SIMPLE  =":
            raise AlmagestError(wrong + ".")
    try:
        with warnings.catch_warnings(), fits.open(path, memmap=True) as hdul:
            warnings.simplefilter("ignore")
            names = {h.name.lower(): h for h in hdul}
            if "mean" not in names or "NSIDE" not in names["mean"].header:
                raise AlmagestError(wrong + ".")
            hdu, header = names["mean"], names["mean"].header
            nside, shells = int(header["NSIDE"]), int(header["NAXIS2"])
            if (header["NAXIS"], header["NAXIS1"], header["BITPIX"]) != (2, 12 * nside**2, -32) \
                    or not str(header["ORDERING"]).upper().startswith("NEST") or nside & (nside - 1):
                raise AlmagestError(wrong + ": its layout is different.")
            offset = hdu.fileinfo()["datLoc"]
            if os.path.getsize(path) < offset + 4 * shells * 12 * nside**2 or "radial pixel centers" not in names:
                raise AlmagestError("The dust map is incomplete. Download it again, and check that the whole file arrives.")
            radii = np.asarray(names["radial pixel centers"].data["radial pixel centers"], np.float64)
            unit = str(names["radial pixel centers"].header.get("CUNIT", "")).strip()
            if len(radii) != shells or shells < 2 or not (np.diff(radii) > 0).all() or unit != "pc":
                raise AlmagestError(wrong + ": its distances are different.")
            density_unit = str(header.get("CUNIT", "")).strip()
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise AlmagestError(f"The dust map is damaged or incomplete: {e}") from e
    return DustMap(path, nside, radii, offset, density_unit)


def plan(dust, options):
    """Voxel size: at most the budget, and never finer than half a map pixel."""
    if not (np.isfinite(options.size) and options.size > 0):
        raise AlmagestError("The size must be larger than 0.")
    if not (np.isfinite(options.distance) and options.distance >= 0):
        raise AlmagestError("The distance cannot be negative.")
    if not (options.units_per_parsec > 0 and np.isfinite(options.units_per_parsec)):
        raise AlmagestError("Units per parsec must be larger than 0.")
    if options.voxel_budget < 8:
        raise AlmagestError("The voxel budget must be at least 8.")
    if not (np.isfinite(options.l) and -90 <= options.b <= 90):
        raise AlmagestError("The latitude must be between -90 and 90 degrees.")
    pixel = np.sqrt(4 * np.pi / (12 * dust.nside**2)) * max(options.distance, dust.reach[0])
    n = min(int(np.floor(options.voxel_budget ** (1 / 3) + 1e-9)), int(np.ceil(options.size / (pixel / 2))))
    n = max(n, 2)
    near, far = options.distance - options.size * np.sqrt(3) / 2, options.distance + options.size * np.sqrt(3) / 2
    if near >= dust.reach[1] or far <= dust.reach[0]:
        raise AlmagestError(f"This region is outside the map, which covers {dust.reach[0]:.0f} to "
                            f"{dust.reach[1]:.0f} pc from the Sun.")
    return Plan(n, options.size / n, float(pixel))


def centre(options):
    """Position of the region in parsec, along the axes of the chosen frame."""
    l, b = np.radians(options.l), np.radians(options.b)
    xyz = options.distance * np.array([[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]])
    if options.frame == "ICRS":
        return (xyz @ _to_galactic())[0]
    if options.frame == "GALACTIC":
        return xyz[0]
    raise AlmagestError(f"Unknown frame '{options.frame}'.")


def _to_galactic():
    """Matrix m with galactic = m @ icrs."""
    return astrometry.icrs_to_galactic_xyz(np.eye(3)).T


class _Block:
    """Logarithm of the density for the spheres and pixels that a region needs."""

    def __init__(self, dust, first, last, direction, angle, progress, check):
        npix = 12 * dust.nside**2
        nested = healpix.ring_to_nested(dust.nside)
        if angle < np.pi:
            z, phi = healpix.ring_centres(dust.nside)
            r = np.sqrt(1 - z**2)
            near = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1) @ direction > np.cos(angle)
            ring = np.flatnonzero(near)
        else:
            ring = np.arange(npix)
        self.column = np.full(npix, -1, np.int64)
        self.column[ring] = np.arange(len(ring))
        source = nested[ring]
        self.first = first
        self.log = np.empty((last - first + 1, len(ring)), np.float32)
        with open(dust.path, "rb") as f:
            for i in range(len(self.log)):
                check()
                f.seek(dust.offset + 4 * npix * (first + i))
                row = np.fromfile(f, ">f4", npix)
                if len(row) < npix:
                    raise AlmagestError("The dust map is incomplete.")
                row = row[source].astype(np.float32)
                with np.errstate(divide="ignore", invalid="ignore"):
                    self.log[i] = np.where(np.isfinite(row) & (row > 0), np.log(row), np.nan)
                progress("Reading dust map", (i + 1) / len(self.log))

    def at(self, shell, pixels):
        column = self.column[pixels]
        if (column < 0).any():
            raise AlmagestError("Internal error: a map pixel was not read.")
        return self.log[shell - self.first, column]


def sample(dust, positions, block):
    """Density at galactic positions in parsec, (n, 3); NaN outside the map."""
    r = np.sqrt((positions**2).sum(1))
    out = np.full(len(r), np.nan)
    inside = (r >= dust.radii[0]) & (r < dust.radii[-1])
    if not inside.any():
        return out
    p, r = positions[inside], r[inside]
    shell = np.searchsorted(dust.radii, r, side="right") - 1
    pixels, weights = healpix.interpolation(dust.nside, p[:, 2] / r, np.arctan2(p[:, 1], p[:, 0]))
    w = (r - dust.radii[shell]) / (dust.radii[shell + 1] - dust.radii[shell])
    log = sum(weights[k] * ((1 - w) * block.at(shell, pixels[k]) + w * block.at(shell + 1, pixels[k]))
              for k in range(4))
    out[inside] = np.exp(log)
    return out


def import_region(path, options=None, progress=lambda *_: None, cancelled=lambda: False):
    """Sample a box of the map as a Cube, centred on the region."""
    options = options or Options()
    if options.stretch not in cube_process.STRETCHES:
        raise AlmagestError(f"Unknown stretch '{options.stretch}'.")

    def check():
        if cancelled():
            raise Cancelled()

    progress("Reading headers", 0.0)
    dust = inspect(path)
    p = plan(dust, options)
    middle = centre(options)
    n, step = p.voxels, p.voxel
    axis = (np.arange(n) - (n - 1) / 2) * step
    rotate = _to_galactic().T if options.frame == "ICRS" else np.eye(3)     # rows: galactic = xyz @ rotate
    half = options.size * np.sqrt(3) / 2
    if options.distance > half:
        # Two map pixels of margin, for the neighbours that the interpolation needs.
        angle = np.arcsin(half / options.distance) + 3 * p.map_pixel / max(options.distance, dust.reach[0])
        direction = middle @ rotate / options.distance
    else:
        angle, direction = np.pi, None
    first = max(0, int(np.searchsorted(dust.radii, options.distance - half, side="right")) - 1)
    last = min(len(dust.radii) - 1, int(np.searchsorted(dust.radii, options.distance + half, side="right")))
    block = _Block(dust, first, last, direction, angle, progress, check)

    values = np.empty((n, n, n), np.float32)
    flat = values.reshape(-1)
    for start in range(0, flat.size, CHUNK):
        check()
        i = np.arange(start, min(start + CHUNK, flat.size))
        xyz = np.stack([axis[i // (n * n)], axis[i // n % n], axis[i % n]], 1) + middle
        flat[i] = sample(dust, xyz @ rotate, block)
        progress("Sampling", i[-1] / flat.size)
    valid = values[np.isfinite(values)]
    if not len(valid):
        raise AlmagestError("The map has no data in this region.")
    source_range = [float(valid.min()), float(valid.max())]
    missing = values.size - len(valid)
    del valid
    progress("Stretching", 0.0)
    low, high, problems = cube_process.find_limits(values, options.low_percentile, options.high_percentile)
    check()
    counts = cube_process.apply_stretch(values, low, high, options.stretch)
    if missing:
        problems.append(f"{missing / values.size:.1%} of the box is outside the map, which covers "
                        f"{dust.reach[0]:.0f} to {dust.reach[1]:.0f} pc from the Sun. It is left empty.")

    scale = options.units_per_parsec
    grid = cube_process.Grid((n, n, n), (1, 1, 1), (step * scale,) * 3)
    report = _report(dust, options, p, middle, source_range, (low, high), counts, values.size, missing, problems)
    progress("Stretching", 1.0)
    return cube_process.Cube(values, grid, None, report)


def _report(dust, options, p, middle, source_range, limits, counts, total, missing, problems):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    sky = SkyCoord(options.l * u.deg, options.b * u.deg, frame="galactic").icrs
    scale, n = options.units_per_parsec, p.voxels
    unit = dust.unit or "arbitrary"
    voxels = {"total": total, "with data": total - missing, "outside the map, set to background": missing,
              "clipped to the lower limit": counts["below"], "clipped to the upper limit": counts["above"]}
    if counts["empty"] != missing:
        raise AlmagestError("Internal error: the voxels do not add up.")
    facts = [
        ("File", os.path.basename(dust.path)), ("Region", options.name), ("Type", LABEL),
        ("Centre (Galactic)", f"l {options.l:g}, b {options.b:g} deg"),
        ("Centre (ICRS)", f"RA {sky.ra.deg:.4f}, Dec {sky.dec.deg:.4f} deg"),
        ("Distance", f"{options.distance:g} pc, {options.distance * LIGHT_YEARS:,.0f} light-years"),
        ("Box", f"{options.size:g} pc, {options.size * LIGHT_YEARS:,.0f} light-years along each edge"),
        ("Axes", "ICRS" if options.frame == "ICRS" else "Galactic"),
        ("Voxels", f"{n} x {n} x {n}, {p.voxel:.3g} pc each"),
        ("Map pixel", f"{p.map_pixel:.3g} pc across at this distance"),
        ("Units per parsec", f"{scale:g}"),
        ("Unit", unit),
        ("Range", f"{source_range[0]:g} to {source_range[1]:g}"),
        ("Stretch", options.stretch.lower()),
        ("Percentiles", f"{options.low_percentile:g} to {options.high_percentile:g}"),
        ("Stored 0 to 1 means", f"{limits[0]:g} to {limits[1]:g}")]
    notes = [
        "Dust does not glow like this. The light shows where the dust is, and its colour is your choice.",
        "Shape and distance are measured: the map is based on the light and distances of 54 million stars.",
        "Between map pixels the density is interpolated as in the authors' script. No detail is added.",
        "The density is on a relative scale. Do not read it as an absolute amount of dust.",
        "Credit: Edenhofer et al. 2024, doi 10.5281/zenodo.10658339, CC BY 4.0."]
    return {
        "report_version": cube_process.REPORT_VERSION, "kind": "region", "title": "ALMAGEST REGION IMPORT REPORT",
        "file": os.path.basename(dust.path), "label": f"{LABEL}: {options.name}", "unit": unit,
        "facts": facts, "counts": [("Voxels", voxels)], "shape": [n, n, n],
        "source_range": source_range, "stretch": options.stretch,
        "percentiles": [options.low_percentile, options.high_percentile], "limits": list(limits),
        "sky": None, "spectral": None, "region": {
            "name": options.name, "l": options.l, "b": options.b, "distance": options.distance, "size": options.size,
            "frame": options.frame, "units_per_parsec": scale, "voxel": p.voxel},
        "location": [float(v) * scale for v in middle],
        # A view through the middle of a box of full density then gives 5, whatever the scale of the scene.
        "strength": 5 / (options.size * scale), "palette": PALETTE, "notes": notes, "warnings": problems}
