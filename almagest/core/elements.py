# SPDX-License-Identifier: GPL-3.0-or-later
"""Combine up to three cubes, or three lines in one cube, into one object with a colour per element.

The first cube gives the grid. The others are placed on it by sky position and velocity, with
linear interpolation between their voxels. Cubes on the same grid are used as they are.
"""

import os
from dataclasses import dataclass, field

import numpy as np

from . import AlmagestError, Cancelled, cube_io, cube_process, cube_wcs

MOST = 3
COLOURS = [[0.10, 0.42, 1.0], [1.0, 0.50, 0.12], [1.0, 0.06, 0.05]]     # linear RGB: our choice
C_KM_S = 299792.458             # exact, by definition of the metre


@dataclass
class Element:
    path: str
    name: str = ""
    hdu: int = None
    rest: str = ""              # rest wavelength or frequency with its unit; "": from the header
    colour: tuple = None


@dataclass
class Options:
    velocity: tuple = None      # (low, high) in km/s, or None for everything
    voxel_budget: int = 2**24   # for each element
    stretch: str = "ASINH"
    low_percentile: float = 50.0
    high_percentile: float = 99.95
    common_scale: bool = False  # one range for all elements, instead of one each
    size: float = 2.0
    depth: float = None


@dataclass
class _Source:
    element: Element
    info: object
    hdu: object
    axes: cube_wcs.Axes
    wcs: object = None
    velocity: np.ndarray = None     # km/s of every plane, or None
    frame: str = ""
    first: int = 0                  # planes that are used
    last: int = 0
    header_key: tuple = ()          # what defines its sky grid
    notes: list = field(default_factory=list)

    @property
    def shape(self):
        nx, ny, _nz = self.hdu.volume_shape
        return nx, ny, self.last - self.first


# ---------------------------------------------------------------- velocities

def _rest(text, header, unit, name):
    """Rest value in the unit of the axis, from the user or else from the header."""
    from astropy import units as u
    if text.strip():
        try:
            q = u.Quantity(text.strip())
            if q.unit == u.dimensionless_unscaled:
                raise ValueError("it has no unit")
            return float(q.to_value(unit, u.spectral()))
        except (ValueError, TypeError) as e:
            raise AlmagestError(f"{name}: '{text}' is not a wavelength or frequency, such as 6562.8 Angstrom "
                                f"or 1.42040575 GHz ({e}).") from e
    for key, key_unit in (("RESTFRQ", u.Hz), ("RESTFREQ", u.Hz), ("RESTWAV", u.m)):
        value = header.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float((value * key_unit).to_value(unit, u.spectral()))
    return None


def velocities(ctype, unit, values, rest):
    """Radio velocity in km/s: c (1 - f / f0), from any spectral axis. Greisen et al. 2006, table 1 and 3."""
    from astropy import units as u
    kind, values = ctype[:4].upper(), np.asarray(values, np.float64)
    unit = u.Unit(unit)
    if kind in ("FREQ", "ENER", "WAVN", "AFRQ"):
        ratio = values / rest
    elif kind in ("WAVE", "AWAV"):
        ratio = rest / values
    elif kind == "ZOPT":
        ratio = 1 / (1 + values)
    else:
        v = values if kind == "BETA" else values * unit.to(u.km / u.s) / C_KM_S
        if kind in ("VRAD",):
            ratio = 1 - v
        elif kind in ("VOPT", "FELO"):
            ratio = 1 / (1 + v)
        else:                                           # VELO, BETA: the true, relativistic velocity
            ratio = np.sqrt((1 - v) / (1 + v))
    return C_KM_S * (1 - ratio)


_BY_REST = ("FREQ", "ENER", "WAVN", "AFRQ", "WAVE", "AWAV")      # axes that need a rest value to become a velocity


def _third_axis(hdu):
    return str(hdu.header.get(f"CTYPE{hdu.keep[2] + 1}", "")).strip()[:4].upper()


def uses_rest(hdu):
    """Whether a rest wavelength or frequency has a meaning for this cube."""
    return _third_axis(hdu) in _BY_REST


def needs_rest(hdu):
    """Whether the user must give it, because the file does not."""
    return uses_rest(hdu) and not any(
        isinstance(hdu.header.get(k), (int, float)) and hdu.header[k] > 0 for k in ("RESTFRQ", "RESTFREQ", "RESTWAV"))


def check(elements, options):
    """Raise the errors that can be found quickly, before the import starts."""
    for i, element in enumerate(elements):
        hdu = cube_io.select(cube_io.inspect(element.path), element.hdu)
        if needs_rest(hdu) and not element.rest.strip():
            raise AlmagestError(f"{element.name or f'Element {i + 1}'}: enter the rest wavelength or frequency of "
                                "this line, with its unit, such as 6562.8 Angstrom.")
        if i == 0 and options.depth is None and cube_wcs.describe(hdu.header, hdu.shape, hdu.keep).free_axis is not None:
            raise AlmagestError("Set the depth of the Z axis. The file gives no physical length for it.")


def _open(element, number, plain, hdu, info):
    """Read what the header says about a cube."""
    name = element.name or f"Element {number}"
    with cube_io.open_cube(plain, hdu) as (header, hdul, _slabs):
        axes = cube_wcs.describe(header, hdu.shape, hdu.keep, hdul)
        s = _Source(element, info, hdu, axes, first=0, last=hdu.volume_shape[2])
        spectral = axes.spectral
        if spectral and spectral["first"] is not None:
            if spectral["axis"] != "Z":
                raise AlmagestError(f"{name}: the spectral axis must be the third axis of the cube.")
            w = cube_wcs._wcs(header, hdul)
            index = hdu.keep[2]
            pixels = np.zeros((hdu.volume_shape[2], w.naxis))
            for i in hdu.keep[:2]:
                pixels[:, i] = (hdu.shape[i] - 1) / 2
            pixels[:, index] = np.arange(len(pixels))
            values, ctype = cube_wcs._world(w, pixels)[:, index], w.wcs.ctype[index]
            unit, rest = w.wcs.cunit[index], None
            if ctype[:4].upper() in _BY_REST:
                rest = _rest(element.rest, header, unit, name)
                if rest is None:
                    raise AlmagestError(f"{name}: the third axis is {ctype.strip()}, and the file gives no rest value. "
                                        "Enter the rest wavelength or frequency of this line, with its unit.")
            elif element.rest.strip():
                s.notes.append(f"{name}: the axis is already a velocity, so the rest value is not used.")
            s.velocity = velocities(ctype, unit, values, rest)
            s.frame = str(header.get("SPECSYS", "")).strip().upper()
            step = np.diff(s.velocity)
            if len(step) and not ((step > 0).all() or (step < 0).all()):
                raise AlmagestError(f"{name}: the velocities do not rise or fall steadily.")
        if axes.sky or s.velocity is not None:
            s.wcs = cube_wcs._wcs(header, hdul)
        s.header_key = tuple(str(header.get(k, "")) for k in _KEYS)
    return s


_KEYS = [f"{k}{i}" for k in ("CTYPE", "CRVAL", "CRPIX", "CDELT", "CUNIT", "CROTA") for i in (1, 2)] + [
    "CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "RADESYS", "EQUINOX"]


def _crop(source, limits, name):
    """Use only the planes inside the velocity range."""
    if source.velocity is None:
        raise AlmagestError(f"{name}: a velocity range needs a cube with a velocity, wavelength or frequency axis.")
    inside = np.flatnonzero((source.velocity >= limits[0]) & (source.velocity <= limits[1]))
    if not len(inside):
        low, high = sorted((source.velocity[0], source.velocity[-1]))
        raise AlmagestError(f"{name}: no planes between {limits[0]:g} and {limits[1]:g} km/s. "
                            f"This line has {low:.0f} to {high:.0f} km/s.")
    source.first, source.last = int(inside[0]), int(inside[-1]) + 1


# -------------------------------------------------------------- reading, placing

def _read(plain, source, blocks, progress, check):
    averager = cube_process.BlockAverager(source.shape, blocks)
    with cube_io.open_cube(plain, source.hdu) as (_header, _hdul, slabs):
        for z, slab in slabs(source.first, source.last):
            check()
            averager.add(z - source.first, slab)
            progress(averager.next_plane / source.shape[2])
    return averager.result(), averager


def _same_grid(a, b):
    if a.shape != b.shape or a.header_key != b.header_key:
        return False
    if a.velocity is None or b.velocity is None:
        return a.velocity is None and b.velocity is None
    va, vb = a.velocity[a.first:a.last], b.velocity[b.first:b.last]
    step = abs(va[-1] - va[0]) / max(1, len(va) - 1)
    return np.abs(va - vb).max() <= 0.01 * step if len(va) > 1 else True


def _centres(n, block):
    """Pixel coordinates (0-based) of the averaged voxels."""
    start = np.arange(0, n, block)
    return start + (np.minimum(block, n - start) - 1) / 2


def _linear(at, n, block):
    """Index below, index above and weight for positions given in source pixels; NaN outside."""
    centres = _centres(n, block)
    inside = np.isfinite(at) & (at >= -0.5) & (at <= n - 0.5)
    where = np.interp(np.where(inside, at, 0), centres, np.arange(len(centres)))
    low = np.minimum(where.astype(np.int64), max(len(centres) - 2, 0))
    return low, np.minimum(low + 1, len(centres) - 1), np.where(inside, where - low, np.nan)


def _place(target, blocks, source, source_blocks, values, name):
    """Values of a cube on the grid of the first cube; NaN where it has none."""
    from astropy.wcs.utils import pixel_to_pixel
    if not (target.axes.sky and source.axes.sky) or (target.velocity is None) != (source.velocity is None):
        raise AlmagestError(f"{name}: this cube has another size than the first one, and the headers do not say how "
                            "they fit together. Both need sky coordinates and the same kind of third axis.")
    if target.velocity is None:
        raise AlmagestError(f"{name}: the third axis has no known meaning, so only cubes of the same size and "
                            "position can be combined.")
    nx, ny, nz = target.shape
    x, y = np.meshgrid(_centres(nx, blocks[0]), _centres(ny, blocks[1]), indexing="ij")

    def order(s):
        """Whether the longitude is the first volume axis."""
        return s.hdu.keep.index(s.wcs.wcs.lng) == 0

    first, second = (x, y) if order(target) else (y, x)
    try:
        a, b = pixel_to_pixel(target.wcs.celestial, source.wcs.celestial, first, second)
    except Exception as e:              # astropy raises many unrelated types
        raise AlmagestError(f"{name}: its sky position cannot be compared with the first cube ({e}).") from e
    px, py = (a, b) if order(source) else (b, a)
    v = target.velocity[target.first:target.last]
    v = np.interp(_centres(nz, blocks[2]), np.arange(nz), v)
    own = source.velocity[source.first:source.last]
    index = np.arange(len(own), dtype=np.float64)
    if len(own) > 1:
        half = abs(np.diff(own)).max() / 2
        rising = own[-1] > own[0]
        pz = np.interp(v, own if rising else own[::-1], index if rising else index[::-1])
        pz[(v < own.min() - half) | (v > own.max() + half)] = np.nan
    else:
        raise AlmagestError(f"{name}: one plane is not enough to compare velocities.")
    sx, sy, sz = source.shape
    x0, x1, wx = _linear(px, sx, source_blocks[0])
    y0, y1, wy = _linear(py, sy, source_blocks[1])
    z0, z1, wz = _linear(pz, sz, source_blocks[2])
    out = np.empty((*x.shape, len(v)), np.float32)
    for k in range(len(v)):
        if not np.isfinite(wz[k]):
            out[:, :, k] = np.nan
            continue
        plane = 0
        for z, w in ((z0[k], 1 - wz[k]), (z1[k], wz[k])):
            if w == 0:
                continue
            p = values[:, :, z]
            plane = plane + w * ((1 - wx) * ((1 - wy) * p[x0, y0] + wy * p[x0, y1])
                                 + wx * ((1 - wy) * p[x1, y0] + wy * p[x1, y1]))
        out[:, :, k] = plane
    return out


def _matching_blocks(target, blocks, source):
    """Average a finer cube to about the voxels of the first one, so that no light is skipped."""
    if not (target.axes.sky and source.axes.sky) or target.velocity is None or source.velocity is None:
        return blocks
    ratio = [target.axes.sizes[i] * blocks[i] / source.axes.sizes[i] for i in range(2)]
    step = [np.abs(np.diff(s.velocity)).mean() if len(s.velocity) > 1 else 1.0 for s in (target, source)]
    ratio.append(step[0] * blocks[2] / step[1])
    return tuple(min(n, max(1, int(r + 0.01))) for r, n in zip(ratio, source.shape))


# ------------------------------------------------------------------- import

def combine(elements, options=None, progress=lambda *_: None, cancelled=lambda: False, temp_dir=None):
    """Return a Cube whose values are [element, x, y, z]."""
    options = options or Options()
    if not 1 <= len(elements) <= MOST:
        raise AlmagestError(f"Choose one to {MOST} elements.")
    if options.stretch not in cube_process.STRETCHES:
        raise AlmagestError(f"Unknown stretch '{options.stretch}'.")
    if options.velocity is not None and not options.velocity[0] < options.velocity[1]:
        raise AlmagestError("The lowest velocity must be below the highest.")
    names = [e.name.strip() or f"Element {i + 1}" for i, e in enumerate(elements)]

    def check():
        if cancelled():
            raise Cancelled()

    sources, parts, readings, notes, problems = [], [], [], [], []
    for i, (element, name) in enumerate(zip(elements, names)):
        check()
        progress("Reading headers", 0.0)
        info = cube_io.inspect(element.path)
        hdu = cube_io.select(info, element.hdu)
        with cube_io.plain_file(info, lambda f: progress(f"Decompressing {name}", f), cancelled, temp_dir) as plain:
            s = _open(element, i + 1, plain, hdu, info)
            if options.velocity is not None:
                _crop(s, options.velocity, name)
            if i == 0:
                blocks = cube_process.choose_blocks(s.shape, options.voxel_budget, s.axes.free_axis)
                own = blocks
                plan = cube_process.Plan(s.shape, 0, blocks, cube_process._reduced(s.shape, blocks), 0, 0)
                grid = cube_process.make_grid(plan, s.axes, options)
                same = True
            else:
                same = _same_grid(sources[0], s)
                own = blocks if same else _matching_blocks(sources[0], blocks, s)
            values, averager = _read(plain, s, own, lambda f: progress(f"Reading {name}", f), check)
        if not same:
            progress(f"Placing {name}", 0.5)
            values = _place(sources[0], blocks, s, own, values, name)
            notes.append(f"{name} is placed on the grid of {names[0]} by sky position"
                         + (" and velocity" if s.velocity is not None else "") + ", with linear interpolation.")
        if not np.isfinite(values).any():
            raise AlmagestError(f"{name} does not overlap {names[0]}: no voxel has the same sky position and velocity.")
        sources.append(s)
        parts.append(values)
        readings.append(averager)
        notes += s.notes
    frames = {s.frame for s in sources if s.frame}
    if len(frames) > 1:
        problems.append(f"The cubes use different velocity frames ({', '.join(sorted(frames))}). "
                        "They are not corrected for this, so the elements can be shifted by some km/s.")

    # Brightness. Each element has its own range, unless a common one is asked for.
    units = [s.hdu.unit for s in sources]
    if options.common_scale and len(set(units)) > 1:
        raise AlmagestError(f"A common scale needs one unit, but these cubes have: {', '.join(u or 'none' for u in units)}.")
    limits = []
    for name, v in zip(names, parts):
        check()
        low, high, w = cube_process.find_limits(v, options.low_percentile, options.high_percentile)
        problems += [f"{name}: {text}" for text in w]
        limits.append((low, high))
    if options.common_scale:
        limits = [(min(low for low, _ in limits), max(high for _, high in limits))] * len(parts)
    counts = []
    for name, v, (low, high) in zip(names, parts, limits):
        check()
        progress(f"Stretching {name}", 0.5)
        counts.append(cube_process.apply_stretch(v, low, high, options.stretch))
    values = np.stack(parts)
    report = _report(sources, names, options, plan, grid, limits, counts, readings, values[0].size, notes, problems)
    return cube_process.Cube(values, grid, sources[0].axes, report)


def _report(sources, names, options, plan, grid, limits, counts, readings, total, notes, problems):
    first = sources[0]
    axes = first.axes
    spectral = None
    facts = [("Type", f"{axes.label}, {len(sources)} element(s)")]
    if first.velocity is not None:
        v = first.velocity[first.first:first.last]
        spectral = {"name": "VRAD", "unit": "km/s", "first": float(v[0]), "last": float(v[-1]), "axis": "Z",
                    "even": bool(len(v) < 3 or np.allclose(np.diff(v), np.diff(v).mean(), rtol=1e-3))}
        facts.append(("Z axis", f"radio velocity, {v[0]:.5g} to {v[-1]:.5g} km/s"))
    facts += [("Source size", cube_process._size(plan.source_shape)), ("Volume size", cube_process._size(plan.shape)),
              ("Averaged blocks", cube_process._size(plan.blocks)), ("Stretch", options.stretch.lower()),
              ("Percentiles", f"{options.low_percentile:g} to {options.high_percentile:g}, "
                              + ("one range for all" if options.common_scale else "for each element"))]
    if axes.sky:
        facts += [("Centre", "{:.6f}, {:.6f} deg".format(*axes.sky["centre_deg"]) + f" ({axes.sky['frame']})"),
                  (f"{axes.sky['east_name']} increases", f"towards {axes.sky['east_towards']}")]
    sections, described = [], []
    for i, (s, name, (low, high), n, reading) in enumerate(zip(sources, names, limits, counts, readings)):
        unit = f" {s.hdu.unit}" if s.hdu.unit else ""
        rest = f", rest {s.element.rest.strip()}" if s.element.rest.strip() else ""
        facts += [(name, f"{os.path.basename(s.element.path)}, HDU {s.hdu.index}{rest}"),
                  ("  0 to 1 means", f"{low:g} to {high:g}{unit}")]
        sections.append((name, {"voxels": total, "with data": total - n["empty"],
                                "no data, set to background": n["empty"], "clipped to the lower limit": n["below"],
                                "clipped to the upper limit": n["above"],
                                "source voxels read": int(np.prod(s.shape, dtype=object)),
                                "NaN or blank in the source": reading.not_a_number,
                                "infinite in the source": reading.infinite}))
        described.append({"name": name, "colour": list(s.element.colour or COLOURS[i]), "strength": 1.0,
                          "limits": [low, high], "unit": s.hdu.unit, "rest": s.element.rest.strip()})
    # The axis is velocity now, so what the header says about the spacing no longer applies.
    notes = [n for n in axes.notes if "evenly spaced" not in n] + notes + [
        "The colours stand for the elements. They are chosen, not what the eye would see."]
    if spectral and not spectral["even"]:
        notes.append("The channels are not evenly spaced in velocity, but the volume spaces them evenly.")
    if not options.common_scale and len(sources) > 1:
        notes.append("Each element has its own brightness range, so do not compare amounts between the colours.")
    return {
        "report_version": cube_process.REPORT_VERSION, "kind": "elements", "title": "ALMAGEST ELEMENTS IMPORT REPORT",
        "file": os.path.basename(first.element.path), "label": axes.label, "unit": first.hdu.unit, "facts": facts,
        "counts": sections, "shape": list(plan.shape), "source_shape": list(plan.source_shape),
        "pixel_size": list(grid.pixel_size), "stretch": options.stretch,
        "percentiles": [options.low_percentile, options.high_percentile], "limits": list(limits[0]),
        "source_range": [readings[0].low, readings[0].high], "sky": axes.sky, "spectral": spectral,
        "elements": described, "notes": notes, "warnings": problems}
