# SPDX-License-Identifier: GPL-3.0-or-later
"""What the axes of a cube mean, from its header.

The voxel order is never changed or flipped. This module only reports where the
sky lies and how large a pixel is, so a mirrored sky is always mentioned.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np

AXES = "XYZ"
SKY, SPECTRAL, LENGTH, UNKNOWN = "sky", "spectral", "length", "unknown"

# Common CTYPE names that are not in the FITS standard, so WCSLIB does not know them.
_VELOCITY_NAMES = ("VEL", "FELO", "VRAD", "VOPT", "ZOPT", "BETA", "VLSR", "VHEL")
_SPECTRAL_NAMES = _VELOCITY_NAMES + ("FREQ", "WAVE", "AWAV", "LAMBDA", "ENER", "WAVN", "AFRQ", "VRAD")
_SPECTRAL_TYPES = ("speed", "frequency", "energy", "wavenumber")
_WAVELENGTH_UNITS = ("Angstrom", "nm", "um", "micron")


@dataclass
class Axes:
    """Tuples have one entry per volume axis: X, Y, Z."""
    kinds: tuple
    names: tuple                                # CTYPE, may be ""
    label: str
    sizes: tuple                                # relative pixel size, None if it has no physical ratio to the others
    sky: dict = None
    spectral: dict = None
    notes: list = field(default_factory=list)

    @property
    def free_axis(self):
        """Index of the axis whose scale the user must choose, or None."""
        return self.sizes.index(None) if None in self.sizes else None


def _pixel_axes(note, names=("", "", "")):
    return Axes((UNKNOWN,) * 3, names, "pixel space", (1.0, 1.0, 1.0), notes=[note])


def _wcs(header, hdul):
    from astropy.wcs import WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # repairs of old date and unit spellings
        w = WCS(header, fobj=hdul)
        w.wcs.set()
        return w


def _kind(w, i):
    if i >= w.naxis:
        return UNKNOWN
    name, unit = w.wcs.ctype[i].strip().upper(), w.wcs.cunit[i]
    known = w.get_axis_types()[i]["coordinate_type"]
    if known == "celestial":
        return SKY
    if known == "spectral" or name.startswith(_SPECTRAL_NAMES):
        return SPECTRAL
    if known == "stokes" or name.startswith("STOKES"):
        return UNKNOWN
    if str(unit) in _WAVELENGTH_UNITS or any(t in _SPECTRAL_TYPES for t in unit.physical_type):
        return SPECTRAL
    return LENGTH if "length" in unit.physical_type else UNKNOWN


def _world(w, pixel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return w.all_pix2world(np.atleast_2d(pixel), 0)


def _towards(vector, a, b):
    """Name the volume axis nearest to a direction in the plane of axes a and b."""
    i = int(np.argmax(np.abs(vector)))
    axis = AXES[(a, b)[i]]
    off = np.degrees(np.arctan2(abs(vector[1 - i]), abs(vector[i])))
    text = ("+" if vector[i] > 0 else "-") + axis
    return text if off < 0.05 else f"{text}, {off:.1f} degrees off"


def _sky(w, centre, keep, volume_axes):
    """Pixel sizes and directions at the central pixel; raise ValueError if unusable."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import wcs_to_celestial_frame
    a, b = volume_axes
    pixels = np.repeat(centre[None], 5, axis=0)
    for row, (axis, step) in enumerate(((a, -.5), (a, .5), (b, -.5), (b, .5)), start=1):
        pixels[row, keep[axis]] += step
    world = _world(w, pixels)
    lon, lat = world[:, w.wcs.lng], world[:, w.wcs.lat]
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("the central pixel is not on the sky")
    try:
        c = SkyCoord(lon * u.deg, lat * u.deg, frame=wcs_to_celestial_frame(w)).icrs
        lon, lat, east_name, frame = c.ra.deg, c.dec.deg, "RA", "ICRS"
    except ValueError:                          # solar or planetary coordinates
        east_name, frame = w.wcs.ctype[w.wcs.lng].strip(), "as in the file"
    l, d = np.radians(lon), np.radians(lat)
    unit = np.stack([np.cos(d) * np.cos(l), np.cos(d) * np.sin(l), np.sin(d)], axis=1)
    east = np.array([-np.sin(l[0]), np.cos(l[0]), 0.0])
    north = np.array([-np.sin(d[0]) * np.cos(l[0]), -np.sin(d[0]) * np.sin(l[0]), np.cos(d[0])])
    steps = np.stack([unit[2] - unit[1], unit[4] - unit[3]], axis=1)
    jacobian = np.degrees(np.stack([east @ steps, north @ steps])) * 3600    # arcsec per pixel
    sizes = np.hypot(*jacobian)
    det = np.linalg.det(jacobian)
    if not np.isfinite(det) or abs(det) < 1e-6 * sizes.prod() or not sizes.all():
        raise ValueError("the pixel scale is zero or not finite")
    to_pixel = np.linalg.inv(jacobian)
    # Seen from outside the page (third axis towards the viewer), the sky has
    # east to the left of north, which is a negative determinant.
    third = 3 - a - b
    right_handed = (a, b, third) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    as_seen_from = "+" if (det < 0) == right_handed else "-"
    return {"frame": frame, "centre_deg": [float(lon[0]), float(lat[0])],
            "pixel_arcsec": [float(s) for s in sizes], "east_name": east_name,
            "east_towards": _towards(to_pixel[:, 0], a, b), "north_towards": _towards(to_pixel[:, 1], a, b),
            "as_on_the_sky_from": as_seen_from + AXES[third]}


def _spectral(w, shape, centre, keep, axis, name):
    index = keep[axis]
    n = shape[index]
    pixels = np.repeat(centre[None], n, axis=0)
    pixels[:, index] = np.arange(n)
    values = _world(w, pixels)[:, index]
    unit = str(w.wcs.cunit[index])
    if not np.isfinite(values).all():
        return {"name": name, "unit": unit, "first": None, "last": None, "axis": AXES[axis], "even": None}
    step = np.diff(values)
    even = bool(n < 3 or np.allclose(step, step.mean(), rtol=1e-3, atol=0))
    return {"name": name, "unit": unit, "first": float(values[0]), "last": float(values[-1]),
            "axis": AXES[axis], "even": even}


def _is_velocity(name, unit):
    return name.upper().startswith(_VELOCITY_NAMES) or "speed" in unit.physical_type


def describe(header, shape, keep, hdul=None):
    """Interpret the header.

    shape: all FITS axis lengths, NAXIS1 first. keep: the three FITS axes
    (0-based) that become X, Y, Z.
    """
    try:
        w = _wcs(header, hdul)
    except Exception as e:                      # WCSLIB raises many unrelated types for bad headers
        reason = str(e).strip().splitlines()
        return _pixel_axes("The WCS in the header is invalid, so pixel space is used"
                           + (f" ({reason[-1]})." if reason else "."))
    kinds = [_kind(w, i) for i in keep]
    # As written in the file: astropy renames old types such as VELO-HEL.
    names = tuple(str(header.get(f"CTYPE{i + 1}", "")).strip() for i in keep)
    centre = np.zeros(w.naxis)
    for i in keep:
        if i < w.naxis:
            centre[i] = (shape[i] - 1) / 2
    notes, sky, spectral, sizes = [], None, None, [1.0, 1.0, 1.0]

    sky_axes = [i for i, k in enumerate(kinds) if k == SKY]
    if len(sky_axes) == 2:
        try:
            sky = _sky(w, centre, keep, sky_axes)
            for i, size in zip(sky_axes, sky["pixel_arcsec"]):
                sizes[i] = size
        except Exception as e:
            notes.append(f"The sky coordinates are invalid, so the sky axes use pixel space ({e}).")
    elif sky_axes:
        notes.append("Only one sky axis is usable, so it uses pixel space.")

    spectral_axes = [i for i, k in enumerate(kinds) if k == SPECTRAL]
    if len(spectral_axes) == 1:
        i = spectral_axes[0]
        sizes[i] = None
        velocity = _is_velocity(names[i], w.wcs.cunit[keep[i]])
        try:
            spectral = _spectral(w, shape, centre, keep, i, names[i])
        except Exception as e:
            notes.append(f"The spectral coordinates are invalid ({e}).")
        label = "position-position-velocity"
        if not velocity:
            label += f" ({names[i] or 'spectral'} axis)"
        notes.append(f"The {AXES[i]} axis is spectral, not physical depth. This is not a true 3D shape.")
        if spectral and spectral["even"] is False:
            notes.append(f"The channels are not evenly spaced in {names[i]}, but the volume spaces them evenly.")
        if not sky and not sky_axes:
            notes.append("There are no sky coordinates, so the other axes use pixel space.")
        return Axes(tuple(kinds), names, label, tuple(sizes), sky, spectral, notes)
    if len(spectral_axes) > 1:
        return _pixel_axes("More than one axis is spectral, so pixel space is used.", names)

    if len(sky_axes) == 2:
        third = 3 - sum(sky_axes)
        sizes[third] = None
        notes.append(f"The header does not say how the {AXES[third]} axis relates to the sky axes. "
                     "Do not read it as physical depth.")
        return Axes(tuple(kinds), names, "position-position-unknown", tuple(sizes), sky, None, notes)

    if all(k == LENGTH for k in kinds):
        matrix = w.pixel_scale_matrix[np.ix_(keep, keep)]
        step = np.diag(matrix).copy()
        if np.isfinite(matrix).all() and step.all() and np.allclose(matrix, np.diag(step)):
            step *= [w.wcs.cunit[i].to(w.wcs.cunit[keep[0]]) for i in keep]
            notes.append("Pixel sizes from the header, in " + str(w.wcs.cunit[keep[0]]) + ": "
                         + ", ".join(f"{a} {s:g}" for a, s in zip(AXES, step)) + ".")
            if (step < 0).any():
                notes.append("A negative size means that coordinate falls along the volume axis. Nothing is flipped.")
            return Axes(tuple(kinds), names, "spatial axes", tuple(np.abs(step).tolist()), notes=notes)
        return _pixel_axes("The spatial axes are rotated or have no scale, so pixel space is used.", names)

    return _pixel_axes("The header has no usable WCS, so pixel space is used and voxels are drawn as cubes.", names)
