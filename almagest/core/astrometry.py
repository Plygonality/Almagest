# SPDX-License-Identifier: GPL-3.0-or-later
"""Distances from parallaxes, and Cartesian positions."""

import numpy as np

# How each star's distance was found (attribute alm_distance_method).
PARALLAX_RAW = 1        # 1000 / parallax, no correction applied
PARALLAX_BIAS = 2       # 1000 / (parallax - tentative_parallax_bias)
PARALLAX_OFFSET = 3     # 1000 / (parallax - user-set constant)
CATALOGUE_FALLBACK = 4  # parallax failed, distance column used instead
CATALOGUE_ONLY = 5      # the file has no parallax column
METHOD_LABELS = {
    PARALLAX_RAW: "parallax, no bias correction",
    PARALLAX_BIAS: "parallax, minus tentative_parallax_bias",
    PARALLAX_OFFSET: "parallax, minus user-set constant",
    CATALOGUE_FALLBACK: "catalogue distance, because the parallax failed",
    CATALOGUE_ONLY: "catalogue distance, no parallax column",
}


def correct_parallax(parallax, bias=None, constant=0.0):
    """Return ``(corrected, method, bias_is_null)``.

    The bias is subtracted. ESA: "The corrected parallax is given by
    parallax - tentative_parallax_bias (note the minus sign!)"
    https://www.cosmos.esa.int/web/gaia/dr4-parallax-bias-correction
    A null bias leaves the raw parallax and is flagged. ``constant`` is used
    only when there is no bias column (DR3), with the same sign convention.
    """
    parallax = np.asarray(parallax, dtype=np.float64)
    n = len(parallax)
    if bias is not None:
        null = ~np.isfinite(bias)
        return (parallax - np.where(null, 0.0, bias),
                np.where(null, PARALLAX_RAW, PARALLAX_BIAS).astype(np.int8),
                null)
    method = PARALLAX_OFFSET if constant else PARALLAX_RAW
    return parallax - constant, np.full(n, method, np.int8), np.zeros(n, bool)


def parallax_to_distance(parallax_mas):
    """1000 / parallax in mas gives parsecs; NaN unless the parallax is positive."""
    p = np.asarray(parallax_mas, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    np.divide(1000.0, p, out=out, where=p > 0)
    return out


def icrs_to_xyz(ra_deg, dec_deg, distance):
    """Right-handed ICRS position with the Sun at the origin, in float64."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack((distance * np.cos(dec) * np.cos(ra),
                     distance * np.cos(dec) * np.sin(ra),
                     distance * np.sin(dec)), axis=-1)


def icrs_to_galactic_xyz(xyz):
    """Rotate ICRS vectors to Galactic axes: +X to l=0, b=0 and +Z to b=+90.

    The rotation is astropy's own ICRS to Galactic transform of the unit axes.
    """
    from astropy.coordinates import SkyCoord
    axes = SkyCoord(ra=[0, 90, 0], dec=[0, 0, 90], unit="deg", frame="icrs").galactic
    matrix = axes.cartesian.xyz.value       # columns: images of the ICRS axes
    return np.asarray(xyz) @ matrix.T
