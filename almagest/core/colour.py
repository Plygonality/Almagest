# SPDX-License-Identifier: GPL-3.0-or-later
"""Temperature from colour, and colour from temperature."""

import csv
import functools
import os

import numpy as np

# How each star's temperature was found (attribute alm_temperature_source).
TEFF_NONE = 0
TEFF_CATALOGUE = 1
TEFF_BP_RP = 2
SOURCE_LABELS = {
    TEFF_CATALOGUE: "catalogue temperature",
    TEFF_BP_RP: "estimated from BP-RP",
    TEFF_NONE: "none: neutral white",
}

# Mucciarelli, Bellazzini & Massari 2021, A&A 653, A90, equation 1 and Table 1,
# rows (BP-RP)0, arXiv:2106.03882. theta = 5040 / Teff
#   = b0 + b1 C + b2 C^2 + b3 [Fe/H] + b4 [Fe/H]^2 + b5 [Fe/H] C
# The paper separates giants from dwarfs at log g = 3.0.
_DWARF = (0.4929, 0.5092, -0.0353, 0.0192, -0.0020, -0.0395)
_GIANT = (0.5323, 0.4775, -0.0344, -0.0110, -0.0020, -0.0009)
DWARF_RANGE = (0.39, 1.50)
GIANT_RANGE = (0.33, 1.81)
GIANT_LOGG = 3.0


def teff_from_bp_rp(bp_rp0, feh, giant):
    """Temperature from dereddened BP-RP; NaN outside the valid colour range."""
    c, feh, giant = np.broadcast_arrays(np.asarray(bp_rp0, float), np.asarray(feh, float), np.asarray(giant, bool))
    b = [np.where(giant, g, d) for d, g in zip(_DWARF, _GIANT)]
    theta = b[0] + b[1] * c + b[2] * c**2 + b[3] * feh + b[4] * feh**2 + b[5] * feh * c
    low = np.where(giant, GIANT_RANGE[0], DWARF_RANGE[0])
    high = np.where(giant, GIANT_RANGE[1], DWARF_RANGE[1])
    ok = (c >= low) & (c <= high) & (theta > 0)
    out = np.full(c.shape, np.nan)
    np.divide(5040.0, theta, out=out, where=ok)
    return out


# Second radiation constant hc/k in nm K (exact in the 2019 SI).
_C2 = 1.438776877e7
# Linear Rec.709 from CIE XYZ, D65 white: ITU-R BT.709 primaries, as in IEC 61966-2-1.
_XYZ_TO_RGB = np.linalg.inv(np.array([
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505]]))
LUMA = np.array([0.2126, 0.7152, 0.0722])
TEFF_MIN, TEFF_MAX = 500.0, 200000.0


@functools.cache
def _observer():
    path = os.path.join(os.path.dirname(__file__), "data", "cie1931_2deg_1nm.csv")
    with open(path, newline="") as f:
        rows = list(csv.reader(f))[1:]
    table = np.array(rows, dtype=np.float64)
    return table[:, 0], table[:, 1:]


def blackbody_xyz(temperature):
    """CIE XYZ of a Planck spectrum, scaled to Y = 1."""
    t = np.atleast_1d(np.asarray(temperature, dtype=np.float64))
    wavelength, cmf = _observer()
    exponent = _C2 / (wavelength * t[:, None])
    # Planck's law without constants; exp(-x)/(1-exp(-x)) cannot overflow, and
    # subtracting the smallest exponent keeps cool spectra above underflow.
    spectrum = wavelength**-5.0 * np.exp(-(exponent - exponent.min(axis=1, keepdims=True)))
    spectrum /= -np.expm1(-exponent)
    xyz = spectrum @ cmf
    return xyz / xyz[:, 1:2]


def blackbody_xy(temperature):
    """CIE 1931 chromaticity (x, y)."""
    xyz = blackbody_xyz(temperature)
    return xyz[:, :2] / xyz.sum(axis=1, keepdims=True)


def xyz_to_rec709(xyz):
    """Linear Rec.709 with luminance 1.

    Colours outside the gamut (blackbodies below about 1900 K have negative
    blue) are mixed with D65 white of equal luminance until the lowest channel
    is 0. Luminance and approximate hue stay; saturation is lost. Channels may
    exceed 1, because colour carries no brightness here: luminance is always 1.
    """
    rgb = np.asarray(xyz) @ _XYZ_TO_RGB.T
    rgb = rgb / (rgb @ LUMA)[:, None]
    low = rgb.min(axis=1, keepdims=True)
    mix = np.where(low < 0, low / np.minimum(low - 1.0, -1e-12), 0.0)
    return np.clip(rgb + mix * (1.0 - rgb), 0.0, None)


@functools.cache
def _table():
    logs = np.linspace(np.log(TEFF_MIN), np.log(TEFF_MAX), 4096)
    return logs, xyz_to_rec709(blackbody_xyz(np.exp(logs)))


def temperature_to_rgb(temperature):
    """Linear Rec.709 colour with luminance 1; neutral white where NaN."""
    t = np.asarray(temperature, dtype=np.float64)
    out = np.ones(t.shape + (3,))
    known = np.isfinite(t)
    logs, table = _table()
    x = np.log(t[known])
    for i in range(3):
        out[known, i] = np.interp(x, logs, table[:, i])
    return out
