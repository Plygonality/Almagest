# SPDX-License-Identifier: GPL-3.0-or-later
"""G-band magnitudes and luminosities. Nothing here is bolometric."""

import numpy as np


def absolute_magnitude(g_mag, distance_pc, extinction=0.0):
    """M_G = G + 5 - 5 log10(d / pc) - A_G."""
    return np.asarray(g_mag) + 5.0 - 5.0 * np.log10(distance_pc) - extinction


def relative_luminosity(absolute_mag):
    """G-band luminosity relative to a star with M_G = 0."""
    return 10.0 ** (-0.4 * np.asarray(absolute_mag, dtype=np.float64))
