"""HEALPix geometry against values from healpy 1.20.1, which is not installed with the tests."""

import numpy as np

from almagest.core import healpix

NSIDE = 16
# z, phi, nested pixel, value interpolated from the ring-ordered map (pixel number modulo 97)
HEALPY = [
    (-0.828702, 4.635972, 2628, 51.3199074),
    (-0.526379, 6.008404, 2932, 45.310904007),
    (0.602549, 1.785689, 419, 58.973550136),
    (0.164324, 4.074942, 517, 31.644574887),
    (-0.811743, 4.374454, 2633, 75.732556635),
    (-0.133746, 1.839219, 1355, 58.719092163),
    (-0.041897, 0.009362, 1087, 16.372252105),
    (-0.680522, 6.116431, 2902, 55.353500115),
    (0.469154, 1.87491, 392, 51.457853307),
    (-0.772656, 1.972832, 2439, 16.819635165),
    (-0.217544, 5.602786, 3060, 30.692638499),
    (0.03348, 3.676687, 1625, 34.932143092),
    (-0.138744, 2.961326, 1680, 66.136240479),
    (0.173597, 4.858643, 1989, 41.543420311),
    (0.99999, 0.19067, 255, 1.468090678),
    (-0.99999, 4.441993, 2560, 62.572542252),
    (0.9985, 2.351443, 511, 1.399807548),
    (-0.9985, 0.570844, 2048, 60.810100907),
    (0.666667, 4.150044, 614, 36.772277602),
    (-0.666667, 5.85256, 2917, 65.113391045),
    (0.0, 1.301821, 1433, 61.760239819),
]


def test_pixels_and_interpolation_match_healpy():
    z, phi, pixel, value = (np.array(c) for c in zip(*HEALPY))
    assert np.array_equal(healpix.nested(NSIDE, z, phi), pixel)
    pixels, weights = healpix.interpolation(NSIDE, z, phi)
    assert np.allclose((pixels % 97 * weights).sum(0), value, atol=1e-6)
    assert np.allclose(weights.sum(0), 1) and weights.min() >= 0


def test_every_pixel_has_its_own_nested_number():
    for nside in (1, 2, 32):
        assert np.array_equal(np.sort(healpix.ring_to_nested(nside)), np.arange(12 * nside**2))


def test_interpolation_at_a_pixel_centre_is_that_pixel():
    z, phi = healpix.ring_centres(NSIDE)
    pixels, weights = healpix.interpolation(NSIDE, z, phi)
    values = np.random.default_rng(0).normal(size=len(z))
    assert np.allclose((values[pixels] * weights).sum(0), values, atol=1e-6)
