import numpy as np
import pytest

from almagest.core import colour, photometry
from almagest.core import pipeline as p
from synthetic import data, has, run


def test_absolute_magnitude_at_ten_parsecs():
    s = run(data(parallax=[100.0], g_mag=[5.0]))
    assert s.arrays["abs_mag"][0] == pytest.approx(5.0, abs=1e-12)


def test_five_magnitudes_are_a_factor_100():
    assert photometry.relative_luminosity(0) / photometry.relative_luminosity(5) == pytest.approx(100)


def test_extinction():
    d = data(2, parallax=[100, 100], ag=[1.0, np.nan])
    s = run(d)
    assert np.allclose(s.arrays["abs_mag"], [4, 5]) and list(has(s, p.EXTINCTION_ZERO)) == [False, True]
    s = run(d, extinction_correction=False)
    assert np.allclose(s.arrays["abs_mag"], [5, 5]) and not has(s, p.EXTINCTION_ZERO).any()


def test_star_without_magnitude_is_kept_dark_and_flagged():
    s = run(data(g_mag=[np.nan]))
    assert s.arrays["luminosity"][0] == 0 and np.isnan(s.arrays["abs_mag"][0]) and has(s, p.NO_G_MAG)[0]


@pytest.mark.parametrize("t,x,y", [(3000, .437, .404), (6500, .314, .324), (10000, .281, .288)])
def test_blackbody_chromaticity(t, x, y):
    assert colour.blackbody_xy(t)[0] == pytest.approx((x, y), abs=0.002)


def test_colour_has_unit_luminance_and_no_negative_channel():
    t = np.geomspace(500, 200000, 400)
    rgb = colour.temperature_to_rgb(t)
    assert np.allclose(rgb @ colour.LUMA, 1, atol=1e-6) and rgb.min() >= 0
    assert np.allclose(rgb, colour.xyz_to_rec709(colour.blackbody_xyz(t)), atol=2e-3)


def test_cool_is_red_and_hot_is_blue():
    cool, hot = colour.temperature_to_rgb(np.array([3000.0, 20000.0]))
    assert cool[0] > cool[1] > cool[2] and hot[2] > hot[1] > hot[0]


def test_white_point():
    # D65 white, CIE 15: XYZ = (0.95047, 1, 1.08883)
    assert colour.xyz_to_rec709(np.array([[0.95047, 1, 1.08883]]))[0] == pytest.approx((1, 1, 1), abs=1e-3)


def test_out_of_gamut_colour_is_desaturated_to_the_gamut_edge():
    xyz = colour.blackbody_xyz(1000)
    raw = (xyz @ colour._XYZ_TO_RGB.T)[0]
    out = colour.xyz_to_rec709(xyz)[0]
    assert raw.min() < 0 and out.min() == pytest.approx(0, abs=1e-12) and out @ colour.LUMA == pytest.approx(1)


def test_teff_relation_by_hand():
    # Equation 1 of Mucciarelli et al. 2021 at C = 0.82, written out.
    dwarf = 5040 / (0.4929 + 0.5092 * 0.82 - 0.0353 * 0.82**2)
    giant = 5040 / (0.5323 + 0.4775 * 0.82 - 0.0344 * 0.82**2 + 0.0110 - 0.0020 + 0.0009 * 0.82)
    assert colour.teff_from_bp_rp(0.82, 0, False) == pytest.approx(dwarf)
    assert colour.teff_from_bp_rp(0.82, -1, True) == pytest.approx(giant)


@pytest.mark.parametrize("c,giant,ok", [(.38, 0, 0), (.39, 0, 1), (1.5, 0, 1), (1.51, 0, 0),
                                        (.32, 1, 0), (.33, 1, 1), (1.81, 1, 1), (1.82, 1, 0)])
def test_teff_relation_range(c, giant, ok):
    assert np.isfinite(colour.teff_from_bp_rp(c, 0, bool(giant))) == bool(ok)


def test_temperature_sources_and_assumptions():
    nan = np.nan
    s = run(data(6, teff=[5800, nan, nan, nan, nan, -5], bp_rp=[.8, 1.0, 1.0, 3.0, nan, .8],
                 ebpminrp=[0, .2, nan, 0, 0, 0], mh=[0, 0, nan, 0, 0, 0], logg=[4, 4, nan, 4, 4, 4]))
    t, src = s.arrays["teff"], s.arrays["teff_source"]
    assert list(src) == [1, 2, 2, 0, 0, 2]
    assert t[1] == pytest.approx(colour.teff_from_bp_rp(0.8, 0, False))        # dereddened
    assert t[2] == pytest.approx(colour.teff_from_bp_rp(1.0, 0, False))
    for bit in (p.REDDENING_ZERO, p.FEH_SOLAR, p.CLASS_DWARF):
        assert list(np.flatnonzero(has(s, bit))) == [2]
    assert np.isnan(t[3:5]).all() and np.all(s.arrays["colour"][3:5] == 1)     # neutral white
    assert list(np.flatnonzero(has(s, p.COLOUR_RANGE))) == [3]
    assert list(np.flatnonzero(has(s, p.NO_COLOUR))) == [4]
    assert list(np.flatnonzero(has(s, p.BAD_TEFF))) == [5]


def test_known_issue_flags():
    s = run(data(4, ap_origin=["ap_hot", "ap_hot", "ap_hot", "ap_xp"], flags_esphs=["", "0", "1", ""]))
    assert list(has(s, p.AP_SUSPECT)) == [True, False, False, False]
    assert list(has(s, p.AP_WRONG)) == [False, False, True, False]
