import numpy as np
import pytest

from almagest.core import astrometry as a
from almagest.core import pipeline as p
from synthetic import data, has, run


@pytest.mark.parametrize("ra,dec,axis", [
    (0, 0, (1, 0, 0)), (90, 0, (0, 1, 0)), (180, 0, (-1, 0, 0)), (270, 0, (0, -1, 0)),
    (0, 90, (0, 0, 1)), (123, -90, (0, 0, -1))])
def test_axes(ra, dec, axis):
    s = run(data(ra=[ra], dec=[dec], parallax=[100.0]))
    assert s.arrays["position"].dtype == np.float64
    assert np.allclose(s.arrays["position"][0], 10 * np.array(axis), atol=1e-12)


def test_right_handed():
    x, y, z = a.icrs_to_xyz(np.array([0, 90, 0.]), np.array([0, 0, 90.]), np.ones(3))
    assert np.allclose(np.cross(x, y), z)


def test_bias_is_subtracted():
    s = run(data(parallax=[10.0], parallax_bias=[-0.046]))
    assert s.arrays["distance"][0] == pytest.approx(1000 / 10.046, rel=1e-14)
    assert s.arrays["distance_method"][0] == a.PARALLAX_BIAS


def test_null_bias_uses_raw_parallax_and_flags():
    s = run(data(2, parallax_bias=[np.nan, -0.046]))
    assert s.arrays["distance"][0] == 100.0
    assert list(has(s, p.BIAS_NULL)) == [True, False]
    assert list(s.arrays["distance_method"]) == [a.PARALLAX_RAW, a.PARALLAX_BIAS]


def test_dr3_has_no_correction_by_default_and_a_user_constant():
    assert run(data(), "DR3").arrays["distance"][0] == 100.0
    s = run(data(), "DR3", parallax_constant=-0.017)
    assert s.arrays["distance"][0] == pytest.approx(1000 / 10.017)
    assert s.arrays["distance_method"][0] == a.PARALLAX_OFFSET


def test_user_constant_never_stacks_on_the_dr4_bias():
    s = run(data(parallax_bias=[-0.046]), parallax_constant=-0.017)
    assert s.arrays["distance"][0] == pytest.approx(1000 / 10.046)
    assert any("ignored" in w for w in s.report["warnings"])


ROWS = dict(parallax=[10, 0, -3, np.nan, 0.9, 1.0, 10, 10], parallax_error=[.1, .1, .1, .1, .1, .1, np.nan, 0])


def test_bad_parallaxes_are_excluded_with_one_reason_each():
    s = run(data(8, **ROWS))
    assert list(s.arrays["source_id"]) == [1, 6]                   # S/N exactly 10 meets the limit
    assert s.report["excluded"] == {p.NOT_POSITIVE: 2, p.MISSING_PARALLAX: 1, p.LOW_SNR: 1, p.BAD_ERROR: 2}
    assert s.report["rows"] == {"read": 8, "imported": 2, "excluded": 6}


def test_fallback_uses_the_catalogue_distance():
    s = run(data(8, **ROWS, distance=[200, 201, 202, 203, 204, 205, np.nan, -1]), distance_fallback=True)
    assert list(s.arrays["source_id"]) == [1, 2, 3, 4, 5, 6]
    assert np.allclose(s.arrays["distance"], [100, 201, 202, 203, 204, 1000])
    assert list(s.arrays["distance_method"]) == [1, 4, 4, 4, 4, 1]
    assert s.report["fallback_reason"] == {p.NOT_POSITIVE: 2, p.MISSING_PARALLAX: 1, p.LOW_SNR: 1}
    assert s.report["excluded"] == {p.BAD_ERROR: 2}


def test_snr_uses_the_corrected_parallax():
    d = data(parallax=[0.98], parallax_error=[0.1])
    assert run(d).report["rows"]["imported"] == 0
    d["parallax_bias"] = np.array([-0.05])
    s = run(d)
    assert s.arrays["parallax_snr"][0] == pytest.approx(10.3)


def test_snr_limit_is_adjustable_and_zero_turns_it_off():
    d = data(2, parallax=[1, 1], parallax_error=[0.3, np.nan])
    assert run(d, snr_min=3).report["rows"]["imported"] == 1
    s = run(d, snr_min=0)
    assert s.report["rows"]["imported"] == 2 and list(has(s, p.NO_SNR)) == [False, True]


def test_dr4_missing_parallax_known_issue_is_counted_apart():
    s = run(data(3, parallax=[np.nan, np.nan, 10],
                 astrometry_origin=["nss_acceleration_astro", "all_source_astrometry", "all_source_astrometry"]))
    assert s.report["excluded"] == {p.MISSING_NSS: 1, p.MISSING_PARALLAX: 1}


def test_invalid_position_wins_over_every_other_reason_and_over_fallback():
    s = run(data(4, ra=[np.nan, 400, 10, 10], dec=[0, 0, 91, 0], parallax=[-1, 10, 10, 10]), distance_fallback=True)
    assert s.report["excluded"] == {p.BAD_POSITION: 3}


def test_catalogue_distance_without_a_parallax_column():
    s = run(data(3, parallax=None, parallax_error=None, distance=[50, np.nan, 0]))
    assert list(s.arrays["distance"]) == [50] and s.arrays["distance_method"][0] == a.CATALOGUE_ONLY
    assert s.report["excluded"] == {p.BAD_DISTANCE: 2}


def test_galactic_frame():
    """Against the textbook spherical formulas, independent of astropy.

    Defining constants of the Galactic frame in ICRS: ESA SP-1200 (Hipparcos)
    vol. 1, section 1.5.3: pole 192.85948, +27.12825; ascending node l = 32.93192.
    """
    pole_ra, pole_dec, node = np.radians([192.85948, 27.12825, 32.93192])
    rng = np.random.default_rng(5)
    ra = np.r_[192.85948, rng.uniform(0, 360, 200)]
    dec = np.r_[27.12825, np.degrees(np.arcsin(rng.uniform(-1, 1, 200)))]
    r, d = np.radians(ra), np.radians(dec)
    sin_b = np.sin(d) * np.sin(pole_dec) + np.cos(d) * np.cos(pole_dec) * np.cos(r - pole_ra)
    # cos b cos(l - node) and cos b sin(l - node)
    c = np.cos(d) * np.sin(r - pole_ra)
    s = np.sin(d) * np.cos(pole_dec) - np.cos(d) * np.sin(pole_dec) * np.cos(r - pole_ra)
    expected = np.stack((c * np.cos(node) - s * np.sin(node), c * np.sin(node) + s * np.cos(node), sin_b), axis=1)
    out = run(data(201, ra=ra, dec=dec, parallax=np.full(201, 100.)), frame="GALACTIC")
    assert np.allclose(out.arrays["position"], 10 * expected, rtol=0, atol=1e-5)
    assert np.allclose(out.arrays["position"][0], [0, 0, 10], atol=1e-5)
    assert out.report["frame"] == "GALACTIC"


def test_scale_changes_position_but_not_distance():
    s = run(data(ra=[0]), units_per_parsec=0.1)
    assert np.allclose(s.arrays["position"][0], [10, 0, 0]) and s.arrays["distance"][0] == 100


def test_epoch_is_read_not_assumed():
    s = run(data(3, ref_epoch=[2016.0, 2017.5, np.nan]))
    assert s.report["ref_epoch"] == {"J2016": 1, "J2017.5": 1, "unknown": 1}
    assert any("more than one" in w for w in s.report["warnings"])
    assert run(data(ref_epoch=None)).report["ref_epoch"] == {"unknown": 1}
