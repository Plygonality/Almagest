"""Several cubes, or several lines of one cube, in one object. All data here is synthetic."""

import json

import numpy as np
import pytest
from astropy import constants, units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

from almagest.core import AlmagestError, Cancelled, cube_process, elements
from almagest.core.elements import Element, Options

C = constants.c.to_value(u.km / u.s)
HI, HA, NII = 1.42040575e9, 6562.8, 6583.5       # Hz, Angstrom, Angstrom
FULL = dict(low_percentile=0, high_percentile=100, stretch="LINEAR", depth=1.0)


def cube(path, blobs, shape=(40, 36, 30), centre=(83.8, -5.4), pixel=(-0.004, 0.004), axis=("VRAD", "km/s", -30, 2),
         rest=None, frame="ICRS", crpix=None, invalid=False, unit="K"):
    """blobs: (ra, dec, value along the third axis in its own unit, width of it, brightness)."""
    nx, ny, nz = shape
    h = fits.Header()
    lon, lat = ("GLON-TAN", "GLAT-TAN") if frame == "GALACTIC" else ("RA---TAN", "DEC--TAN")
    h.update(CTYPE1=lon, CTYPE2=lat, CUNIT1="deg", CUNIT2="deg", CRVAL1=centre[0], CRVAL2=centre[1],
             CRPIX1=(crpix or (nx / 2, ny / 2))[0], CRPIX2=(crpix or (nx / 2, ny / 2))[1], CDELT1=pixel[0],
             CDELT2=pixel[1], CTYPE3=axis[0], CUNIT3=axis[1], CRVAL3=axis[2], CDELT3=axis[3], CRPIX3=1.0, BUNIT=unit)
    if frame != "GALACTIC":
        h["RADESYS"] = "ICRS"
    if rest:
        h["RESTFRQ"] = rest
    from astropy.wcs import WCS
    w = WCS(h).celestial
    y, x = np.mgrid[:ny, :nx]
    sky = w.pixel_to_world(x, y)
    third = axis[2] + axis[3] * np.arange(nz)
    data = np.zeros((nz, ny, nx), "f4")
    for ra, dec, at, width, brightness in blobs:
        d = sky.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg
        data += (brightness * np.exp(-d**2 / (2 * 0.012**2))[None] *
                 np.exp(-(third - at)**2 / (2 * width**2))[:, None, None]).astype("f4")
    if invalid:
        data[0, 0, 0] = np.nan
    fits.PrimaryHDU(data, h).writeto(path, overwrite=True)
    return str(path)


def centroid(v):
    return np.array([(v * g).sum() / v.sum() for g in np.indices(v.shape)])


@pytest.mark.parametrize("ctype, unit, convert", [
    ("FREQ", "Hz", u.doppler_radio(HI * u.Hz)), ("VOPT", "m/s", None), ("VELO", "m/s", None)])
def test_velocities_match_astropy(ctype, unit, convert):
    if ctype == "FREQ":
        values = HI * np.array([0.9, 1.0, 1.02])
        expected = (values * u.Hz).to_value(u.km / u.s, convert)
    else:
        values = np.array([-5e5, 0, 3e6])
        kind = u.doppler_optical if ctype == "VOPT" else u.doppler_relativistic
        f = (values * u.m / u.s).to(u.Hz, kind(HI * u.Hz))
        expected = f.to_value(u.km / u.s, u.doppler_radio(HI * u.Hz))
    assert np.allclose(elements.velocities(ctype, unit, values, HI), expected, atol=1e-6)


def test_cubes_on_one_grid_are_not_resampled(tmp_path):
    a = cube(tmp_path / "a.fits", [(83.8, -5.4, 0, 6, 1)], invalid=True)
    b = cube(tmp_path / "b.fits", [(83.83, -5.42, 10, 6, 5)], unit="Jy")
    c = elements.combine([Element(a, "A"), Element(b, "B")], Options(**FULL))
    assert c.values.shape == (2, 40, 36, 30)
    raw = fits.getdata(b).T.astype("f8")
    assert np.allclose(c.values[1], (raw - raw.min()) / (raw.max() - raw.min()), rtol=1e-6, atol=1e-12)
    assert not any("interpolation" in n for n in c.report["notes"])
    assert dict(map(tuple, c.report["counts"]))["A"]["NaN or blank in the source"] == 1


@pytest.mark.parametrize("other", [
    dict(pixel=(0.006, 0.005), shape=(50, 50, 30)),                               # mirrored, coarser
    dict(crpix=(25, 40), shape=(60, 60, 30)),                                     # shifted
    dict(axis=("VRAD", "m/s", 40e3, -1.5e3), shape=(40, 36, 60), scale=1e3),      # falling, other unit and step
    dict(axis=("FREQ", "Hz", HI * (1 + 35 / C), -HI * 2.5 / C), rest=HI, frequency=True),
    dict(frame="GALACTIC", centre=(209.0, -19.4), pixel=(-0.004, 0.004), shape=(90, 90, 30)),
    dict(pixel=(-0.001, 0.001), shape=(170, 170, 30)),                            # finer: averaged first
])
def test_other_grids_are_placed_by_sky_and_velocity(tmp_path, other):
    ra, dec, v, width = 83.815, -5.39, 6.0, 7.0
    scale, frequency = other.pop("scale", 1), other.pop("frequency", False)
    at, w = (HI * (1 - v / C), HI * width / C) if frequency else (v * scale, width * scale)
    a = cube(tmp_path / "a.fits", [(ra, dec, v, width, 1)])
    b = cube(tmp_path / "b.fits", [(ra, dec, at, w, 1)], **other)
    c = elements.combine([Element(a, "A"), Element(b, "B")], Options(**FULL))
    assert any("interpolation" in n for n in c.report["notes"])
    assert np.allclose(centroid(c.values[0]), centroid(c.values[1]), atol=0.15)
    difference = np.abs(c.values[0] - c.values[1])
    assert difference[c.values[1] > 0].max() < 0.06


def test_two_lines_of_one_wavelength_cube(tmp_path):
    """Like MUSE: both lines are in one cube, at the same velocity."""
    v = 40.0
    lines = [(83.8, -5.4, HA * (1 + v / C), 0.8, 1), (83.82, -5.4, NII * (1 + v / C), 0.8, 0.5)]
    path = cube(tmp_path / "a.fits", lines, shape=(40, 36, 60), axis=("AWAV", "Angstrom", 6540.0, 1.0))
    c = elements.combine([Element(path, "Ha", rest="6562.8 Angstrom"), Element(path, "NII", rest="658.35 nm")],
                         Options(velocity=(-300, 380), **FULL))
    ha, nii = centroid(c.values[0]), centroid(c.values[1])
    assert abs(ha[2] - nii[2]) < 0.1 and np.isclose(ha[0] - nii[0], 0.02 * np.cos(np.radians(5.4)) / 0.004, atol=0.1)
    s = c.report["spectral"]
    assert -300 <= s["first"] < s["last"] <= 380 and s["unit"] == "km/s"
    peak = s["first"] + ha[2] * (s["last"] - s["first"]) / (c.values.shape[3] - 1)
    assert abs(peak - v) < 2


def test_spacing_note_is_about_velocity(tmp_path):
    """Channels with a fixed ratio are uneven in wavelength, but even in velocity over a short range."""
    path = cube(tmp_path / "a.fits", [(83.8, -5.4, 6541, 1, 1)], axis=("WAVE-LOG", "Angstrom", 6540.0, 0.1))
    r = elements.combine([Element(path, rest="6564.6 Angstrom")], Options(**FULL)).report
    assert r["spectral"]["even"] and not any("evenly spaced" in n for n in r["notes"])
    path = cube(tmp_path / "b.fits", [(83.8, -5.4, 5000, 900, 1)], axis=("WAVE", "Angstrom", 3000.0, 150.0))
    r = elements.combine([Element(path, rest="6564.6 Angstrom")], Options(**FULL)).report
    assert not r["spectral"]["even"] and any("evenly spaced in velocity" in n for n in r["notes"])


def test_common_scale_keeps_the_ratio(tmp_path):
    a = cube(tmp_path / "a.fits", [(83.8, -5.4, 0, 6, 1)])
    b = cube(tmp_path / "b.fits", [(83.8, -5.4, 0, 6, 4)])
    c = elements.combine([Element(a), Element(b)], Options(common_scale=True, **FULL))
    assert np.isclose(c.values[1].max() / c.values[0].max(), 4, rtol=1e-3)
    d = cube(tmp_path / "d.fits", [(83.8, -5.4, 0, 6, 4)], unit="Jy")
    with pytest.raises(AlmagestError, match="needs one unit"):
        elements.combine([Element(a), Element(d)], Options(common_scale=True, **FULL))


def test_errors_are_clear(tmp_path):
    a = cube(tmp_path / "a.fits", [(83.8, -5.4, 0, 6, 1)])
    wave = cube(tmp_path / "w.fits", [(83.8, -5.4, 6563, 1, 1)], axis=("WAVE", "Angstrom", 6540.0, 1.0))
    plain = tmp_path / "p.fits"
    fits.PrimaryHDU(np.random.default_rng(0).random((5, 6, 7), "f4")).writeto(plain)
    far = cube(tmp_path / "far.fits", [(10, 10, 0, 6, 1)], centre=(10, 10))
    o = Options(**FULL)
    for items, options, message in (
            ([Element(wave, "Line")], o, "Line: .*Enter the rest wavelength"),
            ([Element(wave, rest="6563")], o, "not a wavelength"),
            ([Element(wave, rest="6563 kg")], o, "not a wavelength"),
            ([Element(a), Element(str(plain))], o, "another size"),
            ([Element(a), Element(far, "Far")], o, "Far does not overlap"),
            ([Element(a)], Options(velocity=(900, 1000), **FULL), "no planes between"),
            ([Element(a)], Options(velocity=(5, 5), **FULL), "lowest velocity"),
            ([Element(a)], Options(**(FULL | {"depth": None})), "Set its depth"),
            ([], o, "one to 3")):
        with pytest.raises(AlmagestError, match=message):
            elements.combine(items, options)
    with pytest.raises(Cancelled):
        elements.combine([Element(a)], o, cancelled=lambda: True)


def test_different_velocity_frames_give_a_warning(tmp_path):
    a = cube(tmp_path / "a.fits", [(83.8, -5.4, 0, 6, 1)])
    b = cube(tmp_path / "b.fits", [(83.8, -5.4, 0, 6, 1)])
    fits.setval(a, "SPECSYS", value="LSRK")
    fits.setval(b, "SPECSYS", value="BARYCENT")
    r = elements.combine([Element(a), Element(b)], Options(**FULL)).report
    assert "BARYCENT, LSRK" in r["warnings"][0]


def test_report_and_splats(tmp_path):
    from almagest.core import splats
    a = cube(tmp_path / "a.fits", [(83.8, -5.4, 0, 6, 1)])
    b = cube(tmp_path / "b.fits", [(83.83, -5.42, 10, 6, 5)])
    c = elements.combine([Element(a, "Hydrogen"), Element(b, "Sulphur")], Options(**FULL))
    s = splats.from_cube(c)
    assert s.channels.shape == (2, len(s.values)) and np.allclose(s.channels.sum(0), s.values, rtol=1e-5)
    text = cube_process.to_text(json.loads(cube_process.to_json(c.report)))
    for part in ("Hydrogen", "Sulphur", "not what the eye would see", "own brightness range", "Splat cells"):
        assert part in text, part


def test_mixing_colours():
    from almagest.core import splats
    light, rgb = splats.mix([[1, 0, 0.5, 0], [0, 2, 0.5, 0]], [1, 0.5], [[1, 0, 0], [0, 0, 1]])
    assert light.tolist() == [1, 1, 0.75, 0]
    assert np.allclose(rgb, [[1, 0, 0], [0, 0, 1], [2 / 3, 0, 1 / 3], [0, 0, 0]])
    same, strong = splats.mix([[1, 0, 0.5, 0], [0, 2, 0.5, 0]], [1, 0.5], [[1, 0, 0], [0, 0, 1]], contrast=2)
    assert same.tolist() == light.tolist() and np.allclose(strong, [[1, 0, 0], [0, 0, 1], [0.8, 0, 0.2], [0, 0, 0]])
