"""FITS cubes. All cubes here are synthetic."""

import gzip
import json
import tempfile

import numpy as np
import pytest
from astropy.io import fits
from astropy.visualization import AsinhStretch, LogStretch

from almagest.core import AlmagestError, Cancelled, cube_io, cube_process as cp
from almagest.core.cube_process import Options

SKY = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg", "CRVAL1": 83.8, "CRVAL2": -5.4,
       "CRPIX1": 4.0, "CRPIX2": 3.0, "CDELT1": -1 / 3600, "CDELT2": 1 / 3600, "RADESYS": "ICRS"}
VELOCITY = {"CTYPE3": "VRAD", "CUNIT3": "km/s", "CRVAL3": 5.0, "CRPIX3": 1.0, "CDELT3": 0.5}


def write(path, data, cards=None, **kwargs):
    hdu = fits.PrimaryHDU(np.asarray(data), **kwargs)
    hdu.header.update(cards or {})
    hdu.writeto(path, output_verify="silentfix", overwrite=True)
    return path


def raw_fits(path, shape, bright, value=9.0, cards=()):
    """Build a float32 file byte by byte, so no library decides the axis order.

    shape and bright are (NAXIS1, NAXIS2, ...) and a 1-based FITS pixel.
    """
    head = [("SIMPLE", "T"), ("BITPIX", "-32"), ("NAXIS", str(len(shape)))]
    head += [(f"NAXIS{i + 1}", str(n)) for i, n in enumerate(shape)] + list(cards)
    text = "".join(f"{k:<8}= {v:>20}".ljust(80) for k, v in head) + "END".ljust(80)
    offset, stride = 0, 1
    for n, p in zip(shape, bright):
        offset, stride = offset + (p - 1) * stride, stride * n
    data = np.zeros(stride, ">f4")
    data[offset] = value
    body = data.tobytes()
    path.write_bytes(text.ljust(-(-len(text) // 2880) * 2880).encode() + body.ljust(-(-len(body) // 2880) * 2880, b"\0"))
    return path


def noise(shape=(7, 11, 13), seed=1):
    return np.random.default_rng(seed).normal(10, 3, shape).astype(np.float32)


# ------------------------------------------------------ axis order, handedness

def test_bright_voxel_keeps_its_fits_coordinate(tmp_path):
    cube = cp.import_cube(raw_fits(tmp_path / "a.fits", (7, 6, 4), (3, 5, 2)))
    assert cube.values.shape == (7, 6, 4)
    assert np.argwhere(cube.values > 0).tolist() == [[2, 4, 1]]
    assert cube.values.flags.c_contiguous and cube.values.dtype == np.float32


@pytest.mark.parametrize("shape, bright, index, axes", [
    ((7, 6, 4, 1), (3, 5, 2, 1), [2, 4, 1], [1, 2, 3]),
    ((7, 6, 1, 4), (3, 5, 1, 2), [2, 4, 1], [1, 2, 4]),
    ((1, 7, 6, 4), (1, 3, 5, 2), [2, 4, 1], [2, 3, 4]),
])
def test_4d_with_one_single_axis(tmp_path, shape, bright, index, axes):
    cube = cp.import_cube(raw_fits(tmp_path / "a.fits", shape, bright), planes=3)
    assert np.argwhere(cube.values > 0).tolist() == [index]
    assert cube.report["fits_axes"] == axes
    assert any("was dropped" in n for n in cube.report["notes"])


@pytest.mark.parametrize("shape", [(1, 7, 6, 5), (7, 1, 6, 5), (7, 6, 1, 5), (7, 6, 5, 1)])
def test_4d_compressed(tmp_path, shape):
    data = noise(shape)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, compression_type="GZIP_1", quantize_level=0)]).writeto(
        tmp_path / "a.fits")
    out = reduced(tmp_path / "a.fits", (1, 1, 1), 2)
    assert np.array_equal(out, data.reshape(7, 6, 5).transpose(2, 1, 0))


def test_bright_voxel_position_in_space(tmp_path):
    grid = cp.import_cube(raw_fits(tmp_path / "a.fits", (7, 6, 4), (3, 5, 2)), Options(size=7.0)).grid
    # 1 unit per pixel, centred: the middle pixel (4, 3.5, 2.5) is the origin.
    assert np.allclose(grid.position((3, 5, 2)), (-1.0, 1.5, -0.5))
    assert np.allclose(grid.origin, grid.position((1, 1, 1)))
    assert np.allclose(np.array(grid.origin) + np.array([2, 4, 1]) * grid.voxel_size, grid.position((3, 5, 2)))


def test_position_after_averaging(tmp_path):
    cube = cp.import_cube(raw_fits(tmp_path / "a.fits", (8, 6, 4), (5, 1, 4)), Options(size=8.0, blocks=(4, 2, 2)))
    assert np.argwhere(cube.values > 0).tolist() == [[1, 0, 1]]
    centre = np.array(cube.grid.origin) + np.array([1, 0, 1]) * cube.grid.voxel_size
    # Block 1, 0, 1 covers FITS pixels 5-8, 1-2 and 3-4.
    assert np.allclose(centre, cube.grid.position((6.5, 1.5, 3.5)))


# ------------------------------------------------------------- invalid values

def test_scaled_integers_and_blank(tmp_path):
    header = [("BITPIX", "16"), ("BSCALE", "0.5"), ("BZERO", "100.0"), ("BLANK", "-32768")]
    data = np.arange(24, dtype=">i2")
    data[5] = -32768
    text = "SIMPLE  =                    T".ljust(80) + "BITPIX  =                   16".ljust(80)
    for k, v in [("NAXIS", 3), ("NAXIS1", 4), ("NAXIS2", 3), ("NAXIS3", 2), *header[1:]]:
        text += f"{k:<8}= {v:>20}".ljust(80)
    path = tmp_path / "a.fits"
    path.write_bytes((text + "END").ljust(2880).encode() + data.tobytes().ljust(2880, b"\0"))
    cube = cp.import_cube(path, Options(low_percentile=0, high_percentile=100))
    assert cube.report["source_range"] == [100.0, 111.5]
    assert cube.report["invalid"] == {"blank": 1, "infinite": 0}
    assert cube.values[1, 1, 0] == 0                                # element 5 is x=1, y=1, z=0
    assert np.isclose(cp.original_values(cube.values[3, 2, 1], *cube.report["limits"], "LINEAR"), 111.5)


def test_blank_in_unsigned_integers(tmp_path):
    # BZERO = 32768 is the FITS way to store uint16. BLANK refers to the stored value.
    data = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    path = write(tmp_path / "a.fits", data, {"BLANK": 7 - 32768})
    cube = cp.import_cube(path)
    assert cube.report["invalid"]["blank"] == 1 and cube.report["source_range"] == [0.0, 23.0]


def test_nan_and_infinity_become_background_and_are_counted(tmp_path):
    data = noise((4, 5, 6))
    data[0, 0, 0], data[1, 2, 3], data[3, 4, 5], data[2, 2, 2] = np.nan, np.inf, -np.inf, np.nan
    r = (cube := cp.import_cube(write(tmp_path / "a.fits", data))).report
    assert r["invalid"] == {"NaN": 2, "infinite": 2}
    assert r["source_voxels"] == {"total": 120, "valid": 116}
    assert r["output_voxels"]["empty, set to background"] == 4
    assert np.isfinite(cube.values).all()
    assert [cube.values[i] for i in ((0, 0, 0), (3, 2, 1), (5, 4, 3), (2, 2, 2))] == [0, 0, 0, 0]


def test_constant_cube(tmp_path):
    data = np.full((3, 4, 5), 2.5, np.float32)
    data[0, 0, 0] = np.nan
    cube = cp.import_cube(write(tmp_path / "a.fits", data))
    assert (cube.values.ravel()[1:] == 1).all() and cube.values[0, 0, 0] == 0
    assert "same value" in cube.report["warnings"][0]


def test_all_nan_cube(tmp_path):
    with pytest.raises(AlmagestError, match="no valid voxels"):
        cp.import_cube(write(tmp_path / "a.fits", np.full((3, 4, 5), np.nan, np.float32)))


@pytest.mark.parametrize("factor", [1e60, 1e-60])
def test_values_that_do_not_fit_in_float32(tmp_path, factor):
    with pytest.raises(AlmagestError, match="32-bit"):
        cp.import_cube(write(tmp_path / "a.fits", noise().astype(np.float64) * factor))


def test_ignored_blank_in_a_float_cube_is_reported(tmp_path):
    path = raw_fits(tmp_path / "a.fits", (4, 3, 2), (1, 1, 1), cards=[("BLANK", "-1")])
    assert any("BLANK" in w for w in cp.import_cube(path).report["warnings"])


# --------------------------------------------------------- averaging and slabs

def reference_average(data, blocks):
    """Slow and obvious. data is [z, y, x]; the result is [x, y, z]."""
    nz, ny, nx = data.shape
    bx, by, bz = blocks
    out = np.full((-(-nx // bx), -(-ny // by), -(-nz // bz)), np.nan)
    for i, j, k in np.ndindex(out.shape):
        block = data[k * bz:(k + 1) * bz, j * by:(j + 1) * by, i * bx:(i + 1) * bx].astype(float)
        block = block[np.isfinite(block)]
        if block.size:
            out[i, j, k] = block.mean()
    return out


def reduced(path, blocks, planes):
    hdu = cube_io.select(cube_io.inspect(path), None)
    with cube_io.open_cube(path, hdu, planes) as (_, _, slabs):
        averager = cp.BlockAverager(hdu.volume_shape, blocks)
        for z, slab in slabs():
            averager.add(z, slab)
        return averager.result()


@pytest.mark.parametrize("kind", ["float", "scaled", "compressed", "compressed scaled"])
@pytest.mark.parametrize("blocks", [(1, 1, 1), (2, 3, 4), (5, 1, 3), (13, 11, 7)])
def test_slabs_equal_full_read(tmp_path, kind, blocks):
    path = tmp_path / "a.fits"
    if "scaled" in kind:
        data = np.random.default_rng(2).integers(-500, 500, (7, 11, 13)).astype(np.int16)
        data[1:4, 2:7, 3:9] = -999
        truth = np.where(data == -999, np.nan, data * 0.25 + 3.0)
        extra = {"BSCALE": 0.25, "BZERO": 3.0, "BLANK": -999}
    else:
        data = truth = noise()
        data[1:4, 2:7, 3:9] = np.nan
        extra = {}
    if "compressed" in kind:
        # Tiles of 4 planes, which divide neither the blocks nor the slabs.
        hdu = fits.CompImageHDU(data, compression_type="GZIP_1", tile_shape=(4, 11, 13), quantize_level=0)
        hdu.header.update(extra)
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    else:
        hdu = fits.PrimaryHDU(data)
        hdu.header.update(extra)
        hdu.writeto(path)
    full = reduced(path, blocks, 7)
    assert np.allclose(full, reference_average(truth, blocks), rtol=1e-6, equal_nan=True)
    for planes in (1, 2, 3, 5):
        assert np.array_equal(reduced(path, blocks, planes), full, equal_nan=True)


def test_a_block_with_some_valid_voxels_uses_only_those(tmp_path):
    data = np.full((2, 2, 2), np.nan, np.float32)
    data[0, 0, 0], data[1, 1, 1] = 2, 6
    assert reduced(write(tmp_path / "a.fits", data), (2, 2, 2), 1).tolist() == [[[4.0]]]


def test_budget_and_plan(tmp_path):
    assert cp.choose_blocks((512, 512, 512), 512**3) == (1, 1, 1)
    assert cp.choose_blocks((512, 512, 512), 512**3 - 1) == (2, 2, 2)
    assert cp.choose_blocks((2000, 2000, 50), 60_000_000, free_axis=2) == (2, 2, 1)     # channels are kept
    assert cp.choose_blocks((50, 50, 9000), 9_000_000, free_axis=2) == (1, 1, 3)
    for shape in ((3, 1000, 7), (1, 1, 1), (999, 5, 5)):
        blocks = cp.choose_blocks(shape, 10)
        assert np.prod([-(-n // b) for n, b in zip(shape, blocks)]) <= 10
    hdu = cube_io.inspect(raw_fits(tmp_path / "a.fits", (8, 6, 4), (1, 1, 1))).cubes[0]
    plan = cp.make_plan(hdu, Options(voxel_budget=24))
    assert (plan.source_bytes, plan.blocks, plan.shape, plan.result_bytes) == (768, (2, 2, 2), (4, 3, 2), 96)
    with pytest.raises(AlmagestError, match="budget"):
        cp.make_plan(hdu, Options(voxel_budget=0))
    with pytest.raises(AlmagestError, match="Block"):
        cp.make_plan(hdu, Options(blocks=(0, 1, 1)))


# ------------------------------------------------------------- stretch, report

@pytest.mark.parametrize("kind", cp.STRETCHES)
def test_stretch_matches_astropy_and_can_be_undone(tmp_path, kind):
    x = np.linspace(0, 1, 101)
    reference = {"LINEAR": lambda v: v, "LOG": LogStretch(1000), "ASINH": AsinhStretch(0.1)}[kind]
    if kind == "LOG":       # astropy divides by log(a), as in its documentation: log(a x + 1) / log(a + 1)
        assert np.allclose(cp.stretch(x, kind), np.log(1000 * x + 1) / np.log(1001), atol=1e-12)
    assert np.allclose(cp.stretch(x, kind), reference(x), atol=1e-9)
    data = noise()
    cube = cp.import_cube(write(tmp_path / "a.fits", data), Options(stretch=kind, low_percentile=5, high_percentile=95))
    low, high = cube.report["limits"]
    assert np.allclose((low, high), np.percentile(data, (5, 95)), rtol=1e-6)
    source = data.transpose(2, 1, 0)
    inside = (source > low) & (source < high)
    assert np.allclose(cp.original_values(cube.values, low, high, kind)[inside], source[inside], rtol=1e-5)
    assert cube.values.min() == 0 and cube.values.max() == 1
    out = cube.report["output_voxels"]
    assert out["clipped to the lower limit"] == (source < low).sum()
    assert out["clipped to the upper limit"] == (source > high).sum()


def test_equal_percentiles_fall_back_to_the_full_range(tmp_path):
    r = cp.import_cube(raw_fits(tmp_path / "a.fits", (20, 20, 20), (3, 5, 2))).report
    assert r["limits"] == [0.0, 9.0] and "full range" in r["warnings"][0]


def test_bad_options(tmp_path):
    path = raw_fits(tmp_path / "a.fits", (4, 3, 2), (1, 1, 1))
    for options in (Options(low_percentile=50, high_percentile=50), Options(stretch="SQRT"), Options(size=0),
                    Options(high_percentile=float("nan"))):
        with pytest.raises(AlmagestError):
            cp.import_cube(path, options)


def test_report_text_and_json(tmp_path):
    path = write(tmp_path / "a.fits", noise(), {**SKY, **VELOCITY, "BUNIT": "K"})
    r = cp.import_cube(path, Options(depth=1.0, blocks=(2, 2, 2))).report
    text = cp.to_text(r)
    assert "position-position-velocity" in text and "not a true 3D shape" in text and "RA increases" in text
    assert json.loads(cp.to_json(r)) == r
    r["source_voxels"]["valid"] -= 1
    with pytest.raises(AlmagestError, match="add up"):
        cp.reconcile(r)


# ------------------------------------------------------------------------ WCS

def axes_of(tmp_path, cards, shape=(4, 5, 7), options=None):
    path = tmp_path / f"{len(list(tmp_path.iterdir()))}.fits"
    return cp.import_cube(write(path, noise(shape), cards), options or Options(depth=1.0)).axes


def test_normal_sky(tmp_path):
    sky = axes_of(tmp_path, {**SKY, **VELOCITY}).sky
    assert (sky["east_name"], sky["east_towards"], sky["north_towards"]) == ("RA", "-X", "+Y")
    assert sky["as_on_the_sky_from"] == "+Z"
    assert np.allclose(sky["pixel_arcsec"], 1.0, rtol=1e-6)
    assert np.allclose(sky["centre_deg"], (83.8, -5.4), atol=1e-9)      # the reference pixel is the centre


def test_mirrored_sky_is_reported_not_flipped(tmp_path):
    cards = {**SKY, **VELOCITY, "CDELT1": 1 / 3600}
    sky = axes_of(tmp_path, cards).sky
    assert sky["east_towards"] == "+X" and sky["as_on_the_sky_from"] == "-Z"
    data = noise()
    a = cp.import_cube(write(tmp_path / "x.fits", data, {**SKY, **VELOCITY}), Options(depth=1.0))
    b = cp.import_cube(write(tmp_path / "y.fits", data, cards), Options(depth=1.0))
    assert np.array_equal(a.values, b.values)


def test_rotated_sky(tmp_path):
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    rotated = {"PC1_1": c, "PC1_2": -s, "PC2_1": s, "PC2_2": c}
    sky = axes_of(tmp_path, {**SKY, **VELOCITY, **rotated}).sky
    # The inverse of [[-c, s], [s, c]] is itself: east is (-c, s), north is (s, c).
    assert sky["east_towards"] == "-X, 30.0 degrees off" and sky["north_towards"] == "+Y, 30.0 degrees off"
    assert sky["as_on_the_sky_from"] == "+Z"


def test_oblong_sky_pixels_keep_their_proportions(tmp_path):
    cube = cp.import_cube(write(tmp_path / "a.fits", noise((4, 5, 7)), {**SKY, **VELOCITY, "CDELT2": 3 / 3600}),
                          Options(size=3.0, depth=8.0))
    # X is 7 pixels of 1", Y is 5 pixels of 3" = 15", the longest: 3 units. Z is 8 units over 4 channels.
    assert np.allclose(cube.grid.pixel_size, (0.2, 0.6, 2.0), rtol=1e-6)


def test_galactic_sky_reports_the_ra_direction(tmp_path):
    from astropy.coordinates import SkyCoord
    cards = {**SKY, **VELOCITY, "CTYPE1": "GLON-CAR", "CTYPE2": "GLAT-CAR", "CRVAL1": 30.0, "CRVAL2": 0.0}
    sky = axes_of(tmp_path, cards).sky
    centre = SkyCoord(30, 0, unit="deg", frame="galactic")
    angle = centre.icrs.position_angle(SkyCoord(30, 0.001, unit="deg", frame="galactic").icrs).deg   # +Y, from north to east
    assert np.allclose(sky["centre_deg"], (centre.icrs.ra.deg, centre.icrs.dec.deg), atol=1e-9)
    # Galactic north lies 62 to 63 degrees west of north here, so RA rises mostly towards -Y.
    assert 270 < angle < 360
    assert sky["east_towards"] == f"-Y, {angle - 270:.1f} degrees off"


@pytest.mark.parametrize("cards, label, unit", [
    (VELOCITY, "position-position-velocity", "m / s"),
    ({"CTYPE3": "VELO-LSR", "CUNIT3": "m/s", "CDELT3": 500.0}, "position-position-velocity", "m / s"),
    ({"CTYPE3": "VELOCITY", "CUNIT3": "km/s", "CDELT3": 0.5}, "position-position-velocity", "km / s"),
    ({"CTYPE3": "FREQ", "CUNIT3": "Hz", "CRVAL3": 1.15e11, "CDELT3": 1e5}, "position-position-velocity (FREQ axis)", "Hz"),
    ({"CTYPE3": "AWAV", "CUNIT3": "Angstrom", "CRVAL3": 4750., "CDELT3": 1.25}, "position-position-velocity (AWAV axis)", "m"),
])
def test_spectral_axis_needs_a_depth(tmp_path, cards, label, unit):
    axes = axes_of(tmp_path, {**SKY, **cards})
    assert (axes.label, axes.spectral["unit"], axes.free_axis) == (label, unit, 2)
    assert any("not physical depth" in n for n in axes.notes)
    with pytest.raises(AlmagestError, match="Z axis is spectral.*Set its depth"):
        axes_of(tmp_path, {**SKY, **cards}, options=Options())


def test_spectral_range(tmp_path):
    spectral = axes_of(tmp_path, {**SKY, **VELOCITY}).spectral
    assert np.allclose((spectral["first"], spectral["last"]), (5000, 6500)) and spectral["even"]


def test_spectral_axis_first(tmp_path):
    cards = {"CTYPE1": "VRAD", "CUNIT1": "km/s", "CDELT1": 1.0, "CRPIX2": 1.0, "CRPIX3": 1.0,
             "CTYPE2": "RA---TAN", "CUNIT2": "deg", "CDELT2": -1 / 3600, "CRVAL2": 10.0,
             "CTYPE3": "DEC--TAN", "CUNIT3": "deg", "CDELT3": 1 / 3600, "CRVAL3": 20.0}
    axes = axes_of(tmp_path, cards)
    assert axes.free_axis == 0 and axes.spectral["axis"] == "X"
    assert (axes.sky["east_towards"], axes.sky["north_towards"], axes.sky["as_on_the_sky_from"]) == ("-Y", "+Z", "+X")


def test_unknown_third_axis_is_not_depth(tmp_path):
    axes = axes_of(tmp_path, SKY)
    assert axes.label == "position-position-unknown" and axes.free_axis == 2


def test_missing_and_invalid_wcs_use_pixel_space_and_say_so(tmp_path):
    missing = axes_of(tmp_path, {}, options=Options())
    assert missing.label == "pixel space" and "no usable WCS" in missing.notes[0]
    for bad in ({"CDELT1": 0.0}, {"CTYPE2": "RA---TAN"}, {"CTYPE1": "RA---XXX", "CTYPE2": "DEC--XXX"},
                {"CRVAL2": 95.0, "CRPIX1": 1e9}):
        axes = axes_of(tmp_path, {**SKY, **VELOCITY, **bad})
        assert axes.sky is None, bad
        assert any("pixel space" in n for n in axes.notes), bad


def test_spatial_axes_in_parsec(tmp_path):
    cards = {f"CTYPE{i}": c for i, c in ((1, "X"), (2, "Y"), (3, "Z"))} | {"CUNIT1": "pc", "CUNIT2": "pc", "CUNIT3": "kpc",
             "CDELT1": 2.0, "CDELT2": -1.0, "CDELT3": 0.004}
    axes = axes_of(tmp_path, cards, options=Options())
    assert axes.label == "spatial axes" and np.allclose(axes.sizes, (2, 1, 4))
    assert any("Nothing is flipped" in n for n in axes.notes)


# ----------------------------------------------------------------------- files

def test_list_and_choose_hdus(tmp_path):
    path = tmp_path / "a.fits"
    table = fits.BinTableHDU.from_columns([fits.Column("a", "E", array=np.zeros(3))])
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(noise(), name="DATA"), fits.ImageHDU(noise((9, 9)), name="FLAT"), table,
                  fits.CompImageHDU(noise(seed=3), name="STAT"),
                  fits.ImageHDU(noise((2, 3, 4, 5)), name="BIG4D")]).writeto(path)
    info = cube_io.inspect(path)
    assert [(h.name, h.usable) for h in info.hdus] == [("PRIMARY", False), ("DATA", True), ("FLAT", False), ("", False),
                                                       ("STAT", True), ("BIG4D", False)]
    assert info.hdus[4].compressed and info.hdus[4].shape == (13, 11, 7)
    with pytest.raises(AlmagestError, match="1 DATA, 4 STAT"):
        cp.import_cube(path)
    assert cp.import_cube(path, Options(hdu=1)).report["hdu_name"] == "DATA"
    for index, message in ((2, "2D"), (3, "table"), (5, "4D.*length 1"), (9, "no HDU 9")):
        with pytest.raises(AlmagestError, match=message):
            cp.import_cube(path, Options(hdu=index))


@pytest.mark.parametrize("shape", [(5,), (5, 6), (5, 6, 1, 1), (2, 3, 4, 5), (1, 2, 3, 4, 5)])
def test_other_dimensions_are_rejected(tmp_path, shape):
    with pytest.raises(AlmagestError, match="no data cube"):
        cp.import_cube(write(tmp_path / "a.fits", np.zeros(shape, np.float32)))


def packed(tmp_path, data=None):
    plain = write(tmp_path / "a.fits", noise() if data is None else data)
    path = tmp_path / "a.fits.gz"
    path.write_bytes(gzip.compress(plain.read_bytes()))
    return plain, path


@pytest.fixture
def temp(tmp_path):
    folder = tmp_path / "temp"
    folder.mkdir()
    return folder


def test_gzip_gives_the_same_cube_and_cleans_up(tmp_path, temp):
    plain, path = packed(tmp_path)
    info = cube_io.inspect(path)
    assert info.gzipped and info.size == plain.stat().st_size
    seen = []
    a = cp.import_cube(path, progress=lambda *_: seen.append(len(list(temp.iterdir()))), temp_dir=temp)
    assert max(seen) == 1 and not list(temp.iterdir())
    assert np.array_equal(a.values, cp.import_cube(plain).values)


def test_gzip_cleans_up_after_every_failure(tmp_path, temp, monkeypatch):
    plain, path = packed(tmp_path)
    with pytest.raises(Cancelled):
        cp.import_cube(path, cancelled=lambda: bool(list(temp.iterdir())), temp_dir=temp)
    assert not list(temp.iterdir())
    broken = tmp_path / "broken.fits.gz"
    _, large = packed(tmp_path, noise((60, 60, 60)))
    broken.write_bytes(large.read_bytes()[:-2000])
    seen = []
    with pytest.raises(AlmagestError, match="gzip file is damaged"):
        with cube_io.plain_file(cube_io.CubeFile(str(broken), True, 10**6), lambda f: seen.append(len(list(temp.iterdir()))),
                                temp_dir=temp):
            raise AssertionError("the damaged file was accepted")
    with pytest.raises(AlmagestError):
        cp.import_cube(broken, temp_dir=temp)
    assert not list(temp.iterdir())
    monkeypatch.setattr(cp.BlockAverager, "add", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cp.import_cube(path, temp_dir=temp)
    assert not list(temp.iterdir())


def test_gzip_checks_disk_space_first(tmp_path, temp, monkeypatch):
    _, path = packed(tmp_path)
    monkeypatch.setattr(cube_io.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1000})())
    with pytest.raises(AlmagestError, match="Not enough disk space"):
        cp.import_cube(path, temp_dir=temp)
    assert not list(temp.iterdir())


def test_gzip_uses_the_system_temp_folder_by_default(tmp_path, temp, monkeypatch):
    _, path = packed(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    cp.import_cube(path)
    assert not list(temp.iterdir())


def test_broken_files(tmp_path):
    good = write(tmp_path / "a.fits", noise((20, 20, 20)))
    short = tmp_path / "short.fits"
    short.write_bytes(good.read_bytes()[:20000])
    with pytest.raises(AlmagestError, match="incomplete"):
        cp.import_cube(short)
    (tmp_path / "b.fits").write_text("not a cube")
    with pytest.raises(AlmagestError, match="Not a FITS file"):
        cp.import_cube(tmp_path / "b.fits")
    with pytest.raises(AlmagestError, match="not found"):
        cp.import_cube(tmp_path / "missing.fits")


def test_cancel_while_reading(tmp_path):
    path = write(tmp_path / "a.fits", noise())
    done = []
    with pytest.raises(Cancelled):
        cp.import_cube(path, progress=lambda s, f: done.append(s), cancelled=lambda: done.count("Reading cube") == 2, planes=1)
    assert done.count("Reading cube") == 2
