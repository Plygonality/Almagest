"""Real and synthetic files through the whole core pipeline."""

import gzip

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import MaskedColumn, Table

from almagest.core import AlmagestError, Cancelled, catalog_io, pipeline, report
from almagest.core.pipeline import Options, import_catalogue

BIG = 2**53 + 1


def table(release):
    """Three synthetic stars; the second has a null temperature, the third no parallax."""
    s = "_gspphot" if release == "DR3" else ""
    f = lambda v, u=None: MaskedColumn(v, mask=[x is None for x in v], unit=u) if None not in v else MaskedColumn(
        [0.0 if x is None else x for x in v], mask=[x is None for x in v], unit=u)
    t = Table()
    t["source_id"] = np.array([BIG, 5853498713190525696, 3], dtype=np.int64)
    t["ra"], t["dec"] = f([0.0, 90.0, 10.0], "deg"), f([0.0, 0.0, 10.0], "deg")
    t["parallax"], t["parallax_error"] = f([100.0, 50.0, None], "mas"), f([0.1, 0.1, None], "mas")
    t["phot_g_mean_mag"], t["bp_rp"] = f([5.0, 6.0, 7.0], "mag"), f([0.8, 0.9, 1.0], "mag")
    t["teff" + s], t["ag" + s], t["ebpminrp" + s] = f([5800.0, None, 5000.0], "K"), f([.1, .2, .3]), f([.05, .1, .15])
    t["logg" + s], t["mh" + s] = f([4.4, 4.5, 4.6]), f([0.0, -0.1, -0.2])
    t["ref_epoch"] = f([2016.0] * 3 if release == "DR3" else [2017.5] * 3, "yr")
    if release == "DR4":
        t["tentative_parallax_bias"] = f([0.0, 0.0, None], "mas")
        t["ap_origin"] = ["ap_xp"] * 3
    return t


def write(t, path, kind):
    if kind == "csv":
        t.write(path, format="ascii.csv")
    elif kind == "csv.gz":
        plain = path.with_suffix(".tmp")
        t.write(plain, format="ascii.csv")
        path.write_bytes(gzip.compress(plain.read_bytes()))
    elif kind in ("ecsv", "ecsv-comma"):
        t.write(path, format="ascii.ecsv", delimiter="," if "comma" in kind else " ")
    elif kind == "vot":
        t.write(path, format="votable")
    else:
        t.write(path, format="fits")
    return path


@pytest.mark.parametrize("release", ["DR3", "DR4"])
@pytest.mark.parametrize("kind", ["csv", "csv.gz", "ecsv", "ecsv-comma", "vot", "fits"])
def test_every_format_gives_the_same_stars(tmp_path, release, kind):
    s = import_catalogue(str(write(table(release), tmp_path / f"t.{kind}", kind)), Options())
    a = s.arrays
    assert s.report["release"] == release
    assert list(a["source_id"]) == [BIG, 5853498713190525696]
    assert np.allclose(a["position"], [[10, 0, 0], [0, 20, 0]], atol=1e-12)
    assert a["abs_mag"] == pytest.approx([4.9, 6 + 5 - 5 * np.log10(20) - .2], abs=1e-5)
    assert list(a["teff_source"]) == [1, 2]
    assert s.report["excluded"] == {pipeline.MISSING_PARALLAX: 1}


def test_dr3_and_dr4_agree_when_the_bias_is_zero(tmp_path):
    a = import_catalogue(str(write(table("DR3"), tmp_path / "a.csv", "csv")), Options()).arrays
    b = import_catalogue(str(write(table("DR4"), tmp_path / "b.csv", "csv")), Options()).arrays
    for key in a:
        if key not in ("distance_method",):     # raw parallax against bias-corrected
            assert np.array_equal(a[key], b[key], equal_nan=a[key].dtype.kind == "f"), key


def test_proxima_centauri(fixtures):
    """Real Gaia DR4 row; see tests/fixtures/README.md."""
    s = import_catalogue(str(fixtures / "proxima_dr4.csv"), Options())
    a, r = s.arrays, s.report
    row = dict(zip(*[line.split(",") for line in (fixtures / "proxima_dr4.csv").read_text().split()]))
    assert r["release"] == "DR4" and r["ref_epoch"] == {"J2017.5": 1}
    assert a["source_id"][0] == int(row["source_id"])
    d = 1000 / (float(row["parallax"]) - float(row["tentative_parallax_bias"]))
    assert a["distance"][0] == pytest.approx(d, rel=1e-14) and a["distance"][0] == pytest.approx(1.30, abs=0.005)
    ra, dec = np.radians(float(row["ra"])), np.radians(float(row["dec"]))
    assert np.allclose(a["position"][0],
                       [d * np.cos(dec) * np.cos(ra), d * np.cos(dec) * np.sin(ra), d * np.sin(dec)], rtol=1e-12)
    assert np.all(a["position"][0] < 0)          # RA in the third quadrant, southern sky
    # Independent check of the geometry through astropy.
    from astropy.coordinates import SkyCoord
    sky = SkyCoord(*a["position"][0], unit="pc", representation_type="cartesian").spherical
    assert sky.lon.deg == pytest.approx(float(row["ra"])) and sky.lat.deg == pytest.approx(float(row["dec"]))


def test_ids_keep_every_digit_when_some_are_missing(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text(f"source_id,ra,dec,parallax,parallax_error\n{BIG},1,2,10,.1\n,1,3,10,.1\nnull,1,4,10,.1\n")
    s = import_catalogue(str(f), Options())
    assert list(s.arrays["source_id"]) == [BIG, -1, -1]


def test_float_ids_are_refused(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("source_id,ra,dec,parallax,parallax_error\n5.853498713190526e18,1,2,10,.1\n")
    with pytest.raises(AlmagestError, match="floating point"):
        import_catalogue(str(f), Options())


def test_units_are_converted_and_wrong_ones_refused(tmp_path):
    t = Table({"ra": [90.0], "dec": [0.0], "parallax": [0.1], "parallax_error": [0.001]})
    t["ra"].unit, t["dec"].unit, t["parallax"].unit, t["parallax_error"].unit = "deg", "rad", "arcsec", "arcsec"
    t.write(tmp_path / "t.ecsv")
    assert import_catalogue(str(tmp_path / "t.ecsv"), Options()).arrays["distance"][0] == pytest.approx(10)
    t["parallax"].unit = "K"
    t.write(tmp_path / "bad.ecsv")
    with pytest.raises(AlmagestError, match="parallax.*K"):
        import_catalogue(str(tmp_path / "bad.ecsv"), Options())


def test_blocks_do_not_change_the_result(tmp_path, monkeypatch):
    n = 500
    rng = np.random.default_rng(3)
    t = Table({"source_id": rng.integers(2**53, 2**63 - 1, n), "ra": rng.uniform(0, 360, n),
               "dec": rng.uniform(-90, 90, n), "parallax": rng.uniform(1, 50, n), "parallax_error": np.full(n, .05)})
    t.write(tmp_path / "t.csv")
    whole = import_catalogue(str(tmp_path / "t.csv"), Options())
    for size in (37, 1000, 4096):
        monkeypatch.setattr(catalog_io, "BLOCK", size)
        parts = import_catalogue(str(tmp_path / "t.csv"), Options())
        assert parts.report == whole.report
        assert all(np.array_equal(parts.arrays[k], whole.arrays[k], equal_nan=True) for k in whole.arrays)


@pytest.mark.parametrize("text,message", [
    ("", "empty"), ("ra,dec\n1,2\n", "parallax"), ("ra,ra,dec,parallax\n1,1,2,3\n", "Duplicate"),
    ("ra,dec,parallax,parallax_error\n", "no rows"), ("ra,dec,parallax,parallax_error\n1,2,3\n", "damaged"),
    ("ra,dec,parallax,parallax_error\n1,abc,3,1\n", "dec"), ("<html></html>", "Not a CSV")])
def test_bad_files_give_a_clear_error(tmp_path, text, message):
    f = tmp_path / "t.csv"
    f.write_text(text)
    with pytest.raises(AlmagestError, match=message):
        import_catalogue(str(f), Options())


def test_fits_cube_is_not_a_catalogue(tmp_path):
    fits.PrimaryHDU(np.zeros((2, 2, 2))).writeto(tmp_path / "c.fits")
    with pytest.raises(AlmagestError, match="no table"):
        import_catalogue(str(tmp_path / "c.fits"), Options())


def test_cancel(tmp_path):
    f = write(table("DR4"), tmp_path / "t.csv", "csv")
    with pytest.raises(Cancelled):
        import_catalogue(str(f), Options(), cancelled=lambda: True)


def test_report_reconciles_and_is_readable(tmp_path):
    s = import_catalogue(str(write(table("DR4"), tmp_path / "t.csv", "csv")), Options())
    r = s.report
    assert r["rows"]["read"] == r["rows"]["imported"] + sum(r["excluded"].values()) == 3
    text = report.to_text(r)
    assert "t.csv" in text and pipeline.MISSING_PARALLAX in text and "not bolometric" in text
    assert "J2017.5 (2 stars)" in text and "J2017.5" in report.to_json(r)
    r["rows"]["imported"] += 1
    with pytest.raises(AlmagestError, match="reconcile"):
        report.reconcile(r)


def test_all_rows_excluded_is_reported_not_hidden(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("ra,dec,parallax,parallax_error\n1,2,-3,1\n")
    s = import_catalogue(str(f), Options())
    assert s.report["rows"] == {"read": 1, "imported": 0, "excluded": 1} and len(s.arrays["position"]) == 0
