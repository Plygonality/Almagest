import pytest

from almagest.core import AlmagestError, columns

DR3 = ["source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "teff_gspphot", "ag_gspphot",
       "ebpminrp_gspphot"]
DR4 = ["source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "teff", "ag", "ebpminrp",
       "tentative_parallax_bias"]


@pytest.mark.parametrize("names,epoch,expected", [
    (DR3, None, "DR3"), (DR4, None, "DR4"), ([n.upper() for n in DR4], None, "DR4"),
    (["ra", "dec", "parallax"], 2016.0, "DR3"), (["ra", "dec", "parallax"], 2017.5, "DR4"),
    (["ra", "dec", "parallax"], None, "UNKNOWN"), (["ra", "dec", "parallax"], 2015.5, "UNKNOWN"),
    (DR3 + ["teff"], None, "UNKNOWN"),
])
def test_detection(names, epoch, expected):
    assert columns.detect_release(names, epoch)[0] == expected


def test_official_names():
    assert columns.build_mapping(DR3, "DR3")["teff"] == "teff_gspphot"
    m = columns.build_mapping(DR4, "DR4")
    assert (m["teff"], m["ag"], m["ebpminrp"], m["parallax_bias"]) == ("teff", "ag", "ebpminrp",
                                                                     "tentative_parallax_bias")


def test_file_spelling_is_kept():
    assert columns.build_mapping(["RA", "Dec", "PARALLAX"], "DR3") == {"ra": "RA", "dec": "Dec",
                                                                       "parallax": "PARALLAX"}


def test_override_and_unmap():
    m = columns.build_mapping(DR3 + ["r_med_geo"], "DR3", {"distance": "r_med_geo", "teff": ""})
    assert m["distance"] == "r_med_geo" and "teff" not in m
    with pytest.raises(AlmagestError, match="nope"):
        columns.build_mapping(DR3, "DR3", {"teff": "nope"})


def test_every_missing_column_is_named():
    with pytest.raises(AlmagestError) as e:
        columns.check_required({}, "DR3", 10)
    assert all(word in str(e.value) for word in ("ra", "dec", "parallax", "distance"))


def test_missing_parallax_error():
    m = {"ra": "ra", "dec": "dec", "parallax": "parallax"}
    with pytest.raises(AlmagestError, match="parallax_error"):
        columns.check_required(m, "DR3", 10)
    columns.check_required(m, "DR3", 0)
    columns.check_required({"ra": "ra", "dec": "dec", "distance": "d"}, "DR3", 10)
