import subprocess
import sys

import pytest

from almagest.core import AlmagestError, adql, columns
from conftest import ROOT


@pytest.mark.parametrize("release", ["DR3", "DR4"])
def test_query_columns_import_without_overrides(release):
    q = adql.build_query(release, 8, 10)
    names = [part.strip().removeprefix("gs.") for part in q.split("FROM")[0].removeprefix("SELECT").split(",")]
    assert columns.detect_release(names)[0] == release
    expected = set(columns.COLUMN_MAPS[release]) - {"flags_esphs"}
    assert set(columns.build_mapping(names, release)) == expected
    assert "gs.phot_g_mean_mag <= 8" in q and "gs.parallax_over_error >= 10" in q
    assert f"gaia{release.lower()}.gaia_source" in q


def test_query_options():
    assert "parallax_over_error >=" not in adql.build_query("DR3", 8, 0)
    assert "ap_hot" in adql.build_query("DR4", 8, 10, True) and "ap_hot" not in adql.build_query("DR3", 8, 10, True)
    with pytest.raises(AlmagestError):
        adql.build_query("UNKNOWN", 8, 10)


def test_core_never_imports_bpy():
    code = ("import sys; sys.modules['bpy'] = None\n"
            "from almagest.core import adql, astrometry, catalog_io, colour, columns, photometry, pipeline, report, source_id")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
