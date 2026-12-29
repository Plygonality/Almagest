"""Regions of the 3D dust map. All maps here are synthetic."""

import json

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

from almagest.core import AlmagestError, Cancelled, cube_process, dust
from almagest.core.dust import Options
from synthetic_dust import blob, write_map


def galactic(l, b, d):
    return SkyCoord(l * u.deg, b * u.deg, d * u.pc, frame="galactic").cartesian.xyz.value


@pytest.fixture(scope="module")
def cloud(tmp_path_factory):
    return write_map(tmp_path_factory.mktemp("dust") / "blob.fits", blob(galactic(210, -19, 400), 40), nside=32)


@pytest.mark.parametrize("frame", ["ICRS", "GALACTIC"])
def test_a_cloud_lands_where_astropy_puts_it(cloud, frame):
    # The box is not centred on the cloud, so a wrong axis or sign moves it.
    options = Options(l=214, b=-16, distance=420, size=220, frame=frame, units_per_parsec=0.1, voxel_budget=40**3,
                      low_percentile=0, high_percentile=100)
    cube = dust.import_region(cloud, options)
    axes = [o + s * np.arange(n) for o, s, n in zip(cube.grid.origin, cube.grid.voxel_size, cube.values.shape)]
    index = np.unravel_index(cube.values.argmax(), cube.values.shape)
    found = np.array([a[i] for a, i in zip(axes, index)]) + cube.report["location"]
    c = SkyCoord(210 * u.deg, -19 * u.deg, 400 * u.pc, frame="galactic")
    expected = (c.icrs if frame == "ICRS" else c).cartesian.xyz.value * 0.1
    assert np.linalg.norm(found - expected) < 0.1 * 15                  # a map pixel is 13 pc wide here
    middle = SkyCoord(214 * u.deg, -16 * u.deg, 420 * u.pc, frame="galactic")
    middle = (middle.icrs if frame == "ICRS" else middle).cartesian.xyz.value * 0.1
    assert np.allclose(cube.report["location"], middle, atol=1e-6)


def test_density_between_spheres_is_linear_in_its_logarithm(tmp_path):
    path = write_map(tmp_path / "a.fits", lambda x, y, z: np.exp(-np.sqrt(x * x + y * y + z * z) / 50), nside=8)
    cube = dust.import_region(path, Options(l=30, b=70, distance=300, size=100, voxel_budget=8**3, low_percentile=0,
                                            high_percentile=100, frame="GALACTIC", stretch="LINEAR"))
    n = cube.values.shape[0]
    axis = (np.arange(n) - (n - 1) / 2) * 100 / n
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1) + galactic(30, 70, 300)
    values = cube_process.original_values(cube.values, *cube.report["limits"], "LINEAR")
    assert np.allclose(values, np.exp(-np.linalg.norm(xyz, axis=-1) / 50), rtol=2e-4)


def test_box_around_the_sun_reads_the_whole_sky(tmp_path):
    path = write_map(tmp_path / "a.fits", lambda x, y, z: 1 + (x > 0), nside=8)
    cube = dust.import_region(path, Options(distance=0, size=400, voxel_budget=20**3, frame="GALACTIC",
                                            low_percentile=0, high_percentile=100))
    assert cube.values[-1].min() > 0.99 and cube.values[0].max() < 0.01
    counts = dict(cube.report["counts"])["Voxels"]
    assert 0 < counts["outside the map, set to background"] == counts["total"] - counts["with data"]
    assert cube.values[10, 10, 10] == 0 and "outside the map" in cube.report["warnings"][0]


def test_voxels_are_not_finer_than_the_map_supports(cloud):
    found = dust.inspect(cloud)
    p = dust.plan(found, Options(size=60, distance=400, voxel_budget=10**9))
    assert p.map_pixel / 2 / 1.5 < p.voxel <= p.map_pixel / 2
    assert dust.plan(found, Options(size=600, distance=400, voxel_budget=1000)).voxels == 10


def test_invalid_map_values_become_empty_and_are_counted(tmp_path):
    path = write_map(tmp_path / "a.fits", lambda x, y, z: 1 + 0 * x + np.abs(z), nside=4,
                     bad=[(i, p) for i in range(60) for p in range(96)])
    cube = dust.import_region(path, Options(distance=0, size=300, voxel_budget=12**3))
    counts = dict(cube.report["counts"])["Voxels"]
    assert counts["with data"] + counts["outside the map, set to background"] == counts["total"] == 12**3
    assert np.isfinite(cube.values).all()


def test_errors_are_clear(cloud, tmp_path):
    with pytest.raises(AlmagestError, match="outside the map, which covers 70 to 1250 pc"):
        dust.import_region(cloud, Options(distance=2000))
    with pytest.raises(AlmagestError, match="not found"):
        dust.import_region(str(tmp_path / "no.fits"))
    fits.PrimaryHDU(np.zeros((4, 4, 4), "f4")).writeto(tmp_path / "cube.fits")
    with pytest.raises(AlmagestError, match="not the dust map"):
        dust.inspect(str(tmp_path / "cube.fits"))
    short = tmp_path / "short.fits"
    short.write_bytes(open(cloud, "rb").read()[:200000])
    with pytest.raises(AlmagestError, match="incomplete|damaged"):
        dust.inspect(str(short))
    for bad in (dict(size=0), dict(b=95), dict(distance=-1), dict(units_per_parsec=0), dict(voxel_budget=1)):
        with pytest.raises(AlmagestError):
            dust.import_region(cloud, Options(**bad))
    with pytest.raises(Cancelled):
        dust.import_region(cloud, cancelled=lambda: True)


def test_report(cloud):
    r = dust.import_region(cloud, Options(name="Test", voxel_budget=1000)).report
    text = cube_process.to_text(json.loads(cube_process.to_json(r)))
    for part in ("ALMAGEST REGION IMPORT REPORT", "400 pc, 1,305 light-years", "does not glow", "CC BY 4.0", "Voxels"):
        assert part in text, part


def test_cloud_list():
    rows = dust.clouds()
    assert len(rows) == 98 and sum(r["sightlines"] for r in rows) == 326
    lagoon = next(r for r in rows if r["name"] == "Lagoon")     # table A.1: (6.9, -2.2) 1325 pc, (7.3, -2.4) 1220 pc
    assert (lagoon["l"], lagoon["b"], lagoon["distance"]) == (7.1, -2.3, 1272)
    assert all(r["nearest"] <= r["distance"] <= r["farthest"] and r["size"] >= 60 for r in rows)
