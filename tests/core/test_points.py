"""Tables of 3D points. All data here is synthetic."""

import json

import numpy as np
import pytest
from astropy.io import fits

from almagest.core import AlmagestError, Cancelled, cube_process, points, splats
from almagest.core.points import Options

RNG = np.random.default_rng(5)
P = np.round(RNG.uniform(-3, 3, (400, 3)) * (1, 0.5, 0.25), 4)
F = np.round(RNG.uniform(1, 10, 400), 4)


def table(path, columns, names):
    np.savetxt(path, np.column_stack(columns), "%.6f", ",", header=",".join(names), comments="")
    return str(path)


def image(path, *columns):
    fits.PrimaryHDU(np.column_stack(columns).astype("f4")).writeto(path, overwrite=True)
    return str(path)


def options(**kwargs):
    return Options(**({"x": "x", "y": "y", "z": "z", "values": ("f",), "stretch": "LINEAR",
                       "high_percentile": 100} | kwargs))


@pytest.fixture
def path(tmp_path):
    return table(tmp_path / "a.csv", [P, F], ["x", "y", "z", "f"])


def test_every_point_is_a_splat_at_its_own_place(path):
    cube, s = points.import_points([path], options(size=2.0), True)
    middle = (P.min(0) + P.max(0)) / 2
    assert np.allclose(s.positions, (P - middle) * 2 / np.ptp(P, axis=0).max(), atol=1e-6)
    assert np.allclose(s.values, F / F.max(), rtol=1e-6) and not s.regular
    assert np.isclose(splats.alpha(1, s.depth_factor, cube.report["strength"]), points.PEAK)
    assert dict(map(tuple, cube.report["counts"]))["Rows"] == {"read": 400, "used": 400}


@pytest.mark.parametrize("budget", [2**22, 3000])
def test_volume_holds_the_same_light_in_the_same_place(path, budget):
    _cube, s = points.import_points([path], options(), True)
    cube, none = points.import_points([path], options(voxel_budget=budget), False)
    v = cube.values
    assert none is None and v.size <= budget
    assert np.isclose(v.sum(dtype="f8") * np.prod(cube.grid.voxel_size), s.values.sum() * np.prod(s.cell), rtol=1e-4)
    index = np.argwhere(v > 0)
    at = index * np.array(cube.grid.voxel_size) + cube.grid.origin
    w = v[v > 0]
    splat_centre = (s.positions * s.values[:, None]).sum(0) / s.values.sum()
    assert np.allclose((at * w[:, None]).sum(0) / w.sum(), splat_centre, atol=0.05 * max(cube.grid.voxel_size) * 2)


def test_several_files_without_column_names(tmp_path):
    """Like the public Crab Nebula data: one FITS image per quantity, with the same positions."""
    r1, r2 = RNG.uniform(0, 5, 400), RNG.uniform(0, 3, 400)
    files = [image(tmp_path / "flux.fits", P[:, 1], P[:, 2], P[:, 0], F),
             image(tmp_path / "nii.fits", P[:, 1], P[:, 2], P[:, 0], r1),
             image(tmp_path / "sii.fits", P[:, 1], P[:, 2], P[:, 0], r2)]
    names = points.inspect(files).names
    assert names[:4] == ["flux: column 1", "flux: column 2", "flux: column 3", "flux: column 4"] and len(names) == 12
    o = Options(x="flux: column 3", y="flux: column 1", z="flux: column 2", stretch="LINEAR", high_percentile=100,
                values=("flux: column 4", "nii: column 4", "sii: column 4"), meaning=points.RATIOS)
    cube, s = points.import_points(files, o, True)
    ha = F / (1 + r1 + r2)
    parts = np.stack([ha, ha * r1, ha * r2])
    assert np.allclose(s.channels, parts / parts.max(), rtol=1e-4)
    assert any("ratio" in n for n in cube.report["notes"])
    image(tmp_path / "sii.fits", P[::-1, 1], P[::-1, 2], P[::-1, 0], r2)
    with pytest.raises(AlmagestError, match="do not describe the same points"):
        points.import_points(files, o, True)
    for order in (files[::-1], [files[1], files[0], files[2]]):         # a file browser can use any order
        with pytest.raises(AlmagestError, match="do not describe the same points"):
            points.import_points(order, o, True)
    image(tmp_path / "sii.fits", P[:9, 1], P[:9, 2], P[:9, 0], r2[:9])
    with pytest.raises(AlmagestError, match="400 and 9 rows"):
        points.import_points(files, o, True)


def test_sky_positions_and_distance(tmp_path):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    ra, dec, d = RNG.uniform(80, 82, 50), RNG.uniform(20, 22, 50), RNG.uniform(1.9, 2.1, 50)
    path = str(tmp_path / "a.ecsv")
    from astropy.table import Table
    Table([ra, dec, d * u.kpc, F[:50]], names=["ra", "dec", "dist", "f"]).write(path)
    assert points.guess(points.inspect([path])) == ("SKY", "ra", "dec", "dist")
    for frame in ("ICRS", "GALACTIC"):
        cube, s = points.import_points([path], options(mode="SKY", x="ra", y="dec", z="dist", frame=frame,
                                                       units_per_parsec=0.01), True)
        c = SkyCoord(ra * u.deg, dec * u.deg, d * u.kpc)
        expected = (c if frame == "ICRS" else c.galactic).cartesian.xyz.to_value(u.pc).T * 0.01
        assert np.allclose(s.positions + np.array(cube.report["location"]), expected, atol=1e-4)


def test_unusable_rows_are_counted_once(tmp_path):
    p, f = P[:20].copy(), F[:20].copy()
    p[0, 0] = p[1, 2] = np.nan
    f[1] = f[2] = np.nan
    f[3] = -5
    cube, s = points.import_points([table(tmp_path / "a.csv", [p, f], ["x", "y", "z", "f"])], options(), True)
    counts = dict(map(tuple, cube.report["counts"]))
    assert counts["Rows"] == {"read": 20, "used": 17, "position missing": 2, "value missing": 1}
    assert counts["Element 1"]["negative, set to 0"] == 1
    cells = cube.report["splats"]["cells"]
    assert cells["splats"] == len(s.values) == 16 and cells["without light"] == 1


def test_budget_keeps_the_brightest(path):
    cube, s = points.import_points([path], options(), True, budget=100)
    assert np.isclose(s.values.min(), np.sort(F)[-100] / F.max())
    assert cube.report["splats"]["cells"]["too faint for the budget, left out"] == 300
    assert np.isclose(cube.report["splats"]["light_kept"], np.sort(F)[-100:].sum() / F.sum())


def test_columns_are_only_guessed_from_names(path, tmp_path):
    assert points.guess(points.inspect([path])) == ("XYZ", "x", "y", "z")
    assert points.guess(points.inspect([image(tmp_path / "a.fits", P, F)])) == ("XYZ", "", "", "")


def test_spacing():
    grid = np.stack(np.meshgrid(*[np.arange(8) * 0.5] * 3), -1).reshape(-1, 3)
    assert np.isclose(points.spacing(np.concatenate([grid, grid])), 0.5)


def test_errors_are_clear(path, tmp_path):
    same = table(tmp_path / "s.csv", [np.ones((5, 3)), F[:5]], ["x", "y", "z", "f"])
    zero = table(tmp_path / "z.csv", [P[:5], F[:5] * 0], ["x", "y", "z", "f"])
    for file, change, message in ((path, {"x": ""}, "column for X"), (path, {"values": ()}, "one to 3 value"),
                                  (path, {"values": ("q",)}, "not in the file"), (path, {"values": ("x",)}, "twice"),
                                  (path, {"meaning": "RATIOS"}, "at least one ratio"), (path, {"size": 0}, "size"),
                                  (same, {}, "same place"), (zero, {}, "zero or negative"),
                                  (str(tmp_path / "none.csv"), {}, "not found")):
        with pytest.raises(AlmagestError, match=message):
            points.import_points([file], options(**change), True)
    with pytest.raises(Cancelled):
        points.import_points([path], options(), True, cancelled=lambda: True)


def test_report(path):
    for as_splats in (True, False):
        r = points.import_points([path], options(names=("Oxygen",)), as_splats)[0].report
        text = cube_process.to_text(json.loads(cube_process.to_json(r)))
        assert "ALMAGEST POINTS IMPORT REPORT" in text and "Oxygen" in text and "not measured" in text
