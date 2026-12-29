"""Gaussian splats made from cubes. All data here is synthetic."""

import numpy as np
import pytest

from almagest.core import AlmagestError, Cancelled, cube_process as cp, splats
from test_cubes import SKY, VELOCITY, noise, write

VOXELS = [(0.1, 0.1, 0.1), (0.05, 0.05, 0.4), (0.3, 0.1, 0.1), (0.1, 0.1, 0.013)]


def blob(shape=(24, 20, 16)):
    grid = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij")
    return np.exp(-((grid[0] - 0.2)**2 + grid[1]**2 + (grid[2] + 0.3)**2) / 0.1).astype("f4")


def centroid(positions, weights):
    return (positions * weights[:, None]).sum(0) / weights.sum()


@pytest.mark.parametrize("voxel", VOXELS)
@pytest.mark.parametrize("budget", [400, 5000, 10**6])
def test_light_and_position_are_kept(voxel, budget):
    values, origin = blob(), (1.0, -2.0, 3.0)
    s = splats.from_values(values, voxel, origin, budget, keep=1.0)
    volume = np.prod(s.cell)
    assert len(s.values) <= budget
    assert np.isclose(s.values.sum(dtype="f8") * volume, values.sum(dtype="f8") * np.prod(voxel), rtol=1e-5)
    assert np.isclose(s.report["light_kept"], 1, rtol=1e-5)
    index = np.argwhere(values > 0)
    expected = centroid(index * np.array(voxel) + origin, values[values > 0])
    # Cells are only balanced to within their own size when the blocks do not fit evenly.
    assert np.all(np.abs(centroid(s.positions, s.values) - expected) < 0.1 * max(s.cell))
    assert max(s.cell) / min(s.cell) < 2


def test_one_voxel_becomes_one_splat_at_its_centre():
    values = np.zeros((5, 6, 7), "f4")
    values[1, 4, 2] = 1
    s = splats.from_values(values, (0.5, 0.5, 0.5), (10, 20, 30))
    assert s.positions.tolist() == [[10.5, 22, 31]] and s.values.tolist() == [1]


def test_a_filled_region_has_the_optical_depth_of_the_volume():
    """The sum of overlapping splats along a line, from the middle and from the corner of a cell."""
    n, cell, strength = 21, 0.1, 0.5
    s = splats.from_values(np.ones((n, n, n), "f4"), (cell,) * 3, (0, 0, 0), keep=1.0)
    for direction in range(3):
        across = [i for i in range(3) if i != direction]
        for offset in (0.0, 0.5):
            at = (n // 2 + offset) * cell
            r2 = ((s.positions[:, across] - at)**2).sum(1)
            tau = (s.values * s.depth_factor * strength * np.exp(-r2 / (2 * s.sigma**2))).sum()
            assert np.isclose(tau, strength * n * cell, rtol=0.02)


def test_faintest_cells_go_first_and_are_counted():
    values = np.zeros((10, 10, 10), "f4")
    values[0] = 1
    values[5] = 0.005
    s = splats.from_values(values, (1, 1, 1), (0, 0, 0))
    assert len(s.values) == 100 and set(s.values) == {1}
    assert s.report["cells"] == {"total": 1000, "splats": 100, "too faint, left out": 100, "empty": 800}
    assert np.isclose(s.report["light_kept"], 1 / 1.005)


def test_empty_and_cancelled():
    with pytest.raises(AlmagestError, match="nothing to make splats of"):
        splats.from_values(np.zeros((3, 3, 3), "f4"), (1, 1, 1), (0, 0, 0))
    with pytest.raises(AlmagestError, match="budget"):
        splats.from_values(np.ones((3, 3, 3), "f4"), (1, 1, 1), (0, 0, 0), 0)
    with pytest.raises(Cancelled):
        splats.from_values(np.ones((3, 3, 3), "f4"), (1, 1, 1), (0, 0, 0), cancelled=lambda: True)


def test_report_of_a_spectral_cube(tmp_path):
    cube = cp.import_cube(write(tmp_path / "a.fits", noise(), SKY | VELOCITY), cp.Options(depth=1.0))
    s = splats.from_cube(cube)
    text = cp.to_text(cube.report)
    assert f"{len(s.values):,}, calculated from the values" in text
    assert "Splat cells" in text and "1 - exp(-light)" in text and "not a true 3D shape" in text


def test_colours():
    red, white, blue, green = (1, 0, 0), (1, 1, 1), (0, 0, 1), (0, 1, 0)
    values, depth = np.array([0, 0.5, 1.0]), np.array([1.0, 0.25, 0.0])
    assert splats.colours(splats.SINGLE, values, depth, green, red, white, blue).tolist() == [list(green)] * 3
    assert splats.colours(splats.VALUE, values, depth, green, red, white, blue).tolist() == [
        list(red), list(white), list(blue)]
    assert splats.colours(splats.SPECTRAL, values, depth, green, red, white, blue).tolist() == [
        list(blue), [1, 0.5, 0.5], list(red)]
    # 18% grey is 0.4614 in sRGB (IEC 61966-2-1).
    assert np.allclose(splats.base_colour((0.18, 0, 1)) * splats.SH_C0 + 0.5, (0.4614, 0, 1), atol=1e-4)


def test_ply_holds_the_usual_fields(tmp_path):
    path = tmp_path / "a.ply"
    splats.write_ply(path, np.array([[1, 2, 3], [4, 5, 6.0]]), [0.25, 1.0], 0.1, (1, 0.18, 0), ["caf\u00e9\nx"])
    head, body = path.read_bytes().split(b"end_header\n")
    lines = head.decode("ascii").splitlines()
    assert lines[:2] == ["ply", "format binary_little_endian 1.0"] and "element vertex 2" in lines
    assert lines[2] == "comment caf? x"
    fields = [line.split()[-1] for line in lines if line.startswith("property float")]
    data = np.frombuffer(body, [(f, "<f4") for f in fields])
    assert data["x"].tolist() == [1, 4] and data["rot_0"].tolist() == [1, 1]
    opacity = 1 / (1 + np.exp(-data["opacity"].astype("f8")))
    assert np.allclose(opacity, [0.25, splats.MAX_ALPHA], atol=1e-5)
    assert np.allclose(np.exp(data["scale_2"]), 0.1)
    base = np.stack([data["f_dc_0"], data["f_dc_2"]]) * splats.SH_C0 + 0.5
    assert np.allclose(base, [[1, 1], [0, 0]], atol=1e-6)       # float32


def test_spread_is_small_even_and_repeatable():
    at, cell = np.zeros((20000, 3)), (0.1, 0.2, 0.3)
    moved = splats.spread(at, cell)
    assert np.array_equal(moved, splats.spread(at, cell))
    assert np.all(np.abs(moved) <= splats.SPREAD * np.array(cell))
    assert np.all(np.abs(moved.mean(0)) < 0.005 * np.array(cell))


@pytest.mark.parametrize("name, first, last, expected", [
    ("VRAD", 5, 10, False), ("VELO-HEL", 284, -19, True), ("WAVE", 647, 685, False), ("FREQ", 1.41e9, 1.43e9, True),
    ("FREQ", 1.43e9, 1.41e9, False), ("VRAD", None, None, False)])
def test_red_is_the_receding_end(name, first, last, expected):
    assert splats.red_end_is_first({"name": name, "first": first, "last": last}) is expected
