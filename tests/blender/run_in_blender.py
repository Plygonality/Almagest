"""Headless Blender tests. Run through run_tests.py, which installs the built zip first."""

import importlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "core"))
MODULE = "bl_ext.user_default.almagest"
TMP = Path(tempfile.mkdtemp(prefix="almagest_test_"))
FLUX_TOLERANCE = 0.02       # relative, on the expected ratio 0.25


def mod(name):
    return importlib.import_module(f"{MODULE}.{name}")


def reset():
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=False)


def blocks():
    """Names of all data that an import can create."""
    return {kind: sorted(b.name for b in getattr(bpy.data, kind))
            for kind in ("objects", "pointclouds", "node_groups", "materials", "texts", "actions", "volumes")}


def catalogue(name="syn.csv", n=300):
    """A synthetic DR4 catalogue with nulls and rows that must be excluded.

    Of 300 rows, the 30 with i % 10 == 0 cycle through: valid, null, negative
    and low S/N. So 8 are valid, 8 null, 7 negative and 7 low S/N: 22 excluded.
    """
    rng = np.random.default_rng(7)
    path = TMP / name
    lines = ["source_id,ra,dec,parallax,parallax_error,tentative_parallax_bias,phot_g_mean_mag,bp_rp,teff,logg,mh,ag,"
             "ebpminrp,ruwe,ref_epoch"]
    for i in range(n):
        plx = [rng.uniform(5, 50), "", -1, 0.2][0 if i % 10 else (i // 10) % 4]
        teff = "" if i % 3 == 0 else rng.uniform(3000, 20000)
        lines.append(f"{2**53 + 1 + 977 * i},{rng.uniform(0, 360)},{rng.uniform(-90, 90)},{plx},0.05,-0.04,"
                     f"{rng.uniform(3, 12) if i % 17 else ''},{rng.uniform(0, 3)},{teff},4.4,0.0,0.1,0.05,1.0,2017.5")
    path.write_text("\n".join(lines) + "\n")
    return path


def import_gaia(path, **options):
    before = set(bpy.data.objects)
    result = bpy.ops.almagest.import_gaia(filepath=str(path), **options)
    assert result == {"FINISHED"}, result
    return (set(bpy.data.objects) - before).pop()


def fails(path, **options):
    """Run an import that must fail and return the message."""
    try:
        bpy.ops.almagest.import_gaia(filepath=str(path), **options)
    except RuntimeError as e:
        return str(e)
    raise AssertionError("the import did not fail")


def read(cloud, name, width=1, dtype=np.float32, field="value"):
    out = np.empty(len(cloud.attributes[name].data) * width, dtype)
    cloud.attributes[name].data.foreach_get(field, out)
    return out.reshape(-1, width) if width > 1 else out


def evaluated(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    return obj.evaluated_get(graph).data


def setting(obj, name):
    return mod("blender.nodes_stars").modifier_input(obj.modifiers["Almagest"], name)


def add_camera(distance, angle=0.2):
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    bpy.context.scene.collection.objects.link(cam)
    cam.data.angle, cam.data.clip_end = angle, 1e6
    bpy.context.scene.camera = cam
    cam.location = (0, 0, distance)
    return cam


def one_star(ra=0.0, plx=1000.0, g=0.0, dec=0):
    path = TMP / "one.csv"
    path.write_text(f"ra,dec,parallax,parallax_error,phot_g_mean_mag,teff_gspphot\n{ra},{dec},{plx},0.001,{g},\n")
    return path


def flux(size=96, engine="CYCLES"):
    """Integrated linear flux of a render (Cycles on the CPU), in pixel units."""
    s = bpy.context.scene
    s.render.engine, s.cycles.device, s.cycles.samples = engine, "CPU", 128
    s.cycles.use_denoising = s.cycles.use_adaptive_sampling = False
    s.render.resolution_x = s.render.resolution_y = size
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "OPEN_EXR", "32"
    s.render.filepath = str(TMP / "flux.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(s.render.filepath, check_existing=False)
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    rgb = pixels.reshape(-1, 4)[:, :3]
    return float(rgb.mean(axis=1).sum()), int(np.count_nonzero(rgb[:, 0] > 1e-9))


# ---------------------------------------------------------------- tests

def test_installed_from_zip_with_blenders_numpy():
    import addon_utils
    import astropy
    assert addon_utils.check(MODULE)[1]                 # loaded
    assert ".local" in astropy.__file__, astropy.__file__
    assert "extensions" not in np.__file__, np.__file__


def test_disable_and_enable_again():
    import addon_utils
    for _ in range(2):
        addon_utils.disable(MODULE)
        assert not hasattr(bpy.types, "ALMAGEST_PT_gaia") and not hasattr(bpy.types.WindowManager, "almagest")
        addon_utils.enable(MODULE)
        assert hasattr(bpy.types, "ALMAGEST_PT_gaia") and hasattr(bpy.types.WindowManager, "almagest")
    entries = [f.__module__.rpartition(".")[2] for f in bpy.types.TOPBAR_MT_file_import._dyn_ui_initialize()
               if f.__module__.startswith(MODULE)]
    assert sorted(entries) == ["ops_cube", "ops_elements", "ops_gaia", "ops_points", "ops_region"], entries      # one each, also after enabling again


def test_attributes_match_core():
    path = catalogue()
    obj = import_gaia(path)
    pipeline, source_id = mod("core.pipeline"), mod("core.source_id")
    a = pipeline.import_catalogue(str(path), pipeline.Options()).arrays
    cloud = obj.data
    assert obj.type == "POINTCLOUD" and len(cloud.points) == len(a["position"]) == 278
    assert np.array_equal(read(cloud, "position", 3, field="vector"), a["position"].astype("f4"))
    assert np.array_equal(read(cloud, "alm_color", 4, field="color")[:, :3], a["colour"].astype("f4"))
    for name, key in (("teff", "teff"), ("g_mag", "g_mag"), ("abs_mag", "abs_mag"), ("luminosity", "luminosity"),
                      ("distance", "distance"), ("parallax_snr", "parallax_snr"), ("ruwe", "ruwe")):
        assert np.array_equal(read(cloud, "alm_" + name), a[key].astype("f4"), equal_nan=True), name
    for name, key in (("flags", "flags"), ("distance_method", "distance_method"), ("teff_source", "teff_source")):
        assert np.array_equal(read(cloud, "alm_" + name, dtype=np.int32), a[key]), name
    ids = mod("blender.pointcloud").read_source_ids(cloud)
    assert np.array_equal(ids, a["source_id"]) and ids.min() > 2**53
    assert "radius" in cloud.attributes


def test_report_is_stored_and_reconciles():
    obj = import_gaia(catalogue())
    r = json.loads(obj["alm_report"])
    assert r["rows"] == {"read": 300, "imported": 278, "excluded": 22}
    assert sorted(r["excluded"].values()) == [7, 7, 8]
    assert obj["alm_frame"] == "ICRS" and obj["alm_units_per_parsec"] == 1 and obj["alm_release"] == "DR4"
    text = bpy.data.texts[f"Almagest Report {obj.name}"].as_string()
    assert "300  read" in text and "278  imported" in text
    out = TMP / "report.txt"
    assert bpy.ops.almagest.save_report(filepath=str(out)) == {"FINISHED"} and out.read_text() == text
    assert bpy.ops.almagest.save_report(filepath=str(TMP / "r.json")) == {"FINISHED"}
    assert json.loads((TMP / "r.json").read_text()) == r


def test_frame_scale_and_mapping_options():
    path = TMP / "odd.csv"
    path.write_text("my_ra,dec,parallax,parallax_error\n0,0,100,0.1\n")
    assert "ra" in fails(path)
    obj = import_gaia(path, col_ra="my_ra", units_per_parsec=0.5)
    assert np.allclose(read(obj.data, "position", 3, field="vector"), [[5, 0, 0]])
    galactic = import_gaia(path, col_ra="my_ra", frame="GALACTIC")
    p = read(galactic.data, "position", 3, field="vector")
    assert galactic["alm_frame"] == "GALACTIC" and not np.allclose(p, [[10, 0, 0]])
    assert np.isclose(np.linalg.norm(p), 10)


def test_screen_mode_formula_and_camera_updates():
    obj = import_gaia(catalogue())
    cam = add_camera(30.0)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 800, 400
    scene.render.resolution_percentage = 50
    lum, pos = read(obj.data, "alm_luminosity"), read(obj.data, "position", 3, field="vector")
    pixel = 2 * np.tan(cam.data.angle_x / 2) / 400
    for where in ((0, 0, 30), (50, -20, 5)):
        cam.location = where
        bpy.context.view_layer.update()
        e = evaluated(obj)
        d = np.linalg.norm(pos - np.array(where), axis=1)
        assert np.allclose(read(e, "radius"), d * pixel * 2.0 / 2, rtol=1e-4)       # 2 px wide
        assert np.allclose(read(e, "alm_emission"), 100 * lum / d**2 * 2**8, rtol=1e-4)


def test_screen_mode_ignores_import_scale():
    values = []
    for units in (1.0, 0.01):
        reset()
        obj = import_gaia(one_star(plx=100.0), units_per_parsec=units)
        add_camera(20.0 * units)
        values.append(read(evaluated(obj), "alm_emission")[0])
    assert np.isclose(*values, rtol=1e-4)


def test_apparent_magnitude_zero_emits_one():
    obj = import_gaia(one_star(plx=20.0, g=0.0))        # camera at the Sun
    add_camera(0.0)
    setting(obj, "Exposure").value = 0.0
    obj.update_tag()
    assert np.isclose(read(evaluated(obj), "alm_emission")[0], 1.0, rtol=1e-4)


def test_physical_mode_is_constant_in_the_world():
    obj = import_gaia(catalogue())
    setting(obj, "Mode").value = "Physical Falloff"
    setting(obj, "Exposure").value = 0.0
    cam = add_camera(30.0)
    for distance in (30, 60):
        cam.location.z = distance
        obj.update_tag()
        e = evaluated(obj)
        assert np.allclose(read(e, "radius"), 0.05)
        assert np.allclose(read(e, "alm_emission"), read(obj.data, "alm_luminosity"), rtol=1e-5)


def test_magnitude_limit_keeps_stars_without_magnitude():
    obj = import_gaia(catalogue())
    mag = read(obj.data, "alm_g_mag")
    setting(obj, "Magnitude Limit").value = 7.0
    obj.update_tag()
    left = read(evaluated(obj), "alm_g_mag")
    assert np.isnan(mag).any() and len(left) == np.count_nonzero(~(mag > 7.0)) < len(mag)


def _flux_ratio(mode):
    obj = import_gaia(one_star(ra=0.0, plx=1000.0))
    obj.location.x = -1.0                               # star at the world origin
    setting(obj, "Mode").value = mode
    setting(obj, "Star Size").value = 10.0
    setting(obj, "Star Radius").value = 0.05
    cam = add_camera(2.5, angle=0.17)
    near, wide = flux()
    cam.location.z = 5.0
    far, wide_far = flux()
    assert wide > 40 and wide_far > 40, (wide, wide_far)    # at least 7 pixels across
    print(f"    {mode}: {near:.2f} -> {far:.2f}, ratio {far / near:.5f}, lit pixels {wide} -> {wide_far}")
    assert abs(far / near - 0.25) <= 0.25 * FLUX_TOLERANCE, far / near


def test_flux_falls_to_a_quarter_in_screen_mode():
    _flux_ratio("Screen")


def test_flux_falls_to_a_quarter_in_physical_mode():
    _flux_ratio("Physical Falloff")


def _stars_in_line(count, engine="CYCLES", background=0.0):
    """Flux of `count` stars exactly behind each other, each of apparent magnitude 0."""
    path = TMP / "line.csv"
    rows = [f"0,90,{1000 / (10 + i)},0.001,0," for i in range(count)]
    path.write_text("ra,dec,parallax,parallax_error,phot_g_mean_mag,teff_gspphot\n" + "\n".join(rows) + "\n")
    obj = import_gaia(path)
    setting(obj, "Star Size").value = 10.0
    setting(obj, "Exposure").value = 0.0
    cam = add_camera(0.0, angle=0.17)       # at the Sun, looking to the north pole
    cam.rotation_euler = (np.pi, 0, 0)
    world = bpy.data.worlds.new("World")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = background
    bpy.context.scene.world = world
    return flux(engine=engine)[0]


def test_star_flux_is_emission_times_area():
    # Apparent magnitude 0 at Exposure 0 emits 1 over a disc 10 pixels wide.
    value = _stars_in_line(1)
    assert np.isclose(value, np.pi * 5**2, rtol=FLUX_TOLERANCE), value


def test_overlapping_stars_add_up():
    value = _stars_in_line(3)
    assert np.isclose(value, 3 * np.pi * 5**2, rtol=FLUX_TOLERANCE), value


def test_stars_never_darken_the_background():
    value = _stars_in_line(1, background=0.5) - 0.5 * 96 * 96
    assert np.isclose(value, np.pi * 5**2, rtol=FLUX_TOLERANCE), value


def test_five_magnitudes_render_100_times_fainter():
    values = []
    for g in (0.0, 5.0):
        reset()
        obj = import_gaia(one_star(g=g))
        obj.location.x = -1.0
        setting(obj, "Star Size").value = 10.0
        add_camera(2.5, angle=0.17)
        values.append(flux()[0])
    assert np.isclose(values[0] / values[1], 100, rtol=FLUX_TOLERANCE), values


def test_save_and_reopen():
    obj = import_gaia(catalogue())
    setting(obj, "Mode").value = "Physical Falloff"
    setting(obj, "Exposure").value = 3.5
    name, before = obj.name, {a.name: a.data_type for a in obj.data.attributes}
    ids = mod("blender.pointcloud").read_source_ids(obj.data)
    file = str(TMP / "saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=file)
    reset()
    bpy.ops.wm.open_mainfile(filepath=file)
    obj = bpy.data.objects[name]
    assert {a.name: a.data_type for a in obj.data.attributes} == before
    assert np.array_equal(mod("blender.pointcloud").read_source_ids(obj.data), ids)
    assert setting(obj, "Mode").value == "Physical Falloff" and setting(obj, "Exposure").value == 3.5
    assert json.loads(obj["alm_report"])["rows"]["imported"] == 278
    bpy.context.scene.render.resolution_x = 640
    bpy.context.scene.render.resolution_percentage = 50
    bpy.context.view_layer.update()
    assert setting(obj, "Image Width").value == 320 or \
        setting(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()), "Image Width").value == 320


def test_undo_removes_everything_in_one_step():
    bpy.context.preferences.edit.use_global_undo = True
    bpy.ops.ed.undo_push(message="before")
    before = blocks()
    assert bpy.ops.almagest.import_gaia("EXEC_DEFAULT", True, filepath=str(catalogue())) == {"FINISHED"}
    assert blocks() != before
    bpy.ops.ed.undo()
    assert blocks() == before, blocks()


def test_failed_imports_leave_nothing():
    before = blocks()
    bad = TMP / "bad.csv"
    bad.write_text("ra,dec\n1,2\n")
    assert "parallax" in fails(bad)
    bad.write_text("ra,dec,parallax,parallax_error\n1,2,-5,1\n")
    assert "zero or negative" in fails(bad)
    assert "not found" in fails(TMP / "missing.csv")
    assert blocks() == before


def test_failure_halfway_leaves_nothing():
    nodes, path = mod("blender.nodes_stars"), catalogue()
    before, original = blocks(), nodes.add_modifier

    def broken(obj, *args):
        original(obj, *args)
        raise RuntimeError("injected failure")

    nodes.add_modifier = broken
    try:
        assert "injected failure" in fails(path)
    finally:
        nodes.add_modifier = original
    assert blocks() == before, blocks()


def test_second_import_shares_nodes_and_material():
    first, second = import_gaia(catalogue()), import_gaia(catalogue("two.csv"))
    assert first.modifiers[0].node_group == second.modifiers[0].node_group
    assert len(bpy.data.materials) == len(bpy.data.node_groups) == 1
    setting(first, "Exposure").value = 1.0
    assert setting(second, "Exposure").value == 8.0


def test_a_user_group_with_our_name_is_not_touched():
    theirs = bpy.data.node_groups.new("Almagest Stars", "GeometryNodeTree")
    obj = import_gaia(catalogue())
    assert obj.modifiers[0].node_group != theirs and len(theirs.nodes) == 0


# ---------------------------------------------------------------- cubes

PPV = [(k, f"'{v}'" if isinstance(v, str) else v) for k, v in {
    "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CTYPE3": "VRAD", "CUNIT1": "deg", "CUNIT2": "deg", "CUNIT3": "km/s",
    "CRPIX1": 1.0, "CRPIX2": 1.0, "CRPIX3": 1.0, "CRVAL1": 80.0, "CRVAL2": 10.0, "CRVAL3": 5.0,
    "CDELT1": -0.001, "CDELT2": 0.001, "CDELT3": 0.5, "BUNIT": "K"}.items()]


def cube_file(name="cube.fits", shape=(7, 6, 4), bright=(3, 5, 2), cards=()):
    """A synthetic cube, written byte by byte: zero except one voxel of 9."""
    from raw_fits import raw_fits
    return raw_fits(TMP / name, shape, bright, cards=cards)


def noise_cube(name="noise.fits", n=20):
    from astropy.io import fits
    data = np.random.default_rng(3).normal(5, 1, (n, n + 1, n + 2)).astype("f4")
    data[2, 3, 4] = np.nan
    fits.PrimaryHDU(data).writeto(TMP / name, overwrite=True)
    return TMP / name


def import_cube(path, **options):
    options.setdefault("folder", str(TMP / "vdb"))
    before = set(bpy.data.objects)
    result = bpy.ops.almagest.import_cube(filepath=str(path), **options)
    assert result == {"FINISHED"}, result
    return (set(bpy.data.objects) - before).pop()


def cube_fails(path, **options):
    options.setdefault("folder", str(TMP / "vdb"))
    try:
        bpy.ops.almagest.import_cube(filepath=str(path), **options)
    except RuntimeError as e:
        return str(e)
    raise AssertionError("the import did not fail")


def loads(obj):
    """Blender can really read the voxels, not only the file header."""
    data = obj.data
    return data.grids.load() and "density" in data.grids and data.grids["density"].load() \
        and not data.grids.error_message


def vdb_files():
    return sorted(str(p) for p in TMP.rglob("*.vdb*"))


def test_bright_voxel_is_at_the_right_world_position():
    import openvdb
    # 7 x 6 pixels of equal size, 7 units wide; 4 channels over 8 units.
    # Middle of the cube: FITS pixel (4, 3.5, 2.5).
    obj = import_cube(cube_file(cards=PPV), size=7.0, depth=8.0)
    expected = np.array([-1.0, 1.5, -1.0])
    obj.location = (10, 20, 30)
    bpy.context.view_layer.update()
    grid = openvdb.read(bpy.path.abspath(obj.data.filepath), "density")
    active = [(v.min, v.value) for v in grid.iterOnValues()]
    assert active == [((2, 4, 1), 1.0)], active
    local = np.array(obj.data.grids["density"].matrix_object) @ (2, 4, 1, 1)
    assert np.allclose(local[:3], expected, atol=1e-5), local
    assert np.allclose(np.array(obj.matrix_world) @ local, (9, 21.5, 29, 1), atol=1e-5)


def _centroid(engine_size=80):
    """Light-weighted mean pixel (x to the right, y up) of a render, in Blender units."""
    flux(engine_size)
    image = bpy.data.images.load(bpy.context.scene.render.filepath, check_existing=False)
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    light = pixels.reshape(engine_size, engine_size, 4)[:, :, 0]
    y, x = np.mgrid[:engine_size, :engine_size] + 0.5
    scale = bpy.context.scene.camera.data.ortho_scale / engine_size
    return tuple(float((light * v).sum() / light.sum() - engine_size / 2) * scale for v in (x, y))


def test_bright_voxel_renders_at_the_right_place():
    import_cube(cube_file(cards=PPV), size=7.0, depth=8.0)
    cam = add_camera(20.0)
    cam.data.type, cam.data.ortho_scale = "ORTHO", 10.0
    front = _centroid()                                 # from +Z: x, y
    cam.location, cam.rotation_euler = (20, 0, 0), (np.pi / 2, 0, np.pi / 2)
    side = _centroid()                                  # from +X: y, z
    print(f"    from +Z {front}, from +X {side}")
    assert np.allclose(front, (-1.0, 1.5), atol=0.05) and np.allclose(side, (1.5, -1.0), atol=0.05)


def test_volume_values_and_metadata_match_core():
    import openvdb
    path = noise_cube()
    obj = import_cube(path, stretch="ASINH", low_percentile=5, high_percentile=95)
    cp = mod("core.cube_process")
    cube = cp.import_cube(str(path), cp.Options(stretch="ASINH", low_percentile=5, high_percentile=95))
    grid = openvdb.read(bpy.path.abspath(obj.data.filepath), "density")
    values = np.zeros(cube.values.shape, "f4")
    grid.copyToArray(values)
    assert np.array_equal(values, cube.values) and values[4, 3, 2] == 0
    r = json.loads(obj["alm_report"])
    assert r == json.loads(json.dumps(cube.report)) == json.loads(grid["alm_report"])
    assert (obj["alm_low"], obj["alm_high"], obj["alm_stretch"]) == (*r["limits"], "ASINH")
    assert np.isclose(grid["alm_low"], r["limits"][0]) and grid["alm_stretch"] == "ASINH"
    assert obj.type == "VOLUME" and loads(obj) and r["invalid"]["NaN"] == 1
    out = TMP / "cube_report.txt"
    assert bpy.ops.almagest.save_report(filepath=str(out)) == {"FINISHED"}
    assert out.read_text() == bpy.data.texts[f"Almagest Report {obj.name}"].as_string()


def test_emission_is_the_sum_along_the_view():
    # A constant cube is stored as 1. Seen through a depth of 3 with strength 0.5 it emits 1.5.
    from astropy.io import fits
    fits.PrimaryHDU(np.ones((30, 20, 20), "f4")).writeto(TMP / "ones.fits", overwrite=True)
    obj = import_cube(TMP / "ones.fits", size=3.0)
    obj.active_material.node_tree.nodes["Strength"].inputs[1].default_value = 0.5
    cam = add_camera(20.0)
    cam.data.type, cam.data.ortho_scale = "ORTHO", 1.0   # only the middle of the 2 x 2 face
    value = flux(32)[0] / 32**2
    print(f"    line of sight: {value:.4f}, expected 1.5")
    assert np.isclose(value, 1.5, rtol=0.05), value


def test_spectral_cube_is_labelled_and_needs_a_depth():
    path = cube_file(cards=PPV)
    before = blocks(), vdb_files()
    assert "Set its depth" in cube_fails(path)
    assert (blocks(), vdb_files()) == before
    obj = import_cube(path, depth=1.0)
    assert obj["alm_label"] == "position-position-velocity" and "PPV" in obj.name


def test_existing_vdb_files_are_never_overwritten():
    first = import_cube(noise_cube())
    path = Path(bpy.path.abspath(first.data.filepath))
    content = path.read_bytes()
    second = import_cube(noise_cube())
    assert second.data.filepath != first.data.filepath and path.read_bytes() == content


def test_gzip_and_non_ascii_names():
    import gzip
    folder = TMP / "h\u00e9 \u661f"
    folder.mkdir(exist_ok=True)
    path = folder / "n\u00e9bula \u661f.fits.gz"
    path.write_bytes(gzip.compress(noise_cube().read_bytes()))
    obj = import_cube(path, folder=str(folder / "cache"))
    assert loads(obj) and Path(obj.data.filepath).parent == folder / "cache"
    assert not list(Path(tempfile.gettempdir()).glob("almagest_*.fits"))


def test_cube_in_saved_file_survives_save_and_reopen():
    project = TMP / "project"
    project.mkdir()
    file = str(project / "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=file)
    obj = import_cube(noise_cube(), folder="", size=5.0)
    assert obj.data.filepath.replace("\\", "/") == "//almagest_cache/noise_hdu0.vdb", obj.data.filepath
    assert (project / "almagest_cache" / "noise_hdu0.vdb").is_file()
    obj.active_material.node_tree.nodes["Strength"].inputs[1].default_value = 7.0
    name, matrix = obj.name, np.array(obj.data.grids["density"].matrix_object)
    bpy.ops.wm.save_mainfile()
    reset()
    project = project.rename(TMP / "moved project")     # the whole project can move
    bpy.ops.wm.open_mainfile(filepath=str(project / "scene.blend"))
    obj = bpy.data.objects[name]
    assert loads(obj), obj.data.grids.error_message
    assert np.allclose(np.array(obj.data.grids["density"].matrix_object), matrix)
    assert obj.active_material.node_tree.nodes["Strength"].inputs[1].default_value == 7.0
    assert json.loads(obj["alm_report"])["shape"] == [22, 21, 20]


def test_unsaved_file_uses_the_preference_folder_and_can_be_collected():
    volume = mod("blender.volume")
    assert not bpy.data.is_saved
    assert volume.default_folder() == os.path.join(os.path.expanduser("~"), "almagest_cache")
    # --addons loads the extension without the preferences entry that a user has.
    addon = bpy.context.preferences.addons.new()
    addon.module = MODULE
    addon.preferences.cache_folder = str(TMP / "chosen")
    try:
        obj = import_cube(noise_cube(), folder="")
    finally:
        bpy.context.preferences.addons.remove(addon)
    original = Path(bpy.path.abspath(obj.data.filepath))
    assert original.parent == TMP / "chosen"
    assert not bpy.ops.almagest.collect_vdb.poll()      # nowhere to copy to yet
    (TMP / "later").mkdir()
    bpy.ops.wm.save_as_mainfile(filepath=str(TMP / "later" / "scene.blend"))
    assert Path(bpy.path.abspath(obj.data.filepath)).resolve() == original.resolve()
    assert bpy.ops.almagest.collect_vdb() == {"FINISHED"}
    copy = TMP / "later" / "almagest_cache" / original.name
    assert copy.read_bytes() == original.read_bytes()
    assert obj.data.filepath.replace("\\", "/") == "//almagest_cache/" + original.name
    assert loads(obj)


def test_undo_removes_the_cube_in_one_step():
    bpy.context.preferences.edit.use_global_undo = True
    bpy.ops.ed.undo_push(message="before")
    before = blocks()
    assert bpy.ops.almagest.import_cube("EXEC_DEFAULT", True, filepath=str(noise_cube()),
                                        folder=str(TMP / "vdb")) == {"FINISHED"}
    assert blocks() != before
    bpy.ops.ed.undo()
    assert blocks() == before, blocks()


def test_failed_cube_imports_leave_nothing():
    from astropy.io import fits
    before = blocks(), vdb_files()
    fits.PrimaryHDU(np.zeros((5, 5), "f4")).writeto(TMP / "flat.fits", overwrite=True)
    fits.PrimaryHDU(np.full((5, 5, 5), np.nan, "f4")).writeto(TMP / "nan.fits", overwrite=True)
    folder = TMP / "never made"
    assert "2D" in cube_fails(TMP / "flat.fits", folder=str(folder))
    assert "no valid voxels" in cube_fails(TMP / "nan.fits", folder=str(folder))
    assert "not found" in cube_fails(TMP / "missing.fits", folder=str(folder))
    (TMP / "a file").write_text("")
    assert "Cannot write" in cube_fails(noise_cube(), folder=str(TMP / "a file"))
    volume = mod("blender.volume")
    original = volume.make_material

    def broken(*args):
        original(*args)
        raise RuntimeError("injected failure")

    volume.make_material = broken
    try:
        assert "injected failure" in cube_fails(noise_cube(), folder=str(folder))
    finally:
        volume.make_material = original
    assert not folder.exists() and (blocks(), vdb_files()) == before, (blocks(), vdb_files())


def splat_support():
    return "type" in bpy.types.PointCloud.bl_rna.properties


def gas_cube(name="gas.fits"):
    """A synthetic spectral cube with long voxels: two blobs at different velocities."""
    from astropy.io import fits
    z, y, x = np.mgrid[-1:1:12j, -1:1:40j, -1:1:40j]
    data = np.exp(-((x + .4)**2 + y**2 + (z + .4)**2) / .06) + np.exp(-((x - .4)**2 + y**2 + (z - .4)**2) / .06)
    hdu = fits.PrimaryHDU(data.astype("f4"))
    hdu.header.update({k: v.strip("'") if isinstance(v, str) else v for k, v in PPV})
    hdu.writeto(TMP / name, output_verify="silentfix", overwrite=True)
    return TMP / name


def read_ply(path):
    head, body = Path(path).read_bytes().split(b"end_header\n")
    names = [line.split()[-1] for line in head.decode("ascii").splitlines() if line.startswith("property float")]
    return np.frombuffer(body, [(n, "<f4") for n in names])


def splat_light(obj, view, size=48):
    """Mean of 1 - exp(-light), the same for a volume and for splats."""
    cam = bpy.context.scene.camera
    from mathutils import Vector
    view = Vector(view).normalized()
    cam.location, cam.rotation_euler = view * 12, view.to_track_quat("Z", "Y").to_euler()
    flux(size)
    image = bpy.data.images.load(bpy.context.scene.render.filepath, check_existing=False)
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    light = pixels.reshape(-1, 4)[:, :3].astype("f8")
    return (-np.expm1(-light) if obj.type == "VOLUME" else light).mean(0)


def test_splats_need_a_blender_that_has_them():
    before = blocks(), vdb_files()
    if splat_support():
        obj = import_cube(gas_cube(), output="SPLATS", depth=2.0)
        assert obj.type == "POINTCLOUD" and obj.data.type == "GAUSSIAN_SPLAT" and vdb_files() == before[1]
        report = json.loads(obj["alm_report"])["splats"]
        assert report["cells"]["splats"] == len(obj.data.points) and report["light_kept"] >= 0.99
        assert "Splat cells" in bpy.data.texts[f"Almagest Report {obj.name}"].as_string()
        out = TMP / "splat_report.txt"
        assert bpy.ops.almagest.save_report(filepath=str(out)) == {"FINISHED"} and "Light kept" in out.read_text()
    else:
        assert "need Blender 5.3" in cube_fails(gas_cube(), output="SPLATS", depth=2.0)
        assert (blocks(), vdb_files()) == before


def test_splats_give_the_light_of_the_volume_from_every_side():
    if not splat_support():
        return print("    skipped: this Blender has no splats")
    path, views = gas_cube(), ((0.02, 0.01, 1), (1, 0.02, 0.01), (1, -0.6, 0.5))
    light = {}
    for output in ("VOLUME", "SPLATS"):
        reset()
        obj = import_cube(path, output=output, depth=2.0)
        if output == "VOLUME":
            obj.active_material.node_tree.nodes["Strength"].inputs[1].default_value = 2.0
        else:
            obj.almagest_splats.strength = 2.0
        add_camera(12.0)
        light[output] = [splat_light(obj, v)[0] for v in views]
    ratios = np.divide(light["SPLATS"], light["VOLUME"])
    print("    splats / volume:", ratios.round(3))
    assert np.allclose(ratios, 1, atol=0.04), ratios


def test_splat_colours_follow_the_settings_and_survive_saving():
    if not splat_support():
        return print("    skipped: this Blender has no splats")
    obj = import_cube(gas_cube(), output="SPLATS", depth=2.0)
    settings = obj.almagest_splats
    settings.color, settings.low, settings.middle, settings.high = (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 0, 0)
    settings.color_by = "SPECTRAL"
    settings.strength = 1.5
    base = read(obj.data, "radiance:base", 4, field="vector")
    z = read(obj.data, "position", 3, field="vector")[:, 2]
    rgb = base[:, :3] * 0.28209479 + 0.5
    assert rgb[z.argmin(), 2] > 0.9 > rgb[z.argmin(), 0] and rgb[z.argmax(), 0] > 0.9 > rgb[z.argmax(), 2]
    assert json.loads(obj["alm_report"])["spectral"]["axis"] == "Z"
    settings.color_by = "SINGLE"
    assert np.allclose(read(obj.data, "radiance:base", 4, field="vector")[:, :3] * 0.28209479 + 0.5, (0, 1, 0), atol=1e-5)
    settings.color_by = "SPECTRAL"
    file, name = str(TMP / "splats.blend"), obj.name
    bpy.ops.wm.save_as_mainfile(filepath=file)
    reset()
    bpy.ops.wm.open_mainfile(filepath=file)
    obj = bpy.data.objects[name]
    assert obj.almagest_splats.color_by == "SPECTRAL" and obj.data.type == "GAUSSIAN_SPLAT"
    assert np.array_equal(read(obj.data, "radiance:base", 4, field="vector"), base)


def test_every_colour_mode_works_without_a_spectral_axis():
    if not splat_support():
        return print("    skipped: this Blender has no splats")
    bpy.context.scene.render.engine = "CYCLES"
    obj = import_cube(noise_cube(), output="SPLATS")
    for mode in ("SPECTRAL", "VALUE", "SINGLE"):
        obj.almagest_splats.color_by = mode
        obj.almagest_splats.strength += 0.5             # an error in the update would leave the old values
        opacity = read(obj.data, "radiance:base", 4, field="vector")[:, 3]
        splats = mod("core.splats")
        expected = splats.alpha(read(obj.data, "alm_value", 1), obj["alm_depth_factor"], obj.almagest_splats.strength)
        assert np.allclose(opacity, np.minimum(expected.ravel() + splats.BLENDER_CUTOFF, splats.MAX_ALPHA), atol=1e-6)


def test_splat_brightness_correction_is_only_for_cycles():
    if not splat_support():
        return print("    skipped: this Blender has no splats")
    def opacity(obj):
        return read(obj.data, "radiance:base", 4, field="vector")[:, 3]

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    obj = import_cube(noise_cube(), output="SPLATS")
    add_camera(12.0)
    plain = opacity(obj)
    expected = mod("core.splats").alpha(read(obj.data, "alm_value"), obj["alm_depth_factor"], 1.0)
    assert np.allclose(plain, expected, atol=1e-6)
    flux(16)                                            # made for EEVEE, rendered in Cycles
    assert np.allclose(opacity(obj) - plain, mod("core.splats").BLENDER_CUTOFF, atol=1e-6)
    scene.render.engine = "BLENDER_EEVEE"
    mod("blender.splat").follow_engine(scene)
    assert np.allclose(opacity(obj), plain, atol=1e-6)


def test_volumes_and_splats_export_the_same_ply():
    volume = import_cube(gas_cube(), depth=2.0)
    volume.active_material.node_tree.nodes["Strength"].inputs[1].default_value = 2.0
    assert bpy.ops.almagest.export_splats(filepath=str(TMP / "volume.ply")) == {"FINISHED"}
    first = read_ply(TMP / "volume.ply")
    assert len(first) and not (TMP / "volume.ply.part").exists()
    if not splat_support():
        return
    made = import_cube(gas_cube(), output="SPLATS", depth=2.0)
    made.almagest_splats.strength = 2.0
    assert bpy.ops.almagest.export_splats(filepath=str(TMP / "splats.ply")) == {"FINISHED"}
    second = read_ply(TMP / "splats.ply")
    for field in first.dtype.names:
        assert np.allclose(first[field], second[field], atol=1e-4), field
    before = set(bpy.data.objects)
    assert bpy.ops.wm.ply_import(filepath=str(TMP / "splats.ply")) == {"FINISHED"}
    obj = (set(bpy.data.objects) - before).pop()
    assert obj.data.type == "GAUSSIAN_SPLAT" and len(obj.data.points) == len(second)


def test_failed_splats_leave_nothing():
    if not splat_support():
        return print("    skipped: this Blender has no splats")
    before = blocks(), vdb_files()
    splat = mod("blender.splat")
    original = splat._refresh

    def broken(obj):
        original(obj)
        raise RuntimeError("injected failure")

    splat._refresh = broken
    try:
        assert "injected failure" in cube_fails(gas_cube(), output="SPLATS", depth=2.0)
    finally:
        splat._refresh = original
    assert (blocks(), vdb_files()) == before


def dust_file():
    """A synthetic dust map: one round cloud at l 210, b -19, 400 pc."""
    path = TMP / "dust.fits"
    if not path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("synthetic_dust", ROOT / "tests" / "core" / "synthetic_dust.py")
        sys.modules.setdefault("almagest", sys.modules[MODULE])
        sys.modules.setdefault("almagest.core", mod("core"))
        sys.modules.setdefault("almagest.core.healpix", mod("core.healpix"))
        maker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(maker)
        l, b = np.radians(210), np.radians(-19)
        centre = 400 * np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
        maker.write_map(path, maker.blob(centre, 30), nside=32)
    return str(path)


def import_region(**kwargs):
    kwargs = {"l": 210, "b": -19, "distance": 400, "size": 200, "voxel_budget": 0.03, "folder": str(TMP / "vdb")} | kwargs
    assert bpy.ops.almagest.import_region(filepath=dust_file(), **kwargs) == {"FINISHED"}
    return bpy.context.object


def test_region_lies_among_the_stars():
    """A star at the centre of the cloud must be in the middle of the imported box."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(210 * u.deg, -19 * u.deg, frame="galactic").icrs
    for frame in ("ICRS", "GALACTIC"):
        reset()
        stars = import_gaia(one_star(ra=c.ra.deg, dec=c.dec.deg, plx=2.5), frame=frame, units_per_parsec=0.1)
        star = np.array(stars.matrix_world) @ (*read(stars.data, "position", 3, field="vector")[0], 1)
        for output in ("VOLUME", "SPLATS") if splat_support() else ("VOLUME",):
            obj = import_region(frame=frame, units_per_parsec=0.1, output=output)
            bpy.context.view_layer.update()
            assert np.allclose(obj.matrix_world.translation, star[:3], atol=2e-3), (frame, output)
            r = json.loads(obj["alm_report"])
            assert r["kind"] == "region" and np.isclose(r["strength"], 0.25)
            strength = obj.almagest_splats.strength if output == "SPLATS" else \
                obj.active_material.node_tree.nodes["Strength"].inputs[1].default_value
            assert np.isclose(strength, 0.25)
            if output == "SPLATS":
                p, v = read(obj.data, "position", 3, field="vector"), read(obj.data, "alm_value")
                assert np.linalg.norm((p * v[:, None]).sum(0) / v.sum()) < 0.5      # of a box of 20
    out = TMP / "region.txt"
    assert bpy.ops.almagest.save_report(filepath=str(out)) == {"FINISHED"} and "does not glow" in out.read_text()


def test_region_from_the_cloud_list_and_clear_errors():
    ops = bpy.ops.almagest.import_region
    before = blocks()
    for bad, message in (({"cloud": "Nowhere"}, "not in the list"), ({"filepath": ""}, "Choose the dust map"),
                         ({"distance": 5000}, "outside the map")):
        try:
            ops(**({"filepath": dust_file(), "folder": str(TMP / "vdb")} | bad))
            raise AssertionError("no error")
        except RuntimeError as e:
            assert message in str(e), e
    assert blocks() == before
    obj = import_region(cloud="Orion, 420 pc", l=209, b=-17, distance=420)
    r = json.loads(obj["alm_report"])["region"]
    assert r["distance"] == 420 and obj.name.startswith("l209")     # another position is not called Orion


def element_cube(name, centre, brightness, falling=False):
    """A synthetic velocity cube with one round blob; centre in pixels."""
    from astropy.io import fits
    z, y, x = np.mgrid[:24, :24, :24]
    data = brightness * np.exp(-((x - centre[0])**2 + (y - centre[1])**2 + (z - centre[2])**2) / 18)
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CTYPE3="VRAD", CUNIT3="km/s", CRVAL1=80., CRVAL2=10., CRPIX1=12.5,
             CRPIX2=12.5, CRPIX3=1., CDELT1=-.001, CDELT2=.001, CDELT3=1., BUNIT="K")
    if falling:
        data = data[::-1]
        h.update(CRVAL3=23., CDELT3=-1.)
    path = TMP / name
    fits.PrimaryHDU(data.astype("f4"), h).writeto(path, overwrite=True)
    return str(path)


def import_elements(**kwargs):
    files = {"file_1": element_cube("red.fits", (6, 12, 12), 1), "file_2": element_cube("blue.fits", (17, 12, 16), 1, True)}
    kwargs = files | {"count": 2, "name_1": "Red", "name_2": "Blue", "color_1": (1, 0, 0), "color_2": (0, 0, 1),
                      "stretch": "LINEAR", "low_percentile": 0, "high_percentile": 100, "size": 2.0, "depth": 2.0,
                      "folder": str(TMP / "vdb")} | kwargs
    assert bpy.ops.almagest.import_elements(**kwargs) == {"FINISHED"}
    return bpy.context.object


def coloured_light(obj, view=(0.01, -1, 0.02)):     # X to the right, Z up
    """Red, green and blue light, and the place of red and blue in the image."""
    light = splat_light(obj, view)
    image = bpy.data.images.load(bpy.context.scene.render.filepath, check_existing=False)
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(*image.size[::-1], 4)
    bpy.data.images.remove(image)
    columns = np.arange(pixels.shape[1])
    return light, [(pixels[:, :, c].sum(0) * columns).sum() / pixels[:, :, c].sum() for c in (0, 2)]


def test_elements_have_their_own_colour_place_and_strength():
    results = {}
    for output in ("VOLUME", "SPLATS") if splat_support() else ("VOLUME",):
        reset()
        add_camera(12.0)
        obj = import_elements(output=output)
        light, (red, blue) = coloured_light(obj)
        assert light[1] < 1e-4 and np.isclose(light[0], light[2], rtol=0.05), light
        assert blue - red > 5, (red, blue)              # the blobs are 11 of 24 pixels apart
        results[output] = light
        if output == "SPLATS":
            obj.almagest_splats.elements["Blue"].strength = 0
        else:
            obj.active_material.node_tree.nodes["Strength 2"].inputs[1].default_value = 0
        changed = coloured_light(obj)[0]
        assert changed[2] < 1e-4 and np.isclose(changed[0], light[0], rtol=0.03), (light, changed)
    if len(results) == 2:
        ratios = results["SPLATS"][[0, 2]] / results["VOLUME"][[0, 2]]
        print("    splats / volume, red and blue:", ratios.round(3))
        assert np.allclose(ratios, 1, atol=0.05)
    out = TMP / "elements.txt"
    assert bpy.ops.almagest.save_report(filepath=str(out)) == {"FINISHED"} and "not what the eye" in out.read_text()


def test_colour_contrast_keeps_the_light():
    """Two elements at one place, the second at half strength: 2 to 1, or 4 to 1 with contrast 2."""
    same = element_cube("same.fits", (12, 12, 12), 1)
    for output in ("VOLUME", "SPLATS") if splat_support() else ("VOLUME",):
        reset()
        add_camera(12.0)
        obj, lights = import_elements(output=output, file_1=same, file_2=same), []
        nodes = obj.active_material.node_tree.nodes if output == "VOLUME" else None
        for contrast in (1, 2):
            if nodes:
                nodes["Strength 2"].inputs[1].default_value = 0.5
                nodes["Color Contrast"].outputs[0].default_value = contrast
                nodes["Strength"].outputs[0].default_value = 0.05       # thin, so that light only adds up
            else:
                settings = obj.almagest_splats
                settings.elements["Blue"].strength, settings.contrast, settings.strength = 0.5, contrast, 0.05
            lights.append(splat_light(obj, (0.01, -1, 0.02)))
        first, second = lights
        assert np.isclose(first[0] / first[2], 2, rtol=0.03) and np.isclose(second[0] / second[2], 4, rtol=0.03), lights
        assert np.isclose(first.sum(), second.sum(), rtol=0.03), lights


def test_elements_export_the_same_ply():
    import_elements()
    assert bpy.ops.almagest.export_splats(filepath=str(TMP / "a.ply")) == {"FINISHED"}
    first = read_ply(TMP / "a.ply")
    red, blue = first["f_dc_0"] > 1, first["f_dc_2"] > 1
    assert red.any() and blue.any() and first["x"][red].mean() < first["x"][blue].mean() - 0.5
    if splat_support():
        import_elements(output="SPLATS")
        assert bpy.ops.almagest.export_splats(filepath=str(TMP / "b.ply")) == {"FINISHED"}
        second = read_ply(TMP / "b.ply")
        assert all(np.allclose(first[k], second[k], atol=1e-4) for k in first.dtype.names)


def points_file(name="points.csv"):
    """Synthetic points in a thin shell. Red in the half with low x, blue in the other."""
    p = np.random.default_rng(3).normal(size=(3000, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    columns = np.column_stack([p, p[:, 0] < 0, p[:, 0] >= 0])
    np.savetxt(TMP / name, columns, "%.6f", ",", header="x,y,z,a,b", comments="")
    return str(TMP / name), p


def import_points(**kwargs):
    kwargs = {"files": points_file()[0], "x": "x", "y": "y", "z": "z", "value_1": "a", "value_2": "b",
              "name_1": "Red", "name_2": "Blue", "stretch": "LINEAR", "high_percentile": 100,
              "folder": str(TMP / "vdb")} | kwargs
    assert bpy.ops.almagest.import_points(**kwargs) == {"FINISHED"}
    return bpy.context.object


def test_points_as_splats_and_as_a_volume():
    points, results = points_file()[1], {}
    for output in ("VOLUME", "SPLATS") if splat_support() else ("VOLUME",):
        reset()
        add_camera(12.0)
        obj = import_points(output=output, voxel_budget=1)
        if output == "SPLATS":
            for element, colour in zip(obj.almagest_splats.elements, ((1, 0, 0), (0, 0, 1))):
                element.color = colour
            expected = (points - (points.min(0) + points.max(0)) / 2) * 2 / np.ptp(points, axis=0).max()
            assert np.allclose(read(obj.data, "position", 3, field="vector"), expected, atol=2e-5)
        else:
            nodes = obj.active_material.node_tree.nodes
            nodes["Emission 1"].inputs["Color"].default_value = (1, 0, 0, 1)
            nodes["Emission 2"].inputs["Color"].default_value = (0, 0, 1, 1)
        # Thin, because dense splats level off inside a pixel and the volume does not.
        thin = json.loads(obj["alm_report"])["strength"] * 0.05
        if output == "SPLATS":
            obj.almagest_splats.strength = thin
        else:
            nodes["Strength"].outputs[0].default_value = thin
        light, (red, blue) = coloured_light(obj)
        assert light[0] > 1e-3 and light[1] < 1e-4 and blue - red > 3, (light, red, blue)
        results[output] = light
    if len(results) == 2:
        ratios = results["SPLATS"][[0, 2]] / results["VOLUME"][[0, 2]]
        print("    splats / volume, red and blue:", ratios.round(3))
        assert np.allclose(ratios, 1, atol=0.05)


def test_points_are_named_after_the_file_with_the_positions():
    path, points = points_file("where.csv")
    np.savetxt(TMP / "extra.csv", points[:, :1] + 5, "%.6f", ",", header="q", comments="")
    obj = import_points(files=str(TMP / "extra.csv") + "\n" + path, x="where: x", y="where: y", z="where: z",
                        value_1="where: a", value_2="extra: q")
    assert obj.name == "where" and json.loads(obj["alm_report"])["file"] == "where.csv"
    assert import_points().name == "points"             # one file: plain column names


def test_points_with_one_value_use_the_ordinary_colours():
    for output in ("VOLUME", "SPLATS") if splat_support() else ("VOLUME",):
        obj = import_points(value_2="", output=output)
        assert "elements" not in json.loads(obj["alm_report"])
        if output == "SPLATS":
            obj.almagest_splats.color_by = "VALUE"
            assert not obj.almagest_splats.elements
        assert bpy.ops.almagest.export_splats(filepath=str(TMP / "one.ply")) == {"FINISHED"}


def test_elements_and_points_fail_clearly_and_leave_nothing():
    before = blocks()
    e, p = import_elements, import_points
    for call, bad, message in ((e, {"depth": 0.0}, "Set its depth"), (e, {"file_1": "", "file_2": ""}, "Choose a FITS"),
                               (e, {"use_velocity": True, "velocity_low": 900, "velocity_high": 950}, "no planes"),
                               (p, {"x": ""}, "column for X"), (p, {"value_1": "q"}, "not in the file"),
                               (p, {"files": str(TMP / "none.csv")}, "not found")):
        try:
            call(**bad)
            raise AssertionError("no error")
        except RuntimeError as error:
            assert message in str(error), error
    assert blocks() == before


def test_cancelled_vdb_writing_leaves_no_file():
    cp, vdb, core = mod("core.cube_process"), mod("blender.vdb"), mod("core")
    cube = cp.import_cube(str(noise_cube()))
    for allowed in (0, 1):                              # cancel before, then after writing
        calls = []
        try:
            vdb.write(cube, str(TMP / "cancelled"), "x", lambda: calls.append(1) or len(calls) > allowed)
            raise AssertionError("not cancelled")
        except core.Cancelled:
            assert not (TMP / "cancelled").exists()


def test_job_thread_result_error_and_cancel():
    import time
    jobs, core = mod("blender.jobs"), mod("core")

    def wait(job):
        job._thread.join(10)
        assert not job.running
        return job

    def loop(progress, cancelled):
        while not cancelled():
            progress(0.5, "working")
            time.sleep(0.01)
        raise core.Cancelled()

    assert wait(jobs.Job(lambda p, c: 42)).result == 42
    assert isinstance(wait(jobs.Job(lambda p, c: 1 / 0)).error, ZeroDivisionError)
    job = jobs.Job(loop)
    time.sleep(0.05)
    assert job.running and job.text == "working"
    job.cancel()
    assert wait(job).cancelled


def test_real_proxima_centauri():
    obj = import_gaia(ROOT / "tests" / "fixtures" / "proxima_dr4.csv")
    p = read(obj.data, "position", 3, field="vector")[0]
    assert abs(np.linalg.norm(p) - 1.3019) < 1e-3 and obj["alm_ref_epoch"] == "J2017.5"


def main():
    only = os.environ.get("ALMAGEST_TEST", "")
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and only in n]
    failed = []
    for name, function in tests:
        reset()
        try:
            function()
            print(f"PASSED {name}")
        except Exception:
            failed.append(name)
            traceback.print_exc()
            print(f"FAILED {name}")
    print(f"{len(tests) - len(failed)} passed, {len(failed)} failed")
    if failed or not tests:
        raise SystemExit(1)


main()
