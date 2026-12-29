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
            for kind in ("objects", "pointclouds", "node_groups", "materials", "texts", "actions")}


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


def one_star(ra=0.0, plx=1000.0, g=0.0):
    path = TMP / "one.csv"
    path.write_text(f"ra,dec,parallax,parallax_error,phot_g_mean_mag,teff_gspphot\n{ra},0,{plx},0.001,{g},\n")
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
    assert len([f for f in bpy.types.TOPBAR_MT_file_import._dyn_ui_initialize()
                if f.__module__.startswith(MODULE)]) == 1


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
