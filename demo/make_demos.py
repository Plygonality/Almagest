"""Build and render the two demo scenes from real data. Almagest must be installed and enabled.

    blender --background --python demo/make_demos.py -- pleiades OUTPUT_FOLDER
    blender --background --python demo/make_demos.py -- ngc2403 OUTPUT_FOLDER NGC2403-HR-cube.fits

See SOURCES.md for where the data comes from and its licence.
"""

import hashlib
import sys
from math import cos, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
CUBE_MD5 = "ec939141afc47eac2ce9f059e5105c11"       # from the Zenodo record


def new_scene(credit):
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Black")
    scene.world = world
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    render = scene.render
    render.engine, scene.cycles.device, scene.cycles.samples = "CYCLES", "CPU", 32
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    render.resolution_x, render.resolution_y = 1920, 1080
    for name in dir(render):
        if name.startswith("use_stamp_"):
            setattr(render, name, False)
    render.use_stamp = render.use_stamp_note = True
    render.stamp_note_text, render.stamp_font_size = credit, 18
    text = bpy.data.texts.new("Sources and licences")
    text.write((HERE / "SOURCES.md").read_text(encoding="utf-8"))
    return scene


def camera(name, location, towards):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    bpy.context.scene.collection.objects.link(cam)
    cam.location, cam.data.clip_end = location, 1e5
    cam.rotation_euler = Vector(towards).to_track_quat("-Z", "Y").to_euler()
    return cam


def render(cam, path):
    bpy.context.scene.camera = cam
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def pleiades(out):
    new_scene("Pleiades field, G < 12, seen from the side. Data: ESA/Gaia/DPAC (DR4)")
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "pleiades.blend"))
    bpy.ops.almagest.import_gaia(filepath=str(HERE / "gaia_dr4_pleiades.csv"))
    stars = bpy.context.object
    for item in stars.modifiers["Almagest"].node_group.interface.items_tree:
        if item.name in ("Exposure", "Star Size"):
            value = getattr(stars.modifiers["Almagest"].properties.inputs, item.identifier)
            value.value = {"Exposure": 9.0, "Star Size": 4.0}[item.name]
    ra, dec = radians(56.75), radians(24.12)
    cluster = Vector((cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec)))
    side = cluster.cross((0, 0, 1)).normalized()
    sun = camera("From the Sun", (0, 0, 0), cluster)
    sun.data.angle = radians(7.6)
    beside = camera("Beside the cluster", cluster * 136 + side * 110, -side)
    beside.data.angle = radians(50)
    render(beside, out / "pleiades.png")


def ngc2403(out, cube):
    if hashlib.md5(Path(cube).read_bytes()).hexdigest() != CUBE_MD5:
        raise SystemExit("This is not the file named in SOURCES.md: the checksum differs.")
    new_scene("NGC 2403, hydrogen 21 cm: sky position and velocity, not a 3D shape. "
              "Data: HALOGAS DR1, Heald et al. 2011, CC BY 4.0")
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "ngc2403.blend"))
    # Below the 97th percentile is mostly noise and empty sky; it is stored as 0.
    bpy.ops.almagest.import_cube(filepath=str(cube), size=4.0, depth=2.5, stretch="ASINH", low_percentile=97.0,
                                 high_percentile=99.95)
    nodes = bpy.context.object.active_material.node_tree.nodes
    nodes["Strength"].inputs[1].default_value = 3.0
    nodes["Emission"].inputs["Color"].default_value = (0.25, 0.5, 1.0, 1.0)
    front = camera("As on the sky", (0, 0, 9), (0, 0, -1))
    front.data.angle = radians(32)
    tilted = camera("Tilted", (4.4, -4.4, 1.9), (-4.4, 4.4, -1.9))
    tilted.data.angle = radians(40)
    render(front, out / "ngc2403_sky.png")
    render(tilted, out / "ngc2403_tilted.png")


args = sys.argv[sys.argv.index("--") + 1:]
folder = Path(args[1]).resolve()
folder.mkdir(parents=True, exist_ok=True)
pleiades(folder) if args[0] == "pleiades" else ngc2403(folder, args[2])
bpy.ops.wm.save_mainfile(compress=True)
print("DEMO saved")
