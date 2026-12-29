# SPDX-License-Identifier: GPL-3.0-or-later
"""The "Almagest Stars" Geometry Nodes group and material, built from code.

Emission, for a star of relative G-band luminosity L (M_G = 0 is L = 1):

Screen            radius = pixels wide * camera distance, so the angular size is
                  constant, and emission = 100 L / d^2 (d in parsecs from the
                  camera). Factor 100 = (10 pc)^2: a star that looks like
                  magnitude 0 from the camera emits 1 at Exposure 0.
Physical Falloff  radius is constant in the world, and emission = L. The
                  renderer supplies the inverse square law, because the star
                  covers a smaller solid angle when it is further away.
                  Dividing by d^2 here too would apply it twice.
"""

import bpy

VERSION = 1
GROUP = "Almagest Stars"
MATERIAL = "Almagest Star"
MODIFIER = "Almagest"
SCREEN, PHYSICAL = "Screen", "Physical Falloff"


def _find(collection, name):
    """The add-on's own data-block of this version, not one that shares its name."""
    return next((b for b in collection if b.library is None and b.get("alm_type") == name
                 and b.get("alm_version") == VERSION), None)


def ensure_material(created):
    mat = _find(bpy.data.materials, MATERIAL)
    if mat:
        return mat
    mat = bpy.data.materials.new(MATERIAL)
    created.append((bpy.data.materials, mat))
    mat["alm_type"], mat["alm_version"] = MATERIAL, VERSION
    if mat.node_tree is None:       # before 6.0 a new material has no nodes yet
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    colour = tree.nodes.new("ShaderNodeAttribute")
    colour.attribute_name = "alm_color"
    strength = tree.nodes.new("ShaderNodeAttribute")
    strength.attribute_name = "alm_emission"
    emission = tree.nodes.new("ShaderNodeEmission")
    # Light adds up: a star must not hide the stars or the background behind it.
    # Only the front of the sphere emits, or each star would count twice.
    facing = tree.nodes.new("ShaderNodeNewGeometry")
    front = tree.nodes.new("ShaderNodeMath")
    front.operation = "MULTIPLY_ADD"        # strength * -backfacing + strength
    negative = tree.nodes.new("ShaderNodeMath")
    negative.operation = "MULTIPLY"
    negative.inputs[1].default_value = -1.0
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    add = tree.nodes.new("ShaderNodeAddShader")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(colour.outputs["Color"], emission.inputs["Color"])
    tree.links.new(facing.outputs["Backfacing"], negative.inputs[0])
    tree.links.new(strength.outputs["Fac"], front.inputs[0])
    tree.links.new(negative.outputs[0], front.inputs[1])
    tree.links.new(strength.outputs["Fac"], front.inputs[2])
    tree.links.new(front.outputs[0], emission.inputs["Strength"])
    tree.links.new(emission.outputs["Emission"], add.inputs[0])
    tree.links.new(clear.outputs["BSDF"], add.inputs[1])
    tree.links.new(add.outputs[0], output.inputs["Surface"])
    for node, place in ((colour, (200, 200)), (strength, (0, -20)), (facing, (-200, -240)), (negative, (0, -240)),
                        (front, (200, -60)), (emission, (420, 100)), (clear, (420, -60)), (add, (620, 0)),
                        (output, (800, 0))):
        node.location = place
    mat.surface_render_method = "BLENDED"   # EEVEE: true transparency
    # Stars are seen directly. Sampling each as a light would make Cycles build
    # a light tree over every star.
    mat.cycles.emission_sampling = "NONE"
    return mat


def ensure_group(material, created):
    group = _find(bpy.data.node_groups, GROUP)
    if group:
        return group
    group = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    created.append((bpy.data.node_groups, group))
    group["alm_type"], group["alm_version"] = GROUP, VERSION
    group.is_modifier = True
    nodes, links, face = group.nodes, group.links, group.interface

    def socket(name, kind, default=None, low=None, high=None, tip="", direction="INPUT"):
        s = face.new_socket(name, in_out=direction, socket_type=kind)
        s.description = tip
        if low is not None:
            s.min_value, s.max_value = low, high
        if default is not None:
            s.default_value = default
        return s

    socket("Geometry", "NodeSocketGeometry", direction="OUTPUT")
    socket("Geometry", "NodeSocketGeometry")
    socket("Mode", "NodeSocketMenu", tip="Screen: constant size in the image. "
           "Physical Falloff: constant size in the world; stars smaller than a pixel render noisy")
    socket("Exposure", "NodeSocketFloat", 8.0, -50, 50, "Stops. Screen: at 0, a star of apparent magnitude 0 "
           "emits 1. Physical Falloff: at 0, a star of absolute magnitude 0 emits 1")
    socket("Magnitude Limit", "NodeSocketFloat", 30.0, -30, 30,
           "Hide stars fainter than this catalogue G magnitude, as seen from the Sun")
    socket("Star Size", "NodeSocketFloat", 2.0, 1.0, 1000,
           "Screen mode: diameter in rendered pixels. Below about 1 pixel stars would flicker")
    socket("Star Radius", "NodeSocketFloat", 0.05, 1e-6, 1e6,
           "Physical Falloff mode: radius in Blender units. Far larger than any real star")
    socket("Image Width", "NodeSocketFloat", 1920.0, 1, 1e6, "Rendered pixels, driven by the scene resolution")
    socket("Units per Parsec", "NodeSocketFloat", 1.0, 1e-12, 1e12, "Scale used by the import. Do not change")

    column = {}

    def node(kind, x, **settings):
        n = nodes.new(kind)
        column[x] = column.get(x, 0) - 170
        n.location = (x * 190, column[x])
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def connect(value, into):
        if isinstance(value, (int, float, str)):
            into.default_value = value
        else:
            links.new(value, into)

    def maths(x, operation, a, b):
        n = node("ShaderNodeMath", x, operation=operation)
        connect(a, n.inputs[0])
        connect(b, n.inputs[1])
        return n.outputs[0]

    def named(x, name):
        n = node("GeometryNodeInputNamedAttribute", x, data_type="FLOAT")
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    inp = node("NodeGroupInput", 0).outputs

    # One Menu Switch only: two of them on one input have conflicting item
    # lists, which leaves the modifier's menu empty.
    mode = node("GeometryNodeMenuSwitch", 1, data_type="BOOLEAN")
    mode.enum_items[0].name, mode.enum_items[1].name = SCREEN, PHYSICAL
    links.new(inp["Mode"], mode.inputs[0])
    mode.inputs[1].default_value, mode.inputs[2].default_value = False, True

    def pick(x, screen, physical):
        n = node("GeometryNodeSwitch", x, input_type="FLOAT")
        links.new(mode.outputs[0], n.inputs["Switch"])
        links.new(screen, n.inputs["False"])
        links.new(physical, n.inputs["True"])
        return n.outputs[0]

    # Distance from the active camera, in this object's own units. Without a
    # camera both nodes return defaults: the view is then from the object origin.
    camera = node("GeometryNodeInputActiveCamera", 0).outputs[0]
    where = node("GeometryNodeObjectInfo", 1, transform_space="RELATIVE")
    links.new(camera, where.inputs["Object"])
    lens = node("GeometryNodeCameraInfo", 1)
    links.new(camera, lens.inputs["Camera"])
    matrix = node("FunctionNodeSeparateMatrix", 2)
    links.new(lens.outputs["Projection Matrix"], matrix.inputs[0])
    vector = node("ShaderNodeVectorMath", 2, operation="DISTANCE")
    links.new(node("GeometryNodeInputPosition", 1).outputs[0], vector.inputs[0])
    links.new(where.outputs["Location"], vector.inputs[1])
    distance = maths(3, "MAXIMUM", vector.outputs["Value"], 1e-6)   # a camera inside a star

    # The image is 2 / P wide at distance 1, where P is projection column 1, row 1.
    pixels = maths(3, "MULTIPLY", matrix.outputs["Column 1 Row 1"], inp["Image Width"])
    radius = pick(5, maths(4, "DIVIDE", maths(4, "MULTIPLY", distance, inp["Star Size"]), pixels), inp["Star Radius"])

    luminosity = named(2, "alm_luminosity")
    parsecs = maths(4, "DIVIDE", distance, inp["Units per Parsec"])
    seen = maths(5, "DIVIDE", maths(4, "MULTIPLY", luminosity, 100.0), maths(5, "MULTIPLY", parsecs, parsecs))
    gain = maths(4, "POWER", 2.0, inp["Exposure"])
    emission = maths(7, "MULTIPLY", pick(6, seen, luminosity), gain)

    # A null magnitude is NaN, which is never greater, so those stars stay.
    faint = node("FunctionNodeCompare", 5, data_type="FLOAT", operation="GREATER_THAN")
    links.new(named(4, "alm_g_mag"), faint.inputs[0])
    links.new(inp["Magnitude Limit"], faint.inputs[1])
    cut = node("GeometryNodeDeleteGeometry", 6, domain="POINT")
    links.new(inp["Geometry"], cut.inputs["Geometry"])
    links.new(faint.outputs[0], cut.inputs["Selection"])
    size = node("GeometryNodeSetPointRadius", 7)
    links.new(cut.outputs[0], size.inputs[0])
    links.new(radius, size.inputs["Radius"])
    store = node("GeometryNodeStoreNamedAttribute", 8, data_type="FLOAT", domain="POINT")
    store.inputs["Name"].default_value = "alm_emission"
    links.new(size.outputs[0], store.inputs["Geometry"])
    links.new(emission, store.inputs["Value"])
    look = node("GeometryNodeSetMaterial", 9)
    look.inputs["Material"].default_value = material
    links.new(store.outputs[0], look.inputs["Geometry"])
    links.new(look.outputs[0], node("NodeGroupOutput", 10).inputs[0])
    return group


def modifier_input(modifier, name):
    """The modifier's input, by its label. ``.value`` reads and writes it.

    Blender 5.2 replaced modifier["Socket_2"]:
    https://docs.blender.org/api/5.2/bpy.types.NodesModifier.html
    """
    for item in modifier.node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name:
            return getattr(modifier.properties.inputs, item.identifier)
    raise KeyError(name)


def _identifier(group, name):
    return next(i.identifier for i in group.interface.items_tree
                if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name)


def add_modifier(obj, group, units_per_parsec, mode=SCREEN):
    mod = obj.modifiers.new(MODIFIER, "NODES")
    mod.node_group = group
    modifier_input(mod, "Mode").value = mode
    modifier_input(mod, "Units per Parsec").value = units_per_parsec
    path = f'modifiers["{mod.name}"].properties.inputs.{_identifier(group, "Image Width")}.value'
    driver = obj.driver_add(path).driver
    driver.type = "SCRIPTED"
    for name, prop in (("width", "render.resolution_x"), ("percent", "render.resolution_percentage")):
        var = driver.variables.new()
        var.name, var.type = name, "CONTEXT_PROP"
        var.targets[0].context_property = "ACTIVE_SCENE"
        var.targets[0].data_path = prop
    driver.expression = "width * percent / 100"     # simple expression: needs no script permission
    return mod
