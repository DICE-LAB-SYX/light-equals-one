from __future__ import annotations

from collections.abc import Iterator
import hashlib
import os
import shutil
from typing import TYPE_CHECKING, Final, NamedTuple, cast

from char.lib import face, facedraw
from char.lib.facedraw import State, sun16
from char.modules import lashes
from common import bl
from common.bl import driver, exact, find, plug, put, setup, tree
from common.say import say

if TYPE_CHECKING:

    import bpy

NAME: Final[str] = "表情 Expressions"  # of the menu, of the object that carries it and of its tab
SHIFT: Final[str] = "OpusExpression"  # the group that picks one picture of the set
PX: Final[int] = 2048
FIRST_TILE: Final[int] = 1001
TILES_IN_A_ROW: Final[int] = 10

class Expression(NamedTuple):
    name: str
    state: State

def expressions() -> list[Expression]:
    """What the menu offers; the first one is the face as it was built."""
    return [
        Expression("平静 Calm", State()),
        Expression("浅笑 Faint smile", State(mouth="faint", blush=0.55)),
        Expression("微笑 Smile", State(mouth="smile", blush=0.6, squint=0.25, brow_raise=0.15)),
        Expression("开心 Happy", State(mouth={"smile": 0.45, "ah": 0.55}, blush=0.7, squint=0.35, brow_raise=0.35)),
        Expression("闭眼笑 Smiling, eyes closed", State(blink=1.0, mouth="smile", blush=0.7, brow_raise=0.3)),
        Expression(
            "害羞 Shy", State(mouth="faint", blush=1.0, gaze_x=-0.55, gaze_y=-0.45, brow_raise=0.15, brow_angle=0.45)
        ),
        Expression("惊讶 Surprised", State(wide=0.9, brow_raise=0.7, mouth="open", open=0.35)),
        Expression("说话 Speaking", State(mouth="ah")),
        Expression("难过 Sad", State(mouth="sad", brow_angle=0.9, gaze_y=-0.35, blink=0.12)),
        Expression("含泪 In tears", State(mouth="sad", brow_angle=1.0, tear=1.0, blink=0.08)),
        Expression("严厉 Stern", State(brow_angle=-1.0, blink=0.2)),
        Expression("冷淡 Cold", State(blink=0.32, gaze_x=0.2)),
        Expression("闭眼 Eyes closed", State(blink=1.0)),
        Expression("单眼眨 Wink", State(blink_l=1.0, mouth="smile", blush=0.6, brow_raise_r=0.3)),
        Expression("看向她的左边 Looking to her left", State(gaze_x=0.9)),
        Expression("看向她的右边 Looking to her right", State(gaze_x=-0.9)),
        Expression("眼中有光 Light in her eyes", State(eye_glow=0.4, iris_reflection=sun16(), reflection=0.35)),
    ]

def paint(states: list[State]) -> str:
    """The pictures, painted once for each version of the drawing -> their folder. Numbered as the tiles of one large
    picture: Blender can put those into the .blend, a sequence it cannot."""
    mark = repr([face.signature(s) for s in states]) + face.version() + str(PX)
    folder = f"{face.TEX}/expressions/{hashlib.md5(mark.encode()).hexdigest()[:10]}"
    if os.path.exists(folder):
        return folder
    work = f"{folder}.{os.getpid()}"
    os.makedirs(work, exist_ok=True)
    for kind, calm in zip(("face", "glow"), face.default_texture(), strict=True):
        _ = shutil.copyfile(calm, f"{work}/{kind}.{FIRST_TILE}.png")
    jobs = [
        face.Job(s, PX, None, f"{work}/face.{tile}.png", f"{work}/glow.{tile}.png")
        for tile, s in enumerate(states[1:], FIRST_TILE + 1)
    ]
    face.FARM.run(jobs, min(8, os.cpu_count() or 4), work, "expressions")
    try:
        os.rename(work, folder)
    except OSError:  # another build was faster
        shutil.rmtree(work, ignore_errors=True)
    return folder

def _set(folder: str, kind: str, count: int, like: bpy.types.Image) -> bpy.types.Image:
    """The painted pictures as one image."""
    import bpy

    im = bpy.data.images.load(f"{folder}/{kind}.{FIRST_TILE}.png")
    im.source = "TILED"
    im.filepath = f"{folder}/{kind}.<UDIM>.png"
    for tile in range(FIRST_TILE + 1, FIRST_TILE + count):
        _ = im.tiles.new(tile_number=tile)
    im.alpha_mode = "CHANNEL_PACKED"
    if like.colorspace_settings and im.colorspace_settings:
        im.colorspace_settings.name = like.colorspace_settings.name
    im.name = f"expressions_{kind}"
    return im

def _ends(n: bpy.types.Node) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """The first input and the first output of a node."""
    return n.inputs[0], n.outputs[0]

def _trees() -> Iterator[bpy.types.NodeTree]:
    import bpy

    for m in bpy.data.materials:
        if m.node_tree:
            yield m.node_tree
    for g in bpy.data.node_groups:
        if isinstance(g, bpy.types.ShaderNodeTree):
            yield g

def _showing(im: bpy.types.Image) -> Iterator[tuple[bpy.types.NodeTree, bpy.types.ShaderNodeTexImage]]:
    """Every node that reads a picture: the face, the lashes, the hair she is seen through."""
    import bpy

    for nodes in _trees():
        for n in nodes.nodes:
            if isinstance(n, bpy.types.ShaderNodeTexImage) and n.image == im:
                yield nodes, n

def _menu(names: list[str]) -> tuple[bpy.types.Object, bl.Struct, str, int]:
    """An object with nothing but the menu -> it, the input that holds the choice, the path to it, its first number.
    Geometry nodes, because Blender does not run the scripts of a file it is given; a menu is a number to a driver."""
    import bpy

    g = bl.geometry_group(NAME)
    _ = plug(g, "Geometry", "NodeSocketGeometry")
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    menu = exact(plug(g, NAME, "NodeSocketMenu"), bpy.types.NodeTreeInterfaceSocketMenu)
    given, out = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    switch = exact(g.nodes.new("GeometryNodeMenuSwitch"), bpy.types.GeometryNodeMenuSwitch)
    switch.data_type = "INT"
    switch.enum_items.clear()
    for name in names:
        _ = switch.enum_items.new(name)
    # Blender greys out a menu that changes nothing
    store = setup(g.nodes.new("GeometryNodeStoreNamedAttribute"), data_type="INT")
    put(store.inputs["Name"], "expression")
    chosen, number = _ends(switch)
    _ = g.links.new(given.outputs[NAME], chosen)
    _ = g.links.new(given.outputs["Geometry"], store.inputs["Geometry"])
    _ = g.links.new(number, store.inputs["Value"])
    _ = g.links.new(store.outputs[0], out.inputs[0])

    o = bpy.data.objects.new(NAME, bpy.data.meshes.new(NAME))
    o.hide_render = True
    bl.scene().collection.objects.link(o)
    m = bl.nodes_modifier(o, g, NAME)
    choice = bl.slot(m, menu.identifier)
    bl.feed(m, menu.identifier, names[0])
    items = exact(choice.bl_rna.properties["value"], bpy.types.EnumProperty).enum_items_static_ui
    numbers = {i.identifier: i.value for i in items if i.identifier}
    first = numbers[names[0]]
    if [numbers[n] - first for n in names] != list(range(len(names))):
        raise ValueError(f"the menu is not numbered in its own order: {numbers}")
    return o, choice, choice.path_from_id("value"), first

def _follow(d: bpy.types.Driver, o: bpy.types.Object, path: str, first: int) -> None:
    """Let a driver count the choice from 0."""
    v = d.variables.new()
    v.name = "v"
    v.targets[0].id = o
    v.targets[0].data_path = path
    d.expression = f"v - {first}"

def _shift(o: bpy.types.Object, path: str, first: int) -> bpy.types.ShaderNodeTree:
    """The group that moves texture coordinates on to the picture that was chosen."""
    from char.lib import toon

    g = bl.shader_group(SHIFT)
    _ = plug(g, "Vector", "NodeSocketVector")
    _ = plug(g, "Vector", "NodeSocketVector", "OUTPUT")
    b = toon.Builder(g)
    given, out = b.n("NodeGroupInput"), b.n("NodeGroupOutput")
    choice = b.n("ShaderNodeValue")
    _follow(driver(choice.outputs[0], "default_value"), o, path, first)
    # a single picture goes on at its border, here the next one would begin
    edge = 0.25 / PX
    kept = b.n("ShaderNodeVectorMath", operation="MINIMUM")
    b.link(b.vector_math("MAXIMUM", given.outputs[0], (edge,) * 3), kept.inputs[0])
    put(kept.inputs[1], (1 - edge,) * 3)
    place = b.n("ShaderNodeCombineXYZ")
    b.link(b.math("MODULO", choice.outputs[0], TILES_IN_A_ROW), place.inputs[0])
    b.link(b.math("FLOOR", b.math("DIVIDE", choice.outputs[0], TILES_IN_A_ROW)), place.inputs[1])
    b.link(b.vector_math("ADD", kept.outputs[0], place.outputs[0]), out.inputs[0])
    return g

def install() -> bpy.types.Object | None:
    """Put the menu into the open file: an object with a drop-down list in the modifier tab, which chooses the picture
    of the face and the closure of her lids, and a tab of its own with the face close up. Runs without scripts."""
    import bpy

    release()
    m = find(bpy.data.materials, "face")
    if m is None:  # built without the head
        return None
    offered = expressions()
    states = [e.state for e in offered]
    folder = paint(states)
    o, _choice, path, first = _menu([e.name for e in offered])
    group = _shift(o, path, first)
    for kind, node in (("face", "FACE"), ("glow", "GLOW")):
        calm = exact(exact(tree(m).nodes[node], bpy.types.ShaderNodeTexImage).image, bpy.types.Image)
        every = _set(folder, kind, len(states), calm)
        o[kind] = calm  # release() gives it back
        for nodes, n in list(_showing(calm)):
            n.image = every
            step = setup(nodes.nodes.new("ShaderNodeGroup"), node_tree=group)
            step.name = f"{SHIFT}_{n.name}"
            looked_up, _colour = _ends(n)
            _ = nodes.links.new(bl.fed(looked_up), step.inputs[0])
            _ = nodes.links.new(step.outputs[0], looked_up)
    closures = [facedraw.lids(s) for s in states]
    for side in (0, 1):
        for lash in lashes.objects(side):
            curve = lash.driver_add('["lid"]')
            if isinstance(curve, list) or curve.driver is None:
                raise TypeError(f"the lid of {lash.name} is not a single value")
            _follow(curve.driver, o, path, first)
            for mod in list(curve.modifiers):
                curve.modifiers.remove(mod)
            for i, closed in enumerate(closures):  # a table: choice -> closure
                _ = setup(exact(curve.keyframe_points.insert(i, closed[side]), bpy.types.Keyframe), interpolation="LINEAR")
    _tab(o)
    say("EXPRESSIONS", len(states), folder)
    return o

def release() -> None:
    """Take the menu out again and give back the face as it was built: a shot plays its own. Does nothing where there
    is no menu."""
    import bpy

    for o in [o for o in bpy.data.objects if o.name.split(".")[0] == NAME]:
        for kind in ("face", "glow"):
            calm = exact(cast(bl.Struct, o[kind]), bpy.types.Image)
            for nodes in _trees():
                for n in list(nodes.nodes):
                    if not isinstance(n, bpy.types.ShaderNodeTexImage) or n.image is None:
                        continue
                    if n.image.name.split(".")[0] == f"expressions_{kind}":
                        looked_up, _colour = _ends(n)
                        step = bl.node_of(bl.fed(looked_up))
                        n.image = calm
                        _ = nodes.links.new(bl.fed(step.inputs[0]), looked_up)
                        nodes.nodes.remove(step)
        for lash in lashes.objects(0) + lashes.objects(1):
            _ = lash.driver_remove('["lid"]')
            lash["lid"] = 0.0
            lash.update_tag()
        bpy.data.objects.remove(o)
    for g in [g for g in bpy.data.node_groups if g.name.split(".")[0] in (NAME, SHIFT)]:
        bpy.data.node_groups.remove(g)
    for im in [im for im in bpy.data.images if im.name.startswith("expressions_")]:
        bpy.data.images.remove(im)

def _tab(o: bpy.types.Object) -> None:
    """A workspace for looking at her expressions: a copy of Layout, with the menu ready beside the view."""
    import bpy

    layer = bpy.context.view_layer
    manager = bpy.context.window_manager
    layout = find(bpy.data.workspaces, "Layout")
    if layer is None or manager is None or not manager.windows or layout is None:
        return
    for other in layer.objects:
        other.select_set(False)
    o.select_set(True)
    layer.objects.active = o
    if find(bpy.data.workspaces, NAME):
        return
    window = manager.windows[0]
    before = {w.name for w in bpy.data.workspaces}
    was = window.workspace
    window.workspace = layout
    with bl.standing_in(window, layout):
        _ = bpy.ops.workspace.duplicate()
    tab = next(w for w in bpy.data.workspaces if w.name not in before)
    tab.name = tab.screens[0].name = NAME
    window.workspace = was
