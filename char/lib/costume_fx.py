from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from char.lib.rig import Ctx

from char.lib import toon
from common.bl import exact, find, number, plug, put, setup, shader_group, source, value
from common.kinds import xyz
from common.say import say

import bpy
from mathutils import Vector

type Socket = bpy.types.NodeSocket

SPAN: Final[float] = 0.0045  # metres between black and white in a relief picture (stitch.Sheet.height)

def relief(
    m: bpy.types.Material,
    path: str,
    gain: float | None = None,
    into: float | None = None,
    dist: float | None = None,
    size: float | None = None,
    glaze: float | None = None,
    metal: bool | None = None,
    shine: float | None = None,
    base: str | None = None,
) -> bpy.types.Material:
    """path: relief picture of material m. gain: light on the relief, into: how much of it reaches the crisp edge of the
    shade, dist: height, size: thread width, glaze: light in enamel, metal: the colour picture carries metal thread in
    its alpha, shine: real lamps on that thread, base: which picture that is, when the material has several"""
    m["relief"] = path
    for name, v in (
        ("gain", gain),
        ("into", into),
        ("dist", dist),
        ("size", size),
        ("glaze", glaze),
        ("metal", metal),
        ("shine", shine),
        ("base", base),
    ):
        if v is not None:
            m["rl_" + name] = v
    return m

def _told(m: bpy.types.Material, name: str, default: float) -> float:
    """an option that relief has left on the material"""
    return float(m.get("rl_" + name, default))

def bump_group() -> bpy.types.ShaderNodeTree:
    if g := find(bpy.data.node_groups, "OpusBump"):
        return exact(g, bpy.types.ShaderNodeTree)
    g = shader_group("OpusBump")
    for n, t, d in (
        ("Height", "NodeSocketFloat", 0.5),
        ("Normal", "NodeSocketVector", (0, 0, 1)),
        ("Dist", "NodeSocketFloat", SPAN),
        ("Size", "NodeSocketFloat", 0.0010),
        ("Into", "NodeSocketFloat", 0.32),
    ):
        _ = setup(plug(g, n, t), default_value=d)
    for n in ("Normal", "Full", "Silk"):
        # Normal: for the edge between light and shade, Full: for the relief itself, Silk: the calm form with a little
        # of the folds, for the bands of light on satin
        _ = plug(g, n, "NodeSocketVector", "OUTPUT")
    b = toon.Builder(g)
    gi = g.nodes.new("NodeGroupInput").outputs
    go = g.nodes.new("NodeGroupOutput").inputs
    _ = toon.key_light()
    px = b.math("MULTIPLY", b.n("ShaderNodeCameraData").outputs["View Distance"], b.prop("pxk"))
    det = b.ramp(b.math("DIVIDE", gi["Size"], px), 0.8, 2.4, 0.22, 1.0)
    bp = b.n("ShaderNodeBump")
    put(bp.inputs["Filter Width"], 1.0)
    b.link(det, bp.inputs["Strength"])
    b.link(gi["Dist"], bp.inputs["Distance"])
    b.link(gi["Height"], bp.inputs["Height"])
    b.link(gi["Normal"], bp.inputs["Normal"])
    b.link(bp.outputs[0], go["Full"])
    mx = b.n("ShaderNodeMix", data_type="VECTOR")
    b.link(gi["Into"], mx.inputs[0])
    b.link(gi["Normal"], mx.inputs[4])
    b.link(bp.outputs[0], mx.inputs[5])
    b.link(b.vector_math("NORMALIZE", mx.outputs[1]), go["Normal"])
    b.link(
        b.vector_math(
            "NORMALIZE",
            b.vector_math(
                "ADD",
                b.n("ShaderNodeNewGeometry").outputs["Normal"],
                b.vector_math("SCALE", b.vector_math("SUBTRACT", bp.outputs[0], gi["Normal"]), k=0.22),
            ),
        ),
        go["Silk"],
    )
    return g

def relief_group() -> bpy.types.ShaderNodeTree:
    if g := find(bpy.data.node_groups, "OpusRelief"):
        return exact(g, bpy.types.ShaderNodeTree)
    g = shader_group("OpusRelief")
    c_, f_, v_ = "NodeSocketColor", "NodeSocketFloat", "NodeSocketVector"
    for n, t, d in (
        ("Base", c_, (1, 1, 1, 1)),
        ("Shade", c_, (0.6, 0.4, 0.35, 1)),
        ("Full", v_, (0, 0, 1)),
        ("Plain", v_, (0, 0, 1)),
        ("Metal", f_, 0.0),
        ("Gain", f_, 1.0),
        ("Ramp", f_, 0.80),
        ("Glaze", f_, 0.0),
    ):
        _ = setup(plug(g, n, t), default_value=d)
    for n in ("Base", "Shade"):
        _ = plug(g, n, c_, "OUTPUT")
    b = toon.Builder(g)
    gi = g.nodes.new("NodeGroupInput").outputs
    go = g.nodes.new("NodeGroupOutput").inputs
    m, vs = b.math, b.vector_math
    ls = toon.towards_light(g)

    def dot(x: Socket, y: Socket | tuple[float, float, float]) -> Socket:
        return vs("DOT_PRODUCT", x, y, out=1)

    def cl(x: Socket, a: float, c: float) -> Socket:
        return m("MAXIMUM", a, m("MINIMUM", c, x))

    k = cl(m("MULTIPLY", m("SUBTRACT", dot(gi["Full"], ls), dot(gi["Plain"], ls)), gi["Gain"]), -0.46, 0.30)
    up = (-0.25, -0.35, 0.90)
    # lit side: the key light; shaded side: the sky and what the room throws back
    k2 = cl(
        x=m("MULTIPLY", m("SUBTRACT", dot(gi["Full"], up), dot(gi["Plain"], up)), m("MULTIPLY", gi["Gain"], 0.70)),
        a=-0.34,
        c=0.22,
    )

    def warm(x: Socket) -> Socket:
        c = b.n("ShaderNodeCombineColor")
        for i, w in enumerate((0.88, 1.0, 1.07)):
            b.set(c.inputs[i], m("ADD", 1.0, m("MULTIPLY", x, w)))
        return c.outputs[0]

    bs = b.mix(1.0, gi["Base"], warm(k), "MULTIPLY")
    ss = b.mix(1.0, gi["Shade"], warm(k2), "MULTIPLY")
    v = b.n("ShaderNodeVectorTransform")
    _ = setup(v, vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA")
    b.link(gi["Full"], v.inputs[0])
    u = m("MULTIPLY_ADD", dot(v.outputs[0], xyz(Vector((-0.42, 0.80, -0.42)).normalized())), 0.5, 0.5)
    u = m(
        "ADD",
        u,
        m(
            "MULTIPLY",
            m("SUBTRACT", b.noise(vs("MULTIPLY", b.attr("rest"), (17.0, 17.0, 17.0)), 1.0, 1.0, 0.45), 0.47),
            1.05,
        ),
    )
    r = vs("MULTIPLY", toon.color_ramp(g, u, toon.GOLD), (1.05, 0.92, 0.76))

    def lum(c: Socket) -> Socket:
        return dot(c, (0.2126, 0.7152, 0.0722))

    f = cl(m("DIVIDE", lum(gi["Base"]), 0.40), 0.45, 1.5)
    f2 = cl(m("DIVIDE", lum(gi["Shade"]), 0.40), 0.30, 1.2)
    mt = m("MULTIPLY", gi["Metal"], gi["Ramp"])
    gz = vs("NORMALIZE", vs("ADD", b.n("ShaderNodeNewGeometry").outputs["Incoming"], ls))
    # glaze: the light in the enamel, soft at its rim, combed by the engraving below it
    bs = b.mix(m("MULTIPLY", b.ramp(dot(gi["Full"], gz), 0.955, 0.992), gi["Glaze"]), bs, toon.lin("#FFE2C2"))
    bs = b.mix(mt, bs, vs("SCALE", r, k=f))
    ss = b.mix(m("MULTIPLY", mt, 0.8), ss, vs("SCALE", r, k=f2))
    dk = b.n("ShaderNodeAttribute", attribute_name="dk").outputs[2]
    for n, c in (("Base", bs), ("Shade", ss)):
        b.link(b.mix(1.0, c, warm(m("MULTIPLY", dk, -0.52)), "MULTIPLY"), go[n])
    return g

def apply(m: bpy.types.Material) -> bool:
    nt = m.node_tree
    if nt is None or (g := find(nt.nodes, "TOON")) is None or find(nt.nodes, "BUMP"):
        return False
    b = toon.Builder(nt)
    f = find(nt.nodes, "FINISH")
    h = b.n("ShaderNodeTexImage")
    h.name = "RELIEF_H"
    im = bpy.data.images.load(str(m.get("relief")), check_existing=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    _ = setup(h, image=im, interpolation="Cubic")
    b.link(b.uv(), h.inputs[0])
    n0 = (
        f.outputs["Normal"] if f and number(f.inputs["Crumple"]) > 0 else b.n("ShaderNodeNewGeometry").outputs["Normal"]
    )
    bg = nt.nodes.new("ShaderNodeGroup")
    _ = setup(bg, node_tree=bump_group())
    bg.name = "BUMP"
    b.link(h.outputs[0], bg.inputs["Height"])
    b.link(n0, bg.inputs["Normal"])
    for s, k in (("Dist", "dist"), ("Size", "size"), ("Into", "into")):
        if "rl_" + k in m:
            put(bg.inputs[s], _told(m, k, 0.0))
    rg = nt.nodes.new("ShaderNodeGroup")
    _ = setup(rg, node_tree=relief_group())
    rg.name = "RELIEF"
    b.link(bg.outputs["Full"], rg.inputs["Full"])
    b.link(n0, rg.inputs["Plain"])
    put(rg.inputs["Gain"], _told(m, "gain", 1.0))
    put(rg.inputs["Glaze"], _told(m, "glaze", 0.0))
    for s in ("Base", "Shade"):
        i = g.inputs[s]
        if before := source(i):
            b.link(before, rg.inputs[s])
        else:
            put(rg.inputs[s], value(i))
        b.link(rg.outputs[s], i)
    b.link(bg.outputs["Normal"], g.inputs["Normal"])
    for n in nt.nodes:
        if n.name.startswith("SILK_N"):
            b.link(bg.outputs["Silk"], n.inputs[0])
        if n.name == "GLOSS":
            b.link(bg.outputs["Normal"], n.inputs["Normal"])
    if m.get("rl_metal"):
        _thread(m, nt, b, bg.outputs["Full"], rg.inputs["Metal"])
    return True

def _picture(m: bpy.types.Material, nt: bpy.types.NodeTree) -> tuple[bpy.types.Node, bpy.types.Image] | None:
    """the colour picture of a material and the node that holds it"""
    base = m.get("rl_base")
    for n in nt.nodes:
        if isinstance(n, bpy.types.ShaderNodeTexImage) and n.name != "RELIEF_H" and (im := n.image):
            if base is None or bpy.path.abspath(im.filepath).replace("\\", "/") == base:
                return n, im
    return None

def _thread(m: bpy.types.Material, nt: bpy.types.NodeTree, b: toon.Builder, full: Socket, metal: Socket) -> None:
    """metal thread where the colour picture says so (its alpha)"""
    if (found := _picture(m, nt)) is None:
        return
    t, im = found
    im.alpha_mode = "CHANNEL_PACKED"
    me = b.math(
        "MULTIPLY",
        b.math("SUBTRACT", 1.0, t.outputs["Alpha"], clamp=True),
        b.math("SUBTRACT", 1.0, b.n("ShaderNodeNewGeometry").outputs["Backfacing"]),
    )
    b.link(me, metal)  # no gold on the wrong side
    # the ramp above is the reflection; real lamps are only let in on request (a red lamp, as in S16, turns
    # the gold thread into neon)
    if (sh := _told(m, "shine", 0.0)) <= 0:
        return
    surface = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]
    q = b.n("ShaderNodeBsdfAnisotropic")
    q.name = "GLOSS_M"
    put(q.inputs["Roughness"], 0.36)
    b.link(b.vector_math("SCALE", (1.0, 0.80, 0.50), k=b.math("MULTIPLY", me, sh)), q.inputs["Color"])
    b.link(full, q.inputs["Normal"])
    a = b.n("ShaderNodeAddShader")
    if (before := source(surface)) is None:
        raise ValueError(f"{m.name} has no surface")
    b.link(before, a.inputs[0])
    b.link(q.outputs[0], a.inputs[1])
    b.link(a.outputs[0], surface)

def apply_all() -> None:
    n = sum(apply(m) for m in list(bpy.data.materials) if m.get("relief"))
    say("RELIEF", n, "materials")

def _finished(_rig: bpy.types.Object) -> None:
    apply_all()

def hook(ctx: Ctx) -> None:
    """run apply_all() at the end of ctx.finish(); any costume module may ask for it, it runs once"""
    if _finished not in ctx.after:
        ctx.after.append(_finished)
