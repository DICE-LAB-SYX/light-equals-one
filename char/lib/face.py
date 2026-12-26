from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Final, final

from char.lib import facedraw
from char.lib.facedraw import (
    EYE_Z,
    FULL,
    KEEP,
    KEEP_BROW,
    RATIO,
    SIDE,
    SKIN,
    SKIN_S,
    Box,
    Place,
    State,
    area,
    draw_ear,
    draw_face,
    lids,
    mouth_vec,
)
from char.modules import lashes
from common import bl
from common.bl import driver, fed, mesh, node_of, plug, put, scene, setup, skeleton, source, tree, value, vector
from common.drawing import skia
from common.kinds import F64, U8, Floats, Row, Vec, xyz
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from char.lib import toon

    import bpy

# the Python of the project, which has skia; Blender's own has it too, but one process of it is all there is
PYTHON: Final[str] = ROOT + "/.venv/Scripts/python.exe"

# ------------------------------------------------------------------ files
TEX: Final[str] = ROOT + "/char/tex/head"

def version() -> str:
    """names painted pictures after the code that paints them"""
    with open(facedraw.__file__.replace(".pyc", ".py"), encoding="utf8") as f:
        return hashlib.md5(f.read().encode()).hexdigest()[:8]

def save_png(path: str, a: U8) -> str:
    """atomic and quick; a: uint8 (H,W,3|4)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = f"{path}.{os.getpid()}.tmp"
    try:
        import cv2

        _ok, buf = cv2.imencode(
            ".png", a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]
        )
        data = buf.tobytes()
    except ImportError:
        import io

        from PIL import Image

        b = io.BytesIO()
        Image.fromarray(a).save(b, "PNG", compress_level=2)
        data = b.getvalue()
    with open(t, "wb") as f:
        _ = f.write(data)
    for _ in range(40):
        try:
            os.replace(t, path)
            return path
        except OSError:
            time.sleep(0.1)
    os.remove(t)
    return path

def default_texture(px: int = 4096) -> tuple[str, str]:
    """neutral face for the rest pose, painted on first use -> (colour png, glow png)"""
    v = version()
    a, g = f"{TEX}/face_{px}_{v}.png", f"{TEX}/glow_{v}.png"
    if not os.path.exists(a):
        _ = save_png(a, draw_face(State(), px))
    if not os.path.exists(g):
        _ = save_png(g, draw_face(State(), px // 2, None, True)[1])
    return a, g

def ear_texture() -> str:
    p = f"{TEX}/ear_{version()}.png"
    if not os.path.exists(p):
        im = draw_ear()
        a = np.empty((im.height(), im.width(), 4), np.uint8)
        _ = im.readPixels(
            skia.ImageInfo.Make(im.width(), im.height(), skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType),
            a,
            im.width() * 4,
            0,
            0,
        )
        _ = save_png(p, a[..., :3].copy())
    return p

# ------------------------------------------------------------------ Blender side
def _img(path: str) -> bpy.types.Image:
    import bpy

    im = bpy.data.images.load(path, check_existing=True)
    im.alpha_mode = "CHANNEL_PACKED"
    return im

SHADOW_HUG: Final[float] = 0.79  # 0 long shadow of the fringe .. 1 none (2.5-4 mm wide)
# metres (at hug 0): how far the drawn shadow of the fringe is moved down and to the side; how near to the skin hair
# must be to throw it
FRINGE: Final[tuple[float, float, float]] = (0.0185, 0.0070, 0.105)
EAR_SHADE: Final[float] = 0.42  # how much earlier (N.L) the strip before the ears turns away from the light
SHADOW_SOFT: Final[float] = 0.0006  # metres: how soft the border of that shadow is
# mm on the drawing, u from the middle: kite on the side of the nose, patch of light under the far eye; the way they
# face in degrees
PLANES: Final[tuple[tuple[list[Place], float], ...]] = (
    ([(1.6, -11.6), (-0.3, -17.6), (1.5, -25.4), (8.6, -19.3)], 64.0),
    ([(14.0, -16.2), (23.2, -25.0), (28.6, -19.0)], 0.0),
)
# brightness of these planes (about .9 in full light, .25 in shade)
PLANE_LIGHT: Final[float] = 0.75

def _planes(
    g: bpy.types.ShaderNodeTree, light: toon.Socket, given: toon.Socket, soft: float = 0.20
) -> tuple[toon.Socket, toon.Socket]:
    """the few flat planes a painter gives the face, as shading normals with a clean border. Only on the head itself
    (attribute _face: ears and lashes share this group), and only where the round form lies in shade and the plane
    sees the light: a kite of light on the nose, a patch on the far cheek"""
    from char.lib import toon

    b = toon.Builder(g)
    ms, vs, ls = b.math, b.vector_math, b.link
    x0, y0, x1, y1 = FULL
    uv = b.n("ShaderNodeUVMap", uv_map="UV")
    sp = b.n("ShaderNodeSeparateXYZ")
    ls(uv.outputs[0], sp.inputs[0])
    ge = b.n("ShaderNodeNewGeometry")
    ha = b.n("ShaderNodeGroup", node_tree=toon.head_axes())

    u = ms("ADD", ms("MULTIPLY", sp.outputs[0], x1 - x0), x0)
    v = ms("ADD", ms("MULTIPLY", sp.outputs[1], y1 - y0), y0)
    a = ms("ABSOLUTE", u)
    sg = ms("SIGN", u)
    mn = b.n("ShaderNodeMix", data_type="VECTOR")
    ls(ms("GREATER_THAN", vs("LENGTH", given, out=1), 0.01), mn.inputs[0])
    ls(ge.outputs["Normal"], mn.inputs[4])
    ls(given, mn.inputs[5])
    n = mn.outputs[1]
    tot: toon.Socket | None = None
    at = b.n("ShaderNodeAttribute", attribute_name="_face")
    dark = ms("SUBTRACT", 1.0, b.ramp(vs("DOT_PRODUCT", n, light, out=1), -0.17, -0.09))
    for ps, deg in PLANES:
        d: toon.Socket | None = None
        k = math.radians(deg)
        for (p, q), (r, t) in zip(ps, ps[1:] + ps[:1]):
            n_ = math.hypot(r - p, t - q)
            e = ms(
                "ADD",
                ms("ADD", ms("MULTIPLY", v, (r - p) / n_), ms("MULTIPLY", a, -(t - q) / n_)),
                (p * (t - q) - q * (r - p)) / n_,
            )
            d = e if d is None else ms("MINIMUM", d, e)
        assert d
        f = vs(
            "NORMALIZE",
            vs(
                "ADD",
                vs("SCALE", ha.outputs["Front"], k=math.cos(k)),
                vs(
                    "ADD",
                    vs("SCALE", ha.outputs["X"], k=ms("MULTIPLY", sg, math.sin(k))),
                    vs("SCALE", ha.outputs["Up"], k=-0.07),
                ),
            ),
        )
        w = ms(
            "MULTIPLY",
            ms("MULTIPLY", b.ramp(d, -soft, soft), ms("MULTIPLY", dark, ms("GREATER_THAN", at.outputs["Fac"], 0.5))),
            b.ramp(vs("DOT_PRODUCT", f, light, out=1), -0.20, -0.12),
        )
        n = vs("ADD", vs("SCALE", n, k=ms("SUBTRACT", 1.0, w)), vs("SCALE", f, k=w))
        tot = w if tot is None else ms("MAXIMUM", tot, w)
    assert tot
    return vs("NORMALIZE", n), tot

BAND_LIT: Final[toon.Tint] = (1.24, 1.0, 0.87)
BAND_DARK: Final[toon.Tint] = (0.71, 0.69, 0.71)
# the shadow of the hair on lit skin is warmer than the shade of the form; on skin that lies in shade it is a second,
# deeper step
FOREHEAD: Final[toon.Tint] = (0.84, 0.83, 0.85)

def _input(n: bpy.types.Node, i: int) -> toon.Socket:
    # the stubs of the exact node types allow a node without sockets, those of Node do not
    return n.inputs[i]

def _outputs(n: bpy.types.Node) -> bpy.types.NodeOutputs:
    return n.outputs

def _cut(g: bpy.types.NodeTree, socket: toon.Socket) -> None:
    for part in list(socket.links or ()):
        g.links.remove(part)

def _unplug(g: bpy.types.NodeTree, out: toon.Socket, but: bpy.types.Node | None = None) -> list[toon.Socket]:
    """cut the links of an output, except those to one node, and return the inputs that it fed"""
    links = [part for part in out.links or () if but is None or part.to_node != but]
    to = [part.to_socket for part in links]
    for part in links:
        g.links.remove(part)
    return [t for t in to if t]

def face_group() -> bpy.types.ShaderNodeTree:
    """copy of the shared toon group for skin that must stay clean: only hair, collar and hands cast on it, never the
    head itself"""
    from char.lib import toon

    import bpy

    if isinstance(old := bl.find(bpy.data.node_groups, "OpusToonFace"), bpy.types.ShaderNodeTree):
        return old
    g = bl.exact(toon.group().copy(), bpy.types.ShaderNodeTree)
    g.name = "OpusToonFace"
    for n in g.nodes:  # one clean shadow shape on the face: no half tone, no deep tone
        if n.type == "VALUE" and n.label in ("mid", "deep"):
            for t in _unplug(g, n.outputs[0]):
                put(t, 0.0)
    rays = [n for n in g.nodes if n.name.startswith("LIGHT_RAY")]  # only the rays towards the light
    for n in g.nodes:
        if (
            isinstance(n, bpy.types.ShaderNodeMath)
            and n.operation == "GREATER_THAN"
            and (origin := source(_input(n, 0)))
            and origin.node in rays
        ):
            put(_input(n, 1), 0.15)
    q = g.nodes["SHADOW_LAST"].inputs[1]
    _cut(g, q)
    put(q, 0)
    # hair shadow as it is drawn: the outline of the fringe that the camera sees, moved down and away from the light.
    # (A ray towards the light finds every slit between the locks and spots the forehead.)
    geo = next(n for n in g.nodes if n.type == "NEW_GEOMETRY")
    src = fed(rays[0].inputs["Direction"])
    sun = src
    for _ in range(3):
        sun = fed(node_of(sun).inputs[0])
    b = toon.Builder(g)
    ms, vs, ls = b.math, b.vector_math, b.link
    h = b.group(toon.head_axes())
    vd = geo.outputs["Incoming"]

    up, sx, reach = FRINGE
    hug = b.n("ShaderNodeValue")
    hug.name = "SHADOW_HUG"
    put(hug.outputs[0], SHADOW_HUG)
    k = ms("SUBTRACT", 1.0, hug.outputs[0])
    right = vs("NORMALIZE", vs("CROSS_PRODUCT", h.outputs["Up"], vd))
    sgn = ms("MAXIMUM", ms("MINIMUM", ms("MULTIPLY", vs("DOT_PRODUCT", src, right, out=1), 5.0), 1.0), -1.0)
    move = vs(
        "ADD",
        vs("SCALE", h.outputs["Up"], k=ms("MULTIPLY", k, up)),
        vs("SCALE", right, k=ms("MULTIPLY", ms("MULTIPLY", k, sx), sgn)),
    )
    wn = b.n("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    ls(vs("SCALE", geo.outputs["Position"], k=71933.3), wn.inputs["Vector"])
    sc = b.n("ShaderNodeSeparateColor")
    ls(wn.outputs["Color"], sc.inputs[0])

    def jit(q: toon.Socket) -> toon.Socket:
        return ms("MULTIPLY", ms("SUBTRACT", q, 0.5), SHADOW_SOFT)

    move = vs(
        "ADD",
        move,
        vs("ADD", vs("SCALE", h.outputs["Up"], k=jit(sc.outputs[0])), vs("SCALE", right, k=jit(sc.outputs[1]))),
    )

    def onward(n: bpy.types.Node | None) -> bool:
        """whether a node moves on from the place where one of the rays has hit"""
        if not isinstance(n, bpy.types.ShaderNodeVectorMath) or n.operation != "ADD":
            return False
        origin = source(_input(n, 0))
        return origin is not None and origin.node in rays

    steps = [
        _input(n, 0)
        for n in g.nodes
        if isinstance(n, bpy.types.ShaderNodeVectorMath)
        and n.operation == "SCALE"
        and source(_input(n, 0)) == src
        and any(onward(part.to_node) for part in _outputs(n)[0].links or ())
    ]
    first = next(r for r in rays if r.name == "LIGHT_RAY_0")
    ls(vs("ADD", fed(first.inputs["Position"]), move), first.inputs["Position"])
    for ray in rays:
        ls(vd, ray.inputs["Direction"])
        put(ray.inputs["Length"], reach)
    for q in steps:
        ls(vd, q)
    # what is not hair and farther away (a wall, a flag in front of a lamp, her raised arm) throws its real shadow on
    # the face. Single strands would only leave scratches and speckles on the clean skin. One direction, no random
    # spread
    pos = vs("ADD", geo.outputs["Position"], vs("SCALE", sun, k=0.125))
    wall: toon.Socket | None = None
    go: float | toon.Socket = 1.0
    for i in range(4):
        r = b.n("ShaderNodeRaycast")
        r.name = f"FAR_RAY_{i}"
        for q_ in ("_shell", "ishair"):
            toon.sample(r, q_)
        ls(pos, r.inputs["Position"])
        ls(sun, r.inputs["Direction"])
        toon.drive(r.inputs["Length"], "max(0.001,v-.125)", {"v": '["reach"]'})
        free = ms(
            "MAXIMUM", ms("GREATER_THAN", r.outputs["_shell"], 0.15), ms("GREATER_THAN", r.outputs["ishair"], 0.5)
        )
        hit = ms("MULTIPLY", r.outputs["Is Hit"], go)
        q = ms("MULTIPLY", hit, ms("SUBTRACT", 1.0, free))
        wall = q if wall is None else ms("MAXIMUM", wall, q)
        go = ms("MULTIPLY", hit, free)
        pos = vs("ADD", r.outputs["Hit Position"], vs("SCALE", sun, k=0.0008))
    assert wall
    gi = next(n for n in g.nodes if n.type == "GROUP_INPUT")
    lit = next(n for n in g.nodes if n.type == "MAP_RANGE").outputs[0]  # the first ramp of the group is the terminator
    to = _unplug(g, gi.outputs["Normal"])
    nn, wp = _planes(g, sun, gi.outputs["Normal"])
    for t in to:
        ls(nn, t)
    last = g.nodes["SHADOW_LAST"]
    ea = b.n("ShaderNodeAttribute", attribute_name="ear")
    # the drawn shadow of the fringe belongs on the face, on an ear it is only a stain
    keep = ms("MULTIPLY", ms("SUBTRACT", 1.0, wp), ms("SUBTRACT", 1.0, ea.outputs["Fac"]))
    old = fed(last.inputs[0])
    band = ms("MULTIPLY", old, keep)
    _cut(g, last.inputs[0])
    ls(band, last.inputs[0])
    ls(wall, last.inputs[1])  # the planes of light are drawn, no hair darkens them, only a wall does
    sp = b.n("ShaderNodeSeparateXYZ")
    uv = b.n("ShaderNodeUVMap", uv_map="UV")
    ls(uv.outputs[0], sp.inputs[0])

    def st(x: toon.Socket, a_: float, b_: float) -> toon.Socket:
        return ms("MINIMUM", ms("MAXIMUM", ms("MULTIPLY", ms("SUBTRACT", x, a_), 1.0 / (b_ - a_)), 0.0), 1.0)

    ab = b.n("ShaderNodeMath", operation="ABSOLUTE")
    ls(ms("ADD", ms("MULTIPLY", sp.outputs[0], FULL[2] - FULL[0]), FULL[0]), ab.inputs[0])
    vv = ms("ADD", ms("MULTIPLY", sp.outputs[1], FULL[3] - FULL[1]), FULL[1])
    early = ms(
        "ADD",
        gi.outputs["Threshold"],
        ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                ms("MULTIPLY", st(ab.outputs[0], 55.0, 68.0), st(vv, -42.0, -26.0)),
                ms("SUBTRACT", 1.0, ea.outputs["Fac"]),
            ),
            EAR_SHADE,
        ),
    )
    # the strip before the ear lies under her hair: it turns into shade earlier
    for t in _unplug(g, gi.outputs["Threshold"], but=early.node):
        ls(early, t)
    to = _unplug(g, gi.outputs["Shade"])

    sv = b.n("ShaderNodeSeparateXYZ")
    uv = b.n("ShaderNodeUVMap", uv_map="UV")
    ls(uv.outputs[0], sv.inputs[0])
    fo = b.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    k_ = FULL[3] - FULL[1]
    put(fo.inputs["From Min"], (-12 - FULL[1]) / k_)
    put(fo.inputs["From Max"], (14 - FULL[1]) / k_)
    ls(sv.outputs[1], fo.inputs["Value"])
    at = b.n("ShaderNodeAttribute", attribute_name="_face")
    dim = ms("MULTIPLY", ms("MULTIPLY", fo.outputs[0], at.outputs["Fac"]), ms("SUBTRACT", 1.0, lit))
    # in the shade the forehead under the hair lies one breath deeper than the cheeks
    base = b.mix(dim, gi.outputs["Shade"], b.mix(1.0, gi.outputs["Shade"], (*FOREHEAD, 1.0), "MULTIPLY"))
    pl = b.n("ShaderNodeValue")
    pl.name = "PLANE_LIGHT"
    put(pl.outputs[0], PLANE_LIGHT)
    tb = _unplug(g, gi.outputs["Mask"])
    bb = ms("MULTIPLY", gi.outputs["Mask"], ms("SUBTRACT", 1.0, ms("MULTIPLY", wp, ms("SUBTRACT", 1.0, pl.outputs[0]))))
    for t in tb:  # how bright the planes are: 1 full light .. 0 like the shade
        ls(bb, t)
    c = b.mix(band, base, b.mix(1.0, gi.outputs["Shade"], b.mix(lit, (*BAND_DARK, 1.0), (*BAND_LIT, 1.0)), "MULTIPLY"))
    for t in to:
        ls(c, t)
    return g

def face_finish(g: bpy.types.Node) -> None:
    """the face stays clean: only a slow turn of tone over the cheek, a soft warm edge, no threads, no occlusion (the
    locks would smear it). rim_depth .16: rim light may not leak in under the eye"""
    from char.lib import toon

    clean = toon.Matter(
        form=0.8,
        near_tint=(0.955, 0.86, 0.83, 1),
        base_tint=(0.985, 0.955, 0.94, 1),
        peak_tint=(1.005, 1.005, 1.0, 1),
        sss=0.30,
        kappa=17.0,
        term=0.08,
        soft=0.02,
        ambient=0.18,
        amb_lum=0.25,
        pen=0.02,
        rim_depth=0.16,
    )
    for k, v in clean.inputs():
        put(g.inputs[k], v)

@final
@dataclass(frozen=True, slots=True)
class Lean:
    """What slides sideways on the face when the camera goes round it.

    far: mm for a camera at a right angle, + towards the camera; up: heights (mm) between which it fades in and out;
    out: distances from the middle where it stops"""

    far: float
    up: tuple[float, float, float, float]
    out: Place

# the mouth goes towards the camera, the nose line behind the ridge
LEAN_MOUTH: Final[Lean] = Lean(far=9.6, up=(-64.0, -57.0, -41.0, -36.0), out=(20.0, 34.0))
LEAN_NOSE: Final[Lean] = Lean(far=-6.5, up=(-31.0, -29.0, -22.2, -20.6), out=(5.0, 9.0))

def _lean(nt: bpy.types.ShaderNodeTree) -> toon.Socket:
    """texture coordinates of the face that lean with the view, as an animator draws it: in three-quarter view the
    mouth sits nearer to the camera and the line under the nose gives way to the contour. The last node is called
    FACE_UV"""
    from char.lib import toon

    b = toon.Builder(nt)
    ms, ls = b.math, b.link
    uv = b.n("ShaderNodeUVMap", uv_map="UV")
    uv.name = "FACE_UV0"
    sp = b.n("ShaderNodeSeparateXYZ")
    ls(uv.outputs[0], sp.inputs[0])
    ha = b.group(toon.head_axes())
    ge = b.n("ShaderNodeNewGeometry")
    d = b.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    ls(ge.outputs["Incoming"], d.inputs[0])
    ls(ha.outputs["X"], d.inputs[1])

    def step(x: toon.Socket, lo: float, hi: float) -> toon.Socket:
        """smooth step from 0 at lo to 1 at hi, which may lie below lo"""
        up = lo < hi
        return b.ramp(x, min(lo, hi), max(lo, hi), 0.0 if up else 1.0, 1.0 if up else 0.0)

    x0, y0, x1, y1 = FULL
    u = ms("ABSOLUTE", ms("ADD", ms("MULTIPLY", sp.outputs[0], x1 - x0), x0))
    v = ms("ADD", ms("MULTIPLY", sp.outputs[1], y1 - y0), y0)
    vx = d.outputs[1]
    off: toon.Socket | None = None
    for part in (LEAN_MOUTH, LEAN_NOSE):
        lo, lo1, hi1, hi = part.up
        w = ms("MULTIPLY", ms("MULTIPLY", step(v, lo, lo1), step(v, hi, hi1)), step(u, part.out[1], part.out[0]))
        t = ms("MULTIPLY", ms("MULTIPLY", vx, -part.far / (x1 - x0)), w)
        if part is LEAN_MOUTH:
            # in profile only its near half shows
            t = ms("MULTIPLY", t, ms("SUBTRACT", 1.0, ms("MULTIPLY", step(ms("ABSOLUTE", vx), 0.62, 0.98), 0.64)))
        off = t if off is None else ms("ADD", off, t)
    assert off
    uc, a1, a2, c0, c1 = SIDE
    k = ms("MULTIPLY", step(ms("ABSOLUTE", vx), c0, c1), ms("MULTIPLY", step(v, -27.0, -19.0), step(v, 15.0, 10.0)))
    inn = ms("MAXIMUM", ms("SUBTRACT", uc, u), 0.0)
    ou = ms("MAXIMUM", ms("SUBTRACT", u, uc), 0.0)
    da = ms(
        "ADD",
        ms("SUBTRACT", inn, ms("DIVIDE", inn, ms("ADD", 1.0, ms("MULTIPLY", k, a1)))),
        ms("SUBTRACT", ms("DIVIDE", ou, ms("SUBTRACT", 1.0, ms("MULTIPLY", k, a2))), ou),
    )
    sg = ms("SIGN", ms("ADD", ms("MULTIPLY", sp.outputs[0], x1 - x0), x0))
    off = ms("ADD", off, ms("MULTIPLY", ms("MULTIPLY", da, sg), 1.0 / (x1 - x0)))
    cx = b.n("ShaderNodeCombineXYZ")
    ls(off, cx.inputs[0])
    ad = b.n("ShaderNodeVectorMath", operation="ADD")
    ad.name = "FACE_UV"
    ls(uv.outputs[0], ad.inputs[0])
    ls(cx.outputs[0], ad.inputs[1])
    return ad.outputs[0]

def calm_ink(m: bpy.types.Material, lift: float = 1.0) -> bpy.types.Material:
    """the shared ink gets 2.4 times brighter where it faces the light: round the face that glows coral, one dark
    brown line is wanted. lift: how much brighter instead"""
    em = next(n for n in tree(m).nodes if n.type == "EMISSION")
    q = node_of(fed(em.inputs[0]))
    c = [i for i in q.inputs if i.type == "RGBA" and i.enabled and not i.links]
    if len(c) == 2:
        a, b = sorted(c, key=lambda i: sum(vector(i)[:3]))
        put(b, (*[min(1.0, x * lift) for x in vector(a)[:3]], 1.0))
    return m

def face_ink() -> bpy.types.Material:
    """the contour line of the head: complete against hair, neck and background; inside the face (nose before the far
    cheek) only where the attribute `inl` allows it, under the tip of the nose"""
    from char.lib import toon

    import bpy

    if old := bl.find(bpy.data.materials, "LINE_face"):
        return old
    m = calm_ink(toon.line_mat("LINE_face", "face"), 1.3)
    nt = tree(m)
    b = toon.Builder(nt)
    ms, vs, ls = b.math, b.vector_math, b.link
    mx = next(n for n in nt.nodes if n.type == "MIX_SHADER")
    src = fed(mx.inputs[0])
    ge = b.n("ShaderNodeNewGeometry")

    p = b.n("ShaderNodeVectorMath", operation="ADD")
    ls(ge.outputs["Position"], p.inputs[0])
    ls(vs("SCALE", ge.outputs["Incoming"], k=-0.0022), p.inputs[1])
    r = b.n("ShaderNodeRaycast")
    r.name = "BEHIND_FACE"
    toon.sample(r, "_face")
    ls(p.outputs[0], r.inputs["Position"])
    ls(vs("SCALE", ge.outputs["Incoming"], k=-1.0), r.inputs["Direction"])
    put(r.inputs["Length"], 0.13)

    at = b.n("ShaderNodeAttribute", attribute_name="inl")
    hit = ms("MULTIPLY", r.outputs["Is Hit"], ms("GREATER_THAN", r.outputs["_face"], 0.5))
    ls(
        ms("MULTIPLY", src, ms("SUBTRACT", 1.0, ms("MULTIPLY", hit, ms("SUBTRACT", 1.0, at.outputs["Fac"])))),
        mx.inputs[0],
    )
    return m

def live_normal(nt: bpy.types.ShaderNodeTree) -> None:
    """In renders the modifier `Drawn` (rig.py) gives head and ears the normals they are drawn with. In the live view it
    is off, so that the solid view shows the real form: there the material turns them with her head itself. They go into
    the socket Normal of the group; no length = the normals of the mesh."""
    from char.lib import toon

    b = toon.Builder(nt)
    dn, on = (b.n("ShaderNodeAttribute", attribute_name=name) for name in ("dn", "drawn"))
    parts = b.sep(dn.outputs["Vector"])
    axes = b.n("ShaderNodeGroup", node_tree=toon.head_axes())
    off = b.math("SUBTRACT", 1.0, on.outputs["Fac"])
    total = b.vector_math("SCALE", axes.outputs["X"], k=b.math("MULTIPLY", parts["X"], 1.0))
    for part, axis, sign in (("Y", "Front", -1.0), ("Z", "Up", 1.0)):
        way = b.vector_math("SCALE", axes.outputs[axis], k=b.math("MULTIPLY", parts[part], sign))
        total = b.vector_math("ADD", total, way)
    b.link(b.vector_math("SCALE", total, k=off), nt.nodes["TOON"].inputs["Normal"])

def face_material(rgb: str, glow: str, name: str = "face", threshold: float = -0.14) -> bpy.types.Material:
    """toon material whose colours come from the painted face. Named nodes: FACE, GLOW (images), GLOW_LEVEL (value),
    TOON (group)."""
    from char.lib import toon

    import bpy

    if old := bl.find(bpy.data.materials, name):
        return old
    m = toon.toon(name, SKIN, SKIN_S, threshold=threshold, tones=toon.Tones(term=toon.SKIN_EDGE))
    nt = tree(m)
    ls = nt.links.new
    g = nt.nodes["TOON"]
    _ = setup(g, node_tree=face_group())
    face_finish(g)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    uv = _lean(nt)

    def tex(nm: str, p: str, interpolation: str) -> bpy.types.Node:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.name = nm
        _ = setup(t, image=_img(p), interpolation=interpolation, extension="EXTEND")
        _ = ls(uv, t.inputs[0])
        return t

    f = tex("FACE", rgb, "Cubic")
    e = tex("GLOW", glow, "Linear")
    cr = nt.nodes.new("ShaderNodeMix")
    cr.name = "FACE_RGB"
    _ = setup(cr, data_type="RGBA")
    put(cr.inputs[0], 0)
    _ = ls(f.outputs[0], cr.inputs[6])
    al = nt.nodes.new("ShaderNodeMix")
    al.name = "FACE_A"
    put(al.inputs[0], 0)
    _ = ls(f.outputs[1], al.inputs[2])
    gr = nt.nodes.new("ShaderNodeMix")
    gr.name = "GLOW_RGB"
    _ = setup(gr, data_type="RGBA")
    put(gr.inputs[0], 0)
    _ = ls(e.outputs[0], gr.inputs[6])
    rm = nt.nodes.new("ShaderNodeMapRange")
    rm.name = "FACE_RIM"
    _ = ls(al.outputs[0], rm.inputs["Value"])
    put(rm.inputs["To Min"], 0.65)
    put(rm.inputs["To Max"], 0.0)
    _ = ls(rm.outputs[0], g.inputs["RimScale"])  # no rim light on lashes, eyes and lines
    tm = nt.nodes.new("ShaderNodeMapRange")
    tm.name = "FACE_TERM"
    _ = ls(al.outputs[0], tm.inputs["Value"])
    put(tm.inputs["To Min"], value(g.inputs["Term"]))
    put(tm.inputs["To Max"], 0.0)
    _ = ls(tm.outputs[0], g.inputs["Term"])  # and no coral border on them
    r = nt.nodes.new("ShaderNodeMix")
    _ = setup(r, data_type="RGBA")
    put(r.inputs[6], (*RATIO, 1))
    put(r.inputs[7], (*KEEP, 1))
    _ = ls(al.outputs[0], r.inputs[0])
    bk = nt.nodes.new("ShaderNodeMapRange")
    put(bk.inputs["From Min"], 0.86)
    put(bk.inputs["From Max"], 0.95)
    _ = ls(al.outputs[0], bk.inputs["Value"])
    r0 = r
    r = nt.nodes.new("ShaderNodeMix")
    _ = setup(r, data_type="RGBA")
    put(r.inputs[7], (*KEEP_BROW, 1))
    _ = ls(bk.outputs[0], r.inputs[0])
    _ = ls(r0.outputs[2], r.inputs[6])
    s = nt.nodes.new("ShaderNodeMix")
    _ = setup(s, data_type="RGBA", blend_type="MULTIPLY")
    put(s.inputs[0], 1)
    _ = ls(cr.outputs[2], s.inputs[6])
    _ = ls(r.outputs[2], s.inputs[7])
    _ = ls(cr.outputs[2], g.inputs["Base"])
    _ = ls(s.outputs[2], g.inputs["Shade"])
    lv = nt.nodes.new("ShaderNodeValue")
    lv.name = lv.label = "GLOW_LEVEL"
    put(lv.outputs[0], 1.1)
    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "GLOW_EMIT"
    _ = ls(gr.outputs[2], em.inputs[0])
    _ = ls(lv.outputs[0], em.inputs[1])
    ad = nt.nodes.new("ShaderNodeAddShader")
    _ = ls(g.outputs[0], ad.inputs[0])
    _ = ls(em.outputs[0], ad.inputs[1])
    _ = ls(ad.outputs[0], out.inputs["Surface"])
    live_normal(nt)
    return m

# ------------------------------------------------------------------ tracks: parameter -> [(frame, value), ...]
# what a key holds: a number, a mouth (name, weights or vector) or a picture for the iris
type Value = float | str | Row | U8 | Mapping[str, float] | None
type Track = Mapping[str, float | str | Floats | U8 | Mapping[str, float] | Sequence[tuple[float, Value]] | None]
NAMES: Final[frozenset[str]] = frozenset(f.name for f in fields(State))

def _key(v: Row | U8) -> tuple[float, ...]:
    return tuple(np.round(np.asarray(v, float).ravel(), 5))

def sample_track(keys: Sequence[tuple[float, Value]], f: float) -> Value:
    """value of one track at frame f. Numbers and mouth vectors run through smooth (monotone cubic) keys; strings and
    images switch at their key."""
    keys = sorted(keys, key=lambda k: k[0])
    fr = [float(k[0]) for k in keys]
    first = keys[0][1]
    if first is None or isinstance(first, str) or (isinstance(first, np.ndarray) and first.ndim == 3):
        i = max(0, sum(x <= f for x in fr) - 1)
        return keys[i][1]
    vs: F64 = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in keys])
    n = len(fr)
    if f <= fr[0] or n == 1:
        r: F64 = vs[0]
    elif f >= fr[-1]:
        r = vs[-1]
    else:
        i = max(j for j in range(n - 1) if fr[j] <= f)
        h = fr[i + 1] - fr[i]
        u = (f - fr[i]) / h if h > 0 else 1.0

        def tan(j: int) -> F64:
            if j in (0, n - 1):
                return vs[0] * 0
            a: F64 = (vs[j] - vs[j - 1]) / max(1e-9, fr[j] - fr[j - 1])
            b: F64 = (vs[j + 1] - vs[j]) / max(1e-9, fr[j + 1] - fr[j])
            return np.where(a * b > 0, 2 * a * b / np.where(a + b == 0, 1, a + b), 0)

        m0, m1 = tan(i) * h, tan(i + 1) * h
        r = (
            vs[i] * (2 * u**3 - 3 * u * u + 1)
            + m0 * (u**3 - 2 * u * u + u)
            + vs[i + 1] * (3 * u * u - 2 * u**3)
            + m1 * (u**3 - u * u)
        )
    return float(r[0]) if len(r) == 1 else r

def _mouth_keys(keys: Sequence[tuple[float, Value]]) -> list[tuple[float, Value]]:
    """names of mouths as vectors, so that one runs over into the next"""
    out: list[tuple[float, Value]] = []
    for f, v in keys:
        if v is None or isinstance(v, (int, float)):
            raise TypeError(f"{v} is no mouth")
        out.append((f, mouth_vec(np.asarray(v, float) if isinstance(v, np.ndarray) else v)))
    return out

def state_at(track: Track, f: int) -> State:
    """the face of a track at film frame f. mouth keys may be names (blended), iris_reflection may be a path with
    %04d (filled with the frame)"""
    s = State()
    for k, v in track.items():
        assert k in NAMES, f"unknown face parameter {k}"
        keys = v if isinstance(v, Sequence) and not isinstance(v, str) else [(0.0, v)]
        x = sample_track(_mouth_keys(keys) if k == "mouth" else keys, f)
        if k == "iris_reflection" and isinstance(x, str) and "%" in x:
            x = x % int(f)
        if x is not None:
            setattr(s, k, x)
    return s

def signature(s: State) -> tuple[tuple[str, str | tuple[float, ...] | None], ...]:
    """what tells one state from another: equal signatures are the same picture"""

    def sign(v: Value) -> str | tuple[float, ...] | None:
        if v is None or isinstance(v, str):
            return v
        if isinstance(v, Mapping):
            return repr(sorted(v.items()))
        if isinstance(v, np.ndarray) and v.ndim == 3:
            return "arr" + hashlib.md5(v.tobytes()).hexdigest()[:12]
        return _key(v if isinstance(v, (np.ndarray, Sequence)) else (v,))

    return tuple((k, sign(getattr(s, k))) for k in sorted(NAMES))

@final
@dataclass(frozen=True, slots=True)
class Job:
    """One painting: what, how wide, which part, and the files for its colour and its light."""

    state: State
    px: int
    region: str | Box | None
    picture: str
    glow: str

@final
@dataclass(slots=True)
class Baked:
    """One painted sequence of a folder, an entry of its face.json. lid: frame -> closure of her left and right eye"""

    region: Sequence[float]
    f0: int
    f1: int
    px: int
    states: int
    lid: dict[str, Sequence[float]] | None = None

def baked(outdir: str) -> dict[str, Baked]:
    """the sequences in a folder by name; {} while nothing is painted there"""
    path = f"{outdir}/face.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        kept = json.load(f)
    return {name: Baked(**b) for name, b in kept.items()}

def _note(outdir: str, sequences: dict[str, Baked]) -> None:
    rows = {name: {k: v for k, v in asdict(b).items() if v is not None} for name, b in sequences.items()}
    with open(f"{outdir}/face.json", "w") as f:
        json.dump(rows, f)

def bake_one(j: Job) -> None:
    c, e = draw_face(j.state, j.px, j.region, True)
    _ = save_png(j.picture, c)
    _ = save_png(j.glow, e[::2, ::2].copy() if min(e.shape[:2]) > 64 else e)

def _link(src: str, dst: str) -> None:
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        import shutil

        _ = shutil.copyfile(src, dst)

def bake_face(
    track: Track,
    f0: int,
    f1: int,
    outdir: str,
    px: int = 2048,
    region: str | Box | None = None,
    name: str | None = None,
    workers: int | None = None,
    log: bool = True,
) -> str:
    """Paint the film frames f0..f1 of a track. A frame is painted only when its state differs from every state
    painted before; repeats are hard links,
    so the folder is a plain numbered sequence: <name>_%04d.png (colour) and <name>_g_%04d.png (emission).
    region=None paints the whole face; a region ('eye_l','eye_r','eyes','mouth' or mm box) paints a sharp inset, bake
    it into the SAME outdir: apply_face finds it and
    layers it over the face inside its own frame range only.
    Runs in Blender or in the project venv; with many states it spreads over `workers` processes of the venv."""
    f0, f1 = int(f0), int(f1)
    name = name or ("face" if region is None else region if isinstance(region, str) else "inset")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    todo: dict[tuple[tuple[str, str | tuple[float, ...] | None], ...], Job] = {}
    where: dict[int, Job] = {}
    for f in range(f0, f1 + 1):
        s = state_at(track, f)
        job = Job(s, px, region, f"{outdir}/{name}_{f:04d}.png", f"{outdir}/{name}_g_{f:04d}.png")
        where[f] = todo.setdefault(signature(s), job)
    jobs = list(todo.values())
    workers = workers if workers is not None else min(8, os.cpu_count() or 4)
    if len(jobs) > 12 and workers > 1:
        FARM.run(jobs, workers, outdir, name)
    else:
        for j in jobs:
            bake_one(j)
    for f, j in where.items():
        for src, pat in ((j.picture, f"{outdir}/{name}_{f:04d}.png"), (j.glow, f"{outdir}/{name}_g_{f:04d}.png")):
            if src != pat:
                _link(src, pat)
    m = baked(outdir)
    old = m.get(name)
    box = list(area(region))
    a, z = f0, f1
    # another range in the same folder: keep both, hold the last picture across a gap
    if old and list(old.region) == box:
        a, z = min(f0, old.f0), max(f1, old.f1)
        hold = None
        for f in range(a, z + 1):
            q = f"{outdir}/{name}_{f:04d}.png"
            if os.path.exists(q):
                hold = f
            elif hold is not None:
                _link(f"{outdir}/{name}_{hold:04d}.png", q)
                _link(f"{outdir}/{name}_g_{hold:04d}.png", f"{outdir}/{name}_g_{f:04d}.png")
    # Blender asks for the picture before the first one while the film is still ahead of the range
    if a > 0 and not os.path.exists(f"{outdir}/{name}_{a - 1:04d}.png"):
        for q in ("", "_g"):
            _link(f"{outdir}/{name}{q}_{a:04d}.png", f"{outdir}/{name}{q}_{a - 1:04d}.png")
    m[name] = Baked(region=box, f0=a, f1=z, px=px, states=len(jobs))
    if region is None:
        m[name].lid = {
            **((old.lid if old else None) or {}),
            **{str(f): lids(state_at(track, f)) for f in range(f0, f1 + 1)},
        }
    _note(outdir, m)
    if log:
        say(f"FACE {name} {f0}-{f1}: {len(jobs)} paintings, {time.time() - t0:.1f}s")
    return outdir

def farm(jobs: list[Job], n: int, outdir: str, name: str, painter: str = "char.lib.face") -> list[Job]:
    """paint in parallel with the project venv (skia needs no GPU). painter: module that is run with --jobs. Returns
    the jobs that a process has left undone"""
    if not os.path.exists(PYTHON):
        return jobs
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    running: list[tuple[str, subprocess.Popen[bytes]]] = []
    for i in range(n):
        q = f"{outdir}/_{name}_{os.getpid()}_{i}.pkl"
        with open(q, "wb") as f:
            pickle.dump(jobs[i::n], f)
        running.append((q, subprocess.Popen([PYTHON, "-m", painter, "--jobs", q], env=env)))
    bad: list[Job] = []
    for i, (q, p) in enumerate(running):
        if p.wait() != 0:
            bad += jobs[i::n]
        os.remove(q)
    return bad

def paint_jobs(path: str) -> None:
    """the painter's side of farm()"""
    with open(path, "rb") as f:
        jobs: list[Job] = pickle.load(f)
    for j in jobs:
        bake_one(j)

def _farm(jobs: list[Job], n: int, outdir: str, name: str) -> None:
    for j in farm(jobs, n, outdir, name):
        bake_one(j)

@final
@dataclass(slots=True)
class Farm:
    """How many paintings are spread over processes: a shot with a finer hand of its own needs its own painters."""

    run: Callable[[list[Job], int, str, str], None]

FARM: Final[Farm] = Farm(run=_farm)

# ------------------------------------------------------------------ small animation helpers (they only make keys for a track)
def blinks(
    frames: Sequence[float], close: float = 2.5, hold: int = 1, open_: int = 5, depth: float = 1.0
) -> list[Place]:
    """natural blinks starting at the given film frames -> keys for 'blink'. The lid falls fast and rises slower."""
    k: list[Place] = []
    for f in sorted(frames):
        k += [(f, 0.0), (f + close, depth), (f + close + hold, depth), (f + close + hold + open_, 0.0)]
    return k

def gaze_to(
    rig: bpy.types.Object, target: Vec, frame: int | None = None, yaw: float = 26.0, pitch: float = 18.0
) -> Place:
    """gaze_x, gaze_y (-1..1) that make the eyes look at a world point, given the posed head bone of the rig"""
    from mathutils import Vector

    if frame is not None:
        scene().frame_set(int(frame))
    assert rig.pose
    b = rig.pose.bones["head"]
    m = rig.matrix_world @ b.matrix @ b.bone.matrix_local.inverted()
    d = m.inverted() @ Vector(xyz(target)) - Vector((0, -0.05, EYE_Z))
    return max(-1.0, min(1.0, math.degrees(math.atan2(d.x, -d.y)) / yaw)), max(
        -1.0, min(1.0, math.degrees(math.atan2(d.z, math.hypot(d.x, d.y))) / pitch)
    )

# ------------------------------------------------------------------ playback in Blender
def _mat(o: bpy.types.Object | bpy.types.Material | None) -> bpy.types.Material:
    import bpy

    if o is None:
        return bpy.data.materials["face"]
    if isinstance(o, bpy.types.Material):
        return o
    return next(m for m in mesh(o).materials if m and m.node_tree and bl.find(m.node_tree.nodes, "FACE"))

def _tex(node: bpy.types.Node) -> bpy.types.ShaderNodeTexImage:
    import bpy

    return bl.exact(node, bpy.types.ShaderNodeTexImage)

def _play(node: bpy.types.Node, path: str, f0: int, f1: int) -> None:
    """image sequence by absolute scene frame; before f0 and after f1 it holds the first / last picture"""
    import bpy

    im = bpy.data.images.load(path, check_existing=False)
    im.source = "SEQUENCE"
    im.alpha_mode = "CHANNEL_PACKED"
    t = _tex(node)
    t.image = im
    u = t.image_user
    u.frame_duration = f1 - f0 + 1
    u.frame_start = f0
    u.frame_offset = f0 - 1
    u.use_cyclic = False
    u.use_auto_refresh = True

def apply_face(
    o: bpy.types.Object | bpy.types.Material | None, outdir: str, f0: int | None = None, f1: int | None = None
) -> bpy.types.Material:
    """Make the face play a baked folder by absolute scene frame. o: head object, its material or None. Insets baked
    with region=... are layered on top."""
    from char.lib import toon

    import bpy

    m = _mat(o)
    nt = tree(m)
    b = toon.Builder(nt)
    ns = nt.nodes
    ls = nt.links.new
    meta = baked(outdir)
    assert meta, "nothing baked in " + outdir
    if f0 is not None and f1 is not None:
        meta = {
            k: replace(seq, f0=max(int(f0), seq.f0), f1=min(int(f1), seq.f1))
            for k, seq in meta.items()
            if seq.f1 >= f0 and seq.f0 <= f1
        }
    for n in [n for n in ns if n.name.startswith("INSET_")]:
        if n.type == "VALUE":
            _ = n.outputs[0].driver_remove("default_value")
        ns.remove(n)
    col, alp, glo = (ns["FACE"].outputs[0], ns["FACE"].outputs[1], ns["GLOW"].outputs[0])
    if whole := meta.get("face"):
        a, z = whole.f0, whole.f1
        _play(ns["FACE"], f"{outdir}/face_{a:04d}.png", a, z)
        _play(ns["GLOW"], f"{outdir}/face_g_{a:04d}.png", a, z)
    x0, y0, x1, y1 = FULL
    for name, seq in meta.items():
        if name == "face":
            continue
        r = seq.region
        a, z = seq.f0, seq.f1
        mp = ns.new("ShaderNodeMapping")
        mp.name = "INSET_map_" + name
        sx, sy = (x1 - x0) / (r[2] - r[0]), (y1 - y0) / (r[3] - r[1])
        put(mp.inputs["Scale"], (sx, sy, 1))
        put(mp.inputs["Location"], (-(r[0] - x0) / (x1 - x0) * sx, -(r[1] - y0) / (y1 - y0) * sy, 0))
        _ = ls(ns["FACE_UV"].outputs[0], mp.inputs[0])

        def tex(sf: str) -> bpy.types.Node:
            t = ns.new("ShaderNodeTexImage")
            t.name = f"INSET_{name}{sf}"
            _ = setup(t, interpolation="Cubic", extension="EXTEND")
            _ = ls(mp.outputs[0], t.inputs[0])
            _play(t, f"{outdir}/{name}{sf}_{a:04d}.png", a, z)
            return t

        c, g = tex(""), tex("_g")
        sp = ns.new("ShaderNodeSeparateXYZ")
        sp.name = "INSET_sep_" + name
        _ = ls(mp.outputs[0], sp.inputs[0])

        def math_(op: str, *v: float | toon.Socket) -> toon.Socket:
            q = ns.new("ShaderNodeMath")
            q.name = "INSET_m_" + name
            _ = setup(q, operation=op, use_clamp=op == "MULTIPLY")
            for i, x in enumerate(v):
                b.set(q.inputs[i], x)
            return q.outputs[0]

        def inside(along: toon.Socket) -> toon.Socket:
            return math_("MULTIPLY", math_("SUBTRACT", 0.5, math_("ABSOLUTE", math_("SUBTRACT", along, 0.5))), 66.0)

        # mask: 1 inside, feathered 1.5 % at the border
        across = inside(sp.outputs[0])
        mk = math_("MULTIPLY", across, inside(sp.outputs[1]))
        on = ns.new("ShaderNodeValue")
        on.name = "INSET_on_" + name
        dr = driver(on.outputs[0], "default_value")
        dr.expression = f"(frame>={a})*(frame<={z})"
        mask = math_("MULTIPLY", mk, on.outputs[0])  # an inset only exists inside its own frames

        def mx(a_: toon.Socket, b_: toon.Socket, rgba: bool) -> toon.Socket:
            q = ns.new("ShaderNodeMix")
            q.name = "INSET_x_" + name
            _ = setup(q, data_type="RGBA" if rgba else "FLOAT")
            _ = ls(mask, q.inputs[0])
            _ = ls(a_, q.inputs[6 if rgba else 2])
            _ = ls(b_, q.inputs[7 if rgba else 3])
            return q.outputs[2 if rgba else 0]

        col, alp, glo = mx(col, c.outputs[0], True), mx(alp, c.outputs[1], False), mx(glo, g.outputs[0], True)
    _ = ls(col, ns["FACE_RGB"].inputs[6])
    _ = ls(alp, ns["FACE_A"].inputs[2])
    _ = ls(glo, ns["GLOW_RGB"].inputs[6])
    _sync_through()
    if bl.find(bpy.data.objects, "lash_L"):
        # the lashes with body show the same pictures as the face and follow the closure of the lids
        lashes.wear_face()
        if whole and whole.lid:
            lashes.play(whole.lid)
        elif whole:  # baked before bake_face wrote the closures
            lashes.show(False)
            if whole.f1 > whole.f0:
                say(f"LASHES hidden: no closures of the lids in {outdir}/face.json, bake the face again")
    return m

def set_glow(o: bpy.types.Object | bpy.types.Material | None, level: float, frame: float | None = None) -> None:
    """strength of the painted emission (eye_glow, reflections). 0 off, 1 as painted (default 1.1), 3-8 to drive
    bloom"""
    n = tree(_mat(o)).nodes["GLOW_LEVEL"].outputs[0]
    put(n, float(level))
    if frame is not None:
        _ = n.keyframe_insert("default_value", frame=frame)

# ------------------------------------------------------------------ brows and lashes showing through the bangs
# what shines through the hair tints it like a second layer of warm shade (linear; hair 232 150 96, wing over it 180
# 95 53), brows about half as much
THROUGH: Final[toon.Tint] = (0.578, 0.375, 0.268)

def _through_group(steps: int = 12) -> bpy.types.ShaderNodeTree:
    """node group: looks from a hair surface along the view ray for the drawn face behind it. Outputs the drawing, its
    light in shadow and the mix factor."""
    from char.lib import toon

    import bpy

    if isinstance(old := bl.find(bpy.data.node_groups, "OpusFaceThrough"), bpy.types.ShaderNodeTree):
        return old
    g = bl.shader_group("OpusFaceThrough")
    for n, tp, d in (("Amount", "NodeSocketFloat", 0.5), ("Reach", "NodeSocketFloat", 0.085)):
        _ = setup(plug(g, n, tp), default_value=d)
    for n, tp in (("Color", "NodeSocketColor"), ("Shade", "NodeSocketColor"), ("Fac", "NodeSocketFloat")):
        _ = plug(g, n, tp, "OUTPUT")
    b = toon.Builder(g)
    ms, vs, ls = b.math, b.vector_math, b.link
    gi = b.n("NodeGroupInput")
    go = b.n("NodeGroupOutput")
    geo = b.n("ShaderNodeNewGeometry")

    d = vs("SCALE", geo.outputs["Incoming"], k=-1.0)
    eps = vs("SCALE", d, k=0.00005)
    pos = vs("ADD", geo.outputs["Position"], eps)
    alive: float | toon.Socket = 1.0
    fac: toon.Socket | None = None
    uv: toon.Socket | None = None
    for _ in range(steps):
        r = b.n("ShaderNodeRaycast")
        toon.sample(r, "_face")
        toon.sample(r, "UV", "VECTOR")
        ls(pos, r.inputs["Position"])
        ls(d, r.inputs["Direction"])
        ls(gi.outputs["Reach"], r.inputs["Length"])
        face = ms("GREATER_THAN", r.outputs["_face"], 0.5)
        front = ms(
            "MINIMUM",
            ms(
                "MAXIMUM",
                ms(
                    "MULTIPLY",
                    ms("SUBTRACT", vs("DOT_PRODUCT", r.outputs["Hit Normal"], geo.outputs["Incoming"], out=1), 0.10),
                    4.0,
                ),
                0.0,
            ),
            1.0,
        )
        hit = ms("MULTIPLY", r.outputs["Is Hit"], alive)
        on = ms("MULTIPLY", hit, face)
        ok = ms("MULTIPLY", on, front)
        u = vs("SCALE", r.outputs["UV"], k=on)
        fac = ok if fac is None else ms("ADD", fac, ok)
        uv = u if uv is None else vs("ADD", uv, u)
        alive = ms("MULTIPLY", hit, ms("SUBTRACT", 1.0, face))
        pos = vs("ADD", r.outputs["Hit Position"], eps)
    assert fac
    assert uv
    t = b.n("ShaderNodeTexImage")
    t.name = "FACE"
    _ = setup(t, extension="EXTEND", interpolation="Linear")
    ls(uv, t.inputs[0])
    lp = b.n("ShaderNodeLightPath")
    put(go.inputs["Color"], (*THROUGH, 1))
    put(go.inputs["Shade"], (*THROUGH, 1))
    bw = b.n("ShaderNodeRGBToBW")
    ls(t.outputs[0], bw.inputs[0])
    dk = b.n("ShaderNodeMapRange")
    ls(bw.outputs[0], dk.inputs["Value"])  # only what is darker than skin: brows, lashes, iris
    for k_, v_ in (("From Min", 0.60), ("From Max", 0.03), ("To Min", 0.0), ("To Max", 1.0)):
        put(dk.inputs[k_], v_)
    # only brows, lashes and lines (mask above .86) shine through, never the iris. Full effect from the front and in
    # 3/4 view, gone in profile: angle between the camera and the way the head bone looks
    rig = bl.find(bpy.data.objects, "RIG")
    side: float | toon.Socket = 1.0
    if rig and rig.type == "ARMATURE" and "head" in skeleton(rig).bones:
        c = b.n("ShaderNodeCombineXYZ")
        c.name = "HEAD_FORWARD"
        for k_, e_ in enumerate(toon.FORWARD):
            toon.follow_bone(driver(c.inputs[k_], "default_value"), rig, "head", e_)
        side = ms(
            "MINIMUM",
            ms(
                "MAXIMUM",
                ms(
                    "MULTIPLY",
                    ms("SUBTRACT", vs("DOT_PRODUCT", c.outputs[0], geo.outputs["Incoming"], out=1), 0.16),
                    3.2,
                ),
                0.0,
            ),
            1.0,
        )
    # the far eye stops shining through once the camera goes round to the side (at 33 degrees it still does): else its
    # lashes leave a smudge on the fringe
    ha = b.group(toon.head_axes())
    vx = vs("DOT_PRODUCT", ha.outputs["X"], geo.outputs["Incoming"], out=1)
    sx = b.n("ShaderNodeSeparateXYZ")
    ls(uv, sx.inputs[0])
    far = ms("LESS_THAN", ms("MULTIPLY", ms("SUBTRACT", sx.outputs[0], 0.5), vx), 0.0)
    rd = b.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    put(rd.inputs["From Min"], 0.60)
    put(rd.inputs["From Max"], 0.78)
    ls(ms("ABSOLUTE", vx), rd.inputs["Value"])
    side = ms("MULTIPLY", side, ms("SUBTRACT", 1.0, ms("MULTIPLY", far, rd.outputs[0])))
    al = ms(
        "MULTIPLY",
        side,
        ms("MINIMUM", ms("MAXIMUM", ms("MULTIPLY", ms("SUBTRACT", t.outputs[1], 0.83), 9.0), 0.0), 1.0),
    )
    ls(
        ms(
            "MULTIPLY",
            ms("MULTIPLY", fac, ms("MULTIPLY", al, dk.outputs[0])),
            ms("MULTIPLY", ms("MINIMUM", ms("MULTIPLY", gi.outputs["Amount"], 2.0), 1.0), lp.outputs["Is Camera Ray"]),
        ),
        go.inputs["Fac"],
    )
    return g

def _sync_through() -> None:
    """the hair looks at the same pictures as the face"""
    import bpy

    g = bl.find(bpy.data.node_groups, "OpusFaceThrough")
    m = bl.find(bpy.data.materials, "face")
    if not g or not m:
        return
    a, b = _tex(tree(m).nodes["FACE"]), _tex(g.nodes["FACE"])
    b.image = a.image
    if a.image and a.image.source == "SEQUENCE":
        u, v = a.image_user, b.image_user
        v.frame_duration = u.frame_duration
        v.frame_start = u.frame_start
        v.frame_offset = u.frame_offset
        v.use_cyclic = u.use_cyclic
        v.use_auto_refresh = u.use_auto_refresh

def see_through(mats: list[bpy.types.Material] | None = None, amount: float = 0.5) -> list[bpy.types.Material]:
    """Let brows, lashes and eyes show faintly through the hair in front of them. mats: hair materials (default: every
    toon material whose name starts with 'hair').
    amount 0..1 (.5 = as strong as in the reference), animate it on the node 'THROUGH' of each material. Call after
    build; it follows apply_face on its own."""
    import bpy

    if mats is None:
        mats = [
            m
            for m in bpy.data.materials
            if m.name.lower().startswith("hair") and m.node_tree and bl.find(m.node_tree.nodes, "TOON")
        ]
    for m in mats:
        nt = tree(m)
        g = nt.nodes["TOON"]
        h = bl.find(nt.nodes, "THROUGH")
        if not h:
            h = nt.nodes.new("ShaderNodeGroup")
            h.name = "THROUGH"
            _ = setup(h, node_tree=_through_group())
            for sock, o in (("Base", "Color"), ("Shade", "Shade")):
                x = setup(nt.nodes.new("ShaderNodeMix"), data_type="RGBA", blend_type="MULTIPLY")
                i = g.inputs[sock]
                _ = nt.links.new(h.outputs["Fac"], x.inputs[0])
                if painted := source(i):
                    _ = nt.links.new(painted, x.inputs[6])
                else:
                    put(x.inputs[6], value(i))
                _ = nt.links.new(h.outputs[o], x.inputs[7])
                _ = nt.links.new(x.outputs[2], i)
        put(h.inputs["Amount"], amount)
    _sync_through()
    return mats

if __name__ == "__main__" and "--jobs" in sys.argv:
    paint_jobs(sys.argv[sys.argv.index("--jobs") + 1])
