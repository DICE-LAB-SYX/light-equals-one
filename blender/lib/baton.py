from __future__ import annotations

from collections.abc import Sequence
import itertools
import math
from typing import Final

from char.lib import anim, toon
from common.bl import (
    driver,
    exact,
    fcurves,
    fill,
    find,
    geometry_group,
    layer,
    mesh,
    nodes_modifier,
    noted,
    plug,
    put,
    scene,
    skeleton,
    tree,
)
from common.kinds import F64, Point, xyz

import bpy
from mathutils import Vector
import numpy as np

type Rgba = tuple[float, float, float, float]

# metres from the pinch back to the end of the ball, and forward to the calyx where the light begins
BELOW: Final[float] = 0.0645
NECK: Final[float] = 0.0245
#        height, radius in millimetres: ball, neck with a ring, belly, waist, stem
HANDLE: Final[list[tuple[float, float]]] = [
    (-64.5, 0.0),
    (-64.2, 1.2),
    (-63.4, 2.5),
    (-62.1, 3.65),
    (-60.3, 4.45),
    (-58.3, 4.65),
    (-56.4, 4.2),
    (-54.9, 3.3),
    (-54.0, 2.5),
    (-53.4, 2.45),
    (-53.0, 3.05),
    (-52.2, 3.3),
    (-51.4, 3.05),
    (-51.0, 2.5),
    (-48.5, 2.75),
    (-44.0, 3.6),
    (-39.0, 4.4),
    (-34.0, 4.8),
    (-29.0, 4.75),
    (-23.0, 4.25),
    (-16.0, 3.5),
    (-9.0, 2.95),
    (-2.0, 2.7),
    (6.0, 2.6),
    (12.0, 2.65),
    (16.0, 2.85),
    (18.5, 3.2),
    (19.2, 3.95),
    (20.2, 4.2),
    (21.2, 3.95),
    (21.8, 3.2),
    (23.4, 3.1),
    (24.5, 3.0),
]

def radius(z: float | F64) -> F64:
    """radius of the handle (metres) at height z (metres from the pinch)"""
    return np.asarray(np.interp(np.asarray(z, float) * 1000, [p[0] for p in HANDLE], [p[1] for p in HANDLE]) / 1000)

def _lathe(prof: list[tuple[float, float]], n: int, flip: bool = False) -> tuple[list[Point], list[tuple[int, ...]]]:
    """profile [(z,r)] in metres turned round Z -> vertices, faces; a radius of 0 closes the end"""
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    rows: list[list[int]] = []
    a = np.arange(n) * 2 * math.pi / n
    for z, r in prof:
        if r <= 1e-7:
            rows.append([len(vs)] * n)
            vs.append((0.0, 0.0, z))
        else:
            rows.append(list(range(len(vs), len(vs) + n)))
            vs += [(r * math.cos(q), r * math.sin(q), z) for q in a]
    for low, high in itertools.pairwise(rows):
        for i in range(n):
            j = (i + 1) % n
            f = [low[i], low[j], high[j], high[i]]
            f = [x for k, x in enumerate(f) if x not in f[:k]]
            if len(f) > 2:
                fs.append(tuple(f[::-1]) if flip else tuple(f))
    return vs, fs

def _calyx(n: int = 24) -> tuple[list[Point], list[tuple[int, ...]]]:
    """n small petals round the stem, leaning forwards like a cup, each with a ridge along its middle"""
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    ls = 6
    ws = (0.34, 0.62, 0.86, 0.92, 0.74, 0.30)
    for k in range(n):
        a = 2 * math.pi * k / n
        er = np.array([math.cos(a), math.sin(a), 0.0])
        et = np.array([-math.sin(a), math.cos(a), 0.0])
        ez = np.array([0, 0, 1.0])
        o = len(vs)
        for i in range(ls + 1):
            u = i / ls
            r = 3.05 + 4.55 * (u - 0.10 * u * u)
            z = 20.4 + 3.9 * u**1.55
            w = 0.80 * np.interp(u, np.linspace(0, 1, 6), ws)
            t = np.array([4.55 * (1 - 0.2 * u), 0, 3.9 * 1.55 * max(u, 0.02) ** 0.55])
            t /= np.linalg.norm(t)
            nr = -er * t[2] + ez * t[0]  # nr: inner side of the cup
            for x, h in ((-1.0, 0.0), (-0.5, 0.17), (0.0, 0.30), (0.5, 0.17), (1.0, 0.0)):
                vs.append(xyz((er * r + ez * z + et * x * w + nr * (h - 0.10 + 0.16 * x * x)) * 1e-3))
        for i in range(ls):
            for j in range(4):
                q = o + i * 5 + j
                fs.append((q, q + 1, q + 6, q + 5))
        e = len(vs)
        # the back of the petal
        vs += [
            xyz(np.array(vs[o + m]) - (-er * 0 + ez * 0) * 1e-3 - (er * -0.55 + ez * 0.84) * 0.34e-3)
            for m in range(5 * (ls + 1))
        ]
        for i in range(ls):
            for j in range(4):
                q = e + i * 5 + j
                fs.append((q, q + 5, q + 6, q + 1))
        for i in range(ls):
            for j in (0, 4):
                p, q = o + i * 5 + j, e + i * 5 + j
                fs.append((p, p + 5, q + 5, q) if j == 0 else (p, q, q + 5, p + 5))
        p, q = o + 5 * ls, e + 5 * ls
        fs += [(p + j, p + j + 1, q + j + 1, q + j) for j in range(4)]
    return vs, fs

def gold() -> bpy.types.Material:
    """the gold of her buttons and chains, when she is on the stage already; else drawn the same way"""
    if m := find(bpy.data.materials, "baton_gold"):
        return m
    s = find(bpy.data.materials, "top_gold")
    if s and s.node_tree and find(s.node_tree.nodes, "FINISH"):
        copied = exact(s.copy(), bpy.types.Material)
        copied.name = "baton_gold"
        return copied
    m = toon.gold("baton_gold")
    _ = toon.finish(m, next(v for k, v in toon.MATTER if "top_gold" in k))
    return toon.gloss(m, amount=0.40, rough=0.24, color="#FFD9A0")

CORE: Final[Rgba] = (1.0, 0.955, 0.87, 1.0)
RIM: Final[Rgba] = (1.0, 0.66, 0.27, 1.0)
DEEP: Final[Rgba] = (0.80, 0.30, 0.045, 1.0)
# .._P: the same on paper
RIM_P: Final[Rgba] = (0.95, 0.38, 0.07, 1.0)
DEEP_P: Final[Rgba] = (0.56, 0.11, 0.007, 1.0)

def light(
    name: str,
    power: float = 2.0,
    paper: float = 0.3,
    dark: Rgba = (0.0072, 0.0042, 0.0036, 1.0),
) -> bpy.types.Material:
    """white in the heart, golden towards the edge, a thin deep amber line at last: it can be seen on black and on
    ivory. Fine threads of light run towards the tip"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    _ = toon.key_light()
    b = toon.Builder(nt)
    ls = nt.links.new
    weight = b.n("ShaderNodeLayerWeight")
    put(weight.inputs[0], 0.5)
    f = weight.outputs["Facing"]
    page = b.n("ShaderNodeValue")
    page.name = "PAPER"
    put(page.outputs[0], paper)
    pp = page.outputs[0]
    rim_, deep_ = b.mix(pp, RIM, RIM_P), b.mix(pp, DEEP, DEEP_P)
    e1, e2 = (
        b.ramp(f, b.math("MULTIPLY_ADD", pp, -0.10, 0.18), b.math("MULTIPLY_ADD", pp, -0.24, 0.57)),
        b.ramp(f, b.math("MULTIPLY_ADD", pp, -0.28, 0.52), b.math("MULTIPLY_ADD", pp, -0.32, 0.90)),
    )
    u = b.n("ShaderNodeAttribute", attribute_name="along").outputs["Fac"]
    p = b.sep(b.attr("rest"))
    fr = b.n("ShaderNodeValue")
    fr.name = "FRAME"
    d = driver(fr.outputs[0], "default_value")
    d.expression = "frame"
    q = b.noise(
        v=b.xyz(
            x=b.math("MULTIPLY", p[0], 620.0),
            y=b.math("MULTIPLY", p[1], 620.0),
            z=b.math("SUBTRACT", b.math("MULTIPLY", p[2], 16.0), b.math("MULTIPLY", fr.outputs[0], 0.05)),
        ),
        scale=1.0,
        detail=2.0,
        rough=0.55,
    )
    q = b.ramp(q, 0.36, 0.62)  # threads
    root, tip = b.ramp(u, 0.0, 0.045), b.ramp(u, 0.93, 1.0)
    c = b.mix(e1, CORE, rim_)
    c = b.mix(
        f=b.math("MULTIPLY", b.math("SUBTRACT", 1.0, q), b.math("SUBTRACT", 0.34, b.math("MULTIPLY", e1, 0.34))),
        a=c,
        b=(1.0, 0.80, 0.50, 1.0),
    )
    c = b.mix(b.math("MULTIPLY", b.math("SUBTRACT", 1.0, root), 0.75), c, rim_)
    c = b.mix(e2, c, deep_)
    pw = b.n("ShaderNodeValue")
    pw.name = "POWER"
    put(pw.outputs[0], power)
    s = b.math(
        "ADD",
        b.math("MULTIPLY", pw.outputs[0], b.math("SUBTRACT", 1.0, e1)),
        b.math("MULTIPLY", b.math("MAXIMUM", 1.05, b.math("MULTIPLY", pw.outputs[0], 0.55)), e1),
    )
    s = b.math("MULTIPLY", s, b.math("ADD", 0.80, b.math("MULTIPLY", q, 0.20)))
    s = b.math(
        "MULTIPLY", s, b.math("ADD", b.math("ADD", 0.55, b.math("MULTIPLY", root, 0.45)), b.math("MULTIPLY", tip, 0.5))
    )
    k = b.n("ShaderNodeValue")
    k.name = "INK"
    put(k.outputs[0], 0.0)
    c = b.mix(k.outputs[0], c, dark)
    s = b.math("ADD", b.math("MULTIPLY", s, b.math("SUBTRACT", 1.0, k.outputs[0])), k.outputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    _ = ls(c, em.inputs[0])
    _ = ls(s, em.inputs[1])
    _ = ls(em.outputs[0], out.inputs["Surface"])
    toon.mark(nt)
    return m

def _width(name: str, min_px: float) -> bpy.types.GeometryNodeTree:
    """geometry nodes: in a wide shot the light keeps min_px pixels of width"""
    g = geometry_group(name)
    _ = plug(g, "Geometry", "NodeSocketGeometry")
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon.Builder(g)
    i, o = t.n("NodeGroupInput"), t.n("NodeGroupOutput")

    def at(a: str) -> bpy.types.NodeSocket:
        n = t.n("GeometryNodeInputNamedAttribute", data_type="FLOAT")
        put(n.inputs[0], a)
        return n.outputs[0]

    _ = toon.key_light()
    px = t.n("ShaderNodeValue")
    toon.drive(px.outputs[0], "v", {"v": '["pxk"]'})
    c = t.n("GeometryNodeInputActiveCamera")
    q = t.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    t.link(c.outputs[0], q.inputs["Object"])
    p = t.n("GeometryNodeInputPosition")
    s = t.n("ShaderNodeSeparateXYZ")
    t.link(p.outputs[0], s.inputs[0])
    ax = t.n("ShaderNodeCombineXYZ")
    t.link(s.outputs[2], ax.inputs[2])
    d = t.n("ShaderNodeVectorMath", operation="DISTANCE")
    t.link(ax.outputs[0], d.inputs[0])
    t.link(q.outputs["Location"], d.inputs[1])
    far = t.math("MULTIPLY", d.outputs["Value"], px.outputs[0])
    want = t.math("MULTIPLY", far, t.math("MULTIPLY_ADD", at("along"), -0.25 * min_px, 0.5 * min_px))
    k = t.math("MAXIMUM", 1.0, t.math("DIVIDE", want, t.math("MAXIMUM", at("rad"), 1e-4)))
    w = t.n("ShaderNodeCombineXYZ")
    t.link(t.math("MULTIPLY", s.outputs[0], k), w.inputs[0])
    t.link(t.math("MULTIPLY", s.outputs[1], k), w.inputs[1])
    t.link(s.outputs[2], w.inputs[2])
    sp = t.n("GeometryNodeSetPosition")
    t.link(i.outputs[0], sp.inputs["Geometry"])
    t.link(t.math("GREATER_THAN", at("lit"), 0.5), sp.inputs["Selection"])
    t.link(w.outputs[0], sp.inputs["Position"])
    t.link(sp.outputs[0], o.inputs[0])
    return g

def make(
    name: str = "BATON",
    length: float = 0.43,
    power: float = 2.0,
    paper: float = 0.3,
    min_px: float = 2.8,
    root: float = 3.0,
    tip: float = 1.05,
    below: float = BELOW,
    line: str = "#5A2A14",
) -> bpy.types.Object:
    """-> object. root, tip: radius of the light in millimetres"""
    sc = (below / BELOW) if below else 1.0
    hs = [(z / 1000 * (sc if z < 0 else 1.0), r / 1000) for z, r in HANDLE]
    v1, f1 = _lathe(hs, 28)
    v2, f2 = _calyx()
    n = 46
    u = np.linspace(0, 1, n)
    z1 = length - below
    zl = NECK - 0.0035 + (z1 - NECK + 0.0035) * u
    r = (root + (tip - root) * (u * 0.86 + 0.14 * u * u)) * 1e-3
    end = np.clip((z1 - zl) / 0.0055, 0, 1)
    r = r * np.sqrt(np.clip(1 - (1 - end) ** 2, 0, 1))
    extra = [z1 - 0.0055 + 0.0055 * k for k in (0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0)]
    p = [(float(z), float(q)) for z, q in zip(zl, r, strict=True) if z < z1 - 0.0055] + [
        (z, (tip + 0.0) * 1e-3 * math.sqrt(max(0.0, 1 - ((z - (z1 - 0.0055)) / 0.0055) ** 2))) for z in extra
    ]
    p[-1] = (z1, 0.0)
    v3, f3 = _lathe(p, 20)
    v4, f4 = _lathe([(z, q + 0.00042 if q > 0 else 0.0) for z, q in hs[:-2]], 28, flip=True)
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    ms: list[int] = []
    for qs, g, m in ((v1, f1, 0), (v2, f2, 0), (v3, f3, 1), (v4, f4, 2)):
        o = len(vs)
        vs += qs
        fs += [tuple(i + o for i in f) for f in g]
        ms += [m] * len(g)
    me = bpy.data.meshes.new(name)
    me.from_pydata([[float(c) for c in v] for v in vs], [], fs)
    fill(me.polygons, "material_index", np.array(ms, np.int32))
    fill(me.polygons, "use_smooth", np.ones(len(fs), bool))
    me.update()
    a_all = np.array(vs, np.float32)
    a, b = len(v1) + len(v2), len(v1) + len(v2) + len(v3)
    lit = np.zeros(len(vs), np.float32)
    lit[a:b] = 1
    shell = np.zeros(len(vs), np.float32)
    shell[a:] = 2
    along = np.clip((a_all[:, 2] - NECK) / (z1 - NECK), 0, 1) * lit
    # the light and the ink let light pass (_shell), the gold does not
    rad = np.where(lit > 0, np.interp(a_all[:, 2], [q[0] for q in p], [max(q[1], 0.0006) for q in p]), 1.0)
    for k, x in (("lit", lit), ("_shell", shell), ("along", along), ("rad", rad)):
        layer(me, k, "FLOAT", "POINT").data.foreach_set("value", x.astype(np.float32))
    layer(me, "rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a_all.ravel())
    for m in (gold(), light(name + "_light", power, paper), toon.line_mat("LINE_" + line, line)):
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    scene().collection.objects.link(ob)
    ob.visible_shadow = False
    ob["tip"] = float(z1)
    ob["butt"] = -float(below)
    if min_px:
        _ = nodes_modifier(ob, _width(name + "_width", min_px), "Width")
    return ob

def hold(
    rig: bpy.types.Object,
    sd: str = "R",
    name: str = "BATON",
    length: float = 0.43,
    power: float = 2.0,
    paper: float = 0.3,
    min_px: float = 2.8,
) -> tuple[bpy.types.Object, Vector, Vector]:
    """in her hand -> (object, tip, butt)"""
    o = make(name=name, length=length, power=power, paper=paper, min_px=min_px)
    f = anim.hold_prop(rig, o, f"hand.{sd}", "baton")
    w = skeleton(rig).bones[f"hand.{sd}"].head_local
    return o, w + f(noted(o, "tip")), w + f(noted(o, "butt"))

def _hold(owner: bpy.types.ShaderNodeTree | bpy.types.Object, path: str) -> None:
    for c in fcurves(owner):
        if path in c.data_path:
            for p in c.keyframe_points:
                p.interpolation = "CONSTANT"

def keys(o: bpy.types.Object, what: str, k: Sequence[tuple[float, float]]) -> bpy.types.Object:
    """[(frame, value), ..] of INK, PAPER or POWER, held from key to key"""
    if (material := mesh(o).materials[1]) is None:
        raise ValueError(f"{o.name} gives no light")
    nt = tree(material)
    v = nt.nodes[what].outputs[0]
    for f, x in k:
        put(v, float(x))
        _ = v.keyframe_insert("default_value", frame=f)
    _hold(nt, what)
    return o

def ink(o: bpy.types.Object, k: Sequence[tuple[float, float]], thick: float = 1.45) -> bpy.types.Object:
    """[(frame, 0 light .. 1 one dark line), ..]; as a line it is a little stronger, so that it stays one clean stroke
    at a distance"""
    s = o.scale.copy()
    for f, x in k:
        q = 1 + (thick - 1) * x
        o.scale = (s[0] * q, s[1] * q, s[2])
        _ = o.keyframe_insert("scale", frame=f)
    _hold(o, "scale")
    return keys(o, "INK", k)
