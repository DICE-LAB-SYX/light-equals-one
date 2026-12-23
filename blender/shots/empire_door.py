from __future__ import annotations

import math
from typing import Final, NamedTuple

from blender.shots import empire_city
from blender.shots.empire_base import follow, put as place
from blender.shots.ndsl import G, X, shader
from common import bl
from common.bl import material_cycles, put
from common.kinds import Point
from common.say import say

import bpy
import numpy as np


class Threads(NamedTuple):
    """One layer of threads in the light: depth inside the stroke (m), threads per metre, sharpness, strength, speed
    upwards (m/s), pieces per metre of height (a fold in a cloth runs through from top to bottom, a thread of light
    begins and ends)."""

    depth: float
    close: float
    sharp: float
    strong: float
    speed: float
    pieces: float

# half width of the stroke: empire_city.terrace builds it 2.30 wide, fill() lets it reach the posts
HALF: Final[float] = 2.47
# like a flame from the outside to the inside; white is for the threads
EDGE: Final[Point] = (1.0, 0.540, 0.180)
GOLD: Final[Point] = (1.0, 0.680, 0.300)
PLATIN: Final[Point] = (1.0, 0.920, 0.760)
WHITE: Final[Point] = (1.0, 0.970, 0.900)
# how much more of it the stones get than the lens sees: in full sun a lamp has to be strong to be seen on the floor
SPILL: Final[float] = 2.40
# the wide spaced ones are the finest lines: a broad soft band would be a fold in a curtain
LAYER: Final[tuple[Threads, ...]] = (
    Threads(0.04, 8.5, 15.0, 0.95, 1.15, 0.40),
    Threads(0.30, 4.6, 14.0, 1.10, 0.85, 0.30),
    Threads(0.75, 2.8, 18.0, 1.20, 0.60, 0.22),
    Threads(1.50, 1.7, 24.0, 1.25, 0.40, 0.16),
)
# the calm light: at the edge, more in the middle, more in the whole body
BODY: Final[Point] = (0.94, 0.18, 0.05)
# the threads: at the edge, more in the middle
THREAD: Final[tuple[float, float]] = (0.78, 0.60)
# gold turns to platinum from here (1 = the edge) to there; how white a thread is
TINT: Final[Point] = (1.05, 0.10, 0.58)

def _dial(g: G, k: str, ex: str = "v") -> X:
    v = g.val(0, k)
    follow(v.s, k, ex)
    return v

def level(g: G) -> X:
    # the power .6 flattens the dial: from afar this light is bright enough by itself
    return _dial(g, "cursor", "max(0,v)**.6")

def surface(nt: bpy.types.ShaderNodeTree) -> bpy.types.NodeSocket:
    g = G(nt)
    p = g.tc("Object")
    t = _dial(g, "wt")
    px = g.cam("View Distance") * _dial(g, "pix")

    def loc(v: X) -> X:
        n = g.node("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT")
        g.put(n.inputs[0], v)
        return X(g, n.outputs[0])

    vs = loc(g.scale(g.geo("Incoming"), -1.0))
    ns = loc(g.geo("True Normal"))
    d = g.max(g.abs(g.dot(vs, ns)), 0.10)
    m = p + vs * (0.45 / d)
    u = g.abs(p.x + vs.x * (0.18 / d)) * (1 / HALF)
    heart = g.exp(u * u * -5.2)
    body = g.exp(u * u * u * u * -2.0)  # where the look is, half a metre inside
    wave = g.step(0.22, 0.78, g.noise(g.xyz(m.x * 0.10, m.z * 0.040 - t * 0.085, 3.0), 1.0, 2, 0.5), (0.86, 1.16))

    def threads(i: int) -> X:
        dep, fq, sh, am, sp, pc = LAYER[i]
        qs = p + vs * (dep / d)
        z = qs.z - t * sp
        # the threads lean a little to and fro
        x = qs.x + (g.noise(g.xyz(i * 7.7, z * 0.22, i * 2.0), 1.0, 1, 0.5) - 0.5) * (0.16 + 0.05 * i)
        n = g.noise(g.xyz(x * fq, z * 0.075, i * 13.1 + t * 0.035), 1.0, 2, 0.55)
        f = g.pow(1.0 - g.abs(n * 2.0 - 1.0), sh)
        run = g.step(0.34, 0.66, g.noise(g.xyz(x * fq * 0.35, z * pc, i * 3.3 + 9.0), 1.0, 2, 0.5), (0.10, 1.0))
        return f * run * am * g.step(0.55, 0.16, px * fq)

    tot = threads(0)
    for i in range(1, len(LAYER)):
        tot = tot + threads(i)
    ls = (BODY[0] + BODY[1] * heart + BODY[2] * body) * wave + tot * (THREAD[0] + THREAD[1] * heart)
    c = g.mix(
        a=g.mix(g.mix((*EDGE, 1), (*GOLD, 1), g.step(1.02, 0.74, u)), (*PLATIN, 1), g.step(TINT[0], TINT[1], u)),
        b=(*WHITE, 1),
        f=tot * TINT[2],
    )
    lv = level(g)
    see = g.max(g.max(g.path("Is Camera Ray"), g.path("Is Glossy Ray")), g.path("Is Transmission Ray"))
    return g.emission(g.mix((1.0, 0.80, 0.50, 1), c, see), lv * g.mix(1.75 * SPILL, ls, see)).s

def fill() -> None:
    """the stroke reaches the posts on both sides: with a gap of 17 cm there is a line of sky, whiter than the edge of
    the light"""
    for o in bpy.data.objects:
        if not isinstance(me := o.data, bpy.types.Mesh):
            continue
        if not (i_all := [i for i, m in enumerate(me.materials) if m and m.name.startswith("emp_cursor")]):
            continue
        n = len(me.polygons)
        mi = np.empty(n, np.int32)
        bl.read(me.polygons, "material_index", mi)
        vs = np.unique(
            np.concatenate(
                [np.asarray(me.polygons[int(k)].vertices) for k in np.flatnonzero(np.isin(mi, i_all))]
                or [np.zeros(0, np.int32)]
            )
        ).astype(np.int32)
        if len(vs) == 0 or len(vs) > 64:
            continue
        flat = np.empty(len(me.vertices) * 3, np.float32)
        bl.read(me.vertices, "co", flat)
        co = flat.reshape(-1, 3)
        x = co[vs, 0]
        if abs(np.abs(x).max() - 2.30) < 0.02:
            co[vs, 0] = x * (HALF / 2.30)
            bl.fill(me.vertices, "co", co.ravel())
            me.update()
            say("DOOR reaches the posts:", o.name, len(vs), "corners")

def shell(name: str, r: float, z0: float, z1: float, n: int = 64) -> bpy.types.Mesh:
    a = 2 * np.pi * np.arange(n) / n
    vs = [(r * math.cos(q), r * math.sin(q), z) for z in (z0, z1) for q in a]
    fs = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.update()
    return me

def air(
    root: bpy.types.Object | None = None,
    coll: bpy.types.Collection | None = None,
    r: float = 8.4,
    strength: float = 1.0,
) -> bpy.types.Object:
    """The light in the air round the stroke. The shell stands round it like a glass over a candle; where a look
    enters the shell the shader works out how near it will pass to the stroke (plan and height), and a feeler tells
    whether a stone
    or a post is in the way before it gets there: in front of those there is less lit air"""
    fill()
    me = shell("DOOR_AIR", r, 0.02, 126.0)
    o = place(
        name="DOOR_AIR",
        me=me,
        loc=(0, -empire_city.TER_R + empire_city.TER_W - 1.4, empire_city.TER_Z - empire_city.POD),
        parent=root,
        coll=coll,
    )
    m, g, done = shader("emp_door_air")
    p = g.tc("Object")
    w = g.scale(g.geo("Incoming"), -1.0)
    nv = g.node("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT")
    g.put(nv.inputs[0], w)
    v = X(g, nv.outputs[0])
    h = g.sqrt(g.max(v.x * v.x + v.y * v.y, 1e-5))
    hx, hy = v.x / h, v.y / h
    c1 = (HALF * -1.0 - p.x) * hy + p.y * hx
    c2 = (HALF - p.x) * hy + p.y * hx
    hit = (c1 * c2) < 0.0
    side = g.min(g.abs(c1), g.abs(c2)) * (1.0 - hit)  # seen from above: how far the look passes beside the stroke
    s = g.max((p.x * hx + p.y * hy) * -1.0, 0.0)
    t = s / h
    z = p.z + v.z * t
    low = g.max(0.96 - z, 0.0) + g.max(z - 122.0, 0.0)
    d = g.sqrt(side * side + low * low)
    ray = g.node("ShaderNodeRaycast")
    g.put(ray.inputs["Position"], g.geo("Position") + w * 0.02)
    g.put(ray.inputs["Direction"], w)
    put(ray.inputs["Length"], 2 * r)
    there = X(g, ray.outputs["Is Hit"])
    far = X(g, ray.outputs["Hit Distance"])
    clear = g.mix(1.0, g.exp(g.min(far - t + 0.8, 0.0) * (1 / 1.1)), there)
    e = (
        (g.exp(d * (-1 / 0.34)) * 0.42 + g.exp(d * (-1 / 1.6)) * 0.30)
        * g.step(r - 0.6, r * 0.38, side)
        * (1.0 - hit * (z > 0.96) * 0.72)
        * clear
        * (1.0 - g.geo("Backfacing"))
    )
    material_cycles(m).emission_sampling = "NONE"
    _ = done(
        g.addsh(
            a=g.transparent(),
            b=g.emission(
                col=g.mix((1.0, 0.78, 0.46, 1), (1.0, 0.58, 0.25, 1), g.step(0.0, 2.4, d)),
                strength=e * level(g) * strength * g.path("Is Camera Ray"),
            ),
        )
    )
    me.materials.append(m)
    for k in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_volume_scatter"):
        setattr(o, k, False)
    bl.layer(me, "_shell", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(me.vertices), np.float32))
    return o  # her drawing looks for shadows with rays of its own: light is not in the way of light
