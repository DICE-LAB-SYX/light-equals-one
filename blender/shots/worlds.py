from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Final, final

from blender.lib.opus_lib import FPS, obj
from blender.shots import flora
from blender.shots.flora import Haze, Keys
from blender.shots.ndsl import G, Num, X, attach, geonodes, lin, shader
from common import bl
from common.bl import driver, mesh, object_cycles, picked, put, scene, tree
from common.kinds import F64, Floats, Ints, Point
from common.paths import ROOT

import bpy
from mathutils import Vector
import numpy as np

# film frame, metres a frame, width in metres, brightness of a ring of light that runs through the field
type Pulse = tuple[float, float, float, float]
# x, y, film frame, metres a frame, width in metres, brightness, life in frames of a circle on the water
type Ring = tuple[float, float, float, float, float, float, float]
# film frame, place of the lens, focal length, direction it looks in
type Glimpse = tuple[int, Point, float, Point]
# amplitude, wavelength, direction of travel in degrees from +X; phase, or the place and frame of a crest, or None
type Comp = tuple[float, float, float, float | tuple[float, float, float] | None]
type Turn = Callable[[G, X], X]
type Level = float | Callable[[G], X]

GOLDEN: Final[float] = math.pi * (3 - math.sqrt(5))  # 137.50776 deg
R_: Final[str] = ROOT

# ---------------------------------------------------------------- shared
def pointcloud(
    name: str,
    ps: Floats,
    attrs: Mapping[str, Floats | Ints],
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """mesh of loose points with float / vector attributes (input for geometry nodes)"""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(ps))
    bl.fill(me.vertices, "co", np.asarray(ps, "f4").ravel())
    for k, v in attrs.items():
        q = np.asarray(v, "f4")
        if q.ndim == 1:
            bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", q)
        else:
            bl.fill(bl.layer(me, k, "FLOAT_VECTOR", "POINT").data, "vector", q.ravel())
    # the shadow rays of toon.py pass through: drops and dust never throw dark specks on her face
    bl.fill(bl.layer(me, "_shell", "FLOAT", "POINT").data, "value", 2 * np.ones(len(ps), "f4"))
    if mat:
        me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    return o

def no_blur(o: bpy.types.Object) -> bpy.types.Object:
    """half a million moving instances make motion blur slow; only the camera move is blurred on them"""
    object_cycles(o).use_motion_blur = False
    object_cycles(o).use_deform_motion = False
    return o

def hidden(name: str, objs: Sequence[bpy.types.Object]) -> bpy.types.Collection:
    """collection used only as an instance source"""
    c = bpy.data.collections.new(name)
    for o in objs:
        c.objects.link(o)
    return c

def tri_mesh(
    name: str,
    vs: Sequence[Point],
    fs: Sequence[Sequence[int]],
    uv: Sequence[tuple[float, float]] | None = None,
    attrs: Mapping[str, Sequence[float] | Floats] | None = None,
    mat: bpy.types.Material | None = None,
    smooth: bool = False,
) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(vs, float).tolist(), [], [tuple(map(int, f)) for f in fs])
    if uv is not None:
        ls = bl.uv(me, "UV")
        li = np.empty(len(me.loops), np.int32)
        bl.read(me.loops, "vertex_index", li)
        bl.fill(ls, "uv", np.asarray(uv, "f4")[li].ravel())
    for k, v in (attrs or {}).items():
        bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", np.asarray(v, "f4"))
    if mat:
        me.materials.append(mat)
    if smooth:
        bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    return me

# ---------------------------------------------------------------- 1. flowers
# the flower itself (24 petals, never 16; heart of tube flowers; living tissue; light from the heart) is made in
# flora.py
@final
@dataclass(slots=True, frozen=True)
class Mist:
    """what lies in the hollows: its colour, how high it stands, over which height it thins out, the distance after
    which it closes, how much of it there is"""

    color: Sequence[float]
    top: float | Callable[[G], X]
    height: float
    depth: float
    amount: float

def fogged(g: G, col: X, strength: Num, haze: Haze | None = None, low: Mist | None = None) -> X:
    """col*strength seen through the air"""
    if low:
        z0 = low.top(g) if callable(low.top) else low.top
        z = g.geo("Position").z
        n = g.noise(g.geo("Position") * (1, 1, 2.5), 0.012, detail=4)
        m = (
            g.exp(g.max(z - z0 + (n - 0.5) * low.height * 1.2, 0.0) * (-1.0 / low.height))
            * (1.0 - g.exp(-((g.cam("View Distance") / low.depth) ** 2.0)))
            * low.amount
        )
        col = g.mix(col, low.color, g.sat(m))
    if not haze:
        return g.emission(col, strength)
    ds = haze.depth_in(g)
    d = g.max(g.cam("View Distance") - haze.start, 0.0)
    f = 1.0 - g.exp(-((d / ds) ** haze.power))
    hs = haze.glow_in(g)
    return g.mixsh(f, g.emission(col, strength), g.emission(haze.color, hs))

def keyed(g: G, keys: Keys, label: str = "key") -> X:
    """Value node keyframed over film frames: [(frame,value),...]"""
    x = g.val(keys[0][1], label)
    for f, v in keys:
        put(x.s, v)
        _ = x.s.keyframe_insert("default_value", frame=f)
    return x

def sky(stops: Sequence[tuple[float, Sequence[float]]], strength: float = 1.0) -> G:
    """world background from a vertical gradient; stops: [(elevation in degrees, colour)]"""
    nt = tree(bl.world())
    nt.nodes.clear()
    g = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    d = g.norm(g.tc("Generated"))
    el = g.asin(g.clamp(d.z, -1, 1)) * (180 / math.pi)
    lo, hi = stops[0][0], stops[-1][0]
    col = g.ramp(g.line(lo, hi, el), [((e - lo) / (hi - lo), c) for e, c in stops])
    b = nt.nodes.new("ShaderNodeBackground")
    g.put(b.inputs[0], col)
    g.put(b.inputs[1], strength)
    _ = g.link(b.outputs[0], o.inputs[0])
    return g

def back_out_x(g: G, u: Num, s: float = 1.25) -> X:
    w = g.sat(u) - 1.0
    return 1.0 + w * w * w * (s + 1.0) + w * w * s

def vogel(n: Ints, c: float, phase: float = 0.0) -> F64:
    r = c * np.sqrt(n.astype(float))
    a = n * GOLDEN + phase
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], 1)

@final
@dataclass(slots=True, frozen=True)
class Field:
    """a field of flowers and what is known about every one of them: place, frame it opens on, how long that takes,
    turn, size, distance from the middle, how far it opens, how finely it is made"""

    objects: list[bpy.types.Object]
    mat: Sequence[bpy.types.Material]
    points: F64
    tb: F64
    dur: F64
    spin: F64
    size: F64
    pulses: Sequence[Pulse]
    r: F64
    op: F64
    lod: Ints

def flowers(
    births: Callable[[Ints], F64],
    nmax: int = 400000,
    c: float = 0.62,
    size: float = 0.60,
    center: Point = (0, 0, 0),
    phase: float = 0.0,
    stages: int = 24,
    lod: tuple[int, int] = (55, 2500),
    dur: tuple[int, int] = (17, 8),
    pulses: Sequence[Pulse] = (),
    mat: Sequence[bpy.types.Material] | None = None,
    haze: Haze | None = None,
    heave: Callable[[G, X, Callable[[str], X]], tuple[X, X, X, X]] | None = None,
    seed: int = 1,
    skip: Sequence[int] = (),
    name: str = "flowers",
    tilt: float = 7.0,
    hue: Callable[[Ints], F64] | None = None,
    near: Sequence[Glimpse] | None = None,
    first: int = 6,
    extra: Callable[[F64], dict[str, F64]] | None = None,
    grain: tuple[float, bpy.types.Material] | None = None,
    shrink: tuple[float, float, float] | None = None,
) -> Field:
    """births(n array)->film frame at which flower n opens. pulses: [(frame, speed m/frame, width m, gain)] rings of
    light that run through the field.
    near: list of (frame, camera position, lens, look direction): how large a flower ever gets in the picture decides
    how finely it is made (from 130 px macro with its own heart, from 26 px near, below far); without it lod=(n0,n1)
    counts from the middle.
    No two alike: size, turn, lean, how far it opens; four kinds (two in full bloom, one just opened, one fading,
    flora.VAR). The first `first` flowers are perfect: they are seen in close-up.
    heave(g,p,attrs)->(position, normal, crest 0..1, brightness) lets the field ride on another world (used for the
    cut into the sea); flowers on the crest turn pale and bright like foam.
    extra(p)->dict of more attributes per flower, for heave. grain=(size in pixels, material): flowers that never get
    larger than this are grains of light instead of flowers. shrink=(near, far, scale): the petals draw in with the
    distance until only the heart is left."""
    rng = np.random.default_rng(seed)
    n = np.arange(nmax)
    p = vogel(n, c, phase)
    tb = np.asarray(births(n), float)
    r = c * np.sqrt(n)
    mats = mat or flora.flower_mats(name + "_m", haze=haze)
    du = np.interp(np.log1p(n), [0, np.log1p(max(nmax, 2))], dur) * (1 + 0.12 * rng.standard_normal(nmax))
    sp = rng.uniform(0, 2 * math.pi, nmax)
    tx, ty = np.radians(tilt) * rng.standard_normal((2, nmax)).clip(-2, 2)
    sz = size * (1 + 0.09 * rng.standard_normal(nmax).clip(-2, 2))
    hu = hue(n) if hue else arm_hue(n)
    ok = ~np.isin(n, list(skip))
    objs: list[bpy.types.Object] = []
    g2 = np.random.default_rng(seed + 100)
    free = n >= first
    kind = np.where(free, g2.choice(4, nmax, p=[0.43, 0.40, 0.07, 0.10]), n % 2)
    sz = (
        sz
        * np.where(free, np.clip(1.02 + 0.12 * g2.standard_normal(nmax), 0.68, 1.32), 1.0)
        * np.where(kind == 2, 0.80, 1.0)
    )
    op = np.where(kind == 2, g2.uniform(0.42, 0.80, nmax), np.where(free, g2.uniform(0.86, 1.0, nmax), 1.0))
    wi = np.where(kind == 3, g2.uniform(0.4, 1.0, nmax), 0.0)
    tx, ty = tx * np.where(free, 1.5, 0.6), ty * np.where(free, 1.5, 0.6)
    lu = np.where(free, np.exp(0.20 * g2.standard_normal(nmax).clip(-2.2, 2.6)), 1.0)
    if near:
        px = np.zeros(nmax)
        for f, p_, ln, d_ in near:
            v = p + np.array(center) - np.array(p_)
            dn = np.array(d_) / np.linalg.norm(d_)
            z = v @ dn
            q = size * 2.0 / np.maximum(np.linalg.norm(v, axis=1), 0.1) * ln / 36 * 1920
            side = np.linalg.norm(v - z[:, None] * dn, axis=1) / np.maximum(z, 1e-3) * ln / 36 * 1920
            px = np.maximum(px, np.where((z > 0.05) & (side < 1080 + q) & (f > tb + 1.5), q, 0))
        l_of = np.where(px >= 130, 0, np.where(px >= 26, 1, np.where(px >= grain[0], 2, 3) if grain else 2))
    else:
        l_of = np.where(n < lod[0], 0, np.where(n < lod[1], 1, 2))
    more = extra(p) if extra else {}
    for l_ in range(4):
        q = n[(l_of == l_) & ok]
        if not len(q):
            continue
        k = stages if l_ < 2 else max(8, stages // 2)
        ms = [mats[0]] if l_ == 0 else [mats[2]]
        col: bpy.types.Collection | None = None
        if l_ < 3:
            drawings: list[bpy.types.Object] = []
            for v in range(4):
                for i in range(k):
                    nm = f"{name}{l_}_{v:d}{i:02d}"
                    drawings.append(bpy.data.objects.new(nm, flora.flower_mesh(nm, i, k, v, ms, l_)))
            col = hidden(f"{name}_st{l_}", drawings)
        o = pointcloud(
            name=f"{name}_L{l_}",
            ps=p[q],
            attrs={
                "tb": tb[q],
                "dur": du[q],
                "spin": sp[q],
                "tx": tx[q],
                "ty": ty[q],
                "sz": sz[q],
                "hu": hu[q],
                "rr": r[q],
                "kd": kind[q],
                "op": op[q],
                "wi": wi[q],
                "lu": lu[q],
                **{a: v[q] for a, v in more.items()},
            },
        )
        o.location = center
        _t, g, geo, fin = geonodes(f"{name}_gn{l_}")
        fr = g.frame()

        def at(s: str) -> X:
            return g.named(s)

        age = (fr - at("tb")) / at("dur")
        geo = g.delete(geo, g.m("LESS_THAN", age, 0.0))
        st = back_out_x(g, g.sat((age - 0.24) / 0.76)) * at("op")
        gr = g.step(-0.08, 0.42, age)  # first a closed bud, then it bursts open
        glow = (1.0 + 2.6 * g.exp(g.max(age, 0.0) * -2.6)) * at("lu")
        for tk, sp_, wd, ga in pulses:
            x = (at("rr") - (fr - tk) * sp_) / wd
            glow = glow + g.exp(-(x * x)) * ga * g.exp(g.max(fr - tk, 0.0) * -0.07) * (fr > tk)
        pos = g.pos()
        nrm = None
        hu_ = at("hu")
        if heave:
            pos, nrm, crest, bright = heave(g, pos, at)
            glow = glow + crest * 2.6
            hu_ = g.mix(hu_, 1.6, crest)
            glow = glow * bright
        geo = g.store(geo, "glow", glow)
        geo = g.store(geo, "hue", hu_)
        geo = g.store(geo, "age", age)
        geo = g.store(geo, "wilt", at("wi"))
        geo = g.store(geo, "open", st)
        pos = pos + g.xyz(0, 0, (gr - 1.0) * 0.09 + 0.018 * g.sin(fr * 0.11 + at("spin") * 3.0))
        geo = g.setpos(geo, pos)
        dots: X | None = None
        if grain and l_:  # the grain of light in the heart takes over from the petals between 16 and 42 m
            d = g.dist(g.pos(), camera_pos(g))
            gq = g.store(
                geo=geo,
                name="rad",
                v=(d * 0.00025 + 0.074)
                * g.pow(g.clamp(at("lu") * (at("lum") if "lum" in more else 1.0), 0.12, 3.0), 0.32)
                * g.sat(gr)
                * g.step(16.0, 42.0, d),
            )
            mp = g.node("GeometryNodeMeshToPoints")
            _ = g.link(gq.s, mp.inputs[0])
            g.put(mp.inputs["Radius"], g.named("rad"))
            dots = g.setmat(X(g, mp.outputs[0]), grain[1])
            if l_ == 3:
                _ = attach(o, fin(dots))
                _ = no_blur(o)
                objs.append(o)
                continue
        if col is None:
            raise ValueError("grains of light need a material")
        rot = g.call("FunctionNodeEulerToRotation", {0: g.xyz(at("tx"), at("ty"), at("spin"))})
        if nrm is not None:
            al = g.node("FunctionNodeAlignRotationToVector", axis="Z")
            g.put(al.inputs["Vector"], nrm)
            _ = g.link(rot.s, al.inputs["Rotation"])
            rot = X(g, al.outputs[0])

        def plant(src: bpy.types.Collection, scale: X, index: X | None = None) -> X:
            ip = g.node("GeometryNodeInstanceOnPoints")
            ci = g.node("GeometryNodeCollectionInfo")
            put(ci.inputs[0], src)
            put(ci.inputs["Separate Children"], True)
            put(ci.inputs["Reset Children"], True)
            _ = g.link(geo.s, ip.inputs["Points"])
            _ = g.link(ci.outputs[0], ip.inputs["Instance"])
            put(ip.inputs["Pick Instance"], True)
            g.put(ip.inputs["Instance Index"], index if index is not None else 0)
            g.put(ip.inputs["Scale"], scale)
            _ = g.link(rot.s, ip.inputs["Rotation"])
            return X(g, ip.outputs[0])

        s_ = g.max(gr, 0.05) * at("sz")
        if shrink:
            s_ = s_ * g.mix(1.0, shrink[2], g.step(shrink[0], shrink[1], g.dist(g.pos(), camera_pos(g))))
        out = plant(col, s_, g.floor(g.clamp(st / 1.12, 0, 1) * (k - 1.0) + 0.5) + at("kd") * float(k))
        if l_ == 0:
            heart = bpy.data.objects.new(f"{name}_heart0", flora.heart_mesh(f"{name}_heart0", [mats[1]]))
            src = hidden(f"{name}_heart", [heart])
            out = g.join(out, plant(src, s_ * g.mix(0.66, 1.0, g.sat(st * 1.4))))
        if dots is not None:
            out = g.join(out, dots)
        _ = attach(o, fin(out))
        _ = no_blur(o)
        objs.append(o)
    return Field(objects=objs, mat=mats, points=p, tb=tb, dur=du, spin=sp, size=sz, pulses=pulses, r=r, op=op, lod=l_of)

def heart_lamps(
    fs: Field,
    which: range,
    frames: range,
    power: float = 1.0,
    center: Point = (0, 0, 0),
    fade: Callable[[int], float] | None = None,
    color: Point = (1.0, 0.80, 0.38),
) -> list[bpy.types.Object]:
    """a real lamp in the heart of the flowers seen from close by: it shines through the petals and throws their
    shadows on each other. Follows the growth and the pulses of flowers(); fade(frame) -> 0..1"""
    out: list[bpy.types.Object] = []

    def sm(a: float, b: float, x: float) -> float:
        q = min(1.0, max(0.0, (x - a) / (b - a)))
        return q * q * (3 - 2 * q)

    for k in which:
        ls = bl.exact(bpy.data.lights.new(f"heart{k}", "POINT"), bpy.types.PointLight)
        ls.color = color
        o = bpy.data.objects.new(f"heart{k}", ls)
        scene().collection.objects.link(o)
        sz = float(fs.size[k])
        for f in frames:
            age = (f - fs.tb[k]) / fs.dur[k]
            w = min(1.0, max(0.0, (age - 0.24) / 0.76)) - 1.0
            st = (1 + w * w * w * 2.25 + w * w * 1.25) * float(fs.op[k])
            gr = sm(-0.08, 0.42, age)
            gl = (
                1
                + 2.6 * math.exp(-2.6 * max(age, 0))
                + sum(
                    math.exp(-(((fs.r[k] - (f - t) * s) / w_) ** 2)) * ga * math.exp(-0.07 * max(f - t, 0))
                    for t, s, w_, ga in fs.pulses
                    if f > t
                )
            )
            p = fs.points[k] + np.array(center)
            ss = max(gr, 0.05) * sz
            z = (gr - 1) * 0.09 + 0.018 * math.sin(f * 0.11 + fs.spin[k] * 3)
            o.location = (p[0], p[1], p[2] + max(z + ss * (0.070 + 0.100 * min(1, max(0, st))), 0.022 * ss + 0.002))
            ls.shadow_soft_size = 0.030 * ss
            ls.energy = (
                0.0
                if age < 0
                else power
                * gl
                * ss
                * ss
                * (1.7 + 4.8 * min(1, max(0, st)))
                * (1 + 1.1 * sm(0, 0.35, st) * (1 - sm(0.75, 1.08, st)))
                * (fade(f) if fade else 1.0)
            )
            _ = o.keyframe_insert("location", frame=f)
            _ = ls.keyframe_insert("energy", frame=f)
            _ = ls.keyframe_insert("shadow_soft_size", frame=f)
        out.append(o)
    return out

FIB: Final[tuple[int, ...]] = (1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584)

def arm_hue(n: Ints, lo: float = 0.0, hi: float = 1.0) -> F64:
    """0..1 tint that follows the parastichies nature shows at that radius: 13 arms, then 21, 34, 55, ... (visible
    family m changes near n = m^2/5.6)"""
    ns = np.asarray(n, float)
    out = np.zeros(len(ns))
    ws = np.zeros(len(ns))
    x = np.log(np.maximum(ns, 1) * 5.62) / 2
    for j in range(5, 17):
        m, m2 = FIB[j], FIB[j - 2]
        w = np.clip(1 - np.abs(x - np.log(m)) / math.log(1.618), 0, 1)
        w = w * w * (3 - 2 * w)
        rank = (ns * m2) % m
        out += w * (0.5 + 0.5 * np.cos(2 * np.pi * rank / m * max(1, round(m / 2.62))))
        ws += w
    return lo + (hi - lo) * out / np.maximum(ws, 1e-6)

def water(
    rings: Sequence[Ring] = (),
    size: float = 4000,
    haze: Haze | None = None,
    color: Sequence[float] = (0.0015, 0.0012, 0.0014, 1),
    rough: float = 0.035,
    ripple: float = 0.05,
    scale: float = 0.6,
    ringcol: str = "#FFD9A0",
    name: str = "water",
    z: float = 0.0,
    speed: float = 0.02,
) -> bpy.types.Object:
    """black mirror sea. rings: circles of light with a real ripple under them"""
    _ = bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    w = picked()
    w.name = name
    _m, g, done = shader(name)
    p = g.geo("Position")
    fr = g.frame()
    h: Num = 0.0
    em: Num = 0.0
    for x, y, t0, sp, wd, br, life in rings:
        d = g.len(p * (1.0, 1.0, 0.0) - (x, y, 0.0))
        a = g.max(fr - t0, 0.0)
        front = a * sp
        k = (d - front) / wd
        fade = g.exp(a * (-3.0 / life)) * (fr > t0 - 0.5)
        core = g.exp(-(k * k))
        trail = g.exp(g.min(k, 0.0) * 0.35) * (k < 0.0) * (0.5 + 0.5 * g.cos(k * 5.0))
        em = em + (core + trail * 0.22) * fade * br
        h = h + (core * 1.0 + trail * g.cos(k * 5.0) * 0.5) * fade
    no = g.noise(p * (0.8, 1.0, 1.0), scale, detail=5, rough=0.55, w=fr * speed)
    bu = g.node("ShaderNodeBump")
    put(bu.inputs["Strength"], 1.0)
    put(bu.inputs["Distance"], 1.0)
    g.put(bu.inputs["Height"], no * ripple + (h * 0.02 if rings else 0.0))
    gl = g.call(
        t="ShaderNodeBsdfGlossy",
        ins={"Color": (0.92, 0.90, 0.90, 1), "Roughness": rough, "Normal": X(g, bu.outputs[0])},
    )
    base = g.emission(color, 1.0)
    fres = g.node("ShaderNodeFresnel")
    put(fres.inputs[0], 1.33)
    _ = g.link(bu.outputs[0], fres.inputs["Normal"])
    f = g.sat(X(g, fres.outputs[0]) * 1.15 + 0.03)
    sh = g.mixsh(f, base, gl)
    if rings:
        sh = g.addsh(sh, g.emission(lin(ringcol), em))
    if haze:
        ds = haze.depth_in(g)
        ff = 1.0 - g.exp(-((g.max(g.cam("View Distance") - haze.start, 0.0) / ds) ** haze.power))
        sh = g.mixsh(ff, sh, g.emission(haze.color, 1.0))
    _ = mesh(w).materials.append(done(sh))
    return w

def pollen_burst(
    c: Point,
    f0: float,
    n: int = 7000,
    seed: int = 31,
    speed: float = 2.6,
    size: float = 0.0035,
    level: float = 1.0,
) -> bpy.types.Object:
    """an opening flower throws its pollen (gamma speeds, air drag, slow sinking): powder, crumbs, spined grains, torn
    petals and tube flowers"""
    g_ = np.random.default_rng(seed)
    th = g_.uniform(0, 2 * math.pi, n)
    el = np.arcsin(g_.uniform(0.10, 1.0, n))
    v = speed * g_.gamma(2.2, 0.36, n)
    vs = np.stack([np.cos(th) * np.cos(el), np.sin(th) * np.cos(el), np.sin(el)], 1) * v[:, None]
    r = g_.random(n)
    kd = np.select(
        [r < 0.90, r < 0.978, r < 0.987, r < 0.994],
        [g_.integers(0, 2, n), g_.integers(2, 4, n), 4 + g_.integers(0, 2, n), np.full(n, 6)],
        2,
    )
    sz = np.select(
        [r < 0.90, r < 0.978, r < 0.987, r < 0.994],
        [
            size * 0.24 * np.exp(g_.normal(0, 0.60, n)),
            size * 0.62 * np.exp(g_.normal(0, 0.35, n)),
            g_.uniform(0.018, 0.044, n),
            g_.uniform(0.006, 0.0095, n),
        ],
        size,
    )
    vs = vs * np.where((r > 0.978), 0.70, 1.0)[:, None]
    fine = np.where(r < 0.90, g_.random(n) ** 2.2, 0.0)
    o = pointcloud(
        name="pollen_burst",
        ps=np.zeros((n, 3)),
        attrs={
            "v": vs,
            "tb": f0 + g_.uniform(0, 3.5, n),
            "sz": sz,
            "kd": kd.astype(float),
            "r1": g_.random(n),
            "r2": g_.random(n),
            "r3": g_.random(n),
            "rnd": g_.random(n),
            "fine": fine,
        },
    )
    o.location = c
    mat = flora.pollen_mat(level=level)
    src = hidden("pollen_src", [bpy.data.objects.new(f"pg{i}", me) for i, me in enumerate(flora.grains(mat))])
    _t, g, geo, fin = geonodes("pollen_burst_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", (fr > at("tb")))
    k = (1.0 - g.exp(a * -5.0)) / 5.0
    geo = g.store(geo, "heat", g.exp(a * -3.2))
    geo = g.setpos(geo, at("v", "FLOAT_VECTOR") * k * 1.6 + g.xyz(0, 0, a * a * -0.55))
    geo = g.delete(geo, g.named("on") < 0.5)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    bl.put(ci.inputs[0], src)
    bl.put(ci.inputs["Separate Children"], True)
    bl.put(ci.inputs["Reset Children"], True)
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    bl.put(ip.inputs["Pick Instance"], True)
    g.put(ip.inputs["Instance Index"], at("kd"))
    g.put(ip.inputs["Scale"], at("sz") * g.step(0.0, 0.05, a))
    g.put(
        sock=ip.inputs["Rotation"],
        v=g.call(
            t="FunctionNodeEulerToRotation",
            ins={
                0: g.xyz(
                    x=at("r1") * 6.3 + a * 4.0 * at("r2"),
                    y=at("r2") * 6.3 + a * 5.0 * at("r3"),
                    z=at("r3") * 6.3 + a * 3.0,
                )
            },
        ),
    )
    _ = attach(o, fin(X(g, ip.outputs[0])))
    return no_blur(o)

# ---------------------------------------------------------------- 2. waves
G9: Final[float] = 9.81

@final
@dataclass(slots=True)
class Swell:
    """how far a sum of waves moves a point, and the slopes of that"""

    dx: Num = 0.0
    dy: Num = 0.0
    z: Num = 0.0
    jxx: Num = 1.0
    jyy: Num = 1.0
    jxy: Num = 0.0
    zx: Num = 0.0
    zy: Num = 0.0

    def fold(self) -> Num:
        """the jacobian: below zero the surface turns over"""
        return self.jxx * self.jyy - self.jxy * self.jxy

@final
class Sea:
    """Sum of Gerstner (trochoidal) waves. comps: [(A m, wavelength m, travel direction in degrees from +X, phase rad
    or None)].
    phase None = the crest of that component passes through `focus` (x0,y0) exactly at film frame `ff`: dispersive
    focusing, which is how real giant waves appear.
    phase (x,y,frame) = its crest passes that point at that frame.
    phi_i = k_i (d_i . x0) - w_i t + p_i ; w_i = sqrt(g k_i) ; x = x0 - sum A_i d_i sin phi_i ; z = sum A_i cos phi_i"""

    def __init__(
        self,
        comps: Sequence[Comp],
        focus: tuple[float, float] = (0, 0),
        ff: float = 1000.0,
        g: float = G9,
        slow: float = 1.0,
    ) -> None:
        self.g: float = g
        self.ff: float = ff
        self.focus: tuple[float, float] = focus
        self.heights: F64 = np.array([c[0] for c in comps], float)
        self.lam: F64 = np.array([c[1] for c in comps], float)
        self.dir: F64 = np.radians([c[2] for c in comps])
        self.k: F64 = 2 * np.pi / self.lam
        self.w: F64 = np.sqrt(g * self.k) * slow
        self.d: F64 = np.stack([np.cos(self.dir), np.sin(self.dir)], 1)
        self.comps: Sequence[Comp] = comps

        def ph(i: int, c: Comp) -> float:
            if c[3] is None:
                return -(self.k[i] * (self.d[i] @ np.array(focus, float)))
            if isinstance(c[3], (int, float)):
                return c[3]
            return -(self.k[i] * (self.d[i] @ np.array(c[3][:2], float))) + self.w[i] * (c[3][2] - ff) / FPS

        self.p: F64 = np.array([ph(i, c) for i, c in enumerate(comps)], float)

    def phi(self, x: F64, y: F64, f: float | F64) -> F64:
        t = (np.asarray(f, float) - self.ff) / FPS
        return (
            np.asarray(x)[..., None] * self.d[:, 0] * self.k
            + np.asarray(y)[..., None] * self.d[:, 1] * self.k
            - self.w * t[..., None]
            + self.p
            if np.ndim(t)
            else np.asarray(x, float)[..., None] * self.d[:, 0] * self.k
            + np.asarray(y, float)[..., None] * self.d[:, 1] * self.k
            - self.w * t
            + self.p
        )

    def at(self, x: F64, y: F64, f: float | F64, env: float | F64 = 1.0) -> tuple[F64, F64, F64]:
        """displaced position, normal, jacobian of the material point (x,y)"""
        q = self.phi(x, y, f)
        s, c = np.sin(q), np.cos(q)
        a = self.heights * (np.asarray(env)[..., None] if np.ndim(env) else env)
        dx = -(a * self.d[:, 0] * s).sum(-1)
        dy = -(a * self.d[:, 1] * s).sum(-1)
        z = (a * c).sum(-1)
        k_a = self.k * a
        jxx = 1 - (k_a * self.d[:, 0] ** 2 * c).sum(-1)
        jyy = 1 - (k_a * self.d[:, 1] ** 2 * c).sum(-1)
        jxy = -(k_a * self.d[:, 0] * self.d[:, 1] * c).sum(-1)
        zx = -(k_a * self.d[:, 0] * s).sum(-1)
        zy = -(k_a * self.d[:, 1] * s).sum(-1)
        tx = np.stack([jxx, jxy, zx], -1)
        ty = np.stack([jxy, jyy, zy], -1)
        n = np.cross(tx, ty)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        return np.stack([np.asarray(x) + dx, np.asarray(y) + dy, z], -1), n, jxx * jyy - jxy**2

    def param(self, xs: F64, ys: F64, f: float, env: float = 1.0, it: int = 40) -> tuple[F64, F64]:
        """which material point is above the map position (xs,ys) at frame f (damped fixed point iteration)"""
        x, y = np.array(xs, float), np.array(ys, float)
        for _ in range(it):
            p, _n, _j = self.at(x, y, f, env)
            x = x + (xs - p[..., 0]) * 0.55
            y = y + (ys - p[..., 1]) * 0.55
        return x, y

    def height(self, xs: float | F64, ys: float | F64, f: float, env: float = 1.0) -> F64:
        x, y = self.param(np.atleast_1d(xs), np.atleast_1d(ys), f, env)
        return self.at(x, y, f, env)[0][..., 2]

    def nodes(
        self, g: G, x0: X, y0: X, fr: X, env: Num = 1.0, sel: Sequence[int] | None = None, deriv: bool = True
    ) -> Swell:
        """the same sum as geometry nodes"""
        t = (fr - self.ff) / FPS
        r = Swell()
        for i in range(len(self.heights)) if sel is None else sel:
            a, k, w, dx, dy, p = (
                float(self.heights[i]),
                float(self.k[i]),
                float(self.w[i]),
                float(self.d[i, 0]),
                float(self.d[i, 1]),
                float(self.p[i]),
            )
            q = x0 * (k * dx) + y0 * (k * dy) - t * w + p
            s, c = g.sin(q), g.cos(q)
            r.dx = r.dx - s * (a * dx)
            r.dy = r.dy - s * (a * dy)
            r.z = r.z + c * a
            if deriv:
                r.jxx = r.jxx - c * (k * a * dx * dx)
                r.jyy = r.jyy - c * (k * a * dy * dy)
                r.jxy = r.jxy - c * (k * a * dx * dy)
                r.zx = r.zx - s * (k * a * dx)
                r.zy = r.zy - s * (k * a * dy)
        if isinstance(env, X) or env != 1.0:
            r.dx = r.dx * env
            r.dy = r.dy * env
            r.z = r.z * env
            r.jxy = r.jxy * env
            r.zx = r.zx * env
            r.zy = r.zy * env
            r.jxx = (r.jxx - 1.0) * env + 1.0
            r.jyy = (r.jyy - 1.0) * env + 1.0
        return r

    def table(self) -> str:
        return "\n".join(
            f"| {i + 1} | {a:.2f} | {lam:.1f} | {math.degrees(d):.1f} | {w:.3f} |"
            + f" {2 * math.pi / w:.2f} | {w / k:.1f} | {k * a:.3f} |"
            for i, (a, lam, d, w, k) in enumerate(zip(self.heights, self.lam, self.dir, self.w, self.k))
        )

def fan_grid(
    cx: float, cy: float, yaw: float, half: float, r0: float, r1: float, nr: int, na: int
) -> tuple[F64, int, int]:
    """grid that is fine near (cx,cy) and coarse far away: log spacing in radius, fan of +-half degrees round yaw.
    Returns xy, faces"""
    r: F64 = r0 * (r1 / r0) ** (np.arange(nr) / (nr - 1))
    a: F64 = np.radians(yaw) + np.radians(half) * np.linspace(-1, 1, na)
    rs, a_all = np.meshgrid(r, a, indexing="ij")
    return np.stack([cx + rs * np.cos(a_all), cy + rs * np.sin(a_all)], -1).reshape(-1, 2), nr, na

def grid_mesh(name: str, xy: F64, nr: int, na: int, mat: bpy.types.Material | None = None) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    n = len(xy)
    me.vertices.add(n)
    co = np.zeros((n, 3), "f4")
    co[:, :2] = xy
    bl.fill(me.vertices, "co", co.ravel())
    i = np.arange((nr - 1) * na).reshape(nr - 1, na)[:, :-1].ravel()
    fs = np.stack([i, i + na, i + na + 1, i + 1], 1)
    m = len(fs)
    me.loops.add(m * 4)
    bl.fill(me.loops, "vertex_index", fs.ravel().astype(np.int32))
    me.polygons.add(m)
    bl.fill(me.polygons, "loop_start", np.arange(0, m * 4, 4, dtype=np.int32))
    bl.fill(me.polygons, "use_smooth", np.ones(m, bool))
    me.update(calc_edges=True)
    if mat:
        me.materials.append(mat)
    return me

def crest_band(
    sea: Sea,
    f0: float,
    f1: float,
    half_len: float,
    n: int,
    rng: np.random.Generator,
    main: int = 0,
    pad: tuple[float, float] = (60, 25),
) -> tuple[F64, F64]:
    """random material points in the strip that the focused crest sweeps between two frames"""
    d = sea.d[main]
    c = np.array([-d[1], d[0]])
    fs = np.array(sea.focus, float)
    sp = float((sea.w / sea.k * sea.heights).sum() / sea.heights.sum())
    a0 = (f0 - sea.ff) / FPS * sp - pad[0]
    a1 = (f1 - sea.ff) / FPS * sp + pad[1]
    u = rng.uniform(a0, a1, n)
    w = rng.uniform(-half_len, half_len, n)
    return fs[0] + d[0] * u + c[0] * w, fs[1] + d[1] * u + c[1] * w

# ---------------------------------------------------------------- 3. ink mountains
PAPER_COL: Final[tuple[float, float, float, float]] = (0.8800, 0.8150, 0.7060, 1)  # linear; ivory xuan paper
INK_COL: Final[tuple[float, float, float, float]] = (0.0052, 0.0040, 0.0036, 1)  # and black ink
INK: Final[str] = R_ + "/blender/shots/_ink"

@final
@dataclass(slots=True, frozen=True)
class Range:
    """a painted range: distance behind the drawn line, width in m, offset of its middle and of its foot, frames it
    takes to rise, frames until the wash has spread. The heights come from the painted files (inkpaint.SCROLL)"""

    y: float
    w: float
    rise: int
    x: float = 0
    z: float = 0
    wet: float = 26.0

RANGES: Final[dict[str, Range]] = {
    "far2": Range(y=460, w=882, rise=20),
    "far1": Range(y=330, w=648, rise=18),
    "left": Range(y=220, w=450, rise=17),
    "main": Range(y=140, w=306, rise=16),
    "near": Range(y=52, w=148, z=-0.25, rise=13),
}

def paper(g: G, vec: X | None = None, k: float = 1.0) -> X:
    """ivory paper with a soft fibre grain that stays with the picture"""
    v = vec if vec is not None else g.call("ShaderNodeTexCoord", out="Window") * (2.388, 1.0, 1.0)
    f = g.noise(v * (1.0, 3.0, 1.0), 210, detail=4, rough=0.65)
    m = g.noise(v, 5.0, detail=5, rough=0.6)
    fib = g.step(
        a=0.030,
        b=0.0,
        x=g.abs(
            g.noise(v * (1.0, 0.35, 1.0) + (g.noise(v, 9.0, detail=2, out=1) - (0.5, 0.5, 0.5)) * 0.12, 60, detail=2)
            - 0.5
        ),
    )
    q = 1.0 + ((f - 0.5) * 0.070 + (m - 0.5) * 0.045 - fib * 0.020) * k
    return g.scale(g.mix(PAPER_COL, PAPER_COL, 0.0), q)

def ink_on(g: G, d: X, vec: X | None = None, k: float = 1.0) -> X:
    """colour of ink density d on that paper: thin ink is a warm grey, thick ink black, the grain shows through"""
    p = paper(g, vec, k)
    t = g.exp(d * d * -2.6 - d * 1.05)
    t = g.mix(t, 0.0, g.step(0.93, 1.0, d))
    return g.mix(INK_COL, p, g.sat(t))

def range_mat(name: str, t0: float, rise: int, wet: float, tone: float = 1.0) -> bpy.types.Material:
    _m, g, done = shader("ink_" + name)
    uv = g.tc("UV")
    a = g.sep(
        g.call(
            t="ShaderNodeVectorMath",
            ins={0: g.image(f"{INK}/{name}_a.png", uv, interp="Cubic"), 1: (0, 0, 0)},
            operation="ADD",
        )
    )
    t = g.sep(g.call("ShaderNodeVectorMath", {0: g.image(f"{INK}/{name}_t.png", uv), 1: (0, 0, 0)}, operation="ADD"))
    line, wash, mask = a
    tl, tw, _mist = t
    fr = g.frame()
    u = (fr - t0) / rise
    lr = g.step(0.0, 0.16, u * 1.25 - tl * 0.55)
    wr = g.step(0.0, 0.34, (fr - t0 - 2.0) / wet * 1.7 - tw * 1.05)
    fresh = 1.0 + 0.45 * g.exp(g.max(fr - t0, 0.0) * (-1.0 / 14.0))
    d = 1.0 - (1.0 - g.sat(line * lr)) * (1.0 - g.sat(wash * wr * fresh))
    d = g.sat(d * tone)
    vis = mask * (fr > t0 - 0.5)
    return done(g.mixsh(g.step(0.35, 0.65, vis), g.transparent(), g.emission(ink_on(g, d), 1.0)))

def _png_size(p: str) -> tuple[int, int]:
    with open(p, "rb") as f:
        h = f.read(26)
        return int.from_bytes(h[16:20], "big"), int.from_bytes(h[20:24], "big")

def ink_mountains(
    t0: Mapping[str, int],
    origin: Point = (0, 0, 0),
    names: Sequence[str] = ("far2", "far1", "left", "main", "near"),
    yaw: float = 0.0,
    scale: float = 1.0,
    ranges: Mapping[str, Range] = RANGES,
    overshoot: float = 1.1,
) -> dict[str, bpy.types.Object]:
    """Ranges painted by inkpaint.py from ridged multifractal terrain, standing one behind the other. t0={name: frame
    at which it shoots up out of the line} (missing = already there).
    origin: point of the drawn line under the middle of the picture; all feet lie on the horizon of a camera that is
    as high as origin.z. Returns {name: object}."""
    out: dict[str, bpy.types.Object] = {}
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    for n in names:
        q = ranges[n]
        ws, hs = _png_size(f"{INK}/{n}_a.png")
        w = q.w * scale
        h = w * hs / ws
        me = tri_mesh(
            name="ink_" + n,
            vs=[(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)],
            fs=[(0, 1, 2, 3)],
            uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
            mat=range_mat(n, t0.get(n, -1e4), q.rise, q.wet),
        )
        o = obj("ink_" + n, me)
        x, y = q.x * scale, q.y * scale
        o.location = (origin[0] + x * cy - y * sy, origin[1] + x * sy + y * cy, origin[2] + q.z * scale)
        o.rotation_euler = (0, 0, math.radians(yaw))
        out[n] = o
        if n in t0:
            f0, r = t0[n], q.rise
            for k in range(-1, r + 9):
                u = max(0, min(1, k / r))
                s_ = (
                    0.003
                    if k < 0
                    else 1
                    - (1 - u) ** 3 * (1 + 0 * u)
                    + overshoot
                    * 0.07
                    * math.sin(math.pi * min(1, max(0, (k / r - 0.45) / 0.9)))
                    * (1 if k / r > 0.45 else 0)
                )
                o.scale = (1, 1, max(0.003, s_))
                _ = o.keyframe_insert("scale", frame=f0 + k)
            o.scale = (1, 1, 1)
            _ = o.keyframe_insert("scale", frame=f0 + int(r * 1.35) + 2)
    return out

def paper_world() -> G:
    """everything that is not painted is paper"""
    nt = tree(bl.world())
    nt.nodes.clear()
    g = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    b = nt.nodes.new("ShaderNodeBackground")
    g.put(b.inputs[0], paper(g))
    _ = g.link(b.outputs[0], o.inputs[0])
    return g

def seal(
    loc: Point, size: float, t0: int, col: str = "#C4321A", name: str = "seal", turn: float = -2.0
) -> bpy.types.Object:
    """A square vermilion name seal, cut with the character 作 (white on red), a little worn: picture from inkpaint.py
    --seal. size = side in metres. Stamped at t0."""
    m, g, done = shader(name)
    uv = g.tc("UV")
    a = g.image(f"{INK}/seal.png", uv, out="Color", interp="Cubic")
    a = g.sep(g.call("ShaderNodeVectorMath", {0: a}, operation="ADD"))
    fr = g.frame()
    q = uv * (1.0, 1.0, 1.0)
    n = g.noise(q, 3.1, detail=4)
    col_ = g.mix(paper(g), g.mix(lin(col), lin("#9E2410"), g.step(0.42, 0.72, n)), g.sat(a[1] * 0.97))
    _ = done(g.mixsh(a[0] * (fr > t0 - 0.5), g.transparent(), g.emission(col_, 1.0)))
    h = size * 0.56
    me = tri_mesh(
        name=name,
        vs=[(-h, 0, -h), (h, 0, -h), (h, 0, h), (-h, 0, h)],
        fs=[(0, 1, 2, 3)],
        uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
        mat=m,
    )
    o = obj(name, me)
    o.location = loc
    o.rotation_euler = (0, math.radians(turn), 0)
    for f, k in ((t0 - 1, 1.35), (t0, 1.10), (t0 + 1, 0.965), (t0 + 3, 1.012), (t0 + 6, 1.0)):
        o.scale = (k, 1, k)
        _ = o.keyframe_insert("scale", frame=f)
    return o

# ---------------------------------------------------------------- 4. galaxy
def spiral_theta(r: F64, a: float, b: float) -> F64:
    return np.log(np.maximum(r, 1e-3) / a) / b

def camera_pos(g: G) -> X:
    """location of the active camera inside a geometry tree (object space of the modifier)"""
    c = g.node("GeometryNodeInputActiveCamera")
    oi = g.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    _ = g.link(c.outputs[0], oi.inputs[0])
    return X(g, oi.outputs["Location"])

def star_mat(name: str = "stars", level: Level = 1.0) -> bpy.types.Material:
    _m, g, done = shader(name)
    return done(fogged(g, g.attr("col", out="Color"), g.attr("lum") * (level(g) if callable(level) else level)))

@final
@dataclass(slots=True, frozen=True)
class Dust:
    """the gold of a galaxy, from its core outwards"""

    core: str
    inner: str
    arm: str
    outer: str
    young: str
    ember: str

GOLD_STARS: Final[Dust] = Dust(
    core="#FFF0CF", inner="#FFCB72", arm="#F59E33", outer="#B44E16", young="#FFF6E6", ember="#E4501E"
)

@final
@dataclass(slots=True, frozen=True)
class Disc:
    stars: bpy.types.Object
    gas: list[bpy.types.Object] = field(default_factory=list)

def galaxy(
    n: int = 1500000,
    radius: float = 700.0,
    center: Point = (0, 900, 260),
    tilt: Point = (62, 0, 0),
    arms: int = 2,
    a: float = 70.0,
    pitch: float = 16.5,
    spin: Turn | None = None,
    shear: float = 0.10,
    level: Level = 1.0,
    px: float = 0.62,
    seed: int = 7,
    gas: bool = True,
    gas_level: Level = 1.0,
    thick: float = 0.014,
    name: str = "galaxy",
    wd: int = 2560,
    spread: float = 1.0,
    gas_core: float = 1.0,
    slices: int = 3,
) -> Disc:
    """Disc of gold dust. arms major arms r = a e^(b theta), b = tan(pitch), and as many faint ones between them.
    level, gas_level: numbers or functions g->X (keyed brightness). spin(g,frame)->X angle in radians (a turn by d
    equals a zoom by e^(-b d))."""
    p = GOLD_STARS
    rng = np.random.default_rng(seed)
    b = math.tan(math.radians(pitch))

    def c(k: str) -> F64:
        return np.array(lin(k)[:3])

    nb_, nd, na = int(n * 0.16), int(n * 0.24), n - int(n * 0.16) - int(n * 0.24)

    def laplace(m: int) -> F64:
        return rng.laplace(0, 1, m)

    # arms
    r = radius * np.clip(rng.beta(1.25, 2.0, na) * 1.12 + 0.05, 0, 1.15)
    minor = rng.random(na) < 0.24
    k = rng.integers(0, arms, na) + 0.5 * minor
    w = (0.085 + 0.12 * (1 - r / radius).clip(0, 1)) * np.where(minor, 1.5, 1.0) * spread
    clump = rng.random(na)
    knots = rng.integers(0, 900, na)
    kr = rng.uniform(0.12, 1.05, 900) * radius
    kd = rng.normal(0, 0.55, 900)
    kk = rng.integers(0, arms, 900)
    isk = clump < 0.20
    r = np.where(isk, kr[knots] + rng.normal(0, radius * 0.012, na) * (1 + rng.exponential(0.8, na)), r)
    k = np.where(isk, kk[knots], k)
    off = np.where(
        isk,
        kd[knots] * w + rng.normal(0, 0.014, na) / np.maximum(r / radius, 0.1) * 0.35,
        laplace(na) * w * 0.62 + 0.02,
    )
    th = spiral_theta(r, a, b) + 2 * math.pi * k / arms + off
    lane = (off < -0.35 * w) & (off > -1.6 * w) & ~isk & (rng.random(na) < 0.72)
    u = r / radius
    lum = np.exp(rng.normal(-0.35, 0.75, na)) * np.where(minor, 0.45, 1) * (1.25 - 0.75 * u).clip(0.15)
    col = np.where(
        (rng.random(na) < 0.07)[:, None], c(p.young), np.where((isk & (rng.random(na) < 0.45))[:, None], c(p.ember), 0)
    )
    mixu = np.clip(u * 1.25 + rng.normal(0, 0.14, na), 0, 1)[:, None]
    base = np.where(
        mixu < 0.45,
        c(p.inner) + (c(p.arm) - c(p.inner)) * (mixu / 0.45),
        c(p.arm) + (c(p.outer) - c(p.arm)) * ((mixu - 0.45) / 0.55),
    )
    col = np.where(col.sum(1, keepdims=True) > 0, col, base)
    keep = ~lane
    a_all = [(r[keep], th[keep], (rng.normal(0, 1, na) * thick * radius * (1.1 - 0.5 * u))[keep], lum[keep], col[keep])]
    # old disc between the arms, bulge
    rd = radius * np.clip(rng.exponential(0.30, nd), 0.02, 1.25)
    a_all.append(
        (
            rd,
            rng.uniform(0, 2 * math.pi, nd),
            rng.normal(0, thick * 1.8 * radius, nd),
            np.exp(rng.normal(-1.5, 0.7, nd)),
            c(p.outer) * 0.6 + (c(p.arm) - c(p.outer) * 0.6) * np.exp(-rd / radius * 3)[:, None],
        )
    )
    v = rng.normal(0, 1, (nb_, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rb = radius * 0.105 * rng.gamma(1.25, 0.62, nb_)
    v *= rb[:, None]
    a_all.append(
        (
            np.hypot(v[:, 0], v[:, 1]),
            np.arctan2(v[:, 1], v[:, 0]),
            v[:, 2] * 0.62,
            np.exp(rng.normal(-0.1, 0.6, nb_)),
            c(p.core) + (c(p.inner) - c(p.core)) * np.clip(rb / (radius * 0.16), 0, 1)[:, None],
        )
    )
    r, th, z, lum, col = (np.concatenate(q) for q in zip(*a_all))
    m = len(r)
    sz = np.exp(rng.normal(-0.15, 0.45, m))
    big = rng.random(m) < 0.0035
    sz = np.where(big, sz * 2.6, sz)
    lum = np.where(big, lum * 3.0, lum)
    st = star_mat(name + "_m", level=level)
    o = pointcloud(
        name=name,
        ps=np.stack([r * np.cos(th), r * np.sin(th), z], 1),
        attrs={"r": r, "th": th, "sz": sz, "lum0": lum, "col": col},
        mat=st,
    )
    o.location = center
    o.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(tilt[2]))
    _t, g, geo, fin = geonodes(name + "_gn")

    def at(s_: str, k: str = "FLOAT") -> X:
        return g.named(s_, k)

    fr = g.frame()
    sp = spin(g, fr) if spin else fr * 0.004
    rr = at("r")
    an = at("th") + sp * (1.0 + shear * (radius * 0.35) / (rr + radius * 0.12))
    ps = g.pos()
    pos = g.xyz(rr * g.cos(an), rr * g.sin(an), ps.z)
    geo = g.setpos(geo, pos)
    cp = camera_pos(g)
    d = g.dist(pos, cp)
    k = px * 36.0 / wd
    lensn = g.val(30.0, "lens")
    drv = driver(lensn.s, "default_value")
    vv = drv.variables.new()
    vv.name = "l"
    vv.type = "SINGLE_PROP"
    vv.targets[0].id_type = "SCENE"
    vv.targets[0].id = scene()
    vv.targets[0].data_path = "camera.data.lens"
    drv.expression = "l"
    mn = d * k / lensn
    rad = g.max(at("sz") * mn, at("sz") * 0.05)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], rad)
    q = X(g, mp.outputs[0])
    q = g.store(q, "lum", at("lum0"))
    _ = attach(o, fin(g.setmat(q, st)))
    out = Disc(stars=o)
    if gas:
        for i, h in enumerate(np.linspace(-0.010, 0.010, slices)):
            _ = bpy.ops.mesh.primitive_plane_add(size=2.6 * radius)
            q = picked()
            q.name = f"{name}_gas{i}"
            q.location = center
            q.rotation_euler = o.rotation_euler
            _ = mesh(q).materials.append(
                gas_mat(
                    name=f"{name}_gas{i}",
                    rs=radius,
                    a=a,
                    b=b,
                    arms=arms,
                    spin=spin,
                    shear=shear,
                    level=(lambda g: gas_level(g) * (1.0 / slices)) if callable(gas_level) else gas_level / slices,
                    i=i,
                    gas_core=gas_core,
                )
            )
            q.location = Vector(center) + o.rotation_euler.to_matrix() @ Vector((0, 0, h * radius))
            out.gas.append(q)
    return out

def gas_mat(
    name: str,
    rs: float,
    a: float,
    b: float,
    arms: int,
    spin: Turn | None,
    shear: float,
    level: Level,
    i: int,
    gas_core: float = 1.0,
) -> bpy.types.Material:
    """glowing gas of one slice of the disc, computed from the same spiral: phase ph = (theta - ln(r/a)/b) m / 2 pi is
    0 on an arm"""
    _m, g, done = shader(name)
    ps = g.tc("Object")
    r = g.len(ps * (1.0, 1.0, 0.0))
    an = g.atan2(ps.y, ps.x)
    fr = g.frame()
    sp = spin(g, fr) if spin else fr * 0.004
    an = an - sp * (1.0 + shear * (rs * 0.35) / (r + rs * 0.12))
    lr = g.log(g.max(r, 1.0) / a)
    ph = (an - lr / b) * float(arms) / (2 * math.pi)
    u = r / rs
    q = g.xyz(r * g.cos(an), r * g.sin(an), i * 41.0) * (1.0 / rs)
    wq = q + (g.noise(q, 4.0, detail=4, out=1) - (0.5, 0.5, 0.5)) * 0.30
    n1 = g.noise(q, 5.5, detail=6, rough=0.62)
    n2 = g.noise(wq, 15.0, detail=9, rough=0.70)
    n3 = 1.0 - g.abs(g.noise(wq, 30.0, detail=7, rough=0.66) - 0.5) * 2.0
    ca, sa = g.cos(ph * 2 * math.pi / float(arms)), g.sin(ph * 2 * math.pi / float(arms))
    sw = g.xyz(ca * 3.0, sa * 3.0, lr * 1.15 + i * 3.0)
    # fil: threads that run along the arms
    fil = (
        1.0
        - g.abs(
            g.noise(sw + (g.noise(q, 9.0, detail=5, out=1) - (0.5, 0.5, 0.5)) * 0.55, 4.6, detail=8, rough=0.66) - 0.5
        )
        * 2.0
    )
    f = g.fract(ph + 0.5 + (n1 - 0.5) * 0.13) - 0.5
    f2 = g.fract(ph + (n1 - 0.5) * 0.2) - 0.5
    core_ = g.exp(u * -15.0) * 2.3 * gas_core
    arm = g.exp(-((f / 0.085) ** 2.0)) + g.exp(-((f2 / 0.075) ** 2.0)) * 0.26
    spur = g.exp(g.abs(f - 0.10) * -7.0) * 0.30
    clump = g.pow(g.max(n2 - 0.30, 0.0) * 2.3, 1.5)
    thr = g.pow(g.sat(fil), 7.0)
    lane = g.exp(-(((f + 0.100) / 0.040) ** 2.0)) * g.step(0.30, 0.52, n3 * 0.55 + n2 * 0.45) * g.step(0.04, 0.13, u)
    web = g.step(0.80, 0.93, n3) * g.step(0.035, 0.10, u) * g.step(1.0, 0.55, u)
    env = g.exp(u * -2.2) * g.step(1.16, 0.62, u)
    dens = ((arm * (clump * 1.5 + thr * 0.85 + 0.05) + spur * clump * 0.7) * env * 1.75 + 0.030 * env) * (
        1.0 - g.sat(lane) * 0.95
    ) * (1.0 - web * 0.62) + core_ * (1.0 - web * 0.35)
    col = g.ramp(
        x=u,
        stops=[
            (0, lin(GOLD_STARS.core)[:3]),
            (0.09, lin(GOLD_STARS.inner)[:3]),
            (0.34, lin(GOLD_STARS.arm)[:3]),
            (0.80, lin(GOLD_STARS.outer)[:3]),
        ],
    )
    hot = g.step(0.62, 0.80, n2) * arm * g.step(0.10, 0.2, u)
    col = g.mix(col, lin(GOLD_STARS.ember), hot * 0.55)
    return done(
        g.addsh(
            a=g.transparent(g.mix((1, 1, 1, 1), (0.30, 0.22, 0.18, 1), g.sat((lane + web * 0.35) * env * 1.7) * 0.85)),
            b=g.emission(col, dens * (level(g) if callable(level) else level)),
        )
    )
