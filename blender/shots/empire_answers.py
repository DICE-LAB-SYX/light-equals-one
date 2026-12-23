from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import os
from typing import Final, NamedTuple

from blender.lib.opus_lib import add_node, connect, lin, new_mat
from blender.shots import empire_base, empire_city, empire_kit, empire_life, flora, worlds
from blender.shots.ndsl import Finish, G, X, attach, geonodes, shader
from common import bl
from common.bl import driver, fill, find, material_cycles, mesh, noted, plug, put, scene, setup
from common.kinds import F64, Bools, Floats, Ints, Point, xyz

import bpy
from mathutils import Vector
import numpy as np

# where a cloud of small things is at the given world times: (times, things, 3)
type Way = Callable[[F64 | list[F64]], F64]

BT: Final[float] = 11.25
B0: Final[float] = 2184.0

def beat(n: int) -> float:
    return B0 + BT * (n - 1)  # n = 1..12 inside bars 49-51

CC: Final[F64] = empire_base.CC
TZ: Final[float] = empire_city.TER_Z

def rise(t: Floats, hits: Sequence[float], a: float, over: float, sink: float = 0.0, floor: float = 0.0) -> F64:
    """0 -> 1 on every hit: quick attack, overshoot, slow sinking to `floor` until the next hit"""
    x = np.asarray(t, float)
    o: F64 = np.zeros_like(x)
    for h in hits:
        u = x - h
        s = 1 - np.exp(-np.clip(u, 0, None) / a * 2.2) * np.cos(np.clip(u, 0, None) / a * 1.25)
        s = s * (1 + over * np.exp(-(((u - a * 1.3) / (a * 0.9)) ** 2)))
        fall = np.exp(-np.clip(u - a * 2.2, 0, None) * sink)
        v = np.where(u < 0, 0, s * (floor + (1 - floor) * fall))
        base = o
        o = np.where((u >= 0), np.maximum(v, base * np.exp(-np.clip(u, 0, None) / 3.0)), o)
    return o

def _vn1(n: int, seed: int, per: int) -> Callable[[float | Floats, float | Floats], F64]:
    """periodic smooth noise sampler on 0..1"""
    r = np.random.default_rng(seed)
    g = r.uniform(-1, 1, (per, n))

    def f(u: float | Floats, v: float | Floats) -> F64:
        us = np.asarray(np.mod(u, 1) * per)
        i = np.floor(us).astype(int)
        a = us - i
        a = a * a * (3 - 2 * a)
        vs = np.asarray(np.mod(v, 1) * n)
        j = np.floor(vs).astype(int)
        b = vs - j
        b = b * b * (3 - 2 * b)

        def q(x: Ints, y: Ints) -> F64:
            return g[x % per, y % n]

        return (q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b

    return f

# ---------------------------------------------------------------- 1. the sea

# ---------------------------------------------------------------- 2. flowers over the roofs
def bloom_mat() -> list[bpy.types.Material]:
    """the great flowers over the roofs: living tissue in the sun of the city (flora.py), petals and heart. From below
    and against the light they glow, one petal lies as a shadow on the next. -> [petals, heart]"""
    petals_, heart = (find(bpy.data.materials, n) for n in ("emp_bloom", "emp_bloom_heart"))
    if petals_ and heart:
        return [petals_, heart]

    def finish(g: G, sh: X, done: Finish) -> bpy.types.Material:
        f = g.node("ShaderNodeGroup")
        _ = setup(f, node_tree=empire_base.air())
        _ = g.link(sh.s, f.inputs[0])
        m = done(X(g, f.outputs[0]))
        material_cycles(m).emission_sampling = "NONE"
        return m

    _m, g, done = shader("emp_bloom")
    hue = g.attr("hue", kind="INSTANCER")
    op = g.attr("open", kind="INSTANCER")
    pid = g.attr("pid")
    u = g.attr("pu")
    iv = g.step(0.45, 0.55, hue)
    t = flora.tissue_nodes(
        g=g,
        path=flora.atlas(),
        uv=g.tc("UV"),
        ck=g.mix(1.12, 0.26, iv)
        * (1.0 + u * 0.60 * (1.0 - iv))
        * (0.84 + pid * 0.34)
        * g.mix(0.70, 1.0, g.step(0.1, 0.8, op)),
        aa=(pid - 0.5) * 0.10 * (1.0 - iv),
        ak=g.mix(0.62, 0.22, iv),
        kr=0.90,
        kt=1.0,
    )
    w = g.mix((0.98, 0.96, 0.34), (0.95, 1.06, 2.1), iv)
    t.ref = t.ref * w
    t.tr = t.tr * w
    n = flora.bump(g, t.h, 0.13, 0.9)
    e_ = g.abs(g.attr("pv"))
    t.ref = t.ref * g.mix(
        a=(1.0, 1.0, 1.0), b=(0.66, 0.42, 0.34), f=g.step(0.94, 0.99, e_) * g.step(0.0, 0.08, u) * 0.5
    )
    sh = flora.tissue_bsdf(
        g=g,
        t=t,
        nrm=n,
        through=0.48,
        thin=0.24,
        rough=0.55,
        spec=0.22,
        sheen=0.08,
        tint=(1.0, 0.66, 0.36),
        bright=(0.82, 1.40),
    )
    sh = g.addsh(sh, g.emission(t.tr, 0.32))
    sh = g.addsh(
        a=sh,
        b=g.emission(
            col=g.mix(t.tr, (1.0, 0.56, 0.10), g.exp(u * -4.6) * 0.62),
            strength=(0.06 + 2.0 * g.exp(u * -3.8)) * g.mix(1.0, 0.72, iv),
        ),
    )
    a = finish(g, sh, done)  # a last glow stays in the throat
    _m, g, done = shader("emp_bloom_heart")
    c = g.attr("fc", out="Color")
    p = g.node("ShaderNodeBsdfPrincipled")
    g.put(p.inputs["Base Color"], c)
    g.put(p.inputs["Roughness"], 0.6)
    g.put(p.inputs["Specular IOR Level"], 0.3)
    sh = g.mixsh(0.28, X(g, p.outputs[0]), g.call("ShaderNodeBsdfTranslucent", {"Color": c}))
    b = finish(
        g=g,
        sh=g.addsh(sh, g.emission(g.mix(c, lin("#FF8A20"), g.attr("fe")), g.mix(0.42, 1.5, g.attr("fe")))),
        done=done,
    )
    return [a, b]

def roof_flowers(
    name: str = "roof_bloom",
    hits: Sequence[int] = (2, 6, 10),
    n0: int = 15,
    n1: int = 226,
    c: float = 66.0,
    z: float = 74.0,
    size: tuple[float, float] = (25, 43),
    waves: Sequence[int] = (226, 226, 226),
    seed: int = 3,
    born: Callable[[F64, F64], F64] | None = None,
    face: tuple[float, float] | None = None,
    tilt: float = 26.0,
) -> bpy.types.Object:
    """r = c sqrt(n), theta = n * 137.508 deg around the great tower; each hit opens the next turns of the spiral,
    from the inside out. Buds, open flowers and fading ones (flora.VAR), no two alike. born: function (x,y) -> film
    frame at which a flower opens, else the hits decide.
    They live on the world clock of the city (dial wt), so they stand still when the world does"""
    r = np.random.default_rng(seed)
    n = np.arange(n0, n1)
    g_ = n * math.pi * (3 - math.sqrt(5))
    rr = c * np.sqrt(n)
    x0 = CC[0] + rr * np.sin(g_)
    y0 = CC[1] - rr * np.cos(g_)
    z0 = z + r.uniform(-14, 34, len(n)) + np.clip(320 - rr, 0, None) * 0.42
    r0 = r.uniform(*size, len(n)) * (0.82 + 0.35 * rr / 1000)
    hue = np.where(r.random(len(n)) < 0.62, r.uniform(0, 0.4, len(n)), r.uniform(0.6, 1, len(n)))
    first = np.zeros(len(n))
    lo = n0
    for h, hi in zip(hits, waves, strict=True):
        k = (n >= lo) & (n < hi)
        first[k] = beat(h) - 2.0 + (np.sqrt(n[k]) - math.sqrt(lo)) / max(1e-3, math.sqrt(hi) - math.sqrt(lo)) * 8.0
        lo = hi
    if born is not None:
        first = np.asarray(born(x0, y0), float)
    q = np.random.default_rng(seed + 50)
    n_ = len(n)
    kd = q.choice(4, n_, p=[0.45, 0.38, 0.07, 0.10])
    op = np.where(kd == 2, q.uniform(0.55, 0.8, n_), q.uniform(0.90, 1.0, n_))
    lean = np.radians(np.where(face is None, 0.0, tilt) + q.normal(0, 5, n_))
    az = np.arctan2(
        (face[1] - y0) if face else q.normal(size=n_), (face[0] - x0) if face else q.normal(size=n_)
    ) + q.normal(0, 0.25, n_)
    ax = np.stack([np.cos(az) * np.sin(lean), np.sin(az) * np.sin(lean), np.cos(lean)], 1)
    o = worlds.pointcloud(
        name=name,
        ps=np.stack([x0, y0, z0], 1),
        attrs={
            "born": first,
            "R0": r0 * np.where(kd == 2, 0.85, 1.0),
            "hu": hue,
            "kd": kd.astype(float),
            "op": op,
            "ax": ax,
            "sp": q.uniform(0, 6.28, n_),
            "nn": n.astype(float),
        },
    )
    sts = 24
    m = bloom_mat()
    src = worlds.hidden(
        name=name + "_src",
        objs=[
            bpy.data.objects.new(f"{name}{v}{i:02d}", flora.flower_mesh(f"{name}{v}{i:02d}", i, sts, v, [m[0]], 0))
            for v in range(4)
            for i in range(sts)
        ],
    )
    hs = worlds.hidden(name + "_hs", [bpy.data.objects.new(name + "_h", flora.heart_mesh(name + "_h", [m[1]]))])
    _, g, geo, fin = geonodes(name + "_gn")
    v = g.val(0.0, "wt")
    empire_base.follow(v.s, "wt")
    ts = v * 24.0
    at = g.named
    u = (ts - at("born")) / 13.0
    geo = g.delete(geo, g.m("LESS_THAN", u, 0.0))
    up = g.max(u, 0.0)
    oo = g.clamp(1.0 - g.exp(up * -5.0) * g.cos(up * 6.0), 0.0, 1.12)
    gs = g.pow(g.clamp(up * 4.0, 0.0, 1.0), 0.6) * (0.45 + 0.55 * g.sat(oo))
    st = oo * at("op")
    geo = g.store(geo, "hue", at("hu"))
    geo = g.store(geo, "open", st)
    geo = g.setpos(geo, offset=g.xyz(0, 0, -10.0 * (1.0 - g.sat(oo))))
    sw = g.sin(ts / 24.0 * 1.3 + at("nn")) * 0.035
    nrm = at("ax", "FLOAT_VECTOR") + g.xyz(sw, sw * 0.5, 0.0)
    al = g.node("FunctionNodeAlignRotationToVector", axis="Z")
    g.put(al.inputs["Vector"], nrm)
    _ = g.link(g.call("FunctionNodeEulerToRotation", {0: g.xyz(0.0, 0.0, at("sp"))}).s, al.inputs["Rotation"])

    def plant(col: bpy.types.Collection, sc: X, idx: int | X) -> X:
        ip = g.node("GeometryNodeInstanceOnPoints")
        ci = g.node("GeometryNodeCollectionInfo")
        put(ci.inputs[0], col)
        put(ci.inputs["Separate Children"], True)
        put(ci.inputs["Reset Children"], True)
        _ = g.link(geo.s, ip.inputs["Points"])
        _ = g.link(ci.outputs[0], ip.inputs["Instance"])
        put(ip.inputs["Pick Instance"], True)
        g.put(ip.inputs["Instance Index"], idx)
        g.put(ip.inputs["Scale"], sc)
        _ = g.link(al.outputs[0], ip.inputs["Rotation"])
        return X(g, ip.outputs[0])

    s_ = g.max(gs, 0.02) * at("R0")
    _ = attach(
        o=o,
        tree=fin(
            g.join(
                plant(src, s_, g.floor(g.clamp(st / 1.12, 0, 1) * (sts - 1.0) + 0.5) + at("kd") * float(sts)),
                plant(hs, s_ * g.mix(0.66, 1.0, g.sat(st * 1.4)), 0),
            )
        ),
    )
    return worlds.no_blur(o)

# ---------------------------------------------------------------- 3. ink mountains
def _ridge(th: F64, seed: int, octaves: int, rough: float, per0: int) -> F64:
    """ridged multifractal on a circle, 0..1"""
    s = np.zeros_like(th)
    a = 1.0
    w = np.ones_like(th)
    tot = 0.0
    for k in range(octaves):
        f = _vn1(4, seed * 31 + k, per0 * 2**k)
        v = (1 - np.clip(np.abs(f(th, 0.1 + 0.13 * k) * 1.5), 0, 1)) ** 2
        s += a * v * w
        w = np.clip(v * 1.8, 0.05, 1)
        tot += a
        a *= rough
    return s / tot

def range_image(i: int, seed: int, width: int = 12288, height: int = 900, n: int = 9) -> str:
    """one range as a brush painting on a strip of 360 degrees: silhouettes one before the other, each with a wet dark
    crest that runs out into mist, dry strokes down the slopes"""
    path = f"{empire_base.CACHE}/ink_range{i}_v4.png"
    if os.path.exists(path):
        return path
    th = (np.arange(width) + 0.5) / width
    z = ((np.arange(height) + 0.5) / height)[:, None]
    cs = np.zeros((height, width, 3))
    a_all = np.zeros((height, width))
    r = np.random.default_rng(seed)
    dark = np.array([0.012, 0.024, 0.052])
    mid = np.array([0.075, 0.130, 0.215])
    pale = np.array([0.46, 0.60, 0.70])
    big = _ridge(th, seed, 3, 0.55, 5)
    big = (big - big.min()) / (big.max() - big.min())
    x = np.broadcast_to(np.arange(width), (height, width))
    for j in range(n):
        u = j / (n - 1)
        h = _ridge(th, seed * 7 + j * 13, 10, 0.55, 9 + 4 * j)
        h = (h - h.min()) / (h.max() - h.min())
        h = (0.10 + 0.86 * h ** (2.4 - 1.2 * u) * (0.22 + 0.78 * big**1.2)) * (1 - 0.80 * u) + 0.02
        h = np.minimum(h, 0.965)
        d = h[None] - z
        ins = np.clip(d * height / 1.3, 0, 1)
        sl = np.gradient(np.convolve(np.pad(h, 12, "wrap"), np.ones(25) / 25, "valid")) * height
        lam = 0.055 + 0.05 * r.random()
        ns = _vn1(256, seed + 100 + j, 3000)
        n2 = _vn1(64, seed + 200 + j, 420)
        sx = (x + np.clip(d * height, 0, None) * np.sign(sl)[None] * 0.75) / width
        dry = ns(sx, z * 2.2 + 0.1) * 0.6 + n2(sx, z * 3.0) * 0.4
        strokes = np.clip(dry * 1.9 - 0.10, 0, 1) * np.exp(-np.clip(d, 0, None) / (lam * 2.4))
        side = np.clip(0.5 + sl[None] * 0.9, 0, 1)
        ink = np.clip(
            np.exp(-np.clip(d, 0, None) * height / 3.2) * 0.55
            + np.exp(-np.clip(d, 0, None) / lam) * (0.42 + 0.38 * side)
            + strokes * (0.30 + 0.50 * side),
            0,
            1,
        )
        k = (
            ins
            * np.clip(np.exp(-np.clip(d - 0.02, 0, None) / (lam * 3.6)) * 1.10 + 0.10, 0, 1)
            * np.clip(z / 0.05, 0, 1)
        )
        col = np.where(
            ink[..., None] > 0.5,
            mid + (dark - mid) * (ink[..., None] - 0.5) * 2,
            pale + (mid - pale) * ink[..., None] * 2,
        )
        col = col + (pale - col) * (0.16 * (1 - u))
        col = (
            col
            + np.array([0.42, 0.27, 0.13]) * ((1 - side) * np.exp(-np.clip(d, 0, None) / (lam * 0.8)))[..., None] * 0.55
        )
        cs = cs * (1 - k[..., None]) + col * k[..., None]
        a_all = a_all * (1 - k) + k
    cs = cs / np.maximum(a_all, 1e-3)[..., None]
    s = np.where(cs <= 0.0031308, 12.92 * cs, 1.055 * np.clip(cs, 1e-6, 1) ** (1 / 2.4) - 0.055)
    from PIL import Image

    im = np.concatenate([s, a_all[..., None]], -1)[::-1]
    tmp = f"{path}.{os.getpid()}.png"
    Image.fromarray((np.clip(im, 0, 1) * 255).astype("u1"), "RGBA").save(tmp)
    os.replace(tmp, path)
    return path

class Ring(NamedTuple):
    """One ring of mountains: distance and height in metres, how far it has paled into the air."""

    dist: float
    high: float
    seed: int
    pale: float

RINGS: Final[tuple[Ring, ...]] = (Ring(7200, 2300, 3, 0.0), Ring(10600, 3500, 11, 0.30))

def ink_range(
    fr: F64,
    t: F64,
    hits: Sequence[int] = (3, 7, 11),
    rings: Sequence[Ring] = RINGS,
) -> list[bpy.types.Object]:
    """rings of painted mountains that heave out of the mist, one behind the other"""
    o_all: list[bpy.types.Object] = []
    for i, (rad, hs, seed, p) in enumerate(rings):
        n = 256
        a = np.linspace(0, 2 * math.pi, n + 1)
        vs = [(rad * math.sin(q), -rad * math.cos(q), z) for z in (0, hs) for q in a]
        fs = [(k, k + 1, n + 1 + k + 1, n + 1 + k) for k in range(n)]
        me = bpy.data.meshes.new(f"range{i}")
        me.from_pydata(vs, [], fs)
        uv = np.array([(k / n, z) for z in (0, 1) for k in range(n + 1)], "f4")
        at = np.empty(len(me.loops), np.int32)
        bl.read(me.loops, "vertex_index", at)
        fill(bl.uv(me, "UV"), "uv", uv[at].ravel())
        m, nt, o = new_mat(f"ink_range{i}")
        g = empire_base.G(nt)
        im = add_node(nt, "ShaderNodeTexImage")
        _ = setup(im, image=bpy.data.images.load(range_image(i, seed), check_existing=True))
        _ = setup(im, interpolation="Cubic", extension="REPEAT")
        em = add_node(nt, "ShaderNodeEmission")
        z = g.xyz(g.geo()["Position"])[2]
        mist = g.ss(z, 0, hs * 0.42, 1.0, 0.0)
        col = g.mix(p, im.outputs[0], (0.42, 0.58, 0.76))
        col = g.mix(g.m("MULTIPLY", mist, 0.80), col, (0.80, 0.86, 0.88))
        connect(nt, col, em.inputs[0])
        tr = add_node(nt, "ShaderNodeBsdfTransparent")
        ms = add_node(nt, "ShaderNodeMixShader")
        connect(nt, g.m("MULTIPLY", im.outputs[1], g.ss(z, -20, hs * 0.16)), ms.inputs[0])
        connect(nt, tr.outputs[0], ms.inputs[1])
        connect(nt, em.outputs[0], ms.inputs[2])
        connect(nt, ms.outputs[0], o.inputs["Surface"])
        material_cycles(m).emission_sampling = "NONE"
        me.materials.append(m)
        ob = empire_base.put(f"range{i}", me, (CC[0], CC[1], 0))
        ob.visible_shadow = False
        ob.visible_diffuse = False
        a_all = rise(t, [beat(h) - 1 + i * 1.1 for h in hits], 7.5, 0.10, 0.018, 0.62)
        for f, x in zip(fr, a_all, strict=True):
            ob.location[2] = -hs * 1.02 * (1 - min(x, 1.12))
            _ = ob.keyframe_insert("location", index=2, frame=float(f))
        o_all.append(ob)
    return o_all

# ---------------------------------------------------------------- 4. stars by day
def star_mat() -> bpy.types.Material:
    if made := find(bpy.data.materials, "emp_star"):
        return made
    m, nt, o = new_mat("emp_star")
    a = empire_base.G(nt)
    k = a.attr("hue")
    c = a.mix(a.ss(k, 0.0, 0.6), (1.0, 0.62, 0.24), (1.0, 0.90, 0.72))
    c = a.mix(a.ss(k, 0.75, 1.0), c, (0.70, 0.86, 1.0))
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, c, em.inputs[0])
    put(em.inputs[1], 2.4)
    connect(nt, em.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    return m

def day_stars(
    fr: F64,
    t: F64,
    name: str = "day_stars",
    hits: Sequence[int] = (4, 8, 12),
    n: int = 26000,
    dist: float = 3000.0,
    radius: float = 1750.0,
    turn: float = 34.0,
    arms: int = 4,
    b: float = 0.30,
    seed: int = 6,
) -> bpy.types.Object:
    """logarithmic spiral r = a e^(b theta) on a plane that faces the terrace; returns the empty to aim:
    aim_stars(e,az,el,frame)"""
    r = np.random.default_rng(seed)
    u = r.random(n)
    s = 0.045 * np.exp(u * math.log(1 / 0.045))
    arm = r.integers(0, arms, n)
    fld = r.random(n) < 0.13
    spread = r.normal(size=n) * (0.17 + 0.10 * (1 - s)) * np.where(r.random(n) < 0.25, 2.4, 1)
    th = np.log(s / 0.045) / b + arm * 2 * math.pi / arms + spread
    th = np.where(fld, r.uniform(0, 2 * math.pi, n), th)
    s = np.where(fld, np.sqrt(r.random(n)) * 1.25, s)
    core = r.random(n) < 0.10
    s = np.where(core, np.abs(r.normal(size=n)) * 0.055, s)
    rs = r.choice([0.9, 1.6, 2.8, 5.6], n, p=[0.66, 0.25, 0.075, 0.015]) * np.where(core, 0.8, 1.0)
    p_all = np.stack(
        [s * np.cos(th) * radius, s * np.sin(th) * radius, r.normal(size=n) * 30 * (1 - np.clip(s, 0, 1))], 1
    )
    a_all = np.zeros(len(fr))
    tt = np.asarray(t, float)
    for h in hits:
        w = tt - (beat(h) - 1)
        a_all += np.where(w > 0, 1 - np.exp(-np.clip(w, 0, None) / 3.4), 0) * turn
    a_all += (tt - B0) * 0.10
    on = rise(tt, [beat(hits[0]) - 1], 3.5, 0.0)
    e = bpy.data.objects.new(name + "_axis", None)
    scene().collection.objects.link(e)
    e.rotation_mode = "QUATERNION"
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    fill(me.vertices, "co", p_all.astype(np.float32).ravel())
    fill(bl.layer(me, "rad", "FLOAT", "POINT").data, "value", rs.astype(np.float32))
    fill(bl.layer(me, "hue", "FLOAT", "POINT").data, "value", r.random(n).astype(np.float32))
    me.materials.append(star_mat())
    o = empire_base.put(name, me, parent=e)
    g = bl.geometry_group(name)
    _ = plug(g, "Geometry", "NodeSocketGeometry")
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    i = g.nodes.new("NodeGroupInput")
    q = g.nodes.new("NodeGroupOutput")
    mp = g.nodes.new("GeometryNodeMeshToPoints")
    at = g.nodes.new("GeometryNodeInputNamedAttribute")
    _ = setup(at, data_type="FLOAT")
    put(at.inputs["Name"], "rad")
    mu = g.nodes.new("ShaderNodeMath")
    _ = setup(mu, operation="MULTIPLY")
    vl = g.nodes.new("ShaderNodeValue")
    sm = g.nodes.new("GeometryNodeSetMaterial")
    put(sm.inputs["Material"], star_mat())
    for a_, b_ in (
        (i.outputs[0], mp.inputs["Mesh"]),
        (at.outputs["Attribute"], mu.inputs[0]),
        (vl.outputs[0], mu.inputs[1]),
        (mu.outputs[0], mp.inputs["Radius"]),
        (mp.outputs[0], sm.inputs["Geometry"]),
        (sm.outputs[0], q.inputs[0]),
    ):
        _ = g.links.new(a_, b_)
    o["on"] = 0.0
    d = driver(vl.outputs[0], "default_value")
    v = d.variables.new()
    v.name = "v"
    v.type = "SINGLE_PROP"
    v.targets[0].id = o
    v.targets[0].data_path = '["on"]'
    d.expression = "v"
    _ = bl.nodes_modifier(o, g, "pts")
    o.visible_shadow = False
    o.visible_diffuse = False
    # the arms themselves, one formula, laid under the points
    me2 = bpy.data.meshes.new(name + "_arms")
    q = radius * 1.15
    me2.from_pydata([(-q, -q, -20), (q, -q, -20), (q, q, -20), (-q, q, -20)], [], [(0, 1, 2, 3)])
    m2, nt, out = new_mat("emp_arms")
    a_ = empire_base.G(nt)
    p_ = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    x_, y_, _ = a_.xyz(p_)
    rr = a_.m("DIVIDE", a_.m("SQRT", a_.m("ADD", a_.m("MULTIPLY", x_, x_), a_.m("MULTIPLY", y_, y_))), radius)
    an = a_.m("ARCTAN2", y_, x_)
    ps = a_.m(
        "SUBTRACT", an, a_.m("DIVIDE", a_.m("LOGARITHM", a_.m("DIVIDE", a_.m("MAXIMUM", rr, 0.004), 0.045), math.e), b)
    )
    nn = a_.noise(p_, 0.0042, 5, 0.62)
    arm_ = a_.m(
        "POWER", a_.m("ADD", 0.5, a_.m("MULTIPLY", a_.m("COSINE", a_.m("MULTIPLY", ps, float(arms))), 0.5)), 2.6
    )
    dens = a_.m("MULTIPLY", arm_, a_.ss(nn, 0.30, 0.72))
    dens = a_.m("MULTIPLY", dens, a_.ss(rr, 0.20, 1.05, 1.0, 0.0))
    heart = a_.m("EXPONENT", a_.m("MULTIPLY", rr, -13.0))
    dens = a_.m("MINIMUM", a_.m("ADD", a_.m("MULTIPLY", dens, 0.62), a_.m("MULTIPLY", heart, 0.85)), 0.9)
    on_ = nt.nodes.new("ShaderNodeAttribute")
    _ = setup(on_, attribute_type="OBJECT", attribute_name="on")
    em = add_node(nt, "ShaderNodeEmission")
    connect(
        nt=nt,
        a=a_.mix(a_.m("MINIMUM", a_.m("MULTIPLY", heart, 1.6), 1.0), (1.0, 0.66, 0.28), (1.0, 0.92, 0.76)),
        b=em.inputs[0],
    )
    put(em.inputs[1], 1.25)
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    ms = add_node(nt, "ShaderNodeMixShader")
    connect(nt, a_.m("MULTIPLY", dens, on_.outputs["Fac"]), ms.inputs[0])
    connect(nt, tr.outputs[0], ms.inputs[1])
    connect(nt, em.outputs[0], ms.inputs[2])
    connect(nt, ms.outputs[0], out.inputs["Surface"])
    material_cycles(m2).emission_sampling = "NONE"
    me2.materials.append(m2)
    arms_o = empire_base.put(name + "_arms", me2, parent=e)
    arms_o.visible_shadow = False
    arms_o.visible_diffuse = False
    arms_o["on"] = 0.0
    e["kids"] = [o.name, arms_o.name]
    for f, x, y in zip(fr, a_all, on, strict=True):
        arms_o.rotation_euler = (0, 0, math.radians(x))
        _ = arms_o.keyframe_insert("rotation_euler", index=2, frame=float(f))
        arms_o["on"] = float(y)
        _ = arms_o.keyframe_insert('["on"]', frame=float(f))
        o.rotation_euler = (0, 0, math.radians(x))
        _ = o.keyframe_insert("rotation_euler", index=2, frame=float(f))
        o["on"] = float(y)
        _ = o.keyframe_insert('["on"]', frame=float(f))
    e["dist"] = dist
    return e

def aim_stars(
    e: bpy.types.Object,
    az: float,
    el: float,
    frame: float | None = None,
    tilt: tuple[float, float] = (0.0, 0.0),
    from_: Point | None = None,
    dist: float | None = None,
) -> None:
    a, b = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)))
    c = Vector(from_ or (CC[0], CC[1], TZ))
    e.location = c + d * (dist or noted(e, "dist"))
    n = (-d + Vector((tilt[0], 0, tilt[1]))).normalized()
    e.rotation_quaternion = n.to_track_quat("Z", "Y")
    if frame is not None:
        _ = e.keyframe_insert("location", frame=frame)
        _ = e.keyframe_insert("rotation_quaternion", frame=frame)

# ---------------------------------------------------------------- close to her: petals and drops on the wind
def out_of_her_light(xs: F64, w: float = 0.80) -> F64:
    """moves small things sideways out of the slab of sunlight that falls on her, so that no drop throws a spot on her
    dress"""
    h = empire_base.SUN[:2] / np.linalg.norm(empire_base.SUN[:2])
    el = empire_base.SUN[2] / np.linalg.norm(empire_base.SUN[:2])
    x, y, z = xs[..., 0] - CC[0], xs[..., 1] - CC[1], xs[..., 2] - TZ
    s = x * h[0] + y * h[1]
    d: F64 = -x * h[1] + y * h[0]
    half: F64 = w + 0.28 * np.clip((1.05 - (z - s * el)) / 0.5, 0, 1)
    k = (s > 0) & (s < 4.6) & (z - s * el > -0.25) & (z - s * el < 2.75) & (np.abs(d) < half)
    nd: F64 = np.where(k, np.where(d >= 0, 1.0, -1.0) * (half + (half - np.abs(d)) * 0.35), d)
    xs[..., 0] += -(nd - d) * h[1]
    xs[..., 1] += (nd - d) * h[0]
    return xs

def wind_petal() -> tuple[F64, Ints, F64]:
    """one grown petal for the wind: rolled, twisted, a little torn. -> points (length 1 along x), quads, uv in the
    atlas of flora.py"""
    nu, nv = 5, 9
    u = np.linspace(0, 1, nv)
    v = np.linspace(-1, 1, nu)
    us, vs = np.meshgrid(u, v, indexing="ij")
    w = 0.255 * np.sin(np.pi * (0.10 + 0.88 * us)) ** 0.8 * (1 - 0.10 * us)
    tw = 1.0 * (us - 0.45)
    a = vs * w
    b = (
        0.16 * np.sin(us * 2.7)
        + 0.55 * w * vs**2
        - 0.16 * w * np.exp(-(((vs + 0.3) / 0.22) ** 2))
        + 0.03 * np.sin(us * 9 + vs * 2) * np.abs(vs)
    )
    return (
        np.stack([us - 0.5, a * np.cos(tw) - b * np.sin(tw) * 0.4, b + a * np.sin(tw)], -1).reshape(-1, 3),
        flora.quads(1, nv, nu),
        np.stack([(0.5 + 0.485 * vs) / flora.TILES, us], -1).reshape(-1, 2),
    )

def wind_mat() -> bpy.types.Material:
    """the same tissue as the last petal of the film, in the light of the city: backlit it burns orange, the veins
    stand in it as shadows. rnd: every petal its own tone, one in four pale"""
    if made := find(bpy.data.materials, "emp_windpetal"):
        return made
    m, g, done = shader("emp_windpetal")
    r = g.attr("rnd")
    iv = g.attr("tint") > 0.72
    t = flora.tissue_nodes(
        g=g,
        path=flora.atlas(),
        uv=g.tc("UV") + g.xyz(g.floor(r * 3.0) / flora.TILES, 0.0, 0.0),
        ck=g.mix(1.15, 0.34, iv) * (0.80 + r * 0.45),
        ak=g.mix(0.9, 0.22, iv),
        kr=0.90,
        kt=1.0,
        interp="Linear",
    )
    w = g.mix((1.0, 1.02, 0.70), (0.92, 1.02, 2.1), iv)
    t.ref = t.ref * w
    t.tr = t.tr * w
    sh = flora.tissue_bsdf(
        g=g,
        t=t,
        nrm=flora.bump(g, t.h, 0.004, 0.9),
        through=0.50,
        thin=0.24,
        rough=0.50,
        spec=0.26,
        sheen=0.08,
        bright=(1.0, 1.20),
    )
    sh = g.addsh(sh, g.emission(t.tr, 0.54))
    f = g.node("ShaderNodeGroup")
    _ = setup(f, node_tree=empire_base.air())
    _ = g.link(sh.s, f.inputs[0])
    _ = done(X(g, f.outputs[0]))
    material_cycles(m).emission_sampling = "NONE"
    return m

def petals(
    fr: F64,
    t: F64,
    name: str = "wind_petals",
    n: int = 230,
    box: Point = (17, 13, 7.5),
    wind: Point = (6.4, 1.9, 0.35),
    size: tuple[float, float] = (0.055, 0.12),
    seed: int = 2,
    centre: Point = (0, 0, 2.2),
    clear: float = 0.75,
    keep: Callable[[Way, F64], Bools] | None = None,
) -> bpy.types.Object:
    """single paper petals that cross the terrace; the box wraps, positions are pure functions of world time. clear:
    they never cross a cylinder round her; keep(path, radii) -> mask of the petals that may stay"""
    r = np.random.default_rng(seed)
    p0 = r.uniform(-1, 1, (n, 3)) * np.array(box)
    w = np.array(wind) * r.uniform(0.72, 1.35, (n, 1))
    ws = np.array(box) * 2
    sw = [
        (r.uniform(1.4, 3, n), r.uniform(0, 6, n)),
        (r.uniform(1.4, 3, n), r.uniform(0, 6, n)),
        (r.uniform(1.4, 3.4, n), r.uniform(0, 6, n)),
    ]

    def path(t: F64 | list[F64]) -> F64:
        t_all = (np.asarray(t, float) - B0) / 24.0
        xs = (
            p0[None]
            + w[None] * t_all[:, None, None]
            + np.stack([g * np.sin(t_all[:, None] * a + b) for g, (a, b) in zip((0.5, 0.5, 0.45), sw, strict=True)], -1)
        )
        xs = np.mod(xs + np.array(box), ws) - np.array(box)
        d = np.hypot(xs[..., 0], xs[..., 1]) + 1e-6
        k = np.maximum(d, clear) / d
        xs[..., 0] *= k
        xs[..., 1] *= k
        xs += np.array([CC[0] + centre[0], CC[1] + centre[1], TZ + centre[2]])
        xs[..., 2] = np.maximum(
            xs[..., 2], TZ + 0.05 - empire_city.POD * (np.hypot(xs[..., 0] - CC[0], xs[..., 1] - CC[1]) > 2.7)
        )
        return out_of_her_light(xs)

    x = path(t)
    ts = (np.asarray(t, float) - B0) / 24.0
    ax = r.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    an = r.uniform(0, 6.28, n)[None] + ts[:, None] * r.uniform(2.5, 7.5, n)[None] * r.choice([-1, 1], n)[None]
    b1 = np.cross(ax, (0, 0, 1.0))
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True) + 1e-9
    b2 = np.cross(ax, b1)
    c, s = np.cos(an)[..., None], np.sin(an)[..., None]
    e1 = b1[None] * c + b2[None] * s
    e2 = ax[None] * np.ones_like(c)
    e3 = np.cross(e1, e2)
    sz = r.uniform(*size, n)[None, :, None]
    if keep is not None:
        x[:, ~keep(path, sz.ravel())] = (0, 0, -200)
    gs, f, uv = wind_petal()
    p = x[:, :, None] + sz[:, :, None] * 2 * (
        e1[:, :, None] * gs[:, 0, None] + e2[:, :, None] * gs[:, 1, None] + e3[:, :, None] * gs[:, 2, None]
    )
    m = len(gs)
    t_ = empire_kit.Tpl(
        verts=p[0].reshape(-1, 3),
        loops=(f.ravel()[None] + np.arange(n)[:, None] * m).ravel(),
        counts=np.full(n * len(f), 4),
        mats=np.full(n * len(f), empire_kit.PO, np.int16),
        smooth=np.ones(n * len(f), bool),
        tint=np.repeat(r.random(n), m).astype(np.float32),
        rnd=np.repeat(r.random(n), m).astype(np.float32),
    )
    o = empire_life.cached(
        name=name,
        t=t_,
        ps=p.reshape(len(fr), -1, 3),
        f0=fr[0],
        ms=[wind_mat()] * len(empire_kit.MATS),
        uv=np.tile(uv, (n, 1)),
    )
    return no_spot(o)

def no_spot(o: bpy.types.Object) -> bpy.types.Object:
    """the shadow rays of the cel shading pass through this object as they pass through ink lines (attribute _shell of
    toon.py): no dark spots on her face"""
    me = mesh(o)
    fill(bl.layer(me, "_shell", "FLOAT", "POINT").data, "value", 2 * np.ones(len(me.vertices), np.float32))
    return o

def pearl_mat() -> bpy.types.Material:
    if made := find(bpy.data.materials, "emp_pearl"):
        return made
    m, nt, o = new_mat("emp_pearl")
    g = add_node(nt, "ShaderNodeBsdfGlass")
    put(g.inputs["IOR"], 1.33)
    put(g.inputs["Roughness"], 0.0)
    put(g.inputs["Color"], (0.97, 0.99, 1, 1))
    e = add_node(nt, "ShaderNodeEmission")
    put(e.inputs[0], (0.80, 0.90, 1, 1))
    put(e.inputs[1], 0.10)
    ad = add_node(nt, "ShaderNodeAddShader")
    connect(nt, g.outputs[0], ad.inputs[0])
    connect(nt, e.outputs[0], ad.inputs[1])
    connect(nt, ad.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    return m

def dew_mat() -> bpy.types.Material:
    """small drops: no refraction, one look at the sky and a bright side towards the sun; hundreds of them cost
    nothing"""
    if made := find(bpy.data.materials, "emp_dew"):
        return made
    m, nt, o = new_mat("emp_dew")
    a = empire_base.G(nt)
    ge = a.geo()
    f = a.m(
        "POWER", a.m("SUBTRACT", 1.0, a.m("ABSOLUTE", a.v("DOT_PRODUCT", ge["Normal"], ge["Incoming"], out=1))), 1.6
    )
    sun = a.ss(a.v("DOT_PRODUCT", ge["Normal"], xyz(empire_base.SUN), out=1), 0.80, 0.93)
    bot = a.ss(a.v("DOT_PRODUCT", ge["Normal"], xyz(-empire_base.SUN), out=1), 0.10, 0.95)
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    put(tr.inputs[0], (0.93, 0.97, 1, 1))
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, a.mix(sun, a.mix(bot, (0.55, 0.74, 0.95), (0.96, 0.97, 0.95)), (1.6, 1.5, 1.3)), em.inputs[0])
    ms = add_node(nt, "ShaderNodeMixShader")
    connect(
        nt=nt,
        a=a.m("MINIMUM", a.m("ADD", a.m("MULTIPLY", f, 0.75), a.m("ADD", sun, a.m("MULTIPLY", bot, 0.55))), 1.0),
        b=ms.inputs[0],
    )
    connect(nt, tr.outputs[0], ms.inputs[1])
    connect(nt, em.outputs[0], ms.inputs[2])
    connect(nt, ms.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    return m

def pearls(
    fr: F64,
    t: F64,
    name: str = "pearls",
    n: int = 5200,
    box: Point = (12, 12, 5.0),
    wind: Point = (5.2, 1.5, 0.9),
    size: Sequence[float] = (0.0035, 0.0065, 0.012, 0.024),
    p: Sequence[float] = (0.60, 0.28, 0.10, 0.02),
    seed: int = 12,
    centre: Point = (0, 0, 2.6),
    clear: float = 0.62,
    burst: float | None = None,
    keep: Callable[[Way, F64], Bools] | None = None,
) -> bpy.types.Object:
    """drops of the sea carried over the terrace; stopped in S26 they hang like glass"""
    r = np.random.default_rng(seed)
    p0 = r.uniform(-1, 1, (n, 3)) * np.array(box)
    w = np.array(wind) * r.uniform(0.7, 1.4, (n, 1))
    ws = np.array(box) * 2
    ph = r.uniform(0, 6, n)
    r_ = r.choice(size, n, p=p)

    def path(t: F64 | list[F64]) -> F64:
        ts = (np.asarray(t, float) - B0) / 24.0
        xs = p0[None] + w[None] * ts[:, None, None]
        xs[..., 2] += 0.35 * np.sin(ts[:, None] * 2.4 + ph)
        xs = np.mod(xs + np.array(box), ws) - np.array(box)
        d = np.hypot(xs[..., 0], xs[..., 1]) + 1e-6
        k = np.maximum(d, clear) / d
        xs[..., 0] *= k
        xs[..., 1] *= k
        xs += np.array([CC[0] + centre[0], CC[1] + centre[1], TZ + centre[2]])
        xs[..., 2] = np.maximum(
            xs[..., 2], TZ + 0.03 - empire_city.POD * (np.hypot(xs[..., 0] - CC[0], xs[..., 1] - CC[1]) > 2.7)
        )
        return out_of_her_light(xs)

    x = path(t)
    if keep is not None:
        x[:, ~keep(path, r_)] = (0, 0, -200)
    if burst is not None:
        x[np.asarray(t) < burst] = (0, 0, -200)
    return empire_life.drops(name, x, r_, fr[0], mat=dew_mat())
