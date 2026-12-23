from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
import math
from typing import Final

from blender.lib import opus_lib
from blender.shots import flora, flora_wave, seq
from blender.shots.flora import Fog, Haze, Keys
from blender.shots.flora_wave import Stand
from blender.shots.ndsl import G, Num, X, attach, geonodes, shader
from blender.shots.worlds import (
    Field,
    back_out_x,
    camera_pos,
    fan_grid,
    grid_mesh,
    hidden,
    keyed,
    no_blur,
    pointcloud,
)
from common import bl
from common.bl import material_cycles, mesh, put, scene, tree
from common.kinds import F32, F64, Bools, Point, xyz
from common.say import say
from fx import plan11

import bpy
from mathutils import Matrix, Vector
import numpy as np
from scipy.interpolate import CubicSpline

# one of the shaped lights of a tree of geometry nodes, by the name of the attribute
type Named = Callable[[str], X]

HER: Final[tuple[float, float]] = (0.0, 0.62)
RISE: Final[int] = flora_wave.F0  # first frame of rise()
# ----------------------------------------------------------------- the lens
# the path up to 904. The points after it are never reached, they give the part before them its curve
LENS: Final[list[Stand]] = [
    (901, (1.65, -9.25, 20.25), (0.486, 0.508), 20.0, 0.0),
    (905, (2.45, -12.1, 16.95), (0.469, 0.560), 20.0, 0.0),
    (908, (3.02, -14.3, 13.2), (0.445, 0.622), 20.0, 0.0),
    (911, (3.52, -16.3, 9.5), (0.411, 0.685), 20.0, 0.0),
    (914, (3.92, -17.5, 6.7), (0.373, 0.734), 19.7, 0.05),
    (917, (3.95, -17.0, 4.45), (0.336, 0.768), 18.9, 0.55),
    (920, (3.50, -14.3, 2.55), (0.302, 0.797), 17.6, 1.4),
    (922, (2.98, -11.4, 1.42), (0.285, 0.815), 16.5, 2.1),
]

@cache
def _path() -> tuple[CubicSpline, CubicSpline, CubicSpline]:
    ks: list[Stand] = []
    for q in range(884, 897):  # the crane; the path leaves it without a kink
        p, d, ls = seq.crane(q)
        r = bl.cross(d, Vector((0, 0, 1))).normalized()
        u = bl.cross(r, d)
        v = -p
        z = v.dot(d)
        ks.append((q, xyz(p), (0.5 + v.dot(r) / z * ls / 36, 0.5 - v.dot(u) / z * ls / 36 * plan11.ASP), ls, 0.0))
    ks += [*LENS, (924, (2.4, -8.2, 0.6), (0.28, 0.85), 15.5, 2.72)]
    ts = [k[0] for k in ks]
    return (
        CubicSpline(ts, np.array([k[1] for k in ks]), bc_type="natural"),
        CubicSpline(ts, np.array([k[2] for k in ks]), bc_type="natural"),
        CubicSpline(ts, [k[3] for k in ks], bc_type="natural"),
    )

def early(f: int) -> tuple[F64, F64, float]:
    """position relative to her, place of her feet on the screen, lens"""
    place, foot, focal = _path()
    return place(f), foot(f), float(focal(f))

def lens(f: int) -> tuple[F64, float]:
    """-> 4x4 matrix (camera looks along -Z, relative to the seed), focal length"""
    if f > 904:
        return flora_wave.lens(f, early)
    p, s, ls = early(f)
    m = plan11.aim(p, (0, 0, 0), ls, 2 * s[0] - 1, 1 - 2 * s[1])
    m[:3, 3] += (*HER, 0)
    return m, ls

def shoot(cam: bpy.types.Object, f: int) -> float:
    """keys the camera: before 897 seq.crane does it. -> how far away she is"""
    if f <= 896:
        p, d, ls = seq.crane(f)
        seq.set_cam(cam, f, p + Vector((*HER, 0)), d, ls)
        return p.length
    ms, ls = lens(f)
    m = Matrix(ms.tolist())
    seq.turn_cam(cam, m.to_quaternion())
    cam.location = m.translation
    bl.lens(cam).lens = ls
    _ = cam.keyframe_insert("location", frame=f)
    _ = cam.keyframe_insert("rotation_quaternion", frame=f)
    _ = bl.lens(cam).keyframe_insert("lens", frame=f)
    return math.dist(ms[:3, 3], (*HER, 1.0))

def attrs(ps: F64) -> dict[str, F64]:
    """how brightly a flower burns when it is far away (many embers, few bright ones)"""
    x, y = ps[:, 0], ps[:, 1]
    r = np.hypot(x - HER[0], y - HER[1])
    g = np.random.default_rng(77)
    lr = np.log(np.maximum(r, 1))

    def q(v: list[float]) -> F64:
        return np.interp(lr, np.log([34, 60, 110, 200, 382]), v)

    lum = np.exp(
        q([0, -0.10, -0.25, -0.75, -1.3]) + q([0, 0.45, 0.75, 0.80, 0.80]) * g.standard_normal(len(ps)).clip(-2.5, 2.6)
    ).clip(0.01, 5.0)
    keep = np.exp(
        np.interp(r, [0, 55, 80, 110, 150, 200, 300, 400], np.log([1, 1, 0.80, 0.52, 0.20, 0.07, 0.012, 0.004]))
    )
    # towards the horizon more and more flowers share one pixel (their number grows with the third power of the
    # distance): only a few may still shine, the rest is a breath of light
    lum = lum * np.where(g.random(len(ps)) < keep, 1.0, 0.045)
    j = q([0, 0.16, 0.55, 0.8, 1.2])
    # far away the strict lattice loosens a little, otherwise it reads as a net of lamps
    return {"lum": lum, "jx": j * g.standard_normal(len(ps)), "jy": j * g.standard_normal(len(ps))}

# --------------------------------------------- the gust: rings that leave her feet on the beats and half beats
RINGS: Final[list[tuple[float, float]]] = [(897.0, 0.75), (901.25, 1.0), (906.9, 0.85), (911.6, 1.15), (916.2, 0.90)]
# frame, strength; radius = V0 a + V1 a^2 after a frames
V0: Final[float] = 1.2
V1: Final[float] = 0.10

def when(r: F64) -> F64:
    return (-V0 + np.sqrt(V0 * V0 + 4 * V1 * np.asarray(r, float))) / (2 * V1)

def gust(g: G, x: X, y: X, fr: X) -> tuple[X, X, X, X, X, X]:
    """-> light, lift (m), lean (tangent of the angle outwards), unit vector outwards"""
    dx, dy = x - HER[0], y - HER[1]
    r = g.sqrt(dx * dx + dy * dy)
    k = 1.0 / g.max(r, 0.3)
    ls: Num = 0.0
    z: Num = 0.0
    t: Num = 0.0
    for t0, s in RINGS:
        a = g.max(fr - t0, 0.0)
        rs = a * V0 + a * a * V1
        q = r - rs
        on = (fr > t0) * g.step(0.0, 2.5, a)
        f = q / (rs * 0.020 + 0.8)
        b_ = q / (rs * 0.075 + 2.2)
        b = (
            g.m("MULTIPLY", g.exp(g.max(f, 0.0) * g.max(f, 0.0) * -1.0), g.exp(g.min(b_, 0.0) * g.min(b_, 0.0) * -1.0))
            * on
            * s
        )
        back = g.exp((b_ + 2.1) * (b_ + 2.1) * -1.0) * on * s
        ls = b * g.exp(rs * -0.0075) + ls
        z = b * g.min(rs * 0.022 + 0.06, 1.25) + z
        t = b * 0.85 - back * 0.22 + t
    if not isinstance(ls, X):
        raise ValueError("a gust without rings")
    return ls, z * g.step(0.6, 3.2, r), t * g.step(0.3, 1.6, r), dx * k, dy * k, r

def heave(g: G, p: X, at: Named) -> tuple[X, X, X, X]:
    """hook of worlds.flowers, f897-910: position, axis, how pale, how bright"""
    fr = g.frame()
    ls, z, t, ux, uy, r = gust(g, p.x, p.y, fr)
    k = g.step(897.0, 905.0, fr)
    n = g.norm(g.xyz(ux * t, uy * t, 1.0))
    pos = g.xyz(p.x + at("jx"), p.y + at("jy"), p.z + z)
    far = g.step(45.0, 110.0, r)
    return (
        pos,
        n,
        ls * 0.22,
        at("lum")
        * pool(g, r, k)
        * (1.0 - k * 0.38)
        * (ls * (far * 6.5 + 2.2) + 1.0)
        * g.mix(1.0, born(g, fr, at), far),
    )

def pool(g: G, r: X, k: Num) -> X:
    return 1.0 - k * 0.80 * g.step(8.5, 2.2, r)  # dark round her

def born(g: G, fr: X, at: Named) -> X:
    # far away nothing flashes when it opens: the field has always been there
    return 1.0 / (1.0 + g.exp(g.max((fr - at("tb")) / at("dur"), 0.0) * -2.6) * 2.6)

# ----------------------------------------------------------------- night, and the light that ends it
NIGHT: Final[list[tuple[int, float]]] = [(879, 0.0), (893, 1.0)]
D_NIGHT: Final[float] = 235.0
E_NIGHT: Final[float] = 1.6
# from the violet night to the orange of the wave
DAWN: Final[list[tuple[int, float]]] = [(903, 0.0), (906, 0.10), (909, 0.36), (912, 0.72), (915, 0.94), (918, 1.0)]
SHUT: Final[list[tuple[int, float]]] = [
    (896, 0.5),
    (903, 0.30),
    (908, 0.16),
    (912, 0.10),
    (916, 0.09),
    (920, 0.11),
    (924, 0.14),
]

def shutter() -> None:
    """long blades while the lens hangs over the field, short ones on the way down: every flower stays a flower"""

    def pre(f: int) -> None:
        scene().render.motion_blur_shutter = float(np.interp(f, [k for k, _ in SHUT], [v for _, v in SHUT]))

    opus_lib.PRE.append(pre)

def dial(g: G, name: str, keys: Keys) -> X:
    if name not in g.known:
        g.known[name] = keyed(g, keys, name)
    return g.known[name]

def night(g: G) -> X:
    return dial(g, "night", NIGHT)

def dawn(g: G) -> X:
    return dial(g, "dawn", DAWN)

# the sky behind the wave: degrees above the horizon, colour
FIRE: Final[list[tuple[float, Point]]] = [
    (-6, (0.40, 0.120, 0.018)),
    (0, (0.56, 0.172, 0.026)),
    (3, (0.47, 0.140, 0.021)),
    (8, (0.255, 0.072, 0.013)),
    (16, (0.092, 0.027, 0.0085)),
    (28, (0.032, 0.0110, 0.0062)),
    (60, (0.010, 0.0050, 0.0055)),
]
MIST: Final[tuple[float, float, float, float]] = (0.50, 0.152, 0.023, 1)  # what far things sink into then

def haze(old: Haze) -> Fog:
    """the amber haze of the first frames, then a blue violet one that swallows the field, with a bank of mist that
    lies in the low places; at last the glowing one of the wave -> function (g, shader) -> shader"""

    def fog(g: G, sh: X) -> X:
        d = g.cam("View Distance")
        k = night(g)
        w = dawn(g)
        z = g.geo("Position").z
        a = 1.0 - g.exp(-((d / old.depth_in(g)) ** old.power))
        b = 1.0 - g.exp(-((d / D_NIGHT) ** E_NIGHT))
        m = g.exp(g.max(z - 1.0, 0.0) * -0.16) * (1.0 - g.exp(-((d / 125.0) ** 2.0))) * 0.38
        b = 1.0 - (1.0 - b) * (1.0 - m)
        c = 1.0 - g.exp(-((d / 430.0) ** 1.7))
        n = g.exp(g.max(z, 0.0) * -0.13) * g.step(46.0, 120.0, d) * 0.26
        c = 1.0 - (1.0 - c) * (1.0 - n)  # a breath of light over the foot of the wave
        amber = g.emission(old.color, old.glow_in(g))
        violet = g.emission(g.mix((0.024, 0.0195, 0.056, 1), (0.050, 0.036, 0.098, 1), m * 2.0), 1.0)
        fire = g.emission(MIST, 1.0)
        return g.mixsh(g.mix(g.mix(a, b, k), c, w), sh, g.mixsh(w, g.mixsh(k, amber, violet), fire))

    return fog

def sun_dir(el: float = 15.5, az: float = -17.5) -> tuple[float, float, float]:
    a, e = math.radians(az), math.radians(el)
    # on the last frame it stands where the sun of S11 will stand in the picture, just above the edge of the wave
    return (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))

def sky(stops: Sequence[tuple[float, Point]], keys: Keys) -> G:
    """amber gradient of the first frames -> deep night: violet haze on the horizon, a few long clouds -> deep orange
    brown with the light of the coming sun behind the wave.
    No line of light on the mathematical horizon: the field ends at 382 m, a good degree below it, so on f912-915 such
    a line hangs in the sky as a straight bar"""
    nt = tree(bl.world())
    nt.nodes.clear()
    g = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    d = g.norm(g.tc("Generated"))
    el = g.asin(g.clamp(d.z, -1, 1)) * (180 / math.pi)

    def ramp(ss: Sequence[tuple[float, Point]]) -> X:
        return g.ramp(g.line(ss[0][0], ss[-1][0], el), [((e - ss[0][0]) / (ss[-1][0] - ss[0][0]), c) for e, c in ss])

    amber = ramp(stops)
    ns = [
        (-6, (0.024, 0.0195, 0.056)),
        (0, (0.050, 0.036, 0.098)),
        (2.5, (0.040, 0.031, 0.090)),
        (8, (0.0200, 0.0180, 0.0590)),
        (20, (0.0075, 0.0075, 0.0290)),
        (55, (0.0020, 0.0020, 0.0100)),
    ]
    n = ramp(ns)
    az = g.atan2(d.x, d.y) * (180 / math.pi)
    cl = g.noise(g.xyz(az * 0.045, el * 0.33, 3.7), 1.0, detail=5, rough=0.58, dist=0.6)
    cl = g.step(0.47, 0.74, cl) * g.step(1.2, 5.0, el) * g.step(40.0, 14.0, el)
    n = n + g.xyz(0.030, 0.0205, 0.050) * cl
    c = g.max(g.dot(d, sun_dir()), 0.0)
    long_ = g.noise(g.xyz(az * 0.030, el * 0.42, 9.1), 1.0, detail=6, rough=0.6, dist=0.8)
    band = g.step(0.42, 0.72, long_) * g.step(1.0, 7.0, el) * g.step(34.0, 12.0, el)
    s = (
        g.xyz(1.0, 0.66, 0.32) * (g.pow(c, 1500.0) * 1.6)
        + g.xyz(1.0, 0.50, 0.17) * (g.pow(c, 170.0) * 0.62)
        + g.xyz(1.0, 0.40, 0.105) * (g.pow(c, 42.0) * 0.30)
        + g.xyz(0.95, 0.34, 0.075) * (g.pow(c, 11.0) * 0.22)
    )
    f = ramp(FIRE)
    f = f * (1.0 - band * 0.30) + g.xyz(0.16, 0.050, 0.011) * (band * g.pow(c, 5.0))
    f = f + s * keyed(g, [(911, 0.0), (914, 0.16), (917, 0.45), (920, 0.80), (923, 1.0)], "sun")
    b = nt.nodes.new("ShaderNodeBackground")
    g.put(b.inputs[0], g.mix(g.mix(amber * keyed(g, keys), n, night(g)), f, dawn(g)))
    g.put(b.inputs[1], 1.0)
    _ = g.link(b.outputs[0], o.inputs[0])
    return g

def grain_mat(name: str, fog: Fog, level: float = 1.7) -> bpy.types.Material:
    """a flower that is too far away to be a flower"""
    m, g, done = shader(name)
    hue = g.sat(g.attr("hue"))
    c = g.mix(flora.rgba("#FF8A2A"), flora.rgba("#FFDFAE"), hue * 0.85)
    material_cycles(m).emission_sampling = "NONE"
    return done(fog(g, g.emission(c, g.attr("glow") * level)))

def water(fog: Fog, name: str = "night_water") -> bpy.types.Object:
    """black water under the lights; it carries the rings"""
    _m, g, done = shader(name)
    p = g.geo("Position")
    no = g.noise(p * (0.8, 1.0, 1.0), 0.7, detail=5, rough=0.55, w=g.frame() * 0.02)
    bu = g.node("ShaderNodeBump")
    put(bu.inputs["Strength"], 1.0)
    put(bu.inputs["Distance"], 1.0)
    g.put(bu.inputs["Height"], no * 0.05)
    nn = X(g, bu.outputs[0])
    gl = g.call("ShaderNodeBsdfGlossy", {"Color": (0.95, 0.93, 0.92, 1), "Roughness": 0.05, "Normal": nn})
    fs = g.node("ShaderNodeFresnel")
    put(fs.inputs[0], 1.33)
    _ = g.link(nn.s, fs.inputs["Normal"])
    f = (
        g.sat(X(g, fs.outputs[0]) * 1.1 + 0.04)
        * g.step(110.0, 40.0, g.cam("View Distance"), (0.35, 1.0))
        * g.mix(1.0, 0.30, dawn(g))
    )
    mat = done(
        fog(g, g.mixsh(f, g.emission(g.mix((0.0016, 0.0012, 0.0024, 1), (0.020, 0.0062, 0.0022, 1), dawn(g)), 1.0), gl))
    )
    xy, nr, na = fan_grid(HER[0], HER[1] - 8, 90, 180, 0.25, 1500, 820, 1100)
    me = grid_mesh(name, xy, nr, na, mat)
    o = opus_lib.obj(name, me)
    _t, g, geo, fin = geonodes(name + "_gn")
    p = g.pos()
    _ls, z, _ts, _ux, _uy, _r = gust(g, p.x, p.y, g.frame())
    _ = attach(o, fin(g.setpos(geo, g.xyz(p.x, p.y, z * 0.8 - 0.035))))
    _ = no_blur(o)
    for f_, h in ((896, True), (897, False)):
        o.hide_render = h
        _ = o.keyframe_insert("hide_render", frame=f_)
    return o

# ----------------------------------------------------------------- the wave
KF: Final[range] = range(RISE, flora_wave.F1 + 2)

def show(o: bpy.types.Object, a: int) -> bpy.types.Object:
    """in the picture from film frame a on"""
    for f, h in ((a - 1, True), (a, False)):
        o.hide_render = h
        _ = o.keyframe_insert("hide_render", frame=f)
    return o

def tween(g: G, name: str, kind: str = "FLOAT_VECTOR") -> X:
    """value of the attribute name<frame> between two film frames"""
    fr = g.clamp(g.frame(), float(KF[0]), float(KF[-1]))
    s: X | None = None
    for k in KF:
        v = g.named(f"{name}{k}", kind) * g.max(1.0 - g.abs(fr - float(k)), 0.0)
        s = v if s is None else s + v
    if s is None:
        raise ValueError("no frames to go between")
    return s

def table(objs: Sequence[bpy.types.Object]) -> dict[str, F32]:
    """the flowers of worlds.flowers() with everything they know about themselves"""
    ts: dict[str, list[F32]] = {}
    for o in objs:
        me = mesh(o)
        n = len(me.vertices)
        co = np.empty(n * 3, "f4")
        bl.read(me.vertices, "co", co)
        ts.setdefault("co", []).append(co.reshape(-1, 3))
        for k in ("tb", "dur", "spin", "tx", "ty", "sz", "hu", "rr", "kd", "op", "wi", "lu", "lum", "jx", "jy"):
            v = np.empty(n, "f4")
            bl.read(bl.layer_of(me, k).data, "value", v)
            ts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in ts.items()}

def far_mat(fog: Fog, name: str = "flower_far", level: float = 1.0) -> bpy.types.Material:
    """the flowers of the wave: 5 to 26 pixels large. From so far away one does not see the lamp in the heart any more
    but the whole flower alight: the petals carry the light out to their tips (deep orange, gold where it is pale),
    darker where one lies in front of the other"""
    m, g, done = shader(name)

    def ins(n: str) -> X:
        return g.attr(n, kind="INSTANCER")

    u = g.attr("pu")
    ao = g.attr("ao")
    pid = g.attr("pid")
    hue = g.sat(ins("hue"))
    glow = ins("glow")
    back = g.geo("Backfacing")
    k = g.sat(u)
    c = g.mix(
        a=g.mix(flora.rgba("#FF8428"), flora.rgba("#F4560E"), k * 0.85),
        b=g.mix(flora.rgba("#FFD592"), flora.rgba("#FFB455"), k * 0.8),
        f=hue,
    )
    e = (0.52 + 1.10 * g.exp(k * -2.1)) * (0.46 + 0.60 * ao) * (0.74 + 0.52 * pid) * (1.0 - back * 0.45)
    h = u < -0.5
    x = -u - 1.0
    ring = g.step(0.40, 0.72, x) * g.step(1.08, 0.92, x)
    sh = g.mixsh(
        f=h,
        a=g.emission(c, e * glow * level),
        b=g.emission(
            col=g.mix(flora.rgba("#FFB455"), flora.rgba("#FFE3B0"), g.max(ring * 0.8, hue)),
            strength=(1.15 + ring * 0.9) * glow * level,
        ),
    )
    material_cycles(m).emission_sampling = "NONE"
    return done(fog(g, sh))

def rise(
    fs: Field,
    fog: Fog,
    dots: bpy.types.Material,
    size: float = 0.66,
    name: str = "rise",
) -> list[bpy.types.Object]:
    """the same flowers from f911 on. Position, axis and light of every one are worked out for every frame by
    flora_wave.py and handed over as attributes; in the first of these frames they are exactly where the others were.
    Two things can draw a thin bright line along the horizon: a grain alone (size 3) that is brighter than petals and
    grain together (size 2), so that the border between the sizes shows; and the rim of the field, which
    opens as late as f910-914, as a ring of buds, upright and flashing. So the light of both sizes is matched (.33 and
    .46), and far away a flower comes fully open"""
    ts = table(fs.objects)
    ps = ts["co"].astype(float)
    n = len(ps)
    a_all: dict[str, F32] = {}
    px = np.zeros(n)
    see = np.zeros(n, bool)
    rn = np.random.default_rng(923)
    wide = 1920.0
    for f in KF:
        o_, n_, u, h = flora_wave.lift(ps, f)
        a, b, c = flora_wave.light(ps, o_, u, h, f)
        a_all[f"p{f}"], a_all[f"q{f}"], a_all[f"l{f}"] = (
            o_.astype("f4"),
            n_.astype("f4"),
            np.stack([a, b, c], 1).astype("f4"),
        )
        if f <= 923:
            m, items = lens(f)
            sx, sy, z = flora_wave.screen(m, items, o_)
            ok = (z > 0.3) & (sx > -0.06) & (sx < 1.06) & (sy > -0.10) & (sy < 1.12) & ~((u < 3.2) & (h > 9.0))
            see |= ok
            px = np.maximum(
                px,
                np.where(ok, size * 2 / np.maximum(np.linalg.norm(o_ - m[:3, 3], axis=1), 0.1) * items / 36 * wide, 0),
            )
    ts["lw"] = (0.84 * np.exp(0.46 * rn.standard_normal(n).clip(-2.0, 2.0))).astype("f4")
    lod = np.select([px >= 130, px >= 26, px >= 5.0], [0, 1, 2], 3)
    old = np.concatenate([np.full(len(mesh(o).vertices), int(o.name[-1])) for o in fs.objects])
    ts["new"] = (old == 3).astype("f4")
    sizes = [int((see & (lod == k)).sum()) for k in range(4)]
    say("rise", n, "flowers,", int(see.sum()), "in the picture, by size", sizes)
    out: list[bpy.types.Object] = []
    fars = far_mat(fog)
    for l_ in range(4):
        q = see & (lod == l_)
        if not q.any():
            continue
        k = 24 if l_ < 2 else 12
        o = pointcloud(
            name=f"{name}_L{l_}",
            ps=ps[q],
            attrs={**{a: v[q] for a, v in ts.items() if a != "co"}, **{a: v[q] for a, v in a_all.items()}},
        )
        _t, g, geo, fin = geonodes(f"{name}_gn{l_}")
        fr = g.frame()
        at = g.named
        age = (fr - at("tb")) / at("dur")
        geo = g.delete(geo, g.m("LESS_THAN", age, 0.0))
        p_ = g.pos()
        age = g.mix(
            a=age,
            b=g.max(age, 1.7),
            f=g.step(45.0, 110.0, g.sqrt((p_.x - HER[0]) * (p_.x - HER[0]) + (p_.y - HER[1]) * (p_.y - HER[1]))),
        )
        st = back_out_x(g, g.sat((age - 0.24) / 0.76)) * at("op")
        gr = g.step(-0.08, 0.42, age)
        glow = (1.0 + 2.6 * g.exp(g.max(age, 0.0) * -2.6)) * at("lu")
        for tk, sp_, wd, ga in fs.pulses:
            x = (at("rr") - (fr - tk) * sp_) / wd
            glow = glow + g.exp(-(x * x)) * ga * g.exp(g.max(fr - tk, 0.0) * -0.07) * (fr > tk)
        ls, zs, t_, ux, uy, r = gust(g, p_.x, p_.y, fr)
        p, ax, li = tween(g, "p"), tween(g, "q"), tween(g, "l")
        w = li.z
        still = 1.0 - w
        op = g.step(float(RISE) - 0.2, float(RISE) + 5.0, fr)
        far = g.step(45.0, 110.0, r)
        nrm = g.norm(ax + g.xyz(ux * t_ * still, uy * t_ * still, 0.0))
        lum = g.mix(at("lum"), at("lw"), g.max(op, w))
        gain = (
            lum
            * pool(g, r, 1.0)
            * g.mix(0.62, 0.92, op)
            * (ls * (far * 6.5 + 2.2) * g.mix(1.0, 0.45, op) * still + 1.0)
            * g.mix(1.0, born(g, fr, at), far)
            * li.x
        )
        glow = (glow + ls * 0.57 * still) * gain
        geo = g.store(
            geo=geo,
            name="glow",
            v=glow * g.mix(g.mix(1.0, 0.46 if l_ == 2 else 0.33, op), 1.0, g.sat(w * 1.4)) if l_ > 1 else glow,
        )
        geo = g.store(geo, "hue", g.mix(g.mix(at("hu"), 1.6, ls * 0.22 * still), 1.15, li.y))
        geo = g.store(geo, "age", age)
        geo = g.store(geo, "wilt", at("wi"))
        geo = g.store(geo, "open", st)
        geo = g.setpos(
            geo=geo,
            p=p
            + g.xyz(at("jx") * g.mix(1.0, 0.46, w), at("jy") * g.mix(1.0, 0.46, w), 0.0)
            + nrm * (zs * still)
            + g.xyz(0.0, 0.0, (gr - 1.0) * 0.09 + 0.018 * g.sin(fr * 0.11 + at("spin") * 3.0)),
        )
        far_light: X | None = None
        if l_:
            d = g.dist(g.pos(), camera_pos(g))
            gq = g.store(
                geo=geo,
                name="rad",
                v=(d * 0.00025 + 0.074)
                * g.pow(g.clamp(at("lu") * lum, 0.12, 3.0), 0.32)
                * g.sat(gr)
                * g.step(16.0, 42.0, d)
                * g.mix(1.0, 0.70, op),
            )
            mp = g.node("GeometryNodeMeshToPoints")
            _ = g.link(gq.s, mp.inputs[0])
            g.put(mp.inputs["Radius"], g.named("rad"))
            far_light = g.setmat(X(g, mp.outputs[0]), dots)
            if l_ == 3:
                _ = attach(o, fin(far_light))
                _ = no_blur(o)
                out.append(show(o, RISE))
                continue
        rot = g.call("FunctionNodeEulerToRotation", {0: g.xyz(at("tx"), at("ty"), at("spin"))})
        al = g.node("FunctionNodeAlignRotationToVector", axis="Z")
        g.put(al.inputs["Vector"], nrm)
        _ = g.link(rot.s, al.inputs["Rotation"])

        def plant(src: str, scale: X, index: X | None = None) -> X:
            ip = g.node("GeometryNodeInstanceOnPoints")
            ci = g.node("GeometryNodeCollectionInfo")
            put(ci.inputs[0], bpy.data.collections[src])
            put(ci.inputs["Separate Children"], True)
            put(ci.inputs["Reset Children"], True)
            _ = g.link(geo.s, ip.inputs["Points"])
            _ = g.link(ci.outputs[0], ip.inputs["Instance"])
            put(ip.inputs["Pick Instance"], True)
            g.put(ip.inputs["Instance Index"], index if index is not None else 0)
            g.put(ip.inputs["Scale"], scale)
            _ = g.link(al.outputs[0], ip.inputs["Rotation"])
            return X(g, ip.outputs[0])

        # far away the petals were drawn in; while it grows light they open to their full size
        s_ = (
            g.max(gr, 0.05)
            * at("sz")
            * g.mix(
                a=g.mix(1.0, g.mix(0.30, 0.0, at("new")), g.step(20.0, 62.0, g.dist(g.pos(), camera_pos(g)))),
                b=1.0,
                f=g.max(op, g.sat(w * 1.6)),
            )
        )
        x = plant(f"flowers_st{l_}", s_, g.floor(g.clamp(st / 1.12, 0, 1) * (k - 1.0) + 0.5) + at("kd") * float(k))
        if l_ == 2:
            x = g.setmat(x, fars)
        if l_ == 0:
            x = g.join(x, plant("flowers_heart", s_ * g.mix(0.66, 1.0, g.sat(st * 1.4))))
        _ = attach(o, fin(g.join(x, far_light) if far_light else x))
        _ = no_blur(o)
        out.append(show(o, RISE))
    return out

def body(fog: Fog, name: str = "flower_wave", nx: int = 640, nu: int = 210) -> bpy.types.Object:
    """the ground that stands up with the flowers: dark amber water, thin and full of light where the edge of the lip
    hangs in front of the sun"""
    ss = {f: flora_wave.sheet(f, nx, nu, (-300.0, 260.0), 0.55) for f in KF}
    xy = np.zeros((nx * nu, 2))
    m, g, done = shader(name)
    e = g.attr("lit")
    ps = g.geo("Position")
    st = g.noise(g.xyz(g.attr("u") * 0.9, ps.x * 0.55, 1.0), 1.0, detail=4, rough=0.62)
    lit = g.mix((0.030, 0.0085, 0.0028, 1), (1.0, 0.33, 0.052, 1), g.sat(e * (0.35 + 0.95 * st)))
    _ = done(fog(g, g.emission(lit, g.mix(0.9, 1.25, e))))
    material_cycles(m).emission_sampling = "NONE"
    me = grid_mesh(name, xy, nx, nu, m)
    for f, (p, u) in ss.items():
        bl.fill(bl.layer(me, f"p{f}", "FLOAT_VECTOR", "POINT").data, "vector", p.astype("f4").ravel())
        h = flora_wave.state(np.linspace(-300, 260, nx), f)[1]
        on = np.clip(h / 24.0, 0, 1)[:, None]
        d = p - np.array([4.0, -21.0, 4.0])
        az = np.arctan2(d[..., 0], d[..., 1]) - math.atan2(flora_wave.SUN[0], flora_wave.SUN[1])
        burn = (
            (np.exp(-(((u - 8.4) / 1.5) ** 2)) * 0.9 + 0.28 * flora_wave.ss(12.5, 8.5, u) * flora_wave.ss(3.0, 5.0, u))
            * on
            * (0.65 + 0.6 * np.exp(-((az / 0.34) ** 2)))
        )
        bl.fill(bl.layer(me, f"e{f}", "FLOAT", "POINT").data, "value", burn.astype("f4").ravel())
    bl.fill(bl.layer(me, "u", "FLOAT", "POINT").data, "value", ss[923][1].astype("f4").ravel())
    o = opus_lib.obj(name, me)
    _t, g, geo, fin = geonodes(name + "_gn")
    geo = g.store(geo, "lit", tween(g, "e", "FLOAT"))
    _ = attach(o, fin(g.setpos(geo, tween(g, "p"))))
    _ = no_blur(o)
    return show(o, RISE)

# ----------------------------------------------------------------- what the wind takes along
def clear_lens(o: bpy.types.Object, near: float = 3.2) -> None:
    """the petals of seq.petals that drift up round her stay; those that would swim right in front of the lens on its
    way down, and all that seq.petals tears off the crest of the field (cr), never appear"""
    me = mesh(o)
    n = len(me.vertices)

    def g(k: str) -> F32:
        v = np.empty(n, "f4")
        bl.read(bl.layer_of(me, k).data, "value", v)
        return v

    ps = np.empty(n * 3, "f4")
    bl.read(me.vertices, "co", ps)
    ps = ps.reshape(-1, 3)
    tb, cr, r1, r2, r3 = [g(k) for k in ("tb", "cr", "r1", "r2", "r3")]
    bad = cr > 0.5
    for f in range(900, 925):
        t = np.maximum(f - tb, 0) / 24
        qs = np.stack(
            [ps[:, 0] + (r2 - 0.5) * 1.2 * t, ps[:, 1] + (r3 - 0.5) * 1.2 * t, 0.2 + (0.55 + r1 * 0.9) * t], 1
        )
        c = lens(f)[0][:3, 3]
        bad |= (np.linalg.norm(qs - c, axis=1) < near) & (f > tb)
    tb[bad] = 1e9
    bl.fill(bl.layer_of(me, "tb").data, "value", tb)

def dust_mat(fog: Fog, name: str = "gust_dust") -> bpy.types.Material:
    if m := bl.find(bpy.data.materials, name):
        return m
    m, g, done = shader(name)
    c = g.mix(flora.rgba("#FF9A34"), flora.rgba("#FFE6BC"), g.attr("rr"))
    material_cycles(m).emission_sampling = "NONE"
    return done(fog(g, g.emission(c, g.attr("lum"))))

def petal_src(fog: Fog) -> bpy.types.Collection:
    if c := bl.find(bpy.data.collections, "gust_src"):
        return c
    # nobody wears it: petal_card makes its own, in the amber air of the first frames
    _ = flora.loose_mat("gust_petal", haze=fog, glow=True, level=1.9)
    return hidden("gust_src", [bpy.data.objects.new("gust0", flora.petal_card("gust0"))])

def torn(fog: Fog, n: tuple[int, int, int] = (2400, 7000, 1100), seed: int = 91) -> None:
    """petals and dust of light torn off by the rings, dust that hangs in the air above the field"""
    rs = np.random.default_rng(seed)
    np_, nd, na = n
    tw = 2 * math.pi

    def ring(m: int, r0: float, r1: float, p: float) -> tuple[F64, F64, F64, F64, F64]:
        r = r0 + (r1 - r0) * rs.random(m) ** p
        k = rs.choice(len(RINGS), m, p=[0.14, 0.22, 0.22, 0.26, 0.16])
        tb = np.array([q[0] for q in RINGS])[k] + when(r) + rs.uniform(-0.4, 1.6, m)
        th = rs.uniform(0, tw, m)
        return r, th, tb, HER[0] + r * np.cos(th), HER[1] + r * np.sin(th)

    def fly(g: G, at: Named, a: X, drag: float = 2.0) -> X:
        """seconds after the birth -> displacement: thrown out and up, slowed by the air, fluttering"""
        s = (1.0 - g.exp(a * -drag)) * (1.0 / drag)
        w = g.sin(a * 7.0 + at("r1") * tw) * 0.16
        v = g.cos(a * 6.0 + at("r2") * tw) * 0.16
        return g.xyz(at("vx") * s + w * a * 2.0, at("vy") * s + v * a * 2.0, at("vz") * s - a * a * 0.35)

    # petals
    r, th, tb, x, y = ring(np_, 1.2, 62.0, 1.25)
    vo = rs.uniform(3.0, 9.0, np_) + r * 0.05
    vz = 1.2 + 7.5 * rs.random(np_) ** 1.7 + r * 0.03
    o = pointcloud(
        name="gust_petals",
        ps=np.stack([x, y, 0 * x + 0.22], 1),
        attrs={
            "tb": tb,
            "vx": vo * np.cos(th),
            "vy": vo * np.sin(th),
            "vz": vz,
            "r1": rs.random(np_),
            "r2": rs.random(np_),
            "r3": rs.random(np_),
            "sz": rs.uniform(0.075, 0.15, np_) * (1 + 0.012 * r),
        },
    )
    _t, g, geo, fin = geonodes("gust_petals_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", fr > at("tb"))
    geo = g.store(geo, "glow", 0.75 + g.exp(a * -4.5) * 1.6)
    geo = g.setpos(geo, offset=fly(g, at, a))
    geo = g.delete(geo, g.named("on") < 0.5)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    put(ci.inputs[0], petal_src(fog))
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    g.put(ip.inputs["Scale"], at("sz") * g.step(0.0, 0.10, a) * g.step(3.5, 8.5, g.dist(g.pos(), camera_pos(g))))
    g.put(
        sock=ip.inputs["Rotation"],
        v=g.call(
            t="FunctionNodeEulerToRotation",
            ins={
                0: g.xyz(
                    x=at("r1") * tw + a * 9.0 * (at("r2") - 0.3),
                    y=at("r2") * tw + a * 8.0 * (at("r3") - 0.4),
                    z=at("r3") * tw + a * 6.0,
                )
            },
        ),
    )
    _ = attach(o, fin(X(g, ip.outputs[0])))
    _ = no_blur(o)
    # dust: torn off by the rings, and hanging in the air
    r, th, tb, x, y = ring(nd, 1.0, 118.0, 0.85)
    vo = rs.uniform(2.0, 10.0, nd) + r * 0.05
    vz = 1.0 + rs.gamma(1.6, 2.2, nd) + r * 0.045
    a_all = [
        np.stack([x, y, 0 * x + 0.25], 1),
        tb,
        vo * np.cos(th),
        vo * np.sin(th),
        vz,
        np.exp(rs.normal(-0.1, 0.75, nd)),
        rs.uniform(12, 34, nd),
    ]
    y1 = rs.uniform(6, 150, na)
    x1 = rs.uniform(-1, 1, na) * (20 + y1 * 1.0)
    z1 = 1.0 + rs.gamma(1.5, 0.085, na) * y1
    bs = [
        np.stack([x1, y1, z1], 1),
        rs.uniform(901, 917, na),
        rs.normal(0, 1.0, na),
        rs.uniform(0.5, 2.5, na),
        rs.uniform(0.4, 2.6, na),
        np.exp(rs.normal(-0.55, 0.7, na)),
        np.full(na, 90.0),
    ]
    ps, tb, vx, vy, vz, lu, li = [np.concatenate(q) for q in zip(a_all, bs)]
    m = len(ps)
    mt = dust_mat(fog)
    o = pointcloud(
        name="gust_dust",
        ps=ps,
        attrs={
            "tb": tb,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "lu": lu,
            "life": li,
            "r1": rs.random(m),
            "r2": rs.random(m),
            "rr": rs.random(m) ** 1.6,
        },
        mat=mt,
    )
    _t, g, geo, fin = geonodes("gust_dust_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    u = a * 24.0 / at("life")
    geo = g.store(geo, "on", (fr > at("tb")) * (u < 1.0))
    pos = g.pos() + fly(g, at, a, 1.6)
    d = g.dist(pos, camera_pos(g))
    geo = g.store(
        geo=geo,
        name="lum",
        v=at("lu")
        * g.step(3.0, 7.0, d)
        * g.step(0.0, 0.06, u)
        * g.step(1.0, 0.35, u)
        * (1.6 + g.exp(a * -5.0) * 3.0)
        * (0.75 + 0.5 * g.sin(a * 19.0 + at("r1") * tw)),
    )
    geo = g.store(geo, "rad", g.max(d * 0.00036, 0.0045) * (0.75 + at("r2") * 0.6))
    geo = g.setpos(geo, pos)
    geo = g.delete(geo, g.named("on") < 0.5)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], g.named("rad"))
    _ = attach(o, fin(g.setmat(X(g, mp.outputs[0]), mt)))
    _ = no_blur(o)

def spindrift(fog: Fog, n: tuple[int, int] = (5200, 15000), seed: int = 57) -> None:
    """petals and sparks that stream off the edge of the wave. They fly in the frame of the wave (it rises six metres
    a frame, nothing that is thrown off keeps up with it otherwise): blown up and back over the crest and along it,
    and torn forward off the lip"""
    rs = np.random.default_rng(seed)
    tw = 2 * math.pi

    def cloud(m: int, lip: float, t0: float) -> tuple[F64, F64, dict[str, F32], Bools, F64]:
        x_all = rs.uniform(-235, 205, m)
        x_all = x_all + 7 * np.sin(x_all / 9.0 + 1) + 3 * np.sin(x_all / 3.7)
        x_all = np.where(rs.random(m) < 0.35, rs.normal(55, 45, m), x_all)
        tb = t0 + (924.4 - t0) * rs.random(m) ** 0.75
        front = rs.random(m) < lip
        u0 = np.where(front, rs.normal(9.0, 0.5, m), rs.uniform(4.2, 8.6, m))
        vx = np.where(front, rs.normal(4, 6, m), rs.normal(22, 12, m))
        vy = np.where(front, -rs.uniform(8, 34, m), rs.uniform(6, 46, m))
        vz = np.where(front, rs.normal(2, 9, m), 10 + rs.gamma(2.2, 11.0, m))
        s_all: dict[str, F32] = {}
        for f in KF:
            yc, h, st = flora_wave.state(x_all, f)
            arc = flora_wave.table()
            i = np.clip((st * (flora_wave.NS - 1)).round().astype(int), 0, flora_wave.NS - 1)
            d = np.array([np.interp(-float(u), -arc.u[j], arc.g) for u, j in zip(u0, i)])
            x, z, _u, _dx, _dz = flora_wave.section(st, d)
            a = np.maximum(f - tb, 0) / 24.0
            s = (1 - np.exp(-2.2 * a)) / 2.2
            k = np.clip(h / 40.0, 0.15, 1.1)
            fl = np.sin(a * 9 + x_all) * 0.5
            s_all[f"p{f}"] = np.stack(
                [
                    HER[0] + x_all + vx * s * k + fl,
                    HER[1] + yc - x * h + vy * s * k,
                    z * h + vz * s * k - np.where(front, 14.0, 4.0) * a * a,
                ],
                1,
            ).astype("f4")
        return x_all, tb, s_all, front, rs.random((4, m))

    _xs, tb, ss, front, r = cloud(n[0], 0.45, 914.5)
    own: F64 = r[2]
    glow = np.where(front, 1.5 + 1.6 * own, 2.4 + 3.2 * own)
    o = pointcloud(
        name="crest_petals",
        ps=ss[f"p{KF[0]}"],
        attrs={
            "tb": tb,
            "r1": r[0],
            "r2": r[1],
            "r3": r[2],
            "sz": 0.34 + 0.75 * r[3] ** 2.2,
            "gl": glow,
            **ss,
        },
    )
    _t, g, geo, fin = geonodes("crest_petals_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", fr > at("tb"))
    geo = g.store(geo, "glow", at("gl"))
    geo = g.setpos(geo, tween(g, "p"))
    geo = g.delete(geo, g.named("on") < 0.5)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    put(ci.inputs[0], petal_src(fog))
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    g.put(ip.inputs["Scale"], at("sz") * g.step(0.0, 0.05, a))
    g.put(
        sock=ip.inputs["Rotation"],
        v=g.call(
            t="FunctionNodeEulerToRotation",
            ins={
                0: g.xyz(
                    x=at("r1") * tw + a * 9.0 * (at("r2") - 0.3),
                    y=at("r2") * tw + a * 8.0 * (at("r3") - 0.4),
                    z=at("r3") * tw + a * 6.0,
                )
            },
        ),
    )
    _ = attach(o, fin(X(g, ip.outputs[0])))
    _ = no_blur(o)
    _ = show(o, RISE)
    _xs, tb, ss, front, r = cloud(n[1], 0.25, 913.5)
    o = pointcloud(
        name="crest_dust",
        ps=ss[f"p{KF[0]}"],
        attrs={
            "tb": tb,
            "r1": r[0],
            "r2": r[1],
            "rr": r[2] ** 1.3,
            "lu": np.exp(0.35 + 0.75 * (r[3] * 2 - 1) * 1.5),
            "life": 6 + 16 * r[1],
            **ss,
        },
        mat=dust_mat(fog),
    )
    _t, g, geo, fin = geonodes("crest_dust_gn")
    at = g.named
    fr = g.frame()
    u = (fr - at("tb")) / at("life")
    geo = g.store(geo, "on", (u > 0.0) * (u < 1.0))
    pos = tween(g, "p")
    d = g.dist(pos, camera_pos(g))
    geo = g.store(geo, "lum", at("lu") * g.step(1.0, 0.3, u) * 2.2)
    geo = g.store(geo, "rad", d * 0.00042 * (0.6 + at("r2") * 0.9))
    geo = g.setpos(geo, pos)
    geo = g.delete(geo, g.named("on") < 0.5)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], g.named("rad"))
    _ = attach(o, fin(g.setmat(X(g, mp.outputs[0]), dust_mat(fog))))
    _ = no_blur(o)
    _ = show(o, RISE)
