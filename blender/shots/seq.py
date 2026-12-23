from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
import hashlib
import math
import os
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final, NamedTuple, cast, final

from blender.lib.opus_lib import FPS, obj
from blender.lib.shot import Shot, ease
from blender.shots.flora import AMBER, Haze, Keys
from blender.shots.ndsl import G, Num, X, attach, geonodes, lin, shader
from blender.shots.worlds import (
    GOLD_STARS,
    INK,
    Comp,
    Ring,
    Sea,
    Turn,
    camera_pos,
    crest_band,
    fan_grid,
    fogged,
    grid_mesh,
    hidden,
    ink_on,
    keyed,
    no_blur,
    pointcloud,
    star_mat,
    tri_mesh,
)
from char.lib.acting import FaceTrack
from common import bl
from common.bl import mesh, picked, put, scene, skeleton
from common.kinds import F64, Bend, Point, Vec, xyz
from common.paths import ROOT

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Air, Ground
    from char.lib.gain import Gains

# where the world lies relative to her: numbers or nodes
type Away = tuple[Num, Num, Num]
# makes the petal that is scattered, out of its name and a material
type Card = Callable[[str, bpy.types.Material], bpy.types.Mesh]
# x, distance, focal length and vertical shift of the first camera of S12
type Stand = tuple[float, float, float, float]

# ---------------------------------------------------------------- the sea of S11 (and the heave at the end of S10)
D0: Final[float] = -140.0
KS: Final[float] = 1.15
FF: Final[float] = 1091.0
AL: Final[float] = 40.0
CR: Final[float] = 84.0
# amplitude, wavelength, direction relative to D0 ; lengths times KS
BIG: Final[list[tuple[float, float, float]]] = [
    (14, 400, 0),
    (13, 300, -13),
    (11, 225, 9),
    (8, 165, -20),
    (5, 120, 15),
    (2.5, 85, -6),
]
SMALL: Final[list[tuple[float, float, float, float | tuple[float, float, float]]]] = [
    (2.5, 120, -117, (0, 0, 993)),
    (0.57, 43, -54, 2.20),
    (0.45, 25, -100, 1.25),
    (0.25, 14.5, -50, 1.0),
    (0.15, 9.1, -130, 5.2),
]
WAY: Final[tuple[float, float]] = (math.cos(math.radians(D0)), math.sin(math.radians(D0)))
# she is the material point (0,0): 40 m ahead of the focus, 84 m beside its track
FOC: Final[tuple[float, float]] = (-WAY[0] * AL + WAY[1] * CR, -WAY[1] * AL - WAY[0] * CR)

def the_sea(only_big: bool = False, shift: float = 0.0) -> Sea:
    """shift: frames to add, so that the same sea can be filmed again later in the film (its frame 1040 at film frame
    1040+shift)"""
    b: list[Comp] = [(a * KS, item * KS, D0 + d, None) for a, item, d in BIG]
    sm: list[Comp] = [
        (a, item, d, (p[0], p[1], p[2] + shift) if isinstance(p, tuple) else p) for a, item, d, p in SMALL
    ]
    return Sea(b if only_big else b + sm, focus=FOC, ff=FF + shift)

@final
@dataclass(slots=True, frozen=True)
class Lip:
    """a cut through the great wave: its points, the foremost one of the lip and the summit, the directions along the
    travel and across it, the places along the travel"""

    section: F64
    front: F64
    top: F64
    along: F64
    across: F64
    s: F64

def lip(sea: Sea, f: float, w: float = 0.0, n: int = 1400, span: float = 70.0) -> Lip:
    """section through the great wave at frame f, w metres beside the focus line: positions along the travel
    direction"""
    d = np.array(WAY)
    c = np.array([-d[1], d[0]])
    sp = float((sea.w / sea.k * sea.heights)[:6].sum() / sea.heights[:6].sum())
    s0 = (f - sea.ff) / FPS * sp
    s = np.linspace(s0 - span, s0 + span, n)
    x = FOC[0] + d[0] * s + c[0] * w
    y = FOC[1] + d[1] * s + c[1] * w
    p = sea.at(x, y, f)[0]
    a = (p[:, :2] - np.array(FOC)) @ d
    t = int(p[:, 2].argmax())
    hi = (p[:, 2] > p[t, 2] * 0.62) & (np.arange(n) <= t)
    fs = int(np.where(hi, a, -1e9).argmax())
    return Lip(section=p, front=p[fs], top=p[t], along=d, across=c, s=s)

ENV: Final[tuple[tuple[float, float], tuple[float, float]]] = (
    (897.0, 0.0),
    (934.0, 1.0),
)  # the flat field heaves up between these frames, through the cut

def env(f: float) -> float:
    u = min(1.0, max(0.0, (f - ENV[0][0]) / (ENV[1][0] - ENV[0][0])))
    return u * u * u * (u * (6 * u - 15) + 10)

def env_nodes(g: G, fr: X) -> X:
    return g.step(ENV[0][0], ENV[1][0], fr, kind="SMOOTHERSTEP")

def her_disp(g: G) -> Away:
    """displacement of the material point she stands on, so that the world can be drawn relative to her"""
    if g.nt.bl_idname != "GeometryNodeTree":  # shaders cannot evaluate the wave sum: keyframes
        if "her" not in g.places:
            sea = the_sea()
            zs = np.zeros(1)
            v = [g.val(0.0, "her" + c) for c in "xyz"]
            for f in range(895, 1020):
                p = sea.at(zs, zs, f, env(f))[0][0]
                for x, q in zip(v, p):
                    put(x.s, float(q))
                    _ = x.s.keyframe_insert("default_value", frame=f)
            g.places["her"] = (v[0], v[1], v[2])
        return g.places["her"]
    r = the_sea().nodes(g, g.val(0.0), g.val(0.0), g.frame(), env_nodes(g, g.frame()), deriv=False)
    return r.dx, r.dy, r.z

class Stand11(NamedTuple):
    """the camera of S11 at one frame, relative to her feet, and where these are"""

    loc: Vector
    pitch: float
    yaw: float
    lens: float
    her: Vector

@cache
def _stands() -> dict[int, Stand11]:
    sea, big = the_sea(), the_sea(True)
    zs = np.zeros(1)
    qs: list[tuple[int, F64, float, float, float]] = []
    for q in range(918, 1020):
        e = env(q)
        p: F64 = sea.at(zs, zs, q, e)[0][0]
        b: F64 = big.at(zs, zs, q, e)[0][0]
        cx, cy = b[0] + 6.3, b[1] - 22.8
        zc = float(sea.height(cx, cy, q, e)[0])
        ls = np.linspace(0.05, 0.94, 14)
        hw = sea.height(cx + (p[0] - cx) * ls, cy + (p[1] - cy) * ls, q, e)
        los = max(p[2] + 0.10 + (hw - p[2] - 0.10) / (1 - ls))
        qs.append((q, p, cx, cy, max(zc + 0.95, los + 0.15, p[2] + 0.45)))
    k = np.hanning(25)
    k /= k.sum()

    def sm(a: F64) -> F64:
        return np.convolve(np.pad(a, 12, mode="edge"), k, "valid")

    zz = np.array([q[4] for q in qs])
    zz = sm(np.maximum(zz, sm(zz)))
    bs = sm(np.array([q[1][2] for q in qs]))
    out: dict[int, Stand11] = {}
    for (q, p, cx, cy, _z), z, zb in zip(qs, zz, bs):
        u = ease((q - 924) / 89)
        ln = 20 - 1.6 * u
        d = math.hypot(p[0] - cx, p[1] - cy)
        pitch = math.atan((zb - z) / d) + math.atan(36 / 2.388 / 2 / ln * 0.74)
        out[q] = Stand11(Vector((cx - p[0], cy - p[1], z - p[2])), pitch, math.atan2(4, 60), ln, Vector(p.tolist()))
    return out

def cam11(f: float) -> Stand11:
    """S11 camera relative to her feet. Low, 23 m away, solved so that the swell never hides her."""
    return _stands()[int(f)]

def look_dir(pitch: float, yaw: float) -> Vector:
    return Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)))

def turn_cam(cam: bpy.types.Object, q: Quaternion) -> None:
    """Turn a camera; of the two quaternions that mean the same, take the one nearer to the turn before, else it
    spins round between two keys."""
    cam.rotation_mode = "QUATERNION"
    if cam.get("_q") and Quaternion(cast(Sequence[float], cast(object, cam["_q"]))).dot(q) < 0:
        q.negate()
    cam["_q"] = [q.w, q.x, q.y, q.z]
    cam.rotation_quaternion = q

def set_cam(cam: bpy.types.Object, f: float, loc: Vec, d: Vec, lens: float, roll: float = 0.0) -> None:
    turn_cam(cam, Vector(xyz(d)).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), roll))
    cam.location = xyz(loc)
    bl.lens(cam).lens = lens
    _ = cam.keyframe_insert("location", frame=f)
    _ = cam.keyframe_insert("rotation_quaternion", frame=f)
    _ = bl.lens(cam).keyframe_insert("lens", frame=f)

# the crane of S10 (seed at the origin, she stands at (0,C_)): frame, position, look-at, lens. After SEAM[0] it swoops
# into the moving camera of S11 and only settles seven frames after the cut
KEYS10: Final[list[tuple[float, Point, Point, float]]] = [
    (834, (0.075, -0.52, 0.075), (0.0, 0, 0.040), 46),
    (839, (0.10, -0.60, 0.17), (0, 0.0, 0.050), 43),
    (844, (0.20, -0.92, 0.50), (0, 0.05, 0.10), 38),
    (849, (0.34, -1.45, 0.95), (0, 0.30, 0.42), 35),
    (854, (0.42, -1.42, 1.42), (0.02, 0.50, 1.12), 36),
    (859, (0.38, -1.00, 1.60), (0.02, 0.58, 1.46), 40),
    (868, (0.24, -1.00, 1.90), (0.0, 0.58, 1.50), 38.5),
    (873.5, (0.24, -2.0, 4.0), (0, 0.55, 1.15), 30),
    (880, (0.4, -3.6, 10.6), (0, 0.35, 0.2), 23),
    (889, (0.5, -4.6, 19.0), (0, 0.1, 0), 20.5),
    (896, (1.0, -6.4, 21.0), (0.1, 1.1, 0), 20),
]
SEAM: Final[tuple[int, int]] = (896, 931)
C_: Final[float] = 0.62

@cache
def _path10() -> tuple[CubicSpline, CubicSpline, CubicSpline, PchipInterpolator]:
    ks = KEYS10
    ts = [k[0] for k in ks]
    l0s = np.array([k[2] for k in ks])
    off = np.array([k[1] for k in ks]) - l0s
    r = np.linalg.norm(off, axis=1)
    return (
        CubicSpline(ts, l0s, bc_type="natural"),
        CubicSpline(ts, np.log(r), bc_type="natural"),
        CubicSpline(ts, off / r[:, None], bc_type="natural"),
        PchipInterpolator(ts, [k[3] for k in ks]),
    )

def crane(f: float) -> tuple[Vector, Vector, float]:
    """camera of S10 and of the first frames of S11, relative to her feet: position, direction, lens"""
    lk, r, dd, ln = _path10()

    def arm_at(t: float) -> tuple[Vector, Vector, float]:
        d = Vector(dd(t).tolist()).normalized()
        return (
            Vector(lk(t).tolist()) + d * math.exp(float(r(t))) - Vector((0, C_, 0)),
            (-d).normalized(),
            float(ln(t)),
        )

    ta, tb = SEAM
    if f <= ta:
        return arm_at(f)
    u = min(1.0, (f - ta) / (tb - ta))
    w = u * u * (3 - 2 * u) * 0.35 + (u * u * u * (u * (6 * u - 15) + 10)) * 0.65
    e, ep, ey, el, _her = cam11(max(918, min(1019, f)))
    p0, d_, l0 = arm_at(ta)
    p0 = p0 + (arm_at(ta)[0] - arm_at(ta - 1)[0]) * (f - ta) * (1 - w)
    a0 = math.asin(d_.z)
    y0 = math.atan2(d_.x, d_.y)
    return p0.lerp(e, w), look_dir(a0 + (ep - a0) * w, y0 + (ey - y0) * w), l0 + (el - l0) * w

# ---------------------------------------------------------------- pieces of S10
def mirror(
    sea: Sea,
    env: float,
    rings: Sequence[Ring],
    haze: Haze,
    offset: tuple[float, float] = (0, 0),
    her: Callable[[G], Away] = her_disp,
) -> bpy.types.Object:
    """black mirror water on the sea grid; flat while the envelope is zero"""
    xy, nr, na = fan_grid(0, -8, 90, 180, 0.25, 1500, 760, 1100)
    _m, g, done = shader("mirror")
    p = g.xyz(g.attr("x0"), g.attr("y0"), 0)
    fr = g.frame()
    h: Num = 0.0
    em: Num = 0.0
    for x, y, t0, sp, wd, br, life in rings:
        d = g.len(p - (x, y, 0.0))
        a = g.max(fr - t0, 0.0)
        k = (d - a * sp) / wd
        fade = g.exp(a * (-3.0 / life)) * (fr > t0 - 0.5)
        core = g.exp(-(k * k))
        trail = g.exp(g.min(k, 0.0) * 0.30) * (k < 0.0) * g.cos(k * 4.2)
        em = em + (core + g.max(trail, 0.0) * 0.25) * fade * br
        h = h + (core + trail * 0.5) * fade
    no = g.noise(p * (0.8, 1.0, 1.0), 0.7, detail=5, rough=0.55, w=fr * 0.02)
    bu = g.node("ShaderNodeBump")
    put(bu.inputs["Strength"], 1.0)
    put(bu.inputs["Distance"], 1.0)
    g.put(bu.inputs["Height"], no * 0.05 + h * 0.010)
    nn = X(g, bu.outputs[0])
    gl = g.call("ShaderNodeBsdfGlossy", {"Color": (0.95, 0.93, 0.92, 1), "Roughness": 0.03, "Normal": nn})
    fs = g.node("ShaderNodeFresnel")
    put(fs.inputs[0], 1.33)
    _ = g.link(nn.s, fs.inputs["Normal"])
    f = g.sat(X(g, fs.outputs[0]) * 1.2 + 0.05) * g.step(920.0, 905.0, fr, (0.12, 1.0))
    sh = g.addsh(g.mixsh(f, g.emission((0.0016, 0.0011, 0.0010, 1), 1.0), gl), g.emission(lin("#FFD9A0"), em))
    ds = haze.depth_in(g)
    hs = haze.glow_in(g)
    ff = 1.0 - g.exp(-((g.cam("View Distance") / ds) ** haze.power))
    mat = done(g.mixsh(ff, sh, g.emission(haze.color, hs)))
    me = grid_mesh("mirror", xy, nr, na, mat)
    o = obj("mirror", me)
    _t, g, geo, fin = geonodes("mirror_gn")
    p = g.pos()
    x0, y0 = p.x, p.y
    fr = g.frame()
    r = sea.nodes(g, x0 + offset[0], y0 + offset[1], fr, env, deriv=False)
    hd = her(g)
    geo = g.store(geo, "x0", x0)
    geo = g.store(geo, "y0", y0)
    geo = g.setpos(geo, g.xyz(x0 + r.dx - hd[0], y0 + r.dy - hd[1], r.z - hd[2]))
    _ = attach(o, fin(geo))
    _ = no_blur(o)
    t0_ = ENV[0][0]
    _ = bpy.ops.mesh.primitive_plane_add(size=3000)
    fl = picked()
    fl.name = "mirror_flat"
    for k in ("x0", "y0"):
        at = bl.layer(mesh(fl), k, "FLOAT", "POINT").data
        bl.fill(at, "value", [v.co.x if k == "x0" else v.co.y for v in mesh(fl).vertices])
    _ = mesh(fl).materials.append(mat)
    for q_, h0 in ((o, True), (fl, False)):
        q_.hide_render = h0
        _ = q_.keyframe_insert("hide_render", frame=t0_ - 1)
        q_.hide_render = not h0
        _ = q_.keyframe_insert("hide_render", frame=t0_)
    return o

def seed_and_streak(f0: int) -> tuple[bpy.types.Object, bpy.types.Object]:
    """the seed at the moment of contact and the upright line of light its fall has drawn between her fingers and the
    water"""
    m, g, done = shader("seed")
    z = g.geo("Normal")
    _ = done(g.emission(g.mix(lin("#FFB04A"), lin("#FFF6E4"), g.step(-0.2, 0.8, z.z)), 6.0))
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1)
    o = picked()
    o.name = "seed"
    _ = mesh(o).materials.append(m)
    _ = bpy.ops.object.shade_smooth()
    o.scale = (0.0058, 0.0058, 0.0112)
    for f, z_ in (
        (f0 - 3, 0.075),
        (f0 - 2, 0.052),
        (f0 - 1, 0.028),
        (f0, 0.0085),
        (f0 + 2, 0.002),
        (f0 + 5, -0.012),
        (f0 + 8, -0.03),
    ):
        o.location = (0, 0, z_)
        _ = o.keyframe_insert("location", frame=f)
    m, g, done = shader("streak")
    u = g.tc("Generated").z
    fr = g.frame()
    life = g.step(f0 + 13.0, f0 + 1.0, fr)
    top = g.step(1.0, 0.80, u)
    _ = g.step(0.0, 0.004, u)
    gap = g.step(0.0, 0.10, u - g.step(f0 + 2.0, f0 + 16.0, fr) * 1.1)
    _ = done(
        g.addsh(g.transparent(), g.emission(lin("#FFE7C2"), (1.5 + 6.0 * g.exp(u * -9.0)) * life * life * top * gap))
    )
    _ = bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.00062, depth=1.04, location=(0, 0, 0.53))
    s = picked()
    s.name = "streak"
    _ = mesh(s).materials.append(m)
    return o, s

def petal_card(name: str, mat: bpy.types.Material) -> bpy.types.Mesh:
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    n = 6
    for i in range(n + 1):
        u = i / n
        w = 0.42 * math.sin(math.pi * (0.10 + 0.88 * u)) ** 0.8
        z = 0.16 * math.sin(u * 2.6)
        vs += [(-w, u - 0.5, z + 0.10 * w), (0, u - 0.5, z), (w, u - 0.5, z + 0.10 * w)]
    for i in range(n):
        a = 3 * i
        fs += [(a, a + 1, a + 4, a + 3), (a + 1, a + 2, a + 5, a + 4)]
    u = np.repeat(np.linspace(0, 1, n + 1), 3)
    v = np.tile([-1.0, 0.0, 1.0], n + 1)
    return tri_mesh(name, vs, fs, attrs={"pu": u, "pv": v}, mat=mat)

def petals(
    sea: Sea, env: float, card: Card = petal_card, her: Callable[[G], Away] = her_disp, n: int = 26000
) -> bpy.types.Object:
    """loose petals: a few drift up round her, most are torn off the crest of the field at the end like spray"""
    rng = np.random.default_rng(8)
    m, g, done = shader("loose")
    u = g.attr("pu")
    s_ = g.step(-0.02, 0.02, g.attr("pv"))
    _ = done(
        fogged(
            g=g,
            col=g.ramp(u, [(0, lin("#FFE3B0")[:3]), (0.4, lin("#FFA043")[:3]), (1, lin("#D9501C")[:3])]),
            strength=g.mix(0.7, 1.15, s_) * g.attr("glow", kind="INSTANCER"),
            haze=AMBER,
        )
    )
    c = hidden("loose_src", [bpy.data.objects.new("loose0", card("loose0", m))])
    a = n // 5
    r = np.r_[2 + 26 * np.sqrt(rng.random(a)), np.zeros(n - a)]
    an = rng.uniform(0, 2 * math.pi, n)
    x = r * np.cos(an)
    y = r * np.sin(an)
    px, py = crest_band(sea, 906, 924, 300, n - a, rng)
    x[a:] = px
    y[a:] = py + C_
    tb = np.r_[rng.uniform(866, 915, a), rng.uniform(899, 923, n - a)]
    crest = np.r_[np.zeros(a), np.ones(n - a)]
    o = pointcloud(
        name="petals",
        ps=np.stack([x, y, 0 * x], 1),
        attrs={
            "tb": tb,
            "cr": crest,
            "r1": rng.random(n),
            "r2": rng.random(n),
            "r3": rng.random(n),
            "sz": np.r_[rng.uniform(0.05, 0.10, a), rng.uniform(0.35, 1.1, n - a)],
        },
    )
    _t, g, geo, fin = geonodes("petals_gn")
    at = g.named
    fr = g.frame()
    p = g.pos()
    q = sea.nodes(g, p.x, p.y - C_, fr, env, sel=range(6))
    hd = her(g)
    age = g.max(fr - at("tb"), 0.0) / 24.0
    j = q.fold()
    ok = g.max(1.0 - at("cr"), (j < 0.55)) * (fr > at("tb"))
    d = sea.d[0]
    k = at("cr")
    up = g.mix(0.55 + at("r1") * 0.9, 3.0 + at("r1") * 9.0, k)
    wx = g.mix((at("r2") - 0.5) * 1.2, -d[0] * (4.0 + 10.0 * at("r2")), k)
    wy = g.mix((at("r3") - 0.5) * 1.2, -d[1] * (4.0 + 10.0 * at("r3")), k)
    pos = g.xyz(
        x=p.x + q.dx - hd[0] + wx * age + g.sin(age * 5.0 + at("r1") * 9.0) * 0.12,
        y=p.y + q.dy - hd[1] + wy * age + g.cos(age * 4.0 + at("r2") * 9.0) * 0.12,
        z=q.z - hd[2] + 0.2 + up * age - k * age * age * 2.5,
    )
    geo = g.store(geo, "glow", 1.0 + at("r2") * 0.8)
    geo = g.store(geo, "keep", ok)
    geo = g.setpos(geo, pos)
    geo = g.delete(geo, g.named("keep") < 0.5)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    put(ci.inputs[0], c)
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    g.put(ip.inputs["Scale"], at("sz") * g.step(0.0, 0.2, age))
    g.put(
        sock=ip.inputs["Rotation"],
        v=g.call(
            t="FunctionNodeEulerToRotation",
            ins={0: g.xyz(at("r1") * 6.3 + age * 3.1, at("r2") * 6.3 + age * 2.3, at("r3") * 6.3 + age * 1.7)},
        ),
    )
    _ = attach(o, fin(X(g, ip.outputs[0])))
    return no_blur(o)

# ---------------------------------------------------------------- pieces of S12
def project(ps: F64, loc: Vector, pitch: float, yaw: float, lens: float, shift_y: float = 0.0) -> tuple[F64, F64, F64]:
    """points relative to the same origin as loc -> screen x 0..1, y 0..1 from the top, depth (scope frame, 36 mm
    wide)"""
    d = np.array(look_dir(pitch, yaw))
    r = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    u = np.cross(r, d)
    q = np.asarray(ps) - np.array(loc)
    z = q @ d
    k = lens / 36.0
    return 0.5 + q @ r / z * k, 0.5 - (q @ u / z * k - shift_y) * 2.388, z

def crest_line(f: int = 1013, n: int = 400) -> tuple[F64, F64]:
    """silhouette of the great wave in the S11 camera at frame f: screen height (from the top) over screen x"""
    sea = the_sea()
    loc, p, yw, ln, her = cam11(f)
    x_, y_ = np.meshgrid(np.linspace(-330, 330, 900), np.linspace(20, 420, 760))
    ps = sea.at(x_.ravel(), y_.ravel(), f, env(f))[0] - np.array(her)
    x, y, z = project(ps, loc, p, yw, ln)
    ok = z > 8
    x, y = x[ok], y[ok]
    b = np.floor((x + 0.25) / 1.5 * n).astype(int)
    m = (b >= 0) & (b < n)
    out = np.full(n, 2.0)
    np.minimum.at(out, b[m], y[m])
    xs = (np.arange(n) + 0.5) / n * 1.5 - 0.25
    k = out < 1.9
    return xs[k], out[k]

def ink_line(
    hz: float,
    xr: tuple[float, float],
    tr: tuple[int, int],
    cam0: Stand,
    centre: Keys = ((1014, 0.35),),
) -> bpy.types.Object:
    """One stroke of ink. First it is the crest of the last wave; the pen of light passes along it and leaves it level
    behind itself; then the level line bleeds into the paper.
    cam0: the camera at the first frame, so that the line starts exactly on the
    silhouette of S11. centre: [(frame, x)] middle of the picture, the drawing of the stroke stays centred there while
    it grows."""
    x0, x1 = xr
    t0, t1 = tr
    cx, dist, ln, sh = cam0
    x_ = np.r_[
        np.linspace(-150, -3.4, 260, endpoint=False),
        np.linspace(-3.4, 3.4, 960, endpoint=False),
        np.linspace(3.4, 150, 260),
    ]
    xs, ys = crest_line()
    k = 36.0 / ln * dist
    w = np.hanning(9)
    w /= w.sum()
    ys = np.convolve(np.pad(ys, 4, mode="edge"), w, "valid")
    h = interp1d(xs, ys, bounds_error=False, fill_value=(ys[0], ys[-1]))((x_ - cx) / k + 0.5)
    h = ((0.5 - h) / 2.388 + sh) * k
    h = h * (1.0 - np.clip((np.abs(x_) - 3.0) / 8.0, 0, 1))
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    us: list[tuple[float, float]] = []
    hh = 2.6
    for x in x_.tolist():
        vs += [(x, 0, -hh), (x, 0, hh)]
        us += [(x, -hh), (x, hh)]
    for i in range(len(x_) - 1):
        fs.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
    m, g, done = shader("inkline")
    u = g.attr("lx")
    v = g.attr("lv")
    fr = g.frame()
    b0 = t1 + 3.0
    wet = g.max(fr - b0, 0.0)
    grow = g.exp(g.min(wet, 33.0) * 0.066)  # stroke, bleeding and splashes grow together with the frame
    n_ = 6.0
    hw = n_ * 768 / 12288
    uv = g.xyz((u - keyed(g, centre)) / grow / n_ + 0.5 + 0.105, v / grow / hw + 0.5, 0)
    a = g.sep(g.call("ShaderNodeVectorMath", {0: g.image(f"{INK}/stroke.png", uv, interp="Cubic")}, operation="ADD"))
    core, blo, arr = a
    soak = g.step(arr * 24.0, arr * 24.0 + 3.5, wet)
    dry = 0.42 + 0.58 * g.exp(g.max(wet - 24.0, 0.0) * -0.045)
    d = 1.0 - (1.0 - core * 0.985) * (1.0 - g.sat(blo * soak * dry))
    far = g.step(145, 95, g.abs(u))
    _ = done(g.mixsh(g.sat(d * 2.4) * far, g.transparent(), g.emission(ink_on(g, g.sat(d)), 1.0)))
    me = tri_mesh(
        name="inkline",
        vs=vs,
        fs=fs,
        attrs={"lx": [a_ for a_, _ in us], "lv": [b for _, b in us], "h0": np.repeat(h, 2)},
        mat=m,
    )
    o = obj("inkline", me)
    o.location = (0, 0, hz)
    _t, g, geo, fin = geonodes("inkline_gn")
    fr = g.frame()
    p = g.pos()
    u = g.sat((fr - (t0 - 1.0)) / (t1 - t0 + 1.0))
    px = g.mix(x0 - 0.05, x1, (0.5 - 0.5 * g.cos(u * math.pi)) * 0.7 + u * 0.3) + g.max(fr - t1, 0.0) ** 1.9 * 0.050
    pl = x0 - g.max(fr - t0 + 1.0, 0.0) ** 1.8 * 0.045
    ahead = g.step(px - 0.01, px + 0.42, p.x)
    behind = g.step(pl + 0.02, pl - 0.40, p.x)
    s_ = g.max(ahead, behind) * g.step(t1 + 11.0, t1 - 1.0, fr)
    ring = (
        g.exp(g.max(fr - t1, 0.0) * -0.20) * g.sin((fr - t1) * 1.25) * (fr > float(t1)) * g.sin(p.x * 1.9 + 0.4) * 0.026
    )
    _ = attach(o, fin(g.setpos(geo, offset=g.xyz(0, 0, g.named("h0") * s_ + ring))))
    return o

def ink_spray(hz: float, t0: int, cam0: Stand, n: int = 900) -> bpy.types.Object:
    """the foam of the wave, now drops of ink that fall off the line"""
    cx, dist, ln, sh = cam0
    k = 36.0 / ln * dist
    rng = np.random.default_rng(6)
    xs, ys = crest_line()
    u = rng.uniform(0.18, 1.05, n)
    y = np.interp(u, xs, ys) + rng.normal(0, 0.018, n)
    ps = np.stack([(u - 0.5) * k + cx, rng.uniform(-0.02, 0.06, n), hz + ((0.5 - y) / 2.388 + sh) * k], 1)
    m, g, done = shader("inkdrop")
    _ = done(g.emission((0.0065, 0.0050, 0.0046, 1), 1.0))
    o = pointcloud(
        name="inkdrops",
        ps=ps,
        attrs={
            "sz": np.exp(rng.normal(math.log(0.0046), 0.62, n)).clip(0, 0.019),
            "vx": rng.normal(-0.5, 0.7, n),
            "vz": rng.gamma(1.6, 0.45, n) + 0.1,
            "life": rng.uniform(5, 17, n),
        },
        mat=m,
    )
    _t, g, geo, fin = geonodes("inkdrops_gn")
    fr = g.frame()
    a = (fr - (t0 - 2.0)) / 24.0
    at = g.named
    geo = g.setpos(geo, offset=g.xyz(at("vx") * a, 0, at("vz") * a - a * a * 4.9))
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("sz") * g.step(1.0, 0.55, a * 24.0 / at("life")))
    _ = attach(o, fin(g.setmat(X(g, mp.outputs[0]), m)))
    return o

def anim_prop(actor: Actor) -> Callable[[float], Vector]:
    """offset function of a pen held in the right hand (for write_line) without having the object yet"""
    from char.lib import anim

    e = bpy.data.objects.new("_probe", None)
    scene().collection.objects.link(e)
    f = anim.hold_prop(actor.rig, e, "hand.R", "pen")
    bpy.data.objects.remove(e)
    return f

def pen_glow(actor: Actor, f0: int, f1: int, z: float = 0.30) -> bpy.types.Object:
    """soft warm light where the pen touches the paper; z: that end of it, metres from the grip"""
    from char.lib import anim

    m, g, done = shader("penglow")
    r = g.len(g.tc("Object") * (1, 0, 1))
    k = keyed(g, [(f0 - 1, 1.0), (f1 - 8, 1.0), (f1, 0.0)])
    a = g.exp(r * r * -85.0) * 0.62 + g.exp(r * r * -1100.0)
    _ = done(
        g.mixsh(
            f=g.sat(a * k),
            a=g.transparent(),
            b=g.emission(g.mix(lin("#FFB65C"), lin("#FFF3D8"), g.exp(r * r * -600.0)), 1.25),
        )
    )
    _ = bpy.ops.mesh.primitive_plane_add(size=1.2)
    o = picked()
    o.name = "penglow"
    _ = mesh(o).transform(Matrix.Rotation(math.pi / 2, 4, "X"))
    _ = mesh(o).materials.append(m)
    p = anim_prop(actor)
    for f in range(f0 - 1, f1 + 1):
        _rs, c = actor.solve(f)
        q, h = c["hand.R"]
        r, y = c.root
        w = r + anim.rot(0, 0, y) @ (h + q @ p(z))
        o.location = (w.x, w.y + 0.012, w.z)
        _ = o.keyframe_insert("location", frame=f)
    return o

def wind_mix(keys: Sequence[tuple[float, str, Point, float]]) -> Air:
    from char.lib import dyn

    return dyn.mix(*[(f, dyn.PRESETS[n](d, k)) for f, n, d, k in keys])

# ------------------------------------------------------- the heroine: performance + physics + face, cached per shot
CACHE: Final[str] = ROOT + "/blender/shots/_cache"

def _sig(rig: bpy.types.Object) -> str:
    """changes when the skeleton or the chains of the model change, not when only meshes are refined"""
    h = hashlib.md5(str(rig.get("dyn", "")).encode())
    for b in skeleton(rig).bones:
        h.update(f"{b.name}{[round(v, 4) for v in xyz(b.head_local)]}".encode())
    for q in ("gait", "anim", "dyn", "life"):
        h.update(Path(ROOT, f"char/lib/{q}.py").read_bytes())
    return h.hexdigest()[:8]

def _script(act: Callable[[Actor], None]) -> str:
    """the script that holds the performance (its act, its wind, its gains): a changed line there bakes her anew, an
    old bake is never shown for a new performance"""
    h = hashlib.md5()
    own = act.__globals__
    kit = own.get("KIT")
    for p in (own.get("__file__"), kit.__file__ if isinstance(kit, ModuleType) else None):
        if isinstance(p, str) and os.path.exists(p):
            h.update(Path(p).read_bytes())
    return h.hexdigest()[:6]

def heroine(
    shot: Shot,
    key: str,
    act: Callable[[Actor], None],
    wind: Air,
    f0: int,
    f1: int,
    pre: int = 40,
    gain: Gains | None = None,
    floor: float | Ground = 0.0,
    track: FaceTrack | None = None,
    px: int = 2048,
) -> tuple[bpy.types.Object, Actor]:
    """act(A) plays on an anim.Actor (called every time, cheap). Body keys and simulated hair and cloth are baked once
    into _cache/her_<key>_<skeleton>.blend, the drawn face into _cache/face_<key>_<face.py>;
    a new skeleton or a new face.py re-bakes by itself, --rebake forces it. Safe when several render processes start
    together. -> rig, Actor"""
    from char.lib import anim, dyn, face

    os.makedirs(CACHE, exist_ok=True)
    rig = shot.cast()
    a = anim.Actor(rig)
    act(a)
    path = f"{CACHE}/her_{key}_{_sig(rig)}_{_script(act)}.blend"
    a0, a1 = f0 - 2, f1 + 2
    if os.path.exists(path) and "--rebake" not in shot.args and not shot.proxy:
        with bl.library(path) as (src, dst):
            dst.actions = src.actions[:1]
        bl.perform(rig, bl.brought(dst.actions, bpy.types.Action)[0])
        rig.rotation_mode = "XYZ"
    else:
        _ = a.bake(a0 - pre, a1)
        _ = dyn.bake(rig, a0, a1, wind=wind, preroll=pre, gain=gain, floor=floor)
        if not shot.proxy:
            if rig.animation_data is None or (ac := rig.animation_data.action) is None:
                raise RuntimeError("her performance left no keys")
            ac.name = "HER_" + key
            tmp = f"{path[:-6]}.{os.getpid()}.blend"
            bpy.data.libraries.write(tmp, {ac}, fake_user=True)
            try:
                os.replace(tmp, path)
            except OSError:
                pass
    if track is not None and not shot.proxy:
        v = hashlib.md5(
            (face.version() + repr(([face.signature(face.state_at(track, f)) for f in range(a0, a1 + 1)], px))).encode()
        ).hexdigest()[:8]
        d = f"{CACHE}/face_{key}_{v}"
        if not os.path.exists(d + "/face.json") or "--rebake" in shot.args or "--reface" in shot.args:
            _ = face.bake_face(track, a0, a1, d, px=px)
        h = next(
            o
            for o in bpy.data.objects
            if o.type == "MESH"
            and any(m and m.node_tree and bl.find(m.node_tree.nodes, "FACE") for m in mesh(o).materials)
        )
        _ = face.apply_face(h, d)
        _ = face.see_through()
    return rig, a

def light_stick(
    name: str = "pen",
    length: float = 0.34,
    r: float = 0.0042,
    col: str = "#FFC46A",
    strength: float = 3.0,
    hand: float = 0.10,
    flip: bool = False,
) -> bpy.types.Object:
    """pen of light. Origin where it is held, +Z towards its long end; flip: the short end is the white one"""
    m, g, done = shader(name)
    u = g.tc("Object").z
    e = g.step(length, -hand, u) if flip else g.step(-hand, length, u)
    _ = done(g.emission(g.mix(lin(col), lin("#FFF6E2"), e * e), g.mix(strength * 0.45, strength, e)))
    _ = bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1, depth=1, location=(0, 0, 0))
    o = picked()
    o.name = name
    me = mesh(o)
    co = np.empty(len(me.vertices) * 3, "f4")
    bl.read(me.vertices, "co", co)
    co = co.reshape(-1, 3)
    t = co[:, 2] + 0.5
    rr = r * (1 - 0.45 * t)
    co[:, 0] *= rr
    co[:, 1] *= rr
    co[:, 2] = -hand + (length + hand) * t
    bl.fill(me.vertices, "co", co.ravel())
    me.update()
    me.materials.append(m)
    return o

# ------------------------------------------------------ S13: the galaxy, and the arc of ink that turns into its arm
@final
@dataclass(slots=True, frozen=True)
class Galaxy:
    """the turning disc of S13: radius, place, how it lies (degrees), arms of the spiral r = a * exp(b * angle), pitch
    of the arms (degrees)"""

    radius: float
    center: Point
    tilt: Point
    arms: int
    a: float
    pitch: float

GAL: Final[Galaxy] = Galaxy(
    radius=600.0, center=(-130.0, 900.0, 312.0), tilt=(56.0, -15.0, 0.0), arms=2, a=70.0, pitch=16.5
)
HER13: Final[tuple[float, float]] = (0.0, 0.0)
CAM13: Final[tuple[Point, float, float]] = (
    (9.6, -30.0, 1.30),
    24.0,
    0.107,
)  # end of S12 = start of S13, relative to her
SPIN: Final[list[tuple[int, float]]] = [
    (1096, 1.12),
    (1104, 1.20),
    (1112, 1.42),
    (1115, 1.50),
    (1121, 1.74),
    (1126, 1.94),
    (1138, 2.50),
    (1149, 3.05),
    (1160, 3.9),
    (1172, 5.4),
    (1200, 6.0),
]

def spin13(f: float) -> float:
    return -float(PchipInterpolator([k[0] for k in SPIN], [k[1] for k in SPIN])(f))

def spin_nodes(g: G, _fr: X) -> X:
    k = "spin13"
    if k not in g.known:
        x = g.val(0, "spin")
        for f in range(1100, 1196):
            put(x.s, spin13(f))
            _ = x.s.keyframe_insert("default_value", frame=f)
        g.known[k] = x
    return g.known[k]

def arm_curve(
    f: float, k: int = 0, r0: float = 60.0, r1: float | None = None, n: int = 500, off: float = 0.0, shear: float = 0.10
) -> F64:
    """points of arm k on the turning disc in world space, from the core outwards"""
    g_ = GAL
    rs = g_.radius
    r = np.geomspace(r0, r1 or rs * 1.02, n)
    b = math.tan(math.radians(g_.pitch))
    an = (
        np.log(r / g_.a) / b + 2 * math.pi * k / g_.arms + off + spin13(f) * (1 + shear * (rs * 0.35) / (r + rs * 0.12))
    )
    ps = np.stack([r * np.cos(an), r * np.sin(an), 0 * r], 1)
    ms = np.array(Euler([math.radians(q) for q in g_.tilt]).to_matrix())
    return ps @ ms.T + np.array(g_.center)

def dust_ring(n: int = 60000, center: tuple[float, float] = (0, 0), seed: int = 9) -> bpy.types.Object:
    """gold dust close to her, turning round the same axis as the galaxy: it passes before and behind her and gives
    the picture a foreground"""
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(math.log(0.9), math.log(60), n))
    th = rng.uniform(0, 2 * math.pi, n)
    arm = np.log(r) / math.tan(math.radians(16.5))
    th = np.where(rng.random(n) < 0.72, arm + rng.integers(0, 3, n) * 2 * math.pi / 3 + rng.normal(0, 0.28, n), th)
    z = 0.02 + np.abs(rng.normal(0, 0.55 + 0.05 * r, n)) * rng.random(n)
    z = np.where(rng.random(n) < 0.35, 0.01 + 0.03 * rng.random(n), z)

    def c(k: str) -> F64:
        return np.array(lin(k)[:3])

    m = rng.random(n)[:, None]
    col = c(GOLD_STARS.inner) * (1 - m) + c(GOLD_STARS.arm) * m
    st = star_mat("dust_m", level=lambda g: keyed(g, [(1104, 0.22), (1111, 0.30), (1121, 0.95), (1149, 1.1)]))
    o = pointcloud(
        name="dust",
        ps=np.stack([r * np.cos(th), r * np.sin(th), z], 1),
        attrs={
            "r": r,
            "th": th,
            "sz": np.exp(rng.normal(math.log(0.0032), 0.6, n)),
            "lum0": np.exp(rng.normal(0.4, 0.8, n)).clip(0, 3.6),
            "col": col,
        },
        mat=st,
    )
    o.location = (*center, 0)
    _t, g, geo, fin = geonodes("dust_gn")
    at = g.named
    fr = g.frame()
    sp = spin_nodes(g, fr)
    rr = at("r")
    an = at("th") + sp * (1.0 + 1.6 / (rr + 0.8))
    p = g.pos()
    pos = g.xyz(rr * g.cos(an), rr * g.sin(an), p.z + 0.05 * g.sin(fr * 0.09 + at("th") * 7.0) * g.min(p.z * 4.0, 1.0))
    geo = g.setpos(geo, pos)
    cp = camera_pos(g)
    d = g.dist(pos, cp)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], g.max(at("sz"), d * 0.00026))
    q = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
    _ = attach(o, fin(g.setmat(q, st)))
    return o

def screen_path(ps: F64) -> F64:
    """world points -> screen x,y (0..1 from top left) of CAM13, a level camera that looks along +Y"""
    c, ls, s_ = CAM13
    d = np.asarray(ps) - np.array(c)
    k = ls / 36.0 / d[:, 1]
    return np.stack([0.5 + d[:, 0] * k, 0.5 - (d[:, 2] * k - s_) * 2.388], 1)

def arc_of_ink(
    cam: bpy.types.Object, t0s: int, t1: int, dist: Callable[[int], float], half: float = 0.0085, kap: float = 0.70
) -> bpy.types.Object:
    """a brush stroke on the picture plane that follows arm 0 of the coming galaxy round to the seal; parented to the
    camera so that the cut to S13 is exact.
    It does not begin in the empty paper: the horizon line itself lifts off behind her, runs over her head and up into
    the arm, so that line and arc are one stroke. It lies between her and the sheet with the horizon line (dist: frame
    -> distance of that sheet; the stroke is built one metre from the lens and scaled) and is ink on
    paper: it multiplies what is there (as an emitter its pale wash bleached the black line and the mountains)."""
    a_all = screen_path(arm_curve(1104, 0, r0=48.0, r1=GAL.radius, n=900))
    her = np.array([0.5 + (HER13[0] - CAM13[0][0]) / (HER13[1] - CAM13[0][1]) * CAM13[1] / 36.0, 0.700])
    d = np.hypot((a_all[:, 0] - her[0]) * 2.388, a_all[:, 1] - her[1])
    k = int(d.argmin())
    qs = a_all[: k + 1][::-1]
    asp = np.array([2.388, 1.0])
    q0: F64 = qs[0] * asp
    t0: F64 = (qs[6] - qs[0]) * asp
    t0 /= np.linalg.norm(t0)
    yl = 0.5 + CAM13[2] * 2.388 - 0.003
    s0 = np.array([q0[0] + 0.245, yl])
    a = np.linspace(0, 1, 80)[:, None]
    h = 0.44 * np.linalg.norm(q0 - s0)
    lead = (
        (1 - a) ** 3 * s0
        + 3 * (1 - a) ** 2 * a * (s0 + np.array([-1.25 * h, 0]))
        + 3 * (1 - a) * a * a * (q0 - t0 * h)
        + a**3 * q0
    ) / asp
    qs = np.concatenate([lead[:-1], qs])
    ds = 1.0
    w_ = ds * 36.0 / CAM13[1]
    ps: F64 = np.stack([(qs[:, 0] - 0.5) * w_, (0.5 - qs[:, 1]) / 2.388 * w_ + CAM13[2] * w_], 1)
    l_ = np.r_[0, np.cumsum(np.hypot(*np.diff(ps, axis=0).T))]
    u0 = float(l_[len(lead) - 1] / l_[-1])
    n = 520
    u = np.linspace(0, 1, n)
    ks: F64 = u * l_[-1]
    ps = np.stack([np.interp(ks, l_, ps[:, 0]), np.interp(ks, l_, ps[:, 1])], 1)
    ts = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    ns = np.stack([-ts[:, 1], ts[:, 0]], 1)
    hw = half * w_ * 0.1875 * kap / 0.021
    vs: list[Point] = []
    us: list[tuple[float, float]] = []
    for i in range(n):
        for side in (-1, 1):
            x, y = (ps[i] + ns[i] * hw * side).tolist()
            vs.append((x, y, -ds))
        us += [(float(u[i]), 0.0), (float(u[i]), 1.0)]
    fs = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n - 1)]
    m, g, done = shader("arc")
    x = g.attr("lx")
    y = g.attr("lv")
    fr = g.frame()
    uv = g.xyz(
        x=g.max(x - u0, 0.0) * (0.45 / (1.0 - u0)) + 0.53 - g.max(u0 - x, 0.0) * (0.16 / u0),
        y=(y - 0.5) * kap + 0.5,
        z=0,
    )
    a = g.sep(g.call("ShaderNodeVectorMath", {0: g.image(f"{INK}/stroke.png", uv, interp="Cubic")}, operation="ADD"))
    hd = g.sat((fr - (t0s - 1.0)) / (t1 - t0s + 1.0))
    hd = 1.0 - (1.0 - hd) * (1.0 - hd)
    hd = u0 * g.sat((fr - (t0s - 3.0)) / 2.5) + (1.0 - u0) * hd  # the lead-in runs along the line first
    vis = g.step(hd * 1.02 + 0.004, hd * 1.02 - 0.012, x)
    xs = (x - u0) / (1.0 - u0)
    soak = g.step(a[2] * 18.0, a[2] * 18.0 + 3.0, fr - t0s - xs * (t1 - t0s) - 1.0)
    rib = g.step(0.0, 0.20, y) * g.step(1.0, 0.80, y)
    head = g.step(0.0, u0 * 0.55, x)  # the first of it is still the line: it comes up out of the black
    wash = g.step(u0 * 0.45, u0 * 1.25, x)  # no bleeding where line and stroke are one
    d_ = 1.0 - (1.0 - a[0] * 0.985 * g.step(0.0, 0.04, y) * g.step(1.0, 0.96, y) * head) * (
        1.0 - a[1] * soak * rib * 0.7 * wash
    )
    d_ = g.sat(d_ * vis)
    t = g.exp(d_ * d_ * -2.6 - d_ * 1.05)
    t = g.sat(g.mix(t, 0.0, g.step(0.90, 1.0, d_)))
    _ = done(g.transparent(g.xyz(t * 0.985 + 0.015, t * 0.986 + 0.014, t * 0.987 + 0.013)))
    me = tri_mesh("arc", vs, fs, attrs={"lx": [a_ for a_, _ in us], "lv": [b for _, b in us]}, mat=m)
    o = obj("arc", me)
    o.parent = cam
    for v in ("visible_shadow", "visible_diffuse", "visible_glossy"):
        setattr(o, v, False)
    for f in range(t0s - 6, 1107):
        k = dist(f) - 0.07
        o.scale = (k, k, k)
        _ = o.keyframe_insert("scale", frame=f)
    return o

# ---------------------------------------------------------------- S14: the four works fall into one stroke
def fall_group(g: G, at: Callable[[str], X], fr: X, axis: tuple[float, float], kap: float = 0.125) -> tuple[X, X, X, X]:
    """log-spiral fall: every piece reaches the axis at its own frame ta; r = rho (e^(kappa (ta-t)) - 1), theta = th0
    - ln(r)/b"""
    dt = g.max(at("ta") - fr, 0.0)
    r = at("rho") * (g.exp(dt * kap) - 1.0)
    an = at("th") - g.log(r + 0.03) * 1.35
    _ = g.sat(r * 0.55)
    z = g.mix(at("zs"), at("z0"), 1.0 - g.exp(r * -1.1))
    # a piece leaves between two frames, never while the shutter is open: otherwise Cycles loses the motion blur of
    # all of them
    return (g.xyz(r * g.cos(an) + axis[0], r * g.sin(an) * 0.85 + axis[1], z), r, an, (g.floor(fr + 0.5) < at("ta")))

def fall_into(
    axis: tuple[float, float], zr: tuple[float, float], t0: int, t1: int, seed: int = 21
) -> list[bpy.types.Object]:
    """gold dust, paper flowers' petals, foam and dark water, scraps of the painted scroll"""
    rng = np.random.default_rng(seed)
    out: list[bpy.types.Object] = []

    def base(n: int, rho: tuple[float, float], sz: float) -> dict[str, F64]:
        ta = t0 + 3 + (t1 - t0 - 3) * np.sqrt(rng.random(n))
        return {
            "ta": ta,
            "rho": rng.uniform(*rho, n),
            "th": rng.uniform(0, 2 * math.pi, n),
            "zs": rng.uniform(*zr, n),
            "z0": rng.uniform(zr[0] - 1.0, zr[1] + 0.9, n),
            "sz": np.exp(rng.normal(math.log(sz), 0.45, n)),
            "r1": rng.random(n),
            "r2": rng.random(n),
            "r3": rng.random(n),
        }

    # points: gold dust, foam, indigo water
    def c(h: str) -> F64:
        return np.array(lin(h)[:3])

    m = star_mat("fall_m")
    for name, n, rho, sz, cols, lum in (
        ("gold", 52000, (0.04, 0.42), 0.00080, ("#FFE2A8", "#F59E33", "#FFF3DC"), 2.4),
        ("foam", 3800, (0.05, 0.36), 0.0022, ("#F8EFE2", "#DDE3E6", "#F8EFE2"), 0.95),
        ("water", 2800, (0.05, 0.36), 0.0030, ("#24406B", "#54789A", "#16233F"), 1.0),
    ):
        q = base(n, rho, sz)
        k = rng.integers(0, 3, n)
        col = np.stack([c(x) for x in cols])[k]
        o = pointcloud(
            name="fall_" + name,
            ps=np.zeros((n, 3)),
            attrs={**q, "col": col, "lum0": lum * np.exp(rng.normal(0, 0.5, n))},
            mat=m,
        )
        _t, g, geo, fin = geonodes("fall_" + name)
        at = g.named
        fr = g.frame()
        p, r, _an, on = fall_group(g, at, fr, axis)
        geo = g.store(geo, "on", on)
        geo = g.setpos(geo, p)
        geo = g.delete(geo, g.named("on") < 0.5)
        mp = g.node("GeometryNodeMeshToPoints")
        _ = g.link(geo.s, mp.inputs[0])
        g.put(mp.inputs["Radius"], at("sz"))
        q_ = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
        _ = attach(o, fin(g.setmat(q_, m)))
        out.append(o)
    # petals and scraps of the scroll
    mp_, g, done = shader("fall_petal")
    u = g.attr("pu")
    s_ = g.step(-0.02, 0.02, g.attr("pv"))
    _ = done(
        g.emission(
            col=g.ramp(u, [(0, lin("#FFE3B0")[:3]), (0.4, lin("#FFA043")[:3]), (1, lin("#D9501C")[:3])]),
            strength=g.mix(0.55, 1.0, s_) * 1.15,
        )
    )
    ms, g, done = shader("fall_scrap")
    uv = g.tc("UV")
    off = g.attr("uvo", out="Vector", kind="INSTANCER")
    im = g.sep(
        g.call(
            t="ShaderNodeVectorMath",
            ins={0: g.image(f"{INK}/main_a.png", uv * (0.085, 0.30, 1.0) + off, interp="Cubic", ext="REPEAT")},
            operation="ADD",
        )
    )
    ed = g.noise(uv, 6.0, detail=4)
    rag = g.min(uv.x, 1.0 - uv.x) + (ed - 0.5) * 0.22
    rag2 = g.min(uv.y, 1.0 - uv.y) + (ed - 0.5) * 0.16
    a = g.step(0.02, 0.05, g.min(rag, rag2))
    d = 1.0 - (1.0 - im[0]) * (1.0 - im[1])
    bf = g.geo("Backfacing")
    _ = done(g.mixsh(a, g.transparent(), g.emission(ink_on(g, d * (1.0 - bf * 0.72), vec=uv), g.mix(0.95, 0.66, bf))))

    def card(name: str, mat: bpy.types.Material, nx: int = 4, ny: int = 6) -> bpy.types.Mesh:
        vs = [
            ((i / nx - 0.5) * 0.62, (j / ny - 0.5), 0.10 * math.sin(j / ny * 3.0) + 0.05 * math.sin(i / nx * 4 + 1))
            for j in range(ny + 1)
            for i in range(nx + 1)
        ]
        fs = [
            (j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
            for j in range(ny)
            for i in range(nx)
        ]
        return tri_mesh(
            name=name,
            vs=vs,
            fs=fs,
            uv=[(i / nx, j / ny) for j in range(ny + 1) for i in range(nx + 1)],
            mat=mat,
            smooth=True,
        )

    for name, n, rho, sz, me in (
        ("petal", 1900, (0.05, 0.40), 0.032, petal_card("fall_petal", mp_)),
        ("scrap", 170, (0.09, 0.36), 0.088, card("fall_scrap", ms)),
    ):
        q = base(n, rho, sz)
        q["uvo"] = np.stack([rng.uniform(0.10, 0.86, n), rng.uniform(0.12, 0.62, n), 0 * q["r1"]], 1)
        src = hidden("src_" + name, [bpy.data.objects.new("src_" + name, me)])
        o = pointcloud("fall_" + name, np.zeros((n, 3)), q)
        _t, g, geo, fin = geonodes("fall_" + name)
        at = g.named
        fr = g.frame()
        p, r, _an, on = fall_group(g, at, fr, axis)
        geo = g.store(geo, "on", on)
        geo = g.store(geo, "nr", g.step(0.55, 0.62, g.dist(p, camera_pos(g))))
        geo = g.store(geo, "k", g.step(0.0, 0.5, r))  # nothing big may cover the lens
        geo = g.setpos(geo, p)
        geo = g.delete(geo, g.named("on") < 0.5)
        ip = g.node("GeometryNodeInstanceOnPoints")
        ci = g.node("GeometryNodeCollectionInfo")
        put(ci.inputs[0], src)
        _ = g.link(geo.s, ip.inputs["Points"])
        _ = g.link(ci.outputs[0], ip.inputs["Instance"])
        k = g.named("k")
        sc = at("sz") * (0.12 + 0.88 * k) * g.named("nr")
        g.put(ip.inputs["Scale"], g.xyz(sc * (0.25 + 0.75 * k), sc * (1.0 + 0.9 * (1.0 - k)), sc))
        a = at("ta") - fr
        g.put(
            sock=ip.inputs["Rotation"],
            v=g.call(
                t="FunctionNodeEulerToRotation",
                ins={
                    0: g.xyz(
                        x=(at("r1") * 6.3 + a * 0.16) * k + (1.0 - k) * 1.5708,
                        y=(at("r2") * 6.3 + a * 0.11) * k,
                        z=at("r3") * 6.3 + a * 0.09,
                    )
                },
            ),
        )
        _ = attach(o, fin(X(g, ip.outputs[0])))
        out.append(o)
    return out

def stroke_png(path: str) -> str:
    """the upright stroke as it stands in her iris"""
    if not os.path.exists(path):
        from PIL import Image

        n = 512
        y, x = np.mgrid[0:n, 0:n] / (n - 1.0) - 0.5
        a = np.exp(-((x / 0.030) ** 2)) * (np.abs(y) < 0.34)
        g_ = np.exp(-((x / 0.11) ** 2)) * np.exp(-((y / 0.36) ** 4)) * 0.35
        a_all = np.clip(a + g_, 0, 1)
        im = np.zeros((n, n, 4), "u1")
        im[..., 0] = 255
        im[..., 1] = (236 + a * 16).astype("u1")
        im[..., 2] = (190 + a * 50).astype("u1")
        im[..., 3] = (a_all * 255).astype("u1")
        Image.fromarray(im).save(path)
    return path

# two straight fingers, the others closed, the thumb folded over the ring finger, not through it
SEAL_HAND: Final[dict[str, Bend]] = {
    "thumb": (17, 27, 48, 7),
    "index": (4, 3, 2, 7),
    "middle": (6, 4, 3, -5),
    "ring": (67, 88, 47, 0),
    "pinky": (71, 86, 45, 0),
}

def cam10(t: float) -> Vector:
    """where the lens of S10 is while she looks at it"""
    return crane(min(max(t, 834), 896))[0] + Vector((0, C_, 0))

def pollen(n: int = 800, seed: int = 12) -> bpy.types.Object:
    """motes of light that rise from the water round her when the first flower opens; out of focus they become soft
    discs"""
    rng = np.random.default_rng(seed)
    r = 0.7 + 7.5 * rng.random(n) ** 0.8
    th = rng.uniform(0, 2 * math.pi, n)
    m, g, done = shader("pollen")
    _ = done(g.emission(g.mix(lin("#F07A22"), lin("#FFC465"), g.attr("lum")), g.attr("lum") * 1.3 + 0.35))
    o = pointcloud(
        name="pollen",
        ps=np.stack([r * np.cos(th), r * np.sin(th) + 0.6, 0 * r], 1),
        attrs={
            "tb": 841 + rng.uniform(0, 1, n) ** 1.3 * 34 + r * 1.2,
            "vz": rng.uniform(0.18, 0.85, n),
            "r1": rng.random(n),
            "r2": rng.random(n),
            "sz": np.exp(rng.normal(math.log(0.0042), 0.5, n)),
            "lum0": rng.random(n),
        },
        mat=m,
    )
    _t, g, geo, fin = geonodes("pollen_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", (fr > at("tb")))
    geo = g.setpos(
        geo=geo,
        offset=g.xyz(
            x=g.sin(a * 2.1 + at("r1") * 6.3) * 0.10 + (at("r1") - 0.5) * a * 0.5,
            y=g.cos(a * 1.7 + at("r2") * 6.3) * 0.10,
            z=a * at("vz") * 1.5,
        ),
    )
    geo = g.delete(geo, g.named("on") < 0.5)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("sz") * g.step(0.0, 0.25, a) * g.step(905.0, 880.0, fr))
    q = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
    _ = attach(o, fin(g.setmat(q, m)))
    return no_blur(o)

# ---------------------------------------------------------------- pieces for the montage (S27)
def burst(
    c: Point,
    f0: float,
    n: int = 1200,
    seed: int = 31,
    speed: float = 2.6,
    size: float = 0.0035,
    col: tuple[str, str, str] = ("#FFF3D8", "#FFB04A", "#F0702A"),
) -> bpy.types.Object:
    """sparks of pollen thrown out of an opening flower"""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * math.pi, n)
    el = np.arcsin(rng.uniform(0.10, 1.0, n))
    v = speed * rng.gamma(2.2, 0.36, n)
    v_ = np.stack([np.cos(th) * np.cos(el), np.sin(th) * np.cos(el), np.sin(el)], 1) * v[:, None]
    q = np.stack([np.array(lin(x)[:3]) for x in col])[rng.integers(0, 3, n)]
    m = star_mat("burst_m", level=2.0)
    o = pointcloud(
        name="burst",
        ps=np.zeros((n, 3)),
        attrs={
            "v": v_,
            "tb": f0 + rng.uniform(0, 3.5, n),
            "sz": size * np.exp(rng.normal(0, 0.55, n)),
            "lum0": np.exp(rng.normal(0, 0.6, n)),
            "col": q,
            "life": rng.uniform(9, 26, n),
        },
        mat=m,
    )
    o.location = c
    _t, g, geo, fin = geonodes("burst_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", (fr > at("tb")))
    k = (1.0 - g.exp(a * -5.0)) / 5.0
    geo = g.setpos(geo, at("v", "FLOAT_VECTOR") * k * 1.6 + g.xyz(0, 0, a * a * -0.55))
    geo = g.delete(geo, g.named("on") < 0.5)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("sz") * g.step(1.0, 0.4, a * 24.0 / at("life")))
    q_ = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
    _ = attach(o, fin(g.setmat(q_, m)))
    return no_blur(o)

def petal_wind(
    f0: int,
    card: Card = petal_card,
    center: tuple[float, float] = (0, 0),
    n: int = 900,
    seed: int = 33,
    speed: float = 5.2,
    dir: Point = (1.0, 0.18, 0.10),
    box: Point = (5.5, 4.5, 3.4),
    size: tuple[float, float] = (0.030, 0.085),
) -> bpy.types.Object:
    """petals driven through the picture by a strong wind"""
    rng = np.random.default_rng(seed)
    m, g, done = shader("wpetal")
    u = g.attr("pu")
    s_ = g.step(-0.02, 0.02, g.attr("pv"))
    _ = done(
        g.emission(
            col=g.ramp(u, [(0, lin("#FFE3B0")[:3]), (0.4, lin("#FFA043")[:3]), (1, lin("#D9501C")[:3])]),
            strength=g.mix(0.62, 1.08, s_),
        )
    )
    src = hidden("wpetal_src", [bpy.data.objects.new("wpetal0", card("wpetal0", m))])
    ps = np.stack(
        [rng.uniform(-box[0], box[0], n), rng.uniform(-box[1], box[1], n) + 0.6, rng.uniform(0.1, box[2], n)], 1
    )
    o = pointcloud(
        name="wpetals",
        ps=ps,
        attrs={
            "r1": rng.random(n),
            "r2": rng.random(n),
            "r3": rng.random(n),
            "sp": rng.uniform(0.6, 1.5, n),
            "sz": rng.uniform(*size, n),
        },
    )
    o.location = (*center, 0)
    _t, g, geo, fin = geonodes("wpetal_gn")
    at = g.named
    fr = g.frame()
    a = (fr - float(f0)) / 24.0
    ps = g.pos()
    d = a * at("sp") * speed
    x = g.m("FLOORED_MODULO", ps.x + box[0] + d * dir[0], 2 * box[0]) - box[0]
    pos = g.xyz(
        x=x,
        y=ps.y + d * dir[1] + g.sin(a * 6.0 + at("r1") * 9.0) * 0.15,
        z=ps.z + d * dir[2] * (at("r2") - 0.3) + g.cos(a * 5.0 + at("r3") * 9.0) * 0.12,
    )
    geo = g.setpos(geo, pos)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    put(ci.inputs[0], src)
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    g.put(ip.inputs["Scale"], at("sz"))
    g.put(
        sock=ip.inputs["Rotation"],
        v=g.call(
            t="FunctionNodeEulerToRotation",
            ins={0: g.xyz(at("r1") * 6.3 + a * 7.0, at("r2") * 6.3 + a * 5.0, at("r3") * 6.3 + a * 4.0)},
        ),
    )
    _ = attach(o, fin(X(g, ip.outputs[0])))
    return o

def petal_breath(
    f0: float,
    at0: Point,
    dir: Point,
    card: Card = petal_card,
    n: int = 150,
    seed: int = 57,
    speed: float = 4.3,
    size: tuple[float, float] = (0.015, 0.044),
) -> bpy.types.Object:
    """petals that lie in two hands and are blown off them: they leave within five frames, the first ones fast, in a
    cone round dir, slow down in the air, tumble and begin to sink"""
    rng = np.random.default_rng(seed)
    m, g, done = shader("bpetal")
    u = g.attr("pu")
    s_ = g.step(-0.02, 0.02, g.attr("pv"))
    _ = done(
        g.emission(
            col=g.ramp(u, [(0, lin("#FFE3B0")[:3]), (0.4, lin("#FFA043")[:3]), (1, lin("#D9501C")[:3])]),
            strength=g.mix(0.62, 1.08, s_),
        )
    )
    src = hidden("bpetal_src", [bpy.data.objects.new("bpetal0", card("bpetal0", m))])
    d = np.array(dir, float)
    d /= np.linalg.norm(d)
    a = np.cross(d, (0, 0, 1.0))
    a /= np.linalg.norm(a)
    b = np.cross(a, d)
    r = rng.normal(0, 0.36, (n, 2))
    v = d + r[:, :1] * a + r[:, 1:] * b
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * (speed * rng.gamma(5.0, 0.2, n))[:, None]
    tb = f0 + 5.0 * rng.random(n) ** 1.6
    v *= (1.25 - 0.10 * (tb - f0))[:, None]
    q = rng.normal(0, 1, (n, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    p = np.array(at0) + q * rng.random((n, 1)) ** 0.5 * [0.050, 0.038, 0.012] + [0, 0, 0.012]
    sz = rng.uniform(*size, n)
    sz[:26] *= 0.75
    o = pointcloud(
        name="bpetals",
        ps=p,
        attrs={"v": v, "tb": tb, "sz": sz, "r1": rng.random(n), "r2": rng.random(n), "r3": rng.random(n)},
    )
    _t, g, geo, fin = geonodes("bpetal_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    k = (1.0 - g.exp(a * -2.1)) / 2.1
    w = g.min(a * 5.0, 1.0)
    geo = g.setpos(
        geo=geo,
        offset=at("v", "FLOAT_VECTOR") * k
        + g.xyz(
            x=g.sin(a * 9.0 + at("r1") * 6.3) * 0.05 * w,
            y=g.cos(a * 8.0 + at("r2") * 6.3) * 0.05 * w,
            z=a * a * -0.30 + g.sin(a * 7.0 + at("r3") * 6.3) * 0.04 * w,
        ),
    )
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeCollectionInfo")
    put(ci.inputs[0], src)
    _ = g.link(geo.s, ip.inputs["Points"])
    _ = g.link(ci.outputs[0], ip.inputs["Instance"])
    er = g.xyz(
        x=at("r1") * 6.3 + a * (at("r2") * 16.0 + 4.0),
        y=at("r2") * 6.3 + a * (at("r3") * 14.0 - 5.0),
        z=at("r3") * 6.3 + a * 6.0,
    )
    g.put(ip.inputs["Rotation"], g.call("FunctionNodeEulerToRotation", {0: er}))
    g.put(ip.inputs["Scale"], at("sz"))
    _ = attach(o, fin(X(g, ip.outputs[0])))
    return o

def ink_dots(f0: int, f1: int, n: int = 420, seed: int = 51) -> bpy.types.Object:
    """drops of ink thrown up by the rising ranges"""
    rng = np.random.default_rng(seed)
    m, g, done = shader("inkdot")
    _ = done(g.emission((0.0065, 0.0050, 0.0046, 1), 1.0))
    tb = rng.uniform(f0, f1, n)
    ps = np.stack([rng.uniform(-26, 30, n), rng.uniform(-18, 24, n), np.full(n, -1.0)], 1)
    o = pointcloud(
        name="inkdots2",
        ps=ps,
        attrs={
            "tb": tb,
            "vx": rng.normal(0, 5.0, n),
            "vz": rng.gamma(4.0, 6.5, n),
            "sz": np.clip(np.exp(rng.normal(math.log(0.075), 0.75, n)), 0, 0.42),
        },
        mat=m,
    )
    _t, g, geo, fin = geonodes("inkdots2_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    geo = g.store(geo, "on", (fr > at("tb")))
    geo = g.setpos(geo, offset=g.xyz(at("vx") * a, 0, at("vz") * a - a * a * 9.0))
    geo = g.delete(geo, g.named("on") < 0.5)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("sz") * g.step(1.0, 0.4, a * 1.3))
    _ = attach(o, fin(g.setmat(X(g, mp.outputs[0]), m)))
    for f, h_ in ((f0, False), (f1 - 1, False), (f1, True)):
        o.hide_render = h_
        _ = o.keyframe_insert("hide_render", frame=f)
    return o

def near_stars(rs: float, spin: Turn, n: int = 26000, seed: int = 61) -> bpy.types.Object:
    """bright dust above and below the disc near the outer arms: it streams past a camera that flies along the edge"""
    rng = np.random.default_rng(seed)
    r = rs * rng.uniform(0.45, 0.95, n)
    th = rng.uniform(math.radians(-150), math.radians(-40), n)
    z = rng.normal(0, 0.055 * rs, n)

    def c(k: str) -> F64:
        return np.array(lin(k)[:3])

    m = rng.random(n)[:, None]
    col = c(GOLD_STARS.inner) * (1 - m) + c(GOLD_STARS.arm) * m
    st = star_mat("near_m")
    o = pointcloud(
        name="near_stars",
        ps=np.stack([r * np.cos(th), r * np.sin(th), z], 1),
        attrs={
            "r": r,
            "th": th,
            "sz": np.exp(rng.normal(math.log(0.16), 0.6, n)),
            "lum0": np.exp(rng.normal(0.9, 0.7, n)),
            "col": col,
        },
        mat=st,
    )
    _t, g, geo, fin = geonodes("near_gn")
    at = g.named
    fr = g.frame()
    rr = at("r")
    an = at("th") + spin(g, fr)
    p = g.pos()
    pos = g.xyz(rr * g.cos(an), rr * g.sin(an), p.z)
    geo = g.setpos(geo, pos)
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("sz"))
    q = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
    _ = attach(o, fin(g.setmat(q, st)))
    return o

def bokeh(n: int = 150, seed: int = 14) -> bpy.types.Object:
    """a few bright embers far behind her that the lens turns into soft discs while the camera is on her face"""
    rng = np.random.default_rng(seed)
    m, g, done = shader("bokeh")
    _ = done(
        g.emission(g.mix(lin("#F07A22"), lin("#FFC465"), g.attr("lum")), (g.attr("lum") * 26.0 + 9.0) * g.attr("dim"))
    )
    o = pointcloud(
        name="bokeh",
        ps=np.stack([rng.uniform(-7.5, 7.5, n), rng.uniform(3.0, 12.0, n), rng.uniform(-0.4, 1.9, n)], 1),
        attrs={
            "tb": rng.uniform(843, 857, n),
            "vz": rng.uniform(0.35, 1.0, n),
            "r1": rng.random(n),
            "sz": rng.uniform(0.004, 0.0085, n),
            "lum0": rng.random(n),
        },
        mat=m,
    )
    _t, g, geo, fin = geonodes("bokeh_gn")
    at = g.named
    fr = g.frame()
    a = g.max(fr - at("tb"), 0.0) / 24.0
    rn = g.max(at("sz"), (g.dist(g.pos(), camera_pos(g)) - 1.5) * 0.0036)
    geo = g.store(geo, "rn", rn)
    # nearly as large as the lens will draw it and dimmer by the area: a tiny bright point is hit by too few samples
    # and gives mottled patches
    geo = g.store(geo, "dm", at("sz") * at("sz") / (rn * rn))
    geo = g.setpos(geo, offset=g.xyz(g.sin(a * 2.0 + at("r1") * 6.3) * 0.2, 0, a * at("vz")))
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs[0])
    g.put(mp.inputs["Radius"], at("rn") * g.step(0.0, 0.35, a) * g.step(873.0, 867.0, fr))
    q = g.store(X(g, mp.outputs[0]), "lum", at("lum0"))
    q = g.store(q, "dim", at("dm"))
    _ = attach(o, fin(g.setmat(q, m)))
    for f, h_ in ((840, True), (842, False), (873, False), (874, True)):
        o.hide_render = h_
        _ = o.keyframe_insert("hide_render", frame=f)
    return no_blur(o)
