from __future__ import annotations

from collections.abc import Callable
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final, final, override

from blender.lib.opus_lib import box, camera, obj
from blender.lib.shot import R, Shot, ease
from blender.lib.stream import Stream
from blender.shots import act_a as aa
from blender.shots.sea import (
    Footfall,
    G,
    Number,
    Waves,
    X,
    bank,
    card,
    hair_light,
    heroine,
    light_mat,
    mat,
    onto,
    plus,
    rail,
    sea,
    step_rings,
    sun_field,
)
from common.bl import fcurves, fill, find, layer, layer_of, lens, mesh, put
from common.kinds import F32
from fx import plan06

import bpy
from mathutils import Vector
import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Air

S: Final[Shot] = Shot("S06", 384, 473, spp=48, mblur=True, shutter=0.5)
F: Final[int] = 384
E: Final[int] = 473
CACHE: Final[str] = os.environ.get("S06_CACHE", R + "/cache/s06")
HOT: Final[tuple[float, float, float]] = (1.0, 0.86, 0.64)
AMB: Final[tuple[float, float, float]] = (1.0, 0.58, 0.225)
DEEP: Final[tuple[float, float, float]] = (1.0, 0.42, 0.13)  # black and gold: the weaker the light, the deeper the gold
# how loud the drum is, frame by frame
DRUM: Final[list[float]] = json.loads(Path(R + "/audio/drive.json").read_text())["env"]["kick"]

def t(f: float) -> float:
    return f - F

def drum(f: float) -> float:
    return sum(DRUM[max(0, min(len(DRUM) - 1, int(f) - k))] * w for k, w in ((0, 0.5), (1, 0.3), (2, 0.2)))

def beat(f: float) -> float:
    return drum(f) * ease((f - 428) / 6)

def opening(f: float) -> float:
    return plan06.opening(f)

def width(f: float) -> float:
    u = opening(f)
    return 1 - 0.69 * u + 0.75 * math.exp(-t(f) / 2.4) * (f >= F)

def stretch(f: float) -> float:
    return (1 + (0.42 * math.exp(-t(f) / 5.0) * math.cos(t(f) / 4.2) if f >= F else 0)) * (1 + 0.012 * beat(f))

def power(f: float) -> float:
    # light of the mist: the hit, later the heartbeat of the drums
    return 0.0 if f < F else 1 + 2.6 * math.exp(-t(f) / 3.2) + 0.42 * beat(f)

def shake(f: float) -> tuple[float, float]:
    a = 0.0070 * math.exp(-t(f) / 3.0) if f >= F else 0
    b = 0.0042 * plan06.ss(396, 406, f) * (f < plan06.CUT)
    c = 0.0050 * math.exp(-(f - plan06.HIT) / 4.0) if f >= plan06.HIT else 0
    k = a + b + c
    return k * math.sin(f * 2.9), k * math.cos(f * 2.3) * 0.8

def choreo(rig: bpy.types.Object) -> Actor:
    """The hand is still on the light when it bursts. The blast throws the arm aside and pushes her onto the back foot
    (a step, down on f391); she stands, head up, both hands open, and looks at what is coming; when the lip closes
    over her she gives way a hand's breadth and no more.
    When the gold rain falls she is where she was. The weight goes over to one side, she breathes, and on bar 10 one
    hand comes up beside her and takes the rain."""
    from char.lib import anim

    a = anim.Actor(rig, ground=-0.10)
    aa.own(a)
    a.place((0, 0.10), yaw=180)
    a.poise("L", fwd=0.085, wide=0.02, toe=14)
    aa.step(a, "R", (0, 0), 180, 384.5, 391, fwd=-0.16, wide=0.05, h=0.05, toe=26, settle=6)
    a.step("R", 425, 434, *a.stand("R", Vector((0, 0, 0)), 180, 0.018, -0.03, 18), h=0.03)
    aa.flow(
        actor=a,
        keys=[
            aa.Stance(f=330, side=0.0, fwd=0.03, up=-0.008, hips=(6, 0, 5), torso=(8, 1, 6), face=(-6, 0, -4)),
            aa.Stance(f=384, fwd=0.04, up=-0.006, hips=(7, 0, 5), torso=(9, 1, 7), face=(-7, 0, -4)),
            aa.Stance(
                f=388, side=-0.02, fwd=-0.05, up=-0.030, hips=(-3, -2, -9), torso=(-12, -4, -14), face=(-2, 5, 16)
            ),
            aa.Stance(f=393, side=-0.012, fwd=-0.012, up=-0.040, hips=(4, -1, -6), torso=(6, -1, -5), face=(2, 2, 5)),
            aa.Stance(f=399, side=-0.006, fwd=0.012, up=-0.022, hips=(1, 0, -3), torso=(-5, 1, -1), face=(-16, 0, 1)),
            aa.Stance(f=405, side=-0.004, fwd=-0.004, up=-0.014, hips=(-1, 0, -2), torso=(-11, 1, 0), face=(-24, 0, 0)),
            aa.Stance(f=409, fwd=0.012, up=-0.050, hips=(4, 0, -2), torso=(9, 0, 1), face=(4, 0, 1)),
            aa.Stance(f=418, side=0.006, fwd=0.0, up=-0.016, hips=(1, 1, -1), torso=(-2, 1, 1), face=(-9, 0, 0)),
            aa.Stance(f=430, side=0.030, up=-0.006, hips=(0, 3.5, 3), torso=(-3, -3, -3), face=(-11, 2, 0)),
            aa.Stance(f=444, side=0.034, fwd=0.004, up=0.0, hips=(-1, 4, 4), torso=(-6, -2, -7), face=(-12, -3, -6)),
            aa.Stance(f=460, side=0.028, up=-0.004, hips=(0, 3.5, 3), torso=(-4, -3, -5), face=(-8, -4, -8)),
            aa.Stance(f=480, side=0.026, up=-0.003, face=(-9, -3, -7)),
        ],
        soft=1.3,
    )
    _ = aa.arm(
        actor=a,
        sd="R",
        keys=[
            aa.Reach(f=330, at=(0.02, 0.92, 0.14), el=(0.58, -0.08, -0.80), roll=48, flex=-22, dev=-6),
            aa.Reach(f=384.4, at=(0.03, 0.93, 0.15)),
            aa.Reach(f=386.5, at=(0.46, 0.74, 0.34), el=(0.45, -0.45, -0.75), roll=20, flex=-30),
            aa.Reach(f=389.5, at=(0.88, 0.06, 0.26), el=(0.35, -0.60, -0.72), roll=10, flex=-8),
            aa.Reach(f=395, at=(0.78, 0.02, -0.46), roll=30, flex=10),
            aa.Reach(f=401, at=(0.60, 0.16, -0.74), el=(0.42, -0.68, -0.60), roll=-8, flex=0),
            aa.Reach(f=405.5, at=(0.66, 0.12, -0.70), roll=-20, flex=-8),
            aa.Reach(f=409, at=(0.52, -0.10, -0.80), roll=6, flex=4),
            aa.Reach(f=420, at=(0.46, 0.02, -0.86), roll=10, flex=8),
            aa.Reach(f=432, at=(0.48, 0.10, -0.83), roll=-10, flex=8),
            aa.Reach(f=442, at=(0.74, 0.46, -0.36), el=(0.36, -0.62, -0.70), roll=-66, flex=-4),
            aa.Reach(f=451, at=(0.80, 0.44, -0.22), roll=-74, flex=-8),
            aa.Reach(f=464, at=(0.76, 0.42, -0.26), roll=-70, flex=2),
            aa.Reach(f=480, at=(0.74, 0.42, -0.28)),
        ],
        soft=1.3,
    )
    _ = aa.arm(
        actor=a,
        sd="L",
        keys=[
            aa.Reach(f=330, at=(0.42, -0.30, -0.80), el=(0.55, -0.72, -0.40), roll=16, flex=6),
            aa.Reach(f=384.4, at=(0.42, -0.30, -0.80)),
            aa.Reach(f=389, at=(0.80, -0.26, -0.30), el=(0.40, -0.62, -0.66), roll=30, flex=-16),
            aa.Reach(f=396, at=(0.60, 0.02, -0.74), roll=26, flex=8),
            aa.Reach(f=404, at=(0.62, 0.10, -0.72), roll=0, flex=-6),
            aa.Reach(f=409.5, at=(0.50, -0.12, -0.82), roll=14, flex=6),
            aa.Reach(f=422, at=(0.40, -0.04, -0.90), flex=8),
            aa.Reach(f=446, at=(0.44, -0.10, -0.87), roll=20, flex=4),
            aa.Reach(f=480, at=(0.42, -0.08, -0.88)),
        ],
        soft=1.5,
    )
    _ = a.hand("LR", "elegant", 300, 301)
    _ = a.hand("R", "touch", 310, 311)
    _ = a.hand("LR", "open", 385, 389)
    _ = a.hand("L", "court", 412, 420)
    _ = a.hand("R", "elegant", 410, 418)
    _ = a.hand("R", "cupped", 436, 446)
    return a

def wind() -> Air:
    from char.lib import dyn

    d = (-0.80, -0.62, 0.18)
    return dyn.mix(
        (F - 60, dyn.calm(d)),
        (384, dyn.calm(d)),
        (386, dyn.strong_side((0.15, -1, 0.22), k=1.0)),
        (396, dyn.sea_breeze((0.1, 0.9, 0.1), k=1.0)),
        (405, dyn.storm(d, k=1.15)),
        (412, dyn.storm(d, k=0.8)),
        (430, dyn.strong_side(d, k=0.8)),
        (455, dyn.sea_breeze(d, k=1.1)),
        (480, dyn.sea_breeze(d, k=0.9)),
    )

def colour(g: G, s: X) -> X:
    """radiance -> warm colour: deep amber when weak, nearly white when strong"""
    return g.mixc(g.mixc((*DEEP, 1), (*AMB, 1), g.smooth(s, 0.02, 0.20)), (*HOT, 1), g.smooth(s, 0.45, 1.9))

# ---------------------------------------------------------------- the sun, as a formula
# the sky shows it, the water bends it
def rays(g: G, xp: X, zp: X, u: Number, wi: Number, sx: Number, soft: float = 0.0) -> tuple[X, X, X, X]:
    """light of the twenty-four rays at a point of the plane y=900 -> (rays, colour of the rays, golden mist around
    and between them). soft: metres of blur, for the look through water"""
    zc = (zp - 150.0) / sx + 150.0
    xc = xp / sx
    d, r, phi, l_, k = sun_field(g, xc, zc, u, wi)
    hw = wi * 13.0 + soft
    q = r * g.abs(g.sin(phi)) / hw
    al = r / (l_ * 1.05)
    ts = g.frame
    a = g.noise(g.xyz(r * phi / (hw * 0.55) + k * 3.7, r / 62.0 - ts * 0.030, k * 1.3), 1.0, 2, 0.55)
    silk = g.smooth(a, 0.30, 0.70)  # threads of light that run outwards
    tip = g.smooth(al, 1.0, 0.50)
    core = g.smooth(q, 1.0, 0.10) * tip
    skirt = g.gauss(q, 1.05) * g.smooth(al, 1.10, 0.42)
    hub = g.gauss(r, 30.0 + soft)
    s = core * (1.05 + 0.75 * silk) * g.smooth(al, 1.05, 0.05, 0.62, 1.25) + skirt * 0.50 + hub * 1.5
    col = g.mixc(
        a=g.mixc((1.0, 0.52, 0.16, 1), (1.0, 0.80, 0.50, 1), g.smooth(s, 0.10, 0.95)),
        b=(1.0, 0.965, 0.88, 1),
        t=g.smooth(s, 0.85, 1.75),
    )
    vary = 0.62 + 0.38 * g.sin(k * 2.4 + 1.0)
    # each ray goes on as a beam in the mist
    beam = (
        g.gauss(phi * r, 5.0 + r * 0.040)
        * g.smooth(r, l_ * 0.55, l_ * 1.02)
        * g.exp(g.max(r - l_, 0.0) * (-1 / 80.0))
        * 0.30
        * vary
        * g.curve(
            fn=lambda f: float(np.interp(f, [384, 408, 414, 428], [1.0, 1.0, 0.75, 0.36])),
            f0=F - 1,
            f1=E + 2,
            name="beams",
        )
    )
    mist = 0.30 / (1.0 + d / 5.5) + 0.20 * g.exp(r * (-1 / 105.0)) + 0.030 * g.exp(r * (-1 / 330.0)) + beam
    return s, col, mist, r

def build(shot: Shot) -> None:
    def cv(n: str, fn: Callable[[float], float]) -> Callable[[G], X]:
        return lambda g: g.once(n, lambda: g.curve(fn, F - 1, E + 2, name=n))

    u, wi, sx, rf, pw = (
        cv("open", opening),
        cv("width", width),
        cv("stretch", stretch),
        cv("front", plan06.front),
        cv("power", power),
    )
    if "--nobody" in shot.args:
        _ = box("her", (0.42, 0.28, 1.72), light_mat("her", cam=0.004, scene=0.004), loc=(0, 0, 0.86))
    else:
        _rig, _a_all = heroine(shot, choreo, F, E, wind, (aa.ver(__file__),))
        from char.lib import toon

        hair_light(0.35)
        _ = toon.set_key((0, -1, -0.12), key="#FFE9CC", shade="#20130E", rim=1.3, rim_col="#FFD9A0", line=0.5)
    cam = camera((0, -30, 1.2), lens=30)
    _ = rail(
        cam=cam,
        keys=lambda f: ((0, plan06.cam(f)[0], plan06.cam(f)[1]), 0, plan06.cam(f)[2], plan06.cam(f)[3]),
        f0=F,
        f1=E,
        shake=shake,
    )
    for moved in (cam, lens(cam)):  # the camera changes its place under the white: nothing may glide there
        for fc in fcurves(moved):
            for q in fc.keyframe_points:
                if abs(q.co[0] - (plan06.CUT - 1)) < 0.01:
                    q.interpolation = "CONSTANT"

    # ---- the sky
    def halo(g: G, x: X, _y: X, z: X) -> tuple[X, X]:
        ts = g.frame
        lp = g.lightpath("Is Camera Ray")
        s, col, mist, r = rays(g, x, z, u(g), wi(g), sx(g))
        n = g.noise(
            p=g.xyz(x * 0.0050, ts * 0.0011, (z - 150.0) * 0.0064 - ts * 0.0009),
            scale=1.0,
            detail=6,
            rough=0.58,
            w=ts * 0.005,
            dist=0.7,
        )
        n2 = g.noise(g.xyz(x * 0.019, ts * 0.0020, z * 0.024 - ts * 0.004), 1.0, 4, 0.6, dist=0.4)
        rho = g.curve(lambda f: 16 + 1300 * (1 - math.exp(-max(0, t(f)) / 11)), F - 1, E + 2)
        edge = g.curve(lambda f: 0 if f < F else 1.2 * math.exp(-t(f) / 7.0), F - 1, E + 2)
        # the blast punches a hole into the mist
        punch = 1.0 - 0.35 * g.smooth(r - rho, 30.0, -160.0) + edge * g.gauss(r - rho + (n - 0.5) * 120.0, 24.0)
        # mist at the foot of the light: she stands out against it
        foot = (
            g.exp((x / 150.0) * (x / 150.0) * -1.0) * g.exp(g.max(z, 0.0) * (-1 / 12.0)) * 0.34
            + g.exp((x / 520.0) * (x / 520.0) * -1.0) * g.exp(g.max(z, 0.0) * (-1 / 20.0)) * 0.055
        )
        den = (
            g.smooth(n, 0.24, 0.78, 0.42, 1.40)
            * g.smooth(n2, 0.20, 0.80, 0.72, 1.28)
            * (0.66 + 0.5 * g.exp(z * (-1 / 80.0)))
            * punch
        )
        h = (mist + foot) * den * pw(g)
        w = g.max(h + s * 1.0, 1e-4)
        return g.mixc(colour(g, h), col, g.clamp(s * 1.6 / w)), h + s * (1.55 - lp * 0.10) * (pw(g) * 0.25 + 0.75)

    _ = card("HALO", halo, (0, 900, 520), (5600, 2200))

    def glow(g: G, xp: X, zp: X) -> X:
        s, _col, mist, _r = rays(g, xp, zp, u(g), wi(g), sx(g), soft=9.0)
        return (s * 0.55 + mist) * pw(g)

    for k, (y, h, d) in enumerate(((820, 46, 0.75), (560, 30, 0.55), (330, 20, 0.42), (170, 11, 0.30), (60, 6, 0.25))):
        _ = bank(
            name=f"BANK{k}",
            y=y,
            height=h,
            density=d,
            scale=0.9 / h,
            drift=1.2 + k * 0.5,
            glow=glow,
            on=lambda g, y=y: g.smooth(rf(g), 900 - y - 30, 900 - y + 20, 1, 0) * g.lt(g.frame, plan06.CUT - 0.5),
            seed=k + 1.0,
            gain=1.1,
            col=AMB,
        )
    # after the wave: thin mist over the mirror, lit from behind
    for k, (y, h, d) in enumerate(((780, 17, 0.62), (430, 9, 0.46), (190, 4.6, 0.34))):
        _ = bank(
            name=f"VEIL{k}",
            y=y,
            height=h,
            density=d,
            scale=0.8 / h,
            drift=1.6 + k * 0.4,
            glow=glow,
            on=lambda g, k=k: g.smooth(g.frame, 412.0 + 3 * k, 436.0 + 3 * k),
            seed=k + 11.0,
            gain=0.95,
            col=AMB,
        )
    # ---- the sea: black chop before the wave, a mirror after it
    r_ = np.random.default_rng(61)
    drops: list[Footfall] = []
    while len(drops) < 26:
        f = float(r_.uniform(413, 466))
        d = float(r_.uniform(5.5, 58))
        y = plan06.cy_b(f) + d
        x = float(r_.uniform(-1, 1) * 0.52 * d)
        if abs(x) < 1.6 and abs(y) < 2.5:
            continue
        drops.append(Footfall(f, x, y, float(r_.uniform(0.5, 1.2) * (1 - 0.5 * plan06.ss(436, 468, f)))))
    dr = step_rings(sorted(drops), slope=0.20, pace=2.3, fade=1.25, scale=0.42, flash=0, wob=0.02)

    def mirror(g: G) -> X:
        return g.once("mirror", lambda: g.smooth(g.frame, plan06.CUT - 1.2, plan06.CUT - 0.6))

    def shock(g: G, x: X, y: X, t: X) -> tuple[X, X, X, None]:
        dx, dy = x, y - 900.0
        r = g.max(g.sqrt(dx * dx + dy * dy), 1.0)
        s: X | None = None
        for h in (429.1, 446.6, 451.6, 458.2, 463.2):  # every drum of bar 10 sends one thin echo over the mirror
            q = r - (t - h) * 46.0 - 60.0
            e = g.gauss(q, 5.5) * g.sin(q * 0.75) * 0.030 * g.gt(t, h - 0.5) * g.smooth(t, h + 26, h + 20)
            s = plus(s, e)
        return mirror(g) * 0.94, s * dx / r, s * dy / r, None

    def rain(g: G, x: X, y: X, t: X) -> tuple[X, X, X]:
        a, b, _ = dr(g, x, y, t)
        m = mirror(g)
        return a * m, b * m, x * 0.0

    def calm(g: G, x: X, y: X, _t: X) -> X:
        return g.smooth(g.sqrt(x * x + y * y), 4, 22, 0.10, 1)

    _ = sea(cam, F, E, Waves(seed=11, amp=1.15, slow=0.8), hcam=1.3, calm=calm, half=0.72, shock=shock, rings=rain)
    # ---- the wave
    w = Moving(
        name="RING",
        pattern=CACHE + "/ring_{f:04d}.npz",
        mat=amber(u, wi, sx, pw),
        attrs=("X", "S", "u", "up", "ridge", "lip", "thick"),
        frames=(385, plan06.CUT),
    )
    w.o.visible_shadow = False
    w.o.visible_diffuse = False
    lens_water(cam)

def honey(g: G, ls: X) -> X:
    """light that has come through amber water: red-brown when little is left of it, honey, straw, white only where
    the sun itself stands behind"""
    c = g.mixc((0.34, 0.060, 0.008, 1), (0.94, 0.295, 0.040, 1), g.smooth(ls, 0.008, 0.12))
    c = g.mixc(c, (1.0, 0.53, 0.135, 1), g.smooth(ls, 0.10, 0.46))
    c = g.mixc(c, (1.0, 0.77, 0.37, 1), g.smooth(ls, 0.42, 1.25))
    return g.mixc(c, (1.0, 0.95, 0.80, 1), g.smooth(ls, 1.2, 3.0))

def amber(us: Callable[[G], X], wi: Callable[[G], X], sx: Callable[[G], X], pw: Callable[[G], X]) -> bpy.types.Material:
    """The wall of the ring: water with the light behind it. The view goes on through it to the sun, bent by the swell
    and the strands of the surface; the rays run on as beams inside the water, the strands gather and part the light,
    depth turns it to amber. A net of foam lies on it; the lip hangs in strands"""
    m, g, o = mat("RING")

    def at(k: str) -> X:
        return X(g, g.n("ShaderNodeAttribute", attribute_name=k).outputs["Fac"])

    x_, s_, u, up, rd, lip = (at(k) for k in ("X", "S", "u", "up", "ridge", "lip"))
    ts = g.frame
    k = plan06.H / 50.0
    d = g.camdist()

    def noise_of(p: X, det: int = 3, ro: float = 0.55) -> X:
        return g.noise(p, 1.0, det, ro)

    def q(a: float, b: float, c: float = 0.0) -> X:
        return g.xyz(x_ / (a * k), s_ / (b * k), c)

    wv = noise_of(q(16.0, 52.0, 3.0))
    w2 = noise_of(q(4.6, 17.0, 9.0))
    xw = x_ + ((wv - 0.5) * 13.0 + (w2 - 0.5) * 4.2) * k
    sw = s_ + (w2 - 0.5) * 7.0 * k

    def r(a: float, b: float, c: float = 0.0) -> X:
        return g.xyz(xw / (a * k), sw / (b * k), c)

    t0 = noise_of(r(3.4, 44.0, 5.0), 2)
    t1 = noise_of(r(0.62, 7.5, 1.0), 5, 0.62)
    t2 = noise_of(r(0.21, 1.9, 2.0), 4, 0.6)
    t3 = noise_of(r(1.35, 18.0, 6.0))
    cross = noise_of(r(7.5, 4.6, 4.0), 2, 0.5)
    slow = noise_of(q(30.0, 26.0, 14.0), 1, 0.5)
    slo2 = noise_of(q(34.0, 24.0, 15.0), 1, 0.5)
    # where the view goes on behind the water
    near = g.smooth(d, 560.0, 140.0, 0.45, 1.0)
    xp, zp = onto(g)
    mag = g.curve(lambda f: 1.0 + 0.62 * plan06.ss(398, 405.5, f), 384, plan06.CUT + 1, name="mag")
    x0, z0 = xp / mag, (zp - 150.0) / mag
    nx_, _, _ = g.sep(X(g, g.n("ShaderNodeNewGeometry").outputs["Normal"], True))
    bx = ((slo2 - 0.5) * 58.0 + nx_ * 11.0 + (t0 - 0.5) * 13.0 + (t3 - 0.5) * 4.5 + (t1 - 0.5) * 1.5) * near
    bz = ((slow - 0.5) * 70.0 + (cross - 0.5) * 7.0 + (t3 - 0.5) * 3.0) * near
    s, _, _, rr = rays(g, x0 + bx, z0 + 150.0 + bz, us(g), wi(g), sx(g), soft=2.5)
    _, _, phi, _, kk = sun_field(g, x0 + bx, z0 + 150.0 + bz, us(g), wi(g))
    r0 = g.sqrt(x0 * x0 + z0 * z0)
    beam = (
        g.gauss(phi * rr, 4.2 + rr * 0.046)
        * g.smooth(rr, 6.0, 46.0)
        * (g.exp(rr * (-1 / 170.0)) * 1.45 + g.exp(rr * (-1 / 480.0)) * 0.55)
        * (0.70 + 0.30 * g.sin(kk * 2.4 + 1.0))
    )
    glow = g.exp(r0 * (-1 / 88.0)) * 0.62 + g.exp(r0 * (-1 / 250.0)) * 0.36 + g.exp(r0 * (-1 / 820.0)) * 0.115
    # strands: lenses that gather the light, seams that swallow it
    st = g.clamp(rd * 0.25 + (t3 - 0.5) * 0.95 + (t1 - 0.5) * 0.62 + (t2 - 0.5) * 0.12 + 0.42)
    gather = g.smooth(st, 0.10, 0.85, 0.34, 1.50) * g.smooth(t0, 0.22, 0.78, 0.62, 1.34)
    thin = g.smooth(u, 11.8, 8.6) * g.smooth(u, 4.2, 5.4)
    deep = g.m("POWER", g.smooth(up, 1.0, -0.10), 1.35)
    tr = g.exp((0.12 + 1.55 * deep * (1.0 - thin * 0.8)) * -1.0) * g.smooth(up, -0.05, 0.30, 0.45, 1.0)

    def ridge_(p: X, det: int) -> X:
        return 1.0 - g.abs(noise_of(p, det, 0.55) - 0.5) * 2.0

    some = g.smooth(noise_of(r(9.0, 30.0, 65.0), 2), 0.42, 0.66)
    fil = (
        g.smooth(ridge_(r(0.80, 17.0, 61.0), 2), 0.955, 0.992) * 0.8
        + g.smooth(ridge_(r(0.33, 8.5, 62.0), 2), 0.965, 0.995) * 0.45
    ) * some
    # filaments where the light gathers, seams where it is lost: thin and sharp, that is what makes it wet
    seam = (
        g.smooth(ridge_(r(1.9, 30.0, 63.0), 2), 0.915, 0.985) * 0.46
        + g.smooth(ridge_(r(0.60, 13.0, 64.0), 2), 0.945, 0.990) * 0.22
    ) * g.smooth(some, 1.0, 0.0, 0.35, 1.0)
    ls = (
        (s * 1.5 + beam * 1.5 + glow)
        * (gather * (1.0 - g.clamp(seam)) + fil * (0.35 + st))
        * tr
        * (pw(g) * 0.25 + 0.75)
    )

    # foam: a net of threads drawn out along the water, dense at the crest and at the foot; against the light it is
    # dark, beside it it shines
    def vo(p: X) -> X:
        n = g.n("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE", voronoi_dimensions="2D")
        g.put(p, n.inputs["Vector"])
        return X(g, n.outputs["Distance"])

    def j(a: float, b: float) -> X:
        return g.xyz((w2 - 0.5) * a, (t1 - 0.5) * b, 0)

    lace = g.min(
        a=g.min(vo(r(1.35, 8.2, 5.0) + j(1.6, 1.2)) * 1.25 + 0.010, vo(r(0.50, 2.7, 6.0) + j(0.9, 0.9)) * 1.35 + 0.030),
        b=vo(r(0.20, 0.75, 7.0)) * 2.0 + 0.070,
    )
    n0 = noise_of(r(7.0, 46.0, 8.0), 5, 0.62)
    am = g.clamp(
        (n0 - 0.475) * 2.1 * g.smooth(up, 0.02, 0.30)
        + g.smooth(up, 0.80, 1.02) * 0.60 * g.smooth(u, 8.8, 5.2)
        + lip * 0.55
        + g.smooth(up, 0.20, 0.0) * (n0 - 0.08) * 1.9
    )
    f = g.smooth(am * 0.30 - lace, -0.020, 0.018) * g.smooth(am, 0.05, 0.16)
    sol = g.smooth(am + (t1 - 0.5) * 0.60 + (t2 - 0.5) * 0.25, 0.66, 0.94)
    f = g.max(f * (0.30 + 0.50 * g.smooth(t2 + (t1 - 0.5) * 0.4, 0.34, 0.62)), sol)
    lit = g.smooth(t2 * 0.55 + cross * 0.45, 0.25, 0.75)
    fo = (0.075 + glow * 1.15) * (0.30 + 1.05 * lit) * (pw(g) * 0.25 + 0.75)
    gn = noise_of(r(0.13, 0.42, 51.0), 2, 0.6)
    glint = (
        g.smooth(gn + (t2 - 0.5) * 0.25, 0.70, 0.80)
        * (0.05 + glow * 1.9)
        * g.smooth(d, 420.0, 90.0)
        * g.smooth(st, 0.35, 0.8)
    )
    rad = ls * (1.0 - f) + fo * f + glint
    # the lip: strands with nothing between them, the nearer to the tip the more; their edges catch the light
    e = g.abs(u - 9.0)
    hs_ = (
        noise_of(g.xyz(x_ / (0.50 * k), e * 0.9 + ts * 0.012, 31.0), 4, 0.6) * 0.60
        + noise_of(g.xyz(x_ / (2.1 * k), e * 0.45, 37.0), 2, 0.5) * 0.40
    )
    cut = hs_ - g.smooth(e, 0.0, 1.5, 0.60, 0.18)
    lipz = g.smooth(e, 2.0, 0.4)
    hole = g.max(g.smooth(cut, -0.01, 0.085), g.smooth(e, 1.9, 2.1))
    rim = g.gauss(cut - 0.07, 0.045) * lipz
    rad = rad * (1.0 + lipz * 0.10) + rim * (glow * 0.62 + 0.03)
    a = (1.0 - g.exp((d / 820.0) * (d / 820.0) * -1.0)) * 0.72
    hz = (glow * 0.52 + 0.012) * g.smooth(up, 1.1, 0.0, 0.55, 1.35)
    rad = rad * (1.0 - a) + hz * a  # mist between us and the far ring
    fw = g.clamp(f * fo / g.max(rad, 1e-3))
    sh = g.emission(
        color=g.mixc(
            a=honey(g, g.min(rad, 2.0 - lipz * 1.1)),
            b=g.mixc((0.80, 0.315, 0.070, 1), (1.0, 0.82, 0.52, 1), g.smooth(fo, 0.05, 0.85)),
            t=fw * 0.85,
        ),
        strength=rad,
    )
    bu = g.n("ShaderNodeBump")
    put(bu.inputs["Strength"], 0.85)
    put(bu.inputs["Distance"], 0.55 * k)
    g.put((t1 - 0.5) * 0.62 + (t2 - 0.5) * 0.20 + (t3 - 0.5) * 0.8, bu.inputs["Height"])
    gls = g.n("ShaderNodeBsdfAnisotropic", distribution="BECKMANN")
    g.put((1.0, 0.86, 0.62, 1), gls.inputs["Color"])
    put(gls.inputs["Roughness"], 0.10)
    _ = g.nt.links.new(bu.outputs[0], gls.inputs["Normal"])
    fr = g.n("ShaderNodeFresnel")
    put(fr.inputs[0], 1.333)
    _ = g.nt.links.new(bu.outputs[0], fr.inputs["Normal"])
    sh = g.mixs(sh, gls.outputs[0], X(g, fr.outputs[0]) * (1.0 - f) * 0.30 * g.smooth(u, 11.6, 13.0))
    sh = g.mixs(g.clear(), sh, hole)
    _ = g.nt.links.new(sh, o.inputs["Surface"])
    return m

@final
class Moving(Stream):
    """surface with the velocity of its points in the file (vel, metres per frame): Cycles draws it with motion blur,
    a sixth of the real one: the spray carries the speed, the wall has to stay readable as water"""

    @override
    def go(self, f: int) -> None:
        on = self.fr is None or self.fr[0] <= f <= self.fr[1]
        new = on and f != self.f
        super().go(f)
        if not new:
            return
        speed: F32 = np.load(self.p.format(f=f))["vel"].astype("f4")
        me = mesh(self.o)
        if find(me.attributes, "velocity") is None:
            _ = layer(me, "velocity", "FLOAT_VECTOR", "POINT")
        fill(layer_of(me, "velocity").data, "vector", (speed * 24.0 * 0.16).ravel())
        me.update()
        self.o.update_tag(refresh={"DATA"})

def lens_water(cam: bpy.types.Object) -> None:
    """water on the lens after the hit: a pane right before the glass, thick and restless at first, then runs, at last
    single drops; it only bends the view"""
    m, g, o = mat("LENS")
    x, y, _ = g.sep(X(g, g.n("ShaderNodeTexCoord").outputs["Object"], True))
    ts = g.frame
    _ = g.max(ts - float(plan06.CUT), 0.0)
    run = g.curve(
        lambda f: 0.030 * (f - plan06.CUT) + 0.20 * (1 - math.exp(-(f - plan06.CUT) / 4.0)),
        plan06.CUT - 1,
        436,
        name="run",
    )
    lev = g.curve(
        fn=lambda f: float(np.interp(f, [409, 413, 417, 421, 425, 429], [1.0, 0.92, 0.62, 0.34, 0.13, 0.0])),
        f0=plan06.CUT - 1,
        f1=436,
        name="lev",
    )
    a = g.noise(g.xyz(x * 7.0, (y + run) * 2.0, ts * 0.015), 1.0, 4, 0.55)
    b = g.noise(g.xyz(x * 23.0, (y + run * 1.7) * 4.6, ts * 0.02 + 7.0), 1.0, 3, 0.55)
    c = g.noise(g.xyz(x * 2.4, (y + run * 0.6) * 0.9, ts * 0.03 + 3.0), 1.0, 3, 0.5)
    film = g.smooth(c * 0.55 + a * 0.45, 1.02 - lev * 0.86, 1.10 - lev * 0.72)
    h = ((c - 0.5) * 1.9 + (a - 0.5) * 1.05 + (b - 0.5) * 0.30 * g.smooth(lev, 0.1, 0.8)) * film
    vo = g.n("ShaderNodeTexVoronoi", feature="F1", voronoi_dimensions="2D")
    put(vo.inputs["Randomness"], 1.0)
    g.put(g.xyz(x * 7.5, (y + run * 0.30) * 5.6, 0), vo.inputs["Vector"])
    rnd = g.sep(X(g, vo.outputs["Color"], True))
    rad = 0.08 + 0.20 * rnd[0] * rnd[0]
    on = g.gt(rnd[1], 1.0 - lev * 1.1 + 0.12) * g.smooth(ts, 411.0, 414.0)
    q = X(g, vo.outputs["Distance"]) / rad
    bead = g.sqrt(g.max(1.0 - q * q, 0.0)) * rad * on * (1.0 - film)
    bu = g.n("ShaderNodeBump")
    put(bu.inputs["Strength"], 1.0)
    put(bu.inputs["Distance"], 1.0)
    g.put(h * 0.022 + bead * 0.030, bu.inputs["Height"])
    rf = g.n("ShaderNodeBsdfRefraction")
    put(rf.inputs["IOR"], 1.22)
    put(rf.inputs["Roughness"], 0.0)
    _ = g.nt.links.new(bu.outputs[0], rf.inputs["Normal"])
    g.put((1.0, 0.97, 0.92, 1), rf.inputs["Color"])
    wet = g.clamp(film + g.gt(bead, 1e-4) * 1.0)
    _ = g.nt.links.new(g.mixs(g.clear(), rf.outputs[0], wet), o.inputs["Surface"])
    me = bpy.data.meshes.new("LENS")
    me.from_pydata([(-0.5, -0.3, 0), (0.5, -0.3, 0), (0.5, 0.3, 0), (-0.5, 0.3, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    p = obj("LENS", me)
    p.parent = cam
    p.location = (0, 0.10, -0.62)
    p.visible_shadow = False
    p.visible_glossy = False
    p.visible_diffuse = False
    for f, v in ((380, True), (plan06.CUT, False), (430, True)):
        p.hide_render = v
        _ = p.keyframe_insert("hide_render", frame=f)

if __name__ == "__main__":
    S.run(build)
