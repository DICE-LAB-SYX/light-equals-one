from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

from blender.lib.opus_lib import box, camera, empty
from blender.lib.shot import Shot, ease
from blender.shots import act_a as aa
from blender.shots.sea import (
    WARM,
    WARM_DEEP,
    G,
    Waves,
    X,
    bake,
    bar_reflection,
    card,
    drawn_face,
    hair_light,
    heroine,
    lets_light,
    mat,
    motes,
    plus,
    rail,
    sea,
    toon_lamp,
    toon_waves,
)
from char.lib import toon
from char.lib.gain import Gain
from common.bl import lens
from common.kinds import Bend, Fingers, Point

from mathutils import Vector

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Air

    import bpy

S: Final[Shot] = Shot("S05", 339, 383, spp=48)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.9
A0: Final[int] = 339
A1: Final[int] = 383
HIT: Final[int] = 372
HER: Final[tuple[float, float]] = (0.0, -0.60)
TOUCH: Final[tuple[float, float, float]] = (0.17, 0.0, 1.43)
KEYS: Final[list[tuple[float, Point, float, float, float]]] = [
    (339, (1.95, -1.66, 1.47), 58.5, 0.475, 42),
    (352, (2.12, -1.30, 1.47), 66, 0.475, 43),
    (364, (2.34, -0.76, 1.475), 76.7, 0.475, 45),
    (373, (2.45, -0.46, 1.48), 83.2, 0.475, 47),
    (384, (2.46, -0.38, 1.48), 84.8, 0.475, 50),
]

def breath(f: float) -> float:
    return 1.0 - 0.86 * ease((f - 376.5) / 7.0)  # the light is sucked in before the boom

# index finger leads, the others follow in a soft curve
REACH: Final[Fingers] = {
    "thumb": (6, 6, 6, 3),
    "index": (4, 8, 5, 1),
    "middle": (19, 20, 10, 0),
    "ring": (29, 27, 13, 1),
    "pinky": (33, 28, 14, 4),
}
# where she stands at first: one short step before the place from which she reaches it
HER0: Final[tuple[float, float]] = (0.0, -0.90)
# up the light, down to the place she chooses, and up again with the light when it draws in its breath
GAZE: Final[list[tuple[float, Point]]] = [
    (A0 - 2, (0.16, 0, 1.50)),
    (A0 + 6, (0.28, 0, 1.98)),
    (346, (0.28, 0, 1.97)),
    (352, (0.20, 0, 1.52)),
    (HIT + 3, (0.17, 0, 1.45)),
    (379, (0.17, 0, 1.58)),
    (A1 + 1, (0.15, 0, 1.92)),
]

def eyes_at(f: float) -> Vector:
    return Vector(aa.curve(GAZE, 1.2)(f))

def choreo(rig: bpy.types.Object) -> Actor:
    """She has seen this light all her life and wants to know whether it is real. She looks up along it, decides, and
    walks into the touch: the weight goes over the front foot on beat 3, the hand follows late, waits a finger's
    breadth before the light,
    and closes the last two centimetres on beat 4; then the light runs through her and one finger after the other
    comes to rest on it."""
    from char.lib import anim

    a = anim.Actor(rig)
    a.place(HER0, yaw=180)
    aa.own(a)
    a.life = 0.7
    p = Vector(TOUCH)
    aa.step(a, "L", (HER[0], HER[1] - 0.15), 180, 349.0, 361, wide=-0.004, fwd=0.085, settle=6)
    # the head turns past the hand towards us, the drawn eyes stay on it
    _ = a.look(
        at=lambda t: eyes_at(t - 3.5) + Vector((0.21 * ease((t - 352) / 14), 0, 0.09 * ease((t - 352) / 12))),
        start=A0 - 60,
        end=A0 - 59,
        w=0.76,
        eyes=False,
    )
    aa.flow(
        actor=a,
        keys=[
            aa.Stance(
                f=A0 - 14, side=-0.016, fwd=-0.050, up=-0.006, hips=(0, -2, 4), torso=(-1, 2, -3), face=(0, 0, 2)
            ),
            aa.Stance(f=A0 - 2, side=0.010, fwd=0.050, up=-0.022, hips=(4, 2, -2), torso=(4.5, -1, 3), face=(4, 1, -3)),
            aa.Stance(
                f=346.5, side=0.014, up=0.008, fwd=-0.012, hips=(-1, 2.5, -1), torso=(-7.5, -2.5, -1), face=(-5, -2, -4)
            ),  # ARRIVES: the last step still runs out in her
            aa.Stance(f=352.5, side=0.004, up=-0.016, fwd=-0.018, hips=(4, 0, -5), torso=(2, 0, -6), face=(0, 0, -5)),
            aa.Stance(f=361.5, side=-0.014, up=-0.024, fwd=0.022, hips=(9, -2, 3), torso=(10, 2, 4), face=(-9, 1, -7)),
            aa.Stance(f=367, side=-0.012, up=-0.010, fwd=0.034, hips=(9, -2, 6), torso=(11.5, 2, 8), face=(-11, 3, -8)),
            aa.Stance(f=370.3, up=-0.007, fwd=0.026, torso=(9.5, 2, 7.5), face=(-10, 4, -8)),
            aa.Stance(f=HIT + 0.4, up=-0.014, fwd=0.044, hips=(10, -2, 7), torso=(13, 2, 9), face=(-11, 4, -8)),
            aa.Stance(f=375.8, up=0.002, fwd=0.020, hips=(7, -2, 6), torso=(6, 1, 6.5), face=(-15, 2, -8)),
            aa.Stance(f=A1 + 3, side=-0.010, up=0.004, fwd=0.046, hips=(9, -1, 6), torso=(12, 0, 8), face=(-14, 0, -7)),
        ],
    )
    # the finger tip through the room: it hangs, falls behind the wrist, comes up close to the body and stops short of
    # the light
    tips: list[tuple[float, Point]] = [
        (344, (0.300, -0.880, 0.812)),
        (349, (0.304, -0.905, 0.836)),
        (353, (0.292, -0.800, 0.918)),
        (357, (0.252, -0.480, 1.085)),
        (361, (0.194, -0.215, 1.315)),
        (365, (0.168, -0.080, 1.460)),
        (368.6, (0.169, -0.040, 1.458)),
        (370.6, (0.170, -0.047, 1.449)),
        (HIT, TOUCH),
    ]
    line = aa.curve(tips, 0.55, free=True)

    def tip(t: float) -> Vector:
        return p if t >= HIT else Vector(line(t)).lerp(p, ease((t - HIT + 1.5) / 1.5) * 1.0)

    roll = aa.curve([(344, 16), (352, 34), (359, 64), (366, 62), (HIT, 56), (A1 + 2, 38)], 1.4)
    flex = aa.curve(
        keys=[(344, 6), (351, 14), (356, 32), (361, 22), (366, 3), (369, -6), (HIT, -9), (377, -24), (A1 + 2, -31)],
        soft=1.4,
    )
    dev = aa.curve([(344, 0), (357, 6), (366, 2), (HIT, -4), (A1 + 2, -10)], 1.4)
    elbow: list[tuple[float, Point]] = [
        (344, (0.30, -0.60, -0.75)),
        (352, (0.42, -0.72, -0.55)),
        (358, (0.55, -0.40, -0.72)),
        (366, (0.60, -0.10, -0.78)),
        (A1 + 2, (0.58, -0.05, -0.80)),
    ]
    el = aa.curve(elbow, 1.4)
    _ = a.arm("R", a.hang(swing=-1, out=3, bend=11, wrist=6), -1e9, A0 - 30)
    _ = a.arm("R", aa.tool(a, tip, el, roll, flex, dev, "index"), 344, 351, "soft", lag=0.0)
    _ = a.hand("R", "court", -1e9, A0 - 30)
    _ = a.hand("R", "relaxed", 347, 354)
    _ = a.hand("R", REACH, 358, 367)
    d, _ = aa.solve_tips(
        actor=a,
        frame=HIT,
        sd="R",
        base=REACH,
        plane=(0, 0, 0),
        n=(0, -1, 0),
        fingers=("middle", "ring", "pinky"),
        gap={"middle": 0.011, "ring": 0.021, "pinky": 0.032},
    )
    # the first finger is the only one that touches
    ks: list[tuple[float, Fingers]] = [(HIT - 9, REACH), (HIT - 1, d), (HIT + 1, d)]
    for f, q in REST_AT:
        d, _left = aa.solve_tips(a, f, "R", {**ks[-1][1], **{n: REST[n] for n in q}}, (0, 0, 0), (0, -1, 0), q)
        ks.append((f, d))
    _ = a.hand(
        sd="R",
        name=aa.settle(
            actor=a,
            sd="R",
            f0=HIT - 10,
            f1=A1 + 3,
            pose=lambda t: rest(t, ks),
            plane=(0, 0, 0),
            n=(0, -1, 0),
            fingers=("middle", "ring", "pinky"),
        ),
        start=HIT - 10,
        end=HIT - 6,
        free=0.0,
    )
    _ = a.arm(
        sd="L",
        fn=a.hang(
            swing=aa.curve([(346, 2), (353, 5), (363, -13), (HIT, -15), (377, -21), (A1 + 4, -17)], 1.6),
            out=aa.curve([(346, 4), (363, 8), (377, 11)], 1.6),
            bend=aa.curve([(346, 13), (361, 21), (377, 28)], 1.8),
            twist=4,
            wrist=aa.curve([(346, 5), (360, 12), (376, 2)], 2.0),
        ),
        start=-1e9,
        end=A0 - 30,
    )
    _ = a.hand("L", "court", -1e9, A0 - 30)
    _ = a.hand("L", "elegant", HIT, HIT + 6)
    a.hits.append(HIT)
    return a

# the pose they open into, and when which finger lies on the light
REST: Final[Fingers] = {"middle": (4, 10, 6, 0), "ring": (6, 12, 7, 4), "pinky": (4, 10, 6, 9)}
REST_AT: Final[tuple[tuple[float, tuple[str, ...]], ...]] = (
    (376, ("middle",)),
    (377, ("middle", "ring")),
    (378.5, ("middle", "ring", "pinky")),
    (A1 + 2, ("middle", "ring", "pinky")),
)

def rest(t: float, ks: Sequence[tuple[float, Fingers]]) -> Fingers:
    """the fingers between the solved poses"""

    def bend(n: str) -> Bend:
        a, b, c, d = aa.curve([(f, pose[n]) for f, pose in ks], 0.8)(t)
        return a, b, c, d

    return {n: bend(n) for n in REACH}

def wind() -> Air:
    from char.lib import dyn

    d = (0.12, -1, 0.16)
    return dyn.mix(
        (A0 - 60, dyn.calm(d, k=0.45)),
        (HIT + 0.5, dyn.calm(d, k=0.55)),
        (HIT + 3.5, dyn.strong_side((0.10, -1, 0.22), k=1.30)),
        (A1 + 5, dyn.strong_side((0.10, -1, 0.20), k=1.10)),
    )

@final
class Ripple(NamedTuple):
    """The wave that runs through the light, at one place: height -1..1, slope outwards, distance from the finger, the
    direction outwards."""

    h: X
    slope: X
    r: X
    ex: X
    ez: X

def ring(g: G, x: X, z: X, t: X, delay: float = 0.0) -> Ripple:
    dx, dz = x - TOUCH[0], z - TOUCH[2]
    r = g.max(g.sqrt(dx * dx + dz * dz), 0.02)
    a = g.max((t - HIT + 0.5) / 24.0 - delay, 0.0)
    r_ = 5.2 * a
    u = r - r_
    lam = 0.20 + 0.20 * r
    env = g.smooth(u, 0.12, -0.03) * g.exp(g.min(u, 0.0) * 2.6) * (1.0 / g.sqrt(1.0 + r * 1.8))
    ph = u * (2 * math.pi) / lam
    on = g.gt(t, HIT - 0.5)
    return Ripple(g.cos(ph) * env * on, g.sin(ph) * env * on, r, dx / r, dz / r)

def build(shot: Shot) -> None:
    rig, _a = heroine(
        shot=shot,
        choreo=choreo,
        f0=A0,
        f1=A1,
        wind=wind,
        extra=(HER, TOUCH, HIT, aa.ver(__file__)),
        gain={"hair_x1": Gain(wind=0.1, swing=0.1, stiff=8.0, damp=4.0)},
    )
    hair_light(0.45)
    from char.lib import face

    _ = drawn_face(
        shot=shot,
        rig=rig,
        track={
            "blink": [*face.blinks([347.5]), (HIT - 1, 0.0), (HIT + 1.6, 0.30), (HIT + 6, 0.0)],
            "wide": [(361, 0.0), (368, 0.16), (HIT, 0.10), (HIT + 5, 0.30), (A1, 0.22)],
            "brow_raise": [(352, 0.0), (367, 0.16), (HIT + 5, 0.24)],
            "brow_angle": [(339, -0.05), (356, -0.18), (HIT, -0.10), (HIT + 6, 0.10)],
            "open": [(HIT - 0.5, 0.0), (HIT + 3, 0.16), (A1, 0.07)],
            "eye_glow": [(A0, 0.30), (HIT - 1, 0.30), (HIT + 2, 0.55)],
            "iris_reflection": [(A0, bar_reflection())],
            "reflection": [(A0, 0.8)],
            "mouth": [(A0, "neutral")],
        }
        if not shot.proxy
        else {},
        f0=A0,
        f1=A1,
        insets=("eye_r",),
        through=0.85,
        eyes_to=eyes_at,
    )
    cam = camera((3, -1, 1.4), lens=36, fstop=2.0, focus=2.4)
    _ = rail(cam, KEYS, A0, A1)
    foc = empty("FOCUS", (0.0, -0.42, 1.5))
    bake(
        obj_=foc,
        path="location",
        fn=lambda f: Vector((0.02, -0.55, 1.55)).lerp(Vector((0.12, -0.20, 1.45)), ease((f - 352) / 18)),
        f0=A0,
        f1=A1,
    )
    lens(cam).dof.focus_object = foc
    _ = wall_of_light()
    _ = card(
        name="HALO",
        shader=lambda g, x, y, z: (
            WARM_DEEP,
            0.30 * g.exp(g.max(g.abs(x) - 13.0, 0.0) * (-1 / 9.0)) * g.curve(breath, A0 - 1, A1 + 1) + 0.0,
        ),
        loc=(0, 5.2, 150),
        size=(200, 300),
    )

    def calm(_g: G, x: X, _y: X, _t: X) -> X:
        return 0.0 * x + 0.30

    _ = sea(cam, A0, A1, Waves(seed=9, amp=1.0, slow=0.75), hcam=1.4, calm=calm, yaw=80, half=0.75)
    _ = motes(
        name="MOTE",
        cam=cam,
        f0=A0,
        f1=A1,
        n=70,
        near=1.0,
        far=6,
        strength=0.8,
        lens=36,
        size=(0.0004, 0.0013),
        drift=(0.02, -0.10, 0.10),
        zmin=0.2,
        zmax=3,
        towards=False,
    )
    # her light comes from the wall; the rings run over the border between light and shadow
    _ = toon.set_key(
        direction=(-0.10, -1, -0.06),
        key="#F4E7D6",
        shade="#737681",
        level=0.96,
        rim=0.9,
        rim_col="#FFEBD2",
        line=0.5,
        soft=0.02,
        bias=-0.16,
        deep=0.25,
        sky="#AFB8CB",
        ground="#C7AC90",
        amb=1.3,
    )

    felt: dict[G, Ripple] = {}

    def wv(g: G, x: X, z: X) -> Ripple:
        if g not in felt:
            felt[g] = ring(g, x, z, g.frame, 0.03)
        return felt[g]

    def fall(g: G, y: X) -> X:
        return g.exp(y * 1.1)

    toon_lamp(
        point=(TOUCH[0], 0.07, TOUCH[2]),
        radius=0.42,
        pulse=lambda g: g.curve(
            fn=lambda f: 0.35 * ease((f - 352) / 18) if f < HIT else 0.85 + 1.1 * math.exp(-(f - HIT) / 6.0),
            f0=A0 - 1,
            f1=A1 + 1,
        ),
    )
    toon_waves(
        shift=lambda g, x, y, z: wv(g, x, z).h * fall(g, y) * 0.42,
        gain=lambda g, x, y, z: (
            g.mix(g.curve(breath, A0 - 1, A1 + 1), 1.0, g.gauss(wv(g, x, z).r, 0.42))
            * (1.0 + wv(g, x, z).h * fall(g, y) * 0.35)
        ),
    )

def wall_of_light() -> bpy.types.Object:
    """a skin with four depths of fibres behind it; every depth slides against the others when the lens moves"""
    m, g, o = mat("WALL")
    p = g.position()
    inc = X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True)
    ix, iy, iz = g.sep(inc)
    x, _y, z = g.sep(p)
    t = g.frame
    h, sl, r, ex, ez = ring(g, x, z, t)
    d = g.max(iy * -1.0, 0.05)
    total: X | None = None
    b = g.curve(breath, A0 - 1, A1 + 1)
    for i, (dep, fq, sharp, amp, sp, sway) in enumerate(
        (
            (0.03, 9.0, 7.0, 0.95, 0.9, 0.020),
            (0.28, 5.0, 5.0, 0.80, 0.6, 0.05),
            (0.9, 2.6, 3.6, 0.75, 0.35, 0.10),
            (2.4, 1.15, 2.4, 0.70, 0.2, 0.22),
        )
    ):
        k = dep / d
        xx = x - ix * k + sl * ex * (0.17 - 0.025 * i)
        zz = z - iz * k + sl * ez * (0.095 - 0.016 * i)
        xx = xx + (g.noise(g.xyz(i * 7.7, zz * 0.55, t * 0.010 * sp), 1.0, 2, 0.5) - 0.5) * sway * 2.0
        n = g.noise(g.xyz(xx * fq, zz * 0.09 - t * 0.012 * sp, i * 13.1 + t * 0.006), 1.0, 3, 0.62)
        rid = 1.0 - g.abs(n * 2.0 - 1.0)
        f = g.m("POWER", g.clamp(rid), sharp * 2.2)
        gate = g.smooth(
            x=g.noise(g.xyz(xx * fq * 0.33, zz * 0.35 - t * 0.03 * sp, i * 3.3), 1.0, 3, 0.5),
            a=0.32,
            b=0.66,
            lo=0.15,
            hi=1.0,
        )
        q = f * gate * amp
        total = plus(total, q)
    if total is None:
        raise ValueError("a wall without fibres")
    soft = g.smooth(g.noise(g.xyz(x * 0.35, z * 0.10 - t * 0.004, t * 0.003), 1.0, 3, 0.5), 0.25, 0.75, 0.12, 0.38)
    # the light gathers where she stands
    foot = (0.75 + 0.25 * g.smooth(z, 0.0, 4.0)) * (
        0.50 + 0.62 * g.exp(g.sqrt((x - TOUCH[0]) * (x - TOUCH[0]) + (z - 1.6) * (z - 1.6)) * (-1 / 2.6))
    )
    dim = g.mix(b, 1.0, g.gauss(r, 0.34))
    crest = g.max(h, 0.0) * 1.7 - g.max(h * -1.0, 0.0) * 0.55
    touch = g.gauss(r, 0.10) * g.curve(
        fn=lambda f: 0.0 if f < HIT else 2.2 * math.exp(-(f - HIT) / 5.0) + 0.5, f0=A0 - 1, f1=A1 + 1
    )
    s = (total * 0.98 + soft) * foot * dim * (1.0 + crest) + touch + g.max(h, 0.0) * 0.18
    col = g.mixc((1.0, 0.70, 0.45, 1), (*WARM, 1), g.smooth(s, 0.15, 1.0))
    _ = g.nt.links.new(g.emission(col, s), o.inputs["Surface"])
    return lets_light(box("WALL", (26, 5, 300), m, loc=(0, 2.5, 0), origin="bottom"))

if __name__ == "__main__":
    S.run(build)
