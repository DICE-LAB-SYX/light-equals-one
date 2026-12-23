from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import os
from typing import Final, NamedTuple, final

from blender.lib.opus_lib import Framing, cam_path, camera
from blender.lib.shot import Shot
from blender.shots import glow, peel, quill
from char.lib import anim, dyn, gait, hem, skirt24, toon
from char.lib.acting import Sway
from char.lib.anim import Actor
from char.lib.gain import Gain, Gains
from common.bl import scene_cycles, skeleton
from common.kinds import F32, F64, Fingers, Point, Vec, xyz
from common.paths import ROOT

import bpy
from mathutils import Vector
import numpy as np
from scipy.interpolate import PchipInterpolator

# [(frame, number or vector), ...] for along()
type Keys = Sequence[tuple[float, float | Point]]

S: Final[Shot] = Shot("S17", 1419, 1553, spp=48, bounces=3, mblur=True, shutter=0.4)
# five pictures, cut on the notes of the melody and on the first stroke of the drum roll; each has its own physics
A_: Final[int] = 1419
B_: Final[int] = 1453
F_: Final[int] = 1487
C_: Final[int] = 1508
D_: Final[int] = 1531
TAKE: Final[float] = 1475.25  # the finger tips close on it, on the beat
RISE: Final[float] = 1478.6  # she lifts it
OFF_: Final[int] = 1479  # first picture in which it hangs on her fingers
EYE: Final[int] = 1498  # it stands upright before her eyes
PEN0: Final[Vector] = Vector((-0.07, -0.47, 0.0045))
# where it lies (middle, direction): an upright stroke that has fallen over
PDIR: Final[Vector] = Vector((-0.60, -0.80, 0)).normalized()
PK: Final[Vector] = Vector((-0.070, -0.455, 0.0046))
# the same light in the close picture, where she takes it: it points away from her, as one likes to pick up a pen
DK: Final[Vector] = Vector((-0.405, -0.913, 0)).normalized()
# the way her fingers point when they close on it: down and forwards, the back of the hand up and towards the lens,
# the thumb on the side of her body
FK: Final[Vector] = Vector((-0.058, -0.521, -0.850))
# where she draws the first line: its place, its foot and its head
LX: Final[float] = -0.27
LY: Final[float] = -0.37
Z0: Final[float] = 1.02
Z1: Final[float] = 1.77
# takes the height out of a direction
FLOOR: Final[F64] = np.array([1.0, 1.0, 0.0])

@final
class Held(NamedTuple):
    """How a light lies in her right hand at rest: its writing tip, seen from the wrist, and the way from there to its
    other end."""

    tip: Vector
    along: Vector

def held(rig: bpy.types.Object, tip: Vector, end: Vector) -> Held:
    return Held(tip - skeleton(rig).bones["hand.R"].head_local, (end - tip).normalized())

@final
@dataclass(slots=True)
class _Body:
    """Her body at the frame that is just being worked out, for directions that are given in the world."""

    now: anim.Figure | None = None

def ez(f: float, a: float, b: float, k: float = 1.0) -> float:
    u = max(0.0, min(1.0, (f - a) / (b - a)))
    return (u * u * (3 - 2 * u)) ** k

_CURVES: Final[dict[int, PchipInterpolator]] = {}

def along(k: Keys, t: float) -> F64:
    """smooth curve through keys, without overshoot, still outside"""
    if (c := _CURVES.get(id(k))) is None:
        c = _CURVES[id(k)] = PchipInterpolator([q[0] for q in k], np.array([q[1] for q in k], float))
    return c(max(k[0][0], min(k[-1][0], t)))

def tipz(f: float) -> float:
    return Z0 + (Z1 - Z0) * ez(f, 1511, 1533, 0.92)  # height of the pen tip: slowly up, that is the first line

DOWN: Final[list[tuple[int, float]]] = [
    (1537, 0.0),
    (1538, 0.003),
    (1540, 0.043),
    (1542, 0.113),
    (1544, 0.179),
    (1546, 0.245),
    (1548, 0.328),
    (1550, 0.458),
    (1552, 0.692),
    (1554, 1.0),
]

def down(f: float) -> float:
    return float(along(DOWN, f))  # and down with her: the lens keeps her head where it was, 0 .. 1 on f1554

TURN: Final[float] = -25.0  # she kneels turned a little to her right (degrees)

def rk(x: float, y: float, z: float = 0.0) -> Vector:
    a = math.radians(TURN)
    return Vector((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z))

HIT: Final[Vector] = rk(-0.23, -0.68, 0.003)
# where the tip meets the paper, clear of the skirt | how much longer the light is then: arm and light are one line
# down to the paper
LONG: Final[float] = 0.365
SEAT: Final[float] = -0.485
LEAN0: Final[int] = 75
# how far the pelvis comes down: the right knee on the floor, she sits a little back on that heel | first bend of the
# back that is tried
BACK: Final[float] = 0.12
KTURN: Final[float] = 18.0
# she goes down turned a little to her left, so that the light lies free beside the raised knee | her front foot | the
# toes of the kneeling leg
KF: Final[Vector] = Vector((0.215, -0.305, 0))
KT: Final[Vector] = Vector((-0.175, 0.350, 0))

def drop(f: float, a: float = 1438.0, b: float = 1475.0, k: float = 1.35) -> float:
    f = f + 3.0 * ez(f, 1453, 1470)
    u = max(0.0, min(1.0, (f - a) / (b - a))) ** k
    return u * u * u * (u * (6 * u - 15) + 10)  # she sinks: a slow start, fastest at two thirds, a short brake

def lap_cloth(
    rise: tuple[int, int],
    fall: tuple[int, int],
    az0: float = 8.0,
    out: float = 0.17,
    ahead: float = 0.10,
    pull: float = 620.0,
    aside: tuple[int, int] | None = None,
) -> dyn.Drawn:
    """drawn, not guessed: in front the skirt lies taut over the raised left thigh, bends over the knee and falls
    straight to the paper. rise, fall: (first, last frame) of coming and going; az0: direction of that knee, degrees
    from her front;
    aside: (first, last frame): the hand draws the right front in, steep down to the floor, so that it does not fall
    over what lies there"""

    def drape(f: float, gs: F64, s: dyn.Sim, arr: F64, bs: F64) -> tuple[F64, F64] | None:
        k = ez(f, *rise) * (1 - ez(f, *fall))
        k2 = ez(f, *aside) * (1 - ez(f, *fall)) if aside else 0.0
        if max(k, k2) <= 0:
            return None
        nm = [q.name for q in s.cols]
        i, j = nm.index("thigh.L"), nm.index("thigh.R")
        left: F64 = (arr[i] - arr[j]) * FLOOR
        left = left / np.linalg.norm(left)
        front = np.array([left[1], -left[0], 0.0])
        thigh: F64 = (bs[i] - arr[i]) * FLOOR
        thigh = thigh / (np.linalg.norm(thigh) + 1e-9)
        fw = front * 0.4 + thigh * 0.6
        fw /= np.linalg.norm(fw)
        up = np.array([0, 0, 1.0])
        ws = np.zeros(gs.shape[:2])
        y = gs.copy()
        for c in s.fl:
            a = float(s.az[c]) - az0 + 8.0
            w = k * (dyn.ramp((a + 26.0) / 14.0) * dyn.ramp((46.0 - a) / 14.0))
            v = k2 * (dyn.ramp((float(s.az[c]) + 88.0) / 22.0) * dyn.ramp((-6.0 - float(s.az[c])) / 22.0))
            qs = np.zeros((len(gs), 3))
            vs = np.zeros(len(gs))
            if w > 0:
                x = (a - 8.0) / 45.0
                knee: F64 = bs[i]
                top = knee + left * 0.15 * x + up * 0.105 - fw * 0.01
                nose = knee + left * 0.18 * x + fw * 0.108 + up * 0.03
                end = knee + left * (0.15 + out) * x + fw * (ahead + 0.06)
                end[2] = 0.0
                q = np.array([gs[0, c], top, nose, end, end + fw * 0.4])
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                qs += pull * w * np.stack([np.interp(s.arc[:, c], d, q[:, n]) for n in range(3)], 1)
                vs += pull * w
            # gently: the sheet does not stretch, what is pulled in here lifts the hem on the other side
            if v > 0:
                r = math.radians(s.az[c])
                away = left * math.sin(r) + front * math.cos(r)
                hips: F64 = 0.5 * (arr[i] + arr[j])
                end = hips * FLOOR + away * 0.335
                end[2] = -0.30
                start: F64 = gs[0, c]
                ls = np.linalg.norm(end - start)
                u = 120.0 * v * np.clip(s.arc[:, c] / 0.45, 0, 1)
                qs += u[:, None] * (start + (end - start) * np.minimum(s.arc[:, c] / ls, 1.35)[:, None])
                vs += u
            m = vs > 0
            y[m, c] = qs[m] / vs[m][:, None]
            ws[:, c] = vs
        return y, ws

    return drape

def kneeling_cloth(still: Gains) -> dyn.Cloth:
    """the skirt while she goes down on one knee: the air under it lifts it for a moment, then it falls over the
    raised knee and settles in a ring round her; the petticoat gives way under the knee.
    Nothing is tucked away and nothing goes through the floor: she kneels far enough back; on her free side the skirt
    has a drawn course (hem.spread), steeply down and then flat outwards, so that the whole ruffle shows; it ends two
    or three centimetres before the light (stop, clear) and no air pushes it that way"""

    def kn(f: float) -> float:
        return ez(f, 1458, 1472)

    way = np.array([PK.x, PK.y - BACK])
    way = way / np.linalg.norm(way)  # way: from her to the light

    def air(t: float, xs: F64) -> F64:
        f = t * 24
        k = ez(f, 1457, 1463) * (1 - ez(f, 1467, 1474))
        r = (xs - np.array([0.0, BACK, 0.0])) * np.array([1.0, 1.0, 0.0])
        q = np.linalg.norm(r, axis=1, keepdims=True) + 0.05
        low = dyn.smooth((0.80 - xs[:, 2]) / 0.45)[:, None]
        a = dyn.smooth((r[:, :2] / q @ way - 0.70) / 0.25)[:, None]
        return (r / q * 13.0 + np.array([0, 0, 8.0])) * k * low * (1 - a)

    return dyn.Cloth(
        wind=air,
        preroll=34,
        floor=0.012,
        gain={
            **still,
            "hair": Gain(swing=0.0, damp=2.0, grav=1.6, wind=0.0, cohesion=2.4),
            "skirt": Gain(damp=0.9, grav=1.25),
        },
        swell={"petti": lambda f: 1 - 0.65 * kn(f)},
        clear=[dyn.Lane(at=PK - DK * 0.125, to=PK + DK * 0.30, frames=(1454, 1490), fade=4, flat=True)],
        shape=hem.spread(
            rise=(1452, 1459),
            stop=hem.Stop(at=PK - DK * 0.19, to=PK + DK * 0.30, width=0.09),
            base=lap_cloth((1454, 1463), (1600, 1601)),
        ),
        lap=lambda f: ez(f, 1456, 1463),
        rub=lambda f: 0.45 * ez(f, 1470, 1476),
    )

def kneeling(rig: bpy.types.Object, light: Held, lean: float, free: float = RISE) -> Actor:
    """One knee, for something small. She walks her last step into it: the front foot lands, the weight goes over it,
    the body sinks like a column between the feet, the right knee touches, and only then the long back folds.
    The left hand comes down on the raised knee and stays, the right one reaches down to the floor, takes the light
    between three finger tips and lifts it. light: how it lies in the finger tips; free: from this frame on
    the hand is no longer bound to the light on the floor"""
    a_all = Actor(rig)
    a_all.life = 0.8
    a_all.flow = 0.25
    g = Vector((0, BACK, 0))
    a_all.place((0, 0.66), 0.0)
    _ = a_all.ly("root.y", lambda t: BACK + (0.66 - BACK) * (1 - ez(t, 1421, 1456)), -1e8, -1e8)
    _ = a_all.ly("root.yaw", lambda t: KTURN * ez(t, 1440, 1463), -1e8, -1e8)
    a_all.step("R", 1425, 1437, g + Vector((-0.05, 0.30, 0)), -3, h=0.03, pitch=34)
    a_all.step("L", 1441.0, 1452.75, g + KF, KTURN + 7, h=0.045, touch=-9, flat=3.4)
    # the front foot comes down on the beat, a hair before the picture changes: the sole rolls flat in its first
    # frames, the heel behind is up already
    a_all.step("R", 1453.5, 1463.5, g + KT, KTURN - 4, h=0.012, pitch=62)
    # the floor answers: a little too far, and back
    _ = a_all.ly(
        ch="hips.up",
        v=lambda t: (
            SEAT * drop(t)
            - 0.007 * math.exp(-max(0.0, t - 1470.0) / 3.2) * math.sin(min(max(0.0, t - 1470.0) * 0.62, math.pi))
            + 0.015 * ez(t, RISE, RISE + 10)
        ),
        t0=-1e8,
        t1=-1e8,
    )
    _ = a_all.ly(
        ch="hips.fwd",
        v=lambda t: 0.055 * ez(t, 1440, 1455) - 0.155 * ez(t, 1457, 1472) + 0.02 * ez(t, RISE, RISE + 9),
        t0=-1e8,
        t1=-1e8,
    )
    _ = a_all.ly("hips.side", lambda t: 0.030 * ez(t, 1445, 1456) - 0.052 * ez(t, 1460, 1474), -1e8, -1e8)
    _ = a_all.pose(1442, 1460, hips=(7, 2, 0), torso=(5, -1, -3), face=(9, 0, -8), e="sine")
    _ = a_all.pose(1461.5, 1474.0, hips=(18, -7, -2), torso=(lean, -19, 8), face=(-6, 4, -8), e="sine", lag=0.6)
    # the back folds, the pelvis stays: the skirt hangs on it and must not be pulled up
    _ = a_all.pose(
        start=RISE,
        end=RISE + 17,
        hips=(12, -3, -2),
        torso=(max(lean - 36, 2), -6, 0),
        face=(-4, 2, -6),
        e="sine",
        lag=0.8,
    )
    _ = a_all.look(lambda t: PEN0.lerp(PK, ez(t, 1453, 1462)), 1400, 1401, until=1500, out=9)
    # how far the trunk goes along with the arm that cannot quite reach: a smooth curve instead of the engine's own
    # answer, which lets go in one frame when the hand comes within reach
    a_all.lean = lambda t: Vector(xyz(along(HELP, t))) * 0.001
    # left hand: keeps the skirt out of the way of the front foot, comes to rest on the raised knee when the other
    # knee has touched, and takes weight there while the back folds
    _ = a_all.arm("LR", a_all.hang(swing=1, out=5, bend=9, wrist=5), -1e8, -1e8)
    _ = a_all.hand("LR", "court", -1e8, -1e8)
    _ = a_all.arm("L", a_all.wristed((0.36, 0.30, -0.80), (0.75, -0.55, -0.40), roll=48, flex=10), 1440, 1452, "sine")
    _ = a_all.hand("L", "hold_cloth", 1440, 1450)
    body = _Body()

    # a direction in the world as the engine wants it for an elbow: outwards, forwards, up, seen from her chest
    def side(v: Vector, m: int = 1) -> Point:
        if (c := body.now) is None:
            raise ValueError("no arm is being worked out")
        q = c["chest"][0].inverted() @ (anim.rot(0, 0, c.root[1]).inverted() @ v)
        return m * q.x, -q.y, q.z

    def arm(fn: anim.Reaching) -> anim.ArmPose:
        def f(t: float, sd: str, c: anim.Figure) -> anim.Joints:
            body.now = c
            return fn(t, sd, c)

        return anim.ArmPose(f, world=True)

    knee = g + Vector((0.105, -0.285, 0.682))
    _ = a_all.arm(
        sd="L",
        fn=arm(
            a_all.target(
                at=lambda t: (
                    knee
                    + Vector((0.03, 0.05, 0.050)) * (1 - ez(t, 1464, 1475))
                    + Vector((0.02, -0.05, -0.035)) * ez(t, 1464, 1475)
                ),
                elbow=lambda _t: side(Vector((0.95, 0.25, 0.20))),
                fingers=(-0.80, -0.45, -0.40),
                palm=(-0.25, -0.10, -0.96),
                space="world",
            )
        ),
        start=1458,
        end=1473,
        e="sine",
        lock=True,
    )
    _ = a_all.hand("L", "court", 1464, 1475)

    # right hand: she really picks it up. The finger tips lead, the wrist follows a little bent; the thumb on the side
    # of her body, the first two fingers on the other: they close on the beat, press it to the floor for a moment,
    # hold still;
    # then the wrist rises first, the elbow draws back to her side, the shoulder comes last; the far end of the light
    # leaves the floor a frame or two after the near one
    near = PK - DK * 0.085

    def mix(k_: Keys) -> Callable[[float], Vector]:
        return lambda t: Vector(xyz(along(k_, t)))

    # where the elbow points, in the world: out to her right while she reaches, back to her side when she lifts
    def pole(t: float) -> Point:
        a = math.radians(float(along(POLE, t)))
        v = Vector(
            (
                0.828 * math.cos(a) + 0.560 * math.sin(a),
                0.561 * math.cos(a) - 0.826 * math.sin(a),
                -0.25 * ez(t, RISE, RISE + 5),
            )
        )
        return side(v, -1)

    _ = a_all.arm(
        sd="R",
        fn=a_all.wristed(
            at=lambda t: Vector((0.30, 0.13, -0.86)).lerp(Vector((0.50, -0.02, -0.70)), ez(t, 1451, 1462)),
            elbow=(0.70, -0.62, -0.32),
            roll=44,
            flex=12,
        ),
        start=1441,
        end=1450,
        e="sine",
    )
    _ = a_all.hand("R", "hold_cloth", 1441, 1449)  # two fingers at the skirt, as one does

    grip = light.tip + light.along * 0.062

    def w(i: int) -> Callable[[float], float]:
        return lambda t: float(along(WRIST, t)[i])

    def pen(t: float) -> Vector:
        return DK * math.cos(tilt(t)) + Vector((0, 0, math.sin(tilt(t))))

    def spot(t: float) -> Vector:
        return near + DK * 0.062 + Vector(xyz(along(PATH, t)))

    _ = a_all.arm(
        sd="R",
        fn=arm(a_all.wristed(spot, pole, roll=w(0), flex=w(1), dev=w(2), space="world", tip=grip)),
        start=1456,
        end=1467,
        e="sine",
        lock=True,
    )
    _ = a_all.arm(
        sd="R",
        fn=arm(
            peel.held_stick(
                actor=a_all,
                tipoff=light.tip,
                rest_dir=light.along,
                at=lambda t: spot(t) - pen(t) * 0.062,
                pen=pen,
                fingers=mix(TIPS),
                elbow=pole,
            )
        ),
        start=1466.5,
        end=1474.2,
        e="sine",
        lock=True,
    )
    _ = a_all.hand("R", OPEN, 1457, 1468, free=0.0)
    _ = a_all.hand("R", quill.PICK, 1468.2, 1472.9, free=0.0)
    _ = a_all.arm(
        sd="R",
        fn=arm(a_all.wristed(spot, pole, roll=w(0), flex=w(1), dev=w(2), space="world", tip=grip)),
        start=free,
        end=free + 4.0,
        e="sine",
        lock=True,
    )
    return a_all

def tilt(t: float) -> float:
    return math.radians(float(along(TILT, t)))

# mm: to her left, back, up
HELP: Final[list[tuple[int, Point]]] = [
    (1456, (0, 0, 0)),
    (1457, (-1.8, -2.1, -5.5)),
    (1458, (-6.7, -7.9, -18.5)),
    (1459, (-13.9, -16.3, -30)),
    (1460, (-22, -26, -36.8)),
    (1462, (-35.6, -43.6, -39.6)),
    (1464, (-35, -47, -39.7)),
    (1466, (-23, -40, -36.5)),
    (1468, (-12, -30, -29.5)),
    (1470, (-5, -25, -25.5)),
    (1472, (-2, -23, -25)),
    (1474, (-1.2, -22.5, -28)),
    (1476, (-1.3, -23.1, -31.2)),
    (1478, (-1.4, -24.6, -32.4)),
    (1480, (-1.7, -26, -33)),
    (1481, (-2, -25.7, -32.6)),
    (1483, (-2, -22, -27)),
    (1485, (-1.5, -16, -19)),
    (1487, (-1, -10, -11.5)),
    (1489, (-0.5, -5, -5.5)),
    (1492, (0, 0, 0)),
]
# on the way down: thumb and fingers apart, ready
OPEN: Final[Fingers] = {
    "thumb": (-8, 2, 2, -8),
    "index": (22, 20, 9, 5),
    "middle": (28, 25, 11, 1),
    "ring": (38, 34, 16, 2),
    "pinky": (40, 36, 18, 5),
}
# of the place where the fingers hold it, from where it lies (metres)
PATH: Final[list[tuple[int, Point]]] = [
    (1456, (-0.1495, 0.0699, 0.4180)),
    (1459, (-0.1430, 0.0687, 0.3920)),
    (1462, (-0.1303, 0.0661, 0.3469)),
    (1463, (-0.1250, 0.0650, 0.3300)),
    (1464, (-0.1159, 0.0622, 0.3081)),
    (1465, (-0.1017, 0.0573, 0.2785)),
    (1466, (-0.0853, 0.0516, 0.2470)),
    (1467, (-0.0696, 0.0484, 0.2211)),
    (1468, (-0.0563, 0.0400, 0.1864)),
    (1470, (-0.0289, 0.0275, 0.1222)),
    (1472, (-0.0064, 0.0178, 0.0600)),
    (1473, (-0.0018, 0.0083, 0.0337)),
    (1474, (-0.0002, 0.0024, 0.0140)),
    (1475, (0.0000, 0.0001, 0.0014)),
    (1476, (0.0000, 0.0000, -0.0017)),
    (1477, (0.0000, 0.0000, -0.0019)),
    (1478, (0.0000, 0.0000, -0.0002)),
    (1479, (0.0000, 0.0002, 0.0013)),
    (1480, (0.0000, 0.0020, 0.0110)),
    (1481, (-0.0011, 0.0073, 0.0306)),
    (1482, (-0.0031, 0.0155, 0.0609)),
    (1483, (-0.0060, 0.0260, 0.1000)),
    (1484, (-0.0100, 0.0390, 0.1480)),
    (1485, (-0.0150, 0.0540, 0.2000)),
    (1486, (-0.0210, 0.0700, 0.2520)),
    (1488, (-0.0320, 0.1000, 0.3500)),
    (1491, (-0.0400, 0.1300, 0.4400)),
]
# of the light in her hand before it is there: the hand comes in a little tipped up
TILT: Final[list[tuple[float, float]]] = [
    (1455, 14.0),
    (1467, 6.0),
    (1473, 0.0),
    (RISE, 0.0),
    (1480, -6.0),
    (1481, -13.0),
    (1483, -13.0),
    (1491, -13.0),
]
# which way the fingers point
TIPS: Final[list[tuple[int, Point]]] = [
    (1455, (FK.x, FK.y * 0.75, FK.z * 1.25)),
    (1467, (FK.x, FK.y * 0.85, FK.z * 1.12)),
    (1473, xyz(FK)),
    (1491, xyz(FK)),
]
# of the elbow, seen from above in the picture: 180 to the left (her right side), 270 away from the lens (behind her)
POLE: Final[list[tuple[float, float]]] = [
    (1455, 180.0),
    (RISE, 180.0),
    (1482, 215.0),
    (1484, 250.0),
    (1486, 275.0),
    (1489, 292.0),
    (1495, 295.0),
]
# turn of the forearm, bend, sideways (degrees): the hand hangs from the rising wrist, then it is carried
WRIST: Final[list[tuple[int, Point]]] = [
    (1456, (-18.0, -2.0, -8.0)),
    (1466, (-18.1, -2.5, -8.4)),
    (1467, (-18.1, -4.3, -12.3)),
    (1469, (-17.5, -6.2, -19.0)),
    (1471, (-17.6, -5.5, -17.5)),
    (1472, (-17.6, -5.6, -17.8)),
    (1473, (-17.6, -5.1, -15.0)),
    (1474, (-18.0, -2.0, -8.0)),
    (1477, (-17.3, -3.2, -15.7)),
    (1478, (-16.9, -3.6, -18.2)),
    (1479, (-16.4, -2.5, -18.3)),
    (1480, (-15.6, 6.1, -15.0)),
    (1481, (-14.0, 11.9, -11.2)),
    (1482, (0.1, 9.2, -12.5)),
    (1483, (23.5, 8.0, -13.0)),
    (1484, (46.6, 3.0, -6.9)),
    (1485, (68.4, -3.0, -2.7)),
    (1486, (79.5, -7.0, -0.6)),
    (1488, (83.6, -12.4, 1.1)),
    (1489, (84.9, -14.9, 1.6)),
    (1491, (86.0, -16.0, 2.0)),
]

def walking(rig: bpy.types.Object, actor: Actor) -> Actor:
    """She comes out of the distance towards the light with the long step of the whole film (.66 m), one on every
    beat, as the light blinks. The last one does not stop: it is already the kneeling. Where its two feet stand and
    what her body does at the cut is read from `actor` (kneeling): whatever is changed there, this ends in it.
    The front foot comes down on the beat 1452.75, a hair before the picture changes"""
    a_all = Actor(rig)
    a_all.life, a_all.flow = actor.life, actor.flow
    g = gait.MARCH
    v = g.step / anim.BEAT
    end = B_ - 0.25
    back = end - anim.BEAT
    a = end - 6 * anim.BEAT
    t0 = B_ - 10
    n = B_ - t0
    # her feet at the cut: right behind, left in front
    at = {sd: [p for p in actor.plants[sd] if p.t <= B_][-1] for sd in "LR"}

    def way(t: float) -> float:
        return at["R"].pos.y + g.lead * g.step - v * (t - back)

    a_all.place((0, way(a)), 0.0)
    _ = a_all.walk([(0, way(a)), (0, way(end))], a, end, first="R", run_in=True, stop=False)
    for sd, t in (("R", back), ("L", end)):
        for p in a_all.plants[sd]:
            if abs(p.t - t) < 0.01:
                p.pos, p.yaw = at[sd].pos, at[sd].yaw
    # over the last ten frames every part of her passes from the walk into the kneeling; the way she makes keeps its
    # pace (she falls into this step, the front foot catches her) and comes in with half of it
    y0, y1 = way(t0), actor.val("root.y", B_)

    def y(x: float) -> float:
        return (
            (1 + 2 * x) * (1 - x) ** 2 * y0
            - x * (1 - x) ** 2 * n * v
            + x * x * (3 - 2 * x) * y1
            - x * x * (x - 1) * n * 0.030
        )

    def bent(ch: str, t: float, v0: float) -> float:
        k = ez(t, t0, B_ - 0.1)
        return (
            v0
            if k <= 0
            else (y((t - t0) / n) if t < B_ else actor.val(ch, t))
            if ch == "root.y"
            else anim.lerp(v0, actor.val(ch, t), k)
        )

    a_all.bent = bent
    _ = a_all.arm("LR", lambda t, sd, c: actor.arm_at(sd, t, c), 1441, 1452, "sine", lock=True)
    for sd in "LR":
        a_all.fing[sd].extend(item for item in actor.fing[sd] if 1400 < item.t0 < B_)
    _ = a_all.look(PEN0, 1424, 1440, until=1500, out=9)
    return a_all

def glance(actor: Actor, ks: Sequence[tuple[float, float, float]]) -> Actor:
    """moves the eyes alone, not the head: ks [(frame, degrees to her left, degrees up), ...] is added to where she
    looks"""
    x, y = [(k[0], k[1]) for k in ks], [(k[0], k[2]) for k in ks]

    actor.glance = lambda t, gaze: (gaze[0] - float(along(y, t)), gaze[1] + float(along(x, t)))
    return actor

def seeing(rig: bpy.types.Object, light: Held) -> Actor:
    """The face. The stroke that had fallen over is stood up again: it is upright before her eyes exactly on the beat.
    The light is there first, the head comes after it, the lids open to it; then nothing moves any more.
    In the last frames only the eyes go on, past the light into the white: there is the next picture"""
    a = Actor(rig)
    a.life = 0.85
    a.flow = 0.3
    g = Vector((0, 0, 0))
    a.place((0, 0), 0.0)
    a.step("R", 1300, 1310, g + Vector((-0.075, 0.27, 0)), 4, h=0.0, pitch=62)
    a.step("L", 1311, 1320, g + Vector((0.075, 0.27, 0)), -4, h=0.0, pitch=62)
    _ = a.pose(1300, 1322, up=-0.735, fwd=-0.10, hips=(3, 0, 0), torso=(8, 1, 1), face=(15, 0, 2))
    _ = a.arm(
        sd="L",
        fn=a.target(
            at=(0.02, 0.44, -0.74),
            elbow=(0.9, -0.3, -0.2),
            fingers=(-0.45, 0.80, -0.35),
            palm=(-0.1, -0.3, -0.95),
            space="body",
        ),
        start=-1e8,
        end=-1e8,
    )
    _ = a.hand("L", "relaxed", -1e8, -1e8)
    _ = a.hand("R", "stroke", -1e8, -1e8)

    def way(t: float) -> float:
        return 1 - (1 - max(0.0, min(1.0, (t - (F_ - 2.5)) / (EYE - F_ + 2.5)))) ** 2.2

    def at(t: float) -> Vector:
        return Vector((-0.055 - 0.030 * (1 - way(t)), -0.285 + 0.015 * (1 - way(t)), 0.775 - 0.23 * (1 - way(t))))

    def lean(t: float) -> float:
        return math.radians(
            52.0 * (1 - way(t - 0.5)) - 2.2 * math.sin(math.pi * min(1.0, max(0.0, (t - EYE - 1.5) / 6.0)))
        )

    # upright on 1498, a breath too far, and back
    def pen(t: float) -> Vector:
        return Vector((-0.62 * math.sin(lean(t)) + 0.02, -0.55 * math.sin(lean(t)) - 0.03, math.cos(lean(t))))

    stick = peel.held_stick(a, light.tip, light.along, at, pen, (0.45, -0.35, 0.82), elbow=(0.35, -0.55, -1.0))
    _ = a.arm("R", stick, -1e8, -1e8)
    _ = a.pose(F_ + 1, EYE + 4, torso=(1, 1, 0), face=(1, -4, 3), e="sine")
    _ = a.pose(EYE + 2, EYE + 14, torso=(-1.2, 1, 0), up=-0.731, e="sine")
    _ = a.look(lambda t: at(t) + Vector((0, -0.01, 0.09)), -1e8, -1e8)
    return glance(a, [(1502.5, 0.0, 0.0), (1505.5, 15.0, 3.0)])

# how far she bends so that the light reaches the paper: the first value that peel.reach finds in build, S18 needs the
# same
DEEP: Final[float] = 0.0

def fall(f: float) -> float:
    u = max(0.0, min(1.0, (f - 1537.0) / 17.0))
    return u**1.9  # her hand sets off a little before the camera does, so that the elbow can lead

# frames by which her rising is put off: after the stroke she stays down and still, only hair and cloth come to rest
LATE: Final[int] = 6

def grow(f: float) -> float:
    # the light grows while it comes down: from a pen to the baton she will conduct with; it is a pen again when she
    # stands (S18)
    return LONG * ez(f, 1543, 1553.5) * (1 - ez(f, 1565 + LATE, 1583 + LATE))

def rising_cloth(wind: dyn.Air | None = None, c: Sequence[float] = (0.0, 0.0)) -> dyn.Cloth:
    """cloth and hair from the first line (S17, f1508) to the end of S18: one take, so nothing jumps at the cut. The
    skirt fills with air while she goes down, falls open like a fan round her and lies still;
    the petticoat gives way under the knee and comes back when she rises. wind: from 1560 on; c: where she stands"""

    def kn(f: float) -> float:
        return 1 - ez(f, 1500, 1515) if f < 1520 else ez(f, 1539, 1552) * (1 - ez(f, 1569 + LATE, 1586 + LATE))

    here = np.array([c[0], c[1], 0.0])

    def air(t: float, xs: F64) -> F64:
        f = t * 24
        k = ez(f, 1539, 1545) * (1 - ez(f, 1547, 1553))
        r = (xs - here) * np.array([1.0, 1.0, 0.0])
        q = np.linalg.norm(r, axis=1, keepdims=True) + 0.05
        low = dyn.smooth((0.95 - xs[:, 2]) / 0.45)[:, None]
        o = (r / q * 15.0 + np.array([0, 0, 8.0])) * k * low
        return o + wind(t, xs) * ez(f, 1558, 1570) if wind and f > 1558 else o

    # drawn, not guessed: in front the skirt lies taut over the raised thigh, bends over the knee and falls straight
    # to the paper
    def drape(f: float, gs: F64, s: dyn.Sim, arr: F64, bs: F64) -> tuple[F64, F64] | None:
        k = 1 - ez(f, 1492, 1504) if f < 1520 else ez(f, 1546, 1552) * (1 - ez(f, 1567 + LATE, 1576 + LATE))
        if k <= 0:
            return None
        nm = [q.name for q in s.cols]
        i, j = nm.index("thigh.L"), nm.index("thigh.R")
        left: F64 = (arr[i] - arr[j]) * FLOOR
        left = left / np.linalg.norm(left)
        fw = np.array([left[1], -left[0], 0.0])
        up = np.array([0, 0, 1.0])
        ws = np.zeros(gs.shape[:2])
        y = gs.copy()
        for c in s.fl:
            a = float(s.az[c])
            w = dyn.ramp((a + 26.0) / 14.0) * dyn.ramp((46.0 - a) / 14.0)
            if w > 0:
                x = (a - 8.0) / 45.0
                knee: F64 = bs[i]
                top = knee + left * 0.15 * x + up * 0.095 + fw * 0.02
                end = top + left * 0.17 * x + fw * 0.10
                end[2] = 0.0
                q = np.array([gs[0, c], top, end, end + fw * 0.4])
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                y[:, c] = np.stack([np.interp(s.arc[:, c], d, q[:, n]) for n in range(3)], 1)
                ws[:, c] = 620.0 * k * w
        return y, ws

    return dyn.Cloth(
        wind=air,
        preroll=60,
        floor=0.012,
        clear=[dyn.Lane(at=HIT, to=HIT * 1.25, width=0.075, frames=(1540, 1572 + LATE))],
        shape=drape,
        lap=lambda f: 1 - ez(f, 1498, 1510) if f < 1520 else ez(f, 1541, 1546) * (1 - ez(f, 1574 + LATE, 1584 + LATE)),
        gain={
            "hair": Gain(swing=0.5, damp=1.6, grav=1.3),
            "orn": Gain(grav=1.5),
            "skirt": Gain(damp=0.8, grav=1.25),
        },
        swell={"petti": lambda f: 1 - 0.65 * kn(f)},
        rub=lambda f: (
            0.45 * (1 - ez(f, 1492, 1500))
            if f < 1520
            else 0.45 * ez(f, 1551, 1556) * (1 - ez(f, 1566 + LATE, 1574 + LATE))
        ),
    )

# The wrist never folds (measured: below 40 degrees): on the way up the elbow floats out to her side, on the way down
# it leads high and the forearm swings down under it like someone who plants a sword
# turn of the elbow about the line from shoulder to hand: 0 below, 90 beside, 180 above
ELBOW: Final[list[tuple[float, float]]] = [
    (1508, 36.0),
    (1514, 36.0),
    (1520, 48.0),
    (1526, 74.0),
    (1530, 92.0),
    (1534, 104.0),
    (1539, 121.0),
    (1543, 143.0),
    (1547, 152.0),
    (1549.5, 149.0),
    (1551.2, 130.0),
    (1552.7, 94.0),
    (1554, 48.0),
]
FINGER: Final[list[tuple[float, Point]]] = [
    (1508, (0.02, -0.86, 0.50)),
    (1514, (0.00, -0.80, 0.60)),
    (1520, (0.02, -0.66, 0.75)),
    (1526, (0.02, -0.54, 0.84)),
    (1533, (-0.02, -0.47, 0.88)),
    (1539, (0.06, -0.53, 0.85)),
    (1543, (0.10, -0.73, 0.68)),
    (1547, (0.18, -0.91, 0.39)),
    (1549.5, (0.30, -0.93, 0.22)),
    (1551.2, (0.36, -0.92, 0.15)),
    (1552.7, (0.26, -0.95, 0.16)),
    (1554, (-0.14, -0.95, 0.26)),
]
# she gets up from her knee while the light goes up: the legs lift the first half of the line, the arm the rest
UP0: Final[float] = 1491.0
UP1: Final[float] = 1531.0

def rise(f: float) -> float:
    u = max(0.0, min(1.0, (f - UP0) / (UP1 - UP0))) ** 0.80
    return u * u * u * (u * (6 * u - 15) + 10)

# she goes down this far behind the place where the light meets the paper: the skirt has room to fall round her and
# stays clear of it
OFF: Final[float] = 0.15

def warm(actor: Actor) -> Actor:
    """The heel raise of every step is worked out here, once. Left to the first frame in the air the engine does it
    inside its search for hands that cannot reach (Actor.lean) and takes the result for such a hand: the pelvis jumps
    7 cm for one frame"""
    actor.forget()
    for sd in "LR":
        for p in actor.plants[sd]:
            if p.lift is not None:
                _ = actor.foot(sd, p.lift + 0.05)
    return actor

def tip_at(f: float, goal: Vector = HIT, how: Callable[[float], float] = fall) -> Vector:
    """path of the writing tip: up, a small turn, down to the paper"""
    k = how(f)
    s = math.sin(math.pi * min(1, max(0, (f - 1531) / 10.0)))
    a = Vector((LX + 0.045 * s, LY - 0.05 * s, tipz(f) + 0.035 * s))
    q = a.lerp(goal, k)
    q.y -= 0.13 * math.sin(math.pi * k)
    q.x -= 0.05 * math.sin(math.pi * k)
    return q

def standing(rig: bpy.types.Object, deep: float, light: Held) -> Actor:
    """She stands up with the first line: weight on the front foot, the hand leaves the knee, the back unrolls, the
    other foot comes along; the arm carries the light on when the legs are straight. At the top everything holds its
    breath.
    Then she goes down on one knee like a knight and sets the light on the paper like a sword; S18 begins in the same
    performance"""
    a_all = Actor(rig)
    a_all.life = 0.8
    a_all.flow = 0.45
    g = Vector((0, 0, 0))
    a_all.place((0, 0), 0.0)

    a_all.step("R", 1300, 1310, g + Vector((-0.07, 0.43, 0)), -3, h=0.0, pitch=62)
    a_all.step("R", 1512, 1525, *a_all.stand("R", g, 0.0), h=0.030)
    _ = a_all.ly("hips.up", lambda t: -0.47 * (1 - rise(t)), -1e8, -1e8)
    _ = a_all.ly("hips.fwd", lambda t: -0.155 * (1 - ez(t, 1489, 1511)), -1e8, -1e8)
    # first over the front foot, then up
    _ = a_all.ly("hips.side", lambda t: 0.022 * ez(t, 1489, 1505) - 0.022 * ez(t, 1514, 1529), -1e8, -1e8)
    _ = a_all.arm(
        sd="L",
        fn=a_all.target(
            at=Vector((0.075, -0.205, 0.575)),
            elbow=(0.90, -0.35, -0.25),
            fingers=(-0.12, -0.80, -0.55),
            palm=(-0.10, 0.45, -0.88),
            space="world",
        ),
        start=-1e8,
        end=-1e8,
    )
    _ = a_all.arm("L", a_all.wristed((0.40, 0.20, -0.66), (0.70, -0.62, -0.35), roll=36, flex=26), 1501, 1517, "sine")
    # she gathers the skirt while she gets up
    _ = a_all.arm("L", a_all.wristed((0.44, -0.02, -0.72), (0.66, -0.70, -0.28), roll=30, flex=12), 1519, 1535, "sine")
    _ = a_all.hand("L", "court", -1e8, -1e8)
    _ = a_all.hand("L", "hold_cloth", 1503, 1513, until=1530, out=10)
    _ = a_all.hand("R", "pen", -1e8, -1e8)
    _ = a_all.pose(-1e8, -1e8, hips=(15, -1, -3), torso=(15, -2, 3), face=(-3, 0, -4))
    _ = a_all.pose(1500, 1523, hips=(-1, -1, -2), e="sine")
    _ = a_all.pose(1505, 1532, torso=(-6, -3, -4), e="sine")
    # the line goes up through her: she leans to it from below and opens under it
    _ = a_all.sway(
        keys=[
            Sway(f=1504),
            Sway(
                f=1515,
                go=1505,
                side=-0.0136,
                fwd=0.0074,
                hips=(0, -1.24, -3.1),
                torso=(1.86, -2.48, -6.2),
                face=(-1.24, 1.86, 2.48),
                late=1,
            ),
            Sway(
                f=1528,
                go=1516,
                side=0.0087,
                fwd=-0.0074,
                hips=(0, 1.55, 1.24),
                torso=(-3.1, 3.1, 1.86),
                face=(-2.48, -1.24, -1.24),
                late=1,
            ),
            Sway(
                f=1537,
                go=1530,
                side=0.0112,
                fwd=-0.0099,
                hips=(0, 1.86, 1.86),
                torso=(-4.34, 3.1, 2.48),
                face=(-1.86, -1.86, -1.24),
            ),
        ],
        until=1537,
        out=9,
    )

    def up_(t: float) -> float:
        return ez(tipz(min(t, 1538)), Z0, Z1)

    # the pen follows its height: upright below, laid back at the top; on the roll it turns over first, then the arm
    # comes down
    def turn(t: float) -> float:
        return ez(t, 1536.0, 1552.0)

    def mix3(a: Point, b: Point, c: Vector, t: float) -> Vector:
        return (Vector(a).lerp(Vector(b), up_(t))).lerp(c, turn(t))

    def pen(t: float) -> Vector:
        return mix3((-0.10, 0.52, 0.80), (-0.08, 0.93, 0.34), rk(0.02, 0.38, 0.925), t)

    def pole(t: float) -> Point:
        a = math.radians(float(along(ELBOW, t)))
        return math.sin(a), -0.25, -math.cos(a)

    _ = a_all.arm(
        sd="R",
        fn=peel.held_stick(
            actor=a_all,
            tipoff=light.tip,
            rest_dir=light.along,
            at=lambda t: tip_at(max(t, 1511)) + pen(t).normalized() * grow(t),
            pen=pen,
            fingers=lambda t: xyz(along(FINGER, t)),
            elbow=pole,
        ),
        start=-1e8,
        end=-1e8,
    )
    _ = a_all.look(
        at=lambda t: tip_at(max(t, 1511)) + Vector((0.10, -0.30, 0.12)) * (1 - ez(t, 1512, 1530)),
        start=-1e8,
        end=-1e8,
        w=0.72,
    )
    _ = a_all.look(rk(-0.02, -2.3), 1534.5, 1548.5)
    # the eyes are on the paper before the hand is; the head bows only a little, in one slow turn
    _ = a_all.look(HIT, 1536, 1549.5, w=0.28)
    _ = a_all.pose(1531, 1537, up=0.010, torso=(-8, -3, -4), e="sine")
    _ = a_all.ly("root.yaw", TURN, 1538.0, 1552.8, "sine")
    a_all.step("L", 1537.6, 1549.5, g + rk(0.10, -0.50 + OFF), TURN + 6, h=0.05)
    # she turns a third to her right on the way: seen from the side the raised knee can be read
    a_all.step("R", 1539.0, 1551.5, g + rk(-0.09, 0.48 + OFF), TURN - 2, h=0.03, pitch=62)
    # hip over the right knee, left shin upright (measured); the back stays long
    _ = a_all.pose(
        start=1537,
        end=1553.2,
        up=-0.47,
        fwd=0.06 - OFF,
        side=-0.01,
        hips=(11, -2, 4),
        torso=(18 + 20 * deep, -5, 11),
        face=(2, 0, -4),
        e="sine",
        lag=0.6,
    )
    _ = a_all.arm(
        sd="L",
        fn=a_all.target(
            at=lambda t: rk(0.095, -0.475 + OFF, 0.668) + rk(0.13, 0.14, 0.42) * (1 - ez(t, 1537, 1553.2)),
            elbow=(0.85, -0.42, -0.32),
            fingers=rk(-0.12, -0.86, -0.50),
            palm=rk(-0.05, 0.50, -0.86),
            space="world",
        ),
        start=1538,
        end=1553,
        e="sine",
    )
    _ = a_all.hand("L", "court", 1537, 1550)
    return warm(a_all)

def pen_in_eye() -> str:
    """the upright light as it stands in her iris: a white bar with a warm edge"""
    p = ROOT + "/shots/_cache/pen_iris.png"
    if not os.path.exists(p):
        from PIL import Image, ImageDraw, ImageFilter

        n = 512
        im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        for w, a, b, c in (
            (0.070, 150, 11, (255, 170, 92)),
            (0.040, 235, 3.0, (255, 232, 200)),
            (0.027, 255, 1.1, (255, 255, 252)),
        ):
            q = Image.new("RGBA", (n, n), (*c, 0))
            m = Image.new("L", (n, n), 0)
            ImageDraw.Draw(m).rounded_rectangle((n * (0.46 - w), n * 0.17, n * (0.46 + w), n * 0.83), n * 0.02, fill=a)
            q.putalpha(m.filter(ImageFilter.GaussianBlur(b)))
            im = Image.alpha_composite(im, q)
        im.save(p + ".tmp.png")
        os.replace(p + ".tmp.png", p)
    return p

def build(shot: Shot) -> None:
    rig = shot.cast()
    skirt24.trim()
    peel.curve_shape()
    scene_cycles(shot.scene).transparent_max_bounces = 32
    for f, item in (
        (A_, 0.95),
        (B_ - 1, 0.95),
        (B_, 0.62),
        (F_ - 1, 0.55),
        (F_, 0.32),
        (C_ - 1, 0.32),
        (C_, 0.55),
        (D_ - 1, 0.55),
        (D_, 0.42),
        (1553, 0.42),
    ):
        # the raised sleeve must not lay a soft shadow over her mouth like a mask
        _ = toon.set_key(
            direction=(0.46, 0.60, -0.66),
            key="#FFFFFF",
            shade="#F6E8E0",
            level=1.0,
            rim=0.0,
            line=item,
            frame=f,
            reach=0.16 if f >= D_ else 4.0,
        )
    _ = peel.paper_world()
    _ = peel.paper_ground(dark=0.972, ao=0.8, haze=(25.0, 420.0))
    p0, tip0, end0 = peel.light_pen(rig, name="PEN0", grip=quill.PICKED)
    p1, tip1, end1 = peel.light_pen(rig, name="PEN", grip="stroke")
    p2, tip2, end2 = peel.light_pen(rig, name="PEN2", grip="pen")
    picked, wand_, pen_ = held(rig, tip0, end0), held(rig, tip1, end1), held(rig, tip2, end2)
    k_all = peel.reach(
        make=lambda v: kneeling(rig, picked, v),
        frame=TAKE,
        rest_point=tip0,
        goal=PK - DK * 0.085,
        values=np.arange(LEAN0, 84, 1.0),
        ok=0.002,
        label="hand on the pen",
    )
    u = peel.reach(
        make=lambda v: standing(rig, v, pen_),
        frame=1554,
        rest_point=tip2 - pen_.along * grow(1554),
        goal=HIT,
        values=np.linspace(0, 1.0, 21),
        ok=0.004,
        label="tip on the paper",
    )
    fs = seeing(rig, wand_)
    w = walking(rig, k_all)
    still: Gains = {
        "hair": Gain(damp=0.42, grav=1.9, stiff=1.35),
        "orn": Gain(damp=0.6, grav=1.4),
        "capelet": Gain(damp=0.8),
        "skirt": Gain(damp=1.5),
    }
    peel.bake_takes(
        rig=rig,
        takes=[
            (
                w,
                A_ - 1,
                B_ - 1,
                dyn.Cloth(preroll=50, floor=0.012, gain={**still, "hair": Gain(damp=0.7, grav=1.3, stiff=1.1)}),
            ),
            (k_all, B_, F_ - 1, kneeling_cloth(still)),
            (fs, F_, C_ - 1, dyn.Cloth(preroll=90, gain={**still, "hair": Gain(swing=0.3, damp=1.2, grav=1.4)})),
            (u, C_, 1556, rising_cloth()),
        ],
    )
    # on the floor the sheets come together, lining and ruffle lie on it in one piece, no panel floats over them; hair
    # does not go through the floor either
    hem.lie([(1457, 0.0), (1467, 1.0), (1488, 1.0), (1490, 0.0)], also=("hair_",), boots=("sk_bootL",))
    # the petticoat lies down on the floor with her (trim: no white splinters between the panels ; lie: no comb at the
    # edge)
    skirt24.lie([(1488, 0.0), (1490, 1.0), (1507, 1.0), (1508, 0.7), (1516, 0.0), (1541, 0.0), (1551, 1.0)])

    def act(f: float) -> Actor:
        return w if f < B_ else k_all if f < F_ else fs if f < C_ else u

    def pt(f: float, e: int) -> F32:
        a, q = act(f), ((tip0, end0) if f < F_ else (tip1, end1) if f < C_ else (tip2, end2))
        return np.array(a.point(f, "hand.R", q[e] if e or f < C_ else q[0] - pen_.along * grow(f)))

    # the lids fall while the head turns up and open to the light when it stands (1498); it stands in her eyes, as the
    # great one did in S02. At the top of the stroke she closes them for the length of the held breath and looks at
    # the paper when they open: then the hand falls
    _ = peel.play_face(
        sid="S17",
        takes=[(w, A_, B_ - 1), (k_all, B_, F_ - 1), (fs, F_, C_ - 1), (u, C_, 1556)],
        f0=A_,
        f1=1556,
        blink=[
            (1419, 0.0),
            (1470, 0.12),
            (1482, 0.22),
            (1487, 0.36),
            (1489.5, 0.40),
            (1491.5, 1.0),
            (1492.5, 1.0),
            (1496, 0.16),
            (1498, 0.0),
            (1514, 0.10),
            (1517, 1.0),
            (1518, 1.0),
            (1522, 0.06),
            (1532.5, 0.04),
            (1535, 1.0),
            (1537, 1.0),
            (1540.5, 0.12),
            (1545, 0.0),
        ],
        wide=[(1496, 0.0), (1500, 0.16), (1507, 0.10), (1508, 0.0)],
        mouth=[(1419, "neutral")],
        open=[(1532, 0.0), (1536, 0.14), (1542, 0.0)],
        brow_angle=[(1419, 0.15), (1487, 0.12), (1500, 0.06), (1508, 0.0), (1531, -0.1), (1541, -0.16), (1550, -0.38)],
        brow_raise=[(1487, 0.0), (1499, 0.20), (1507, 0.14), (1508, 0.0)],
        eye_glow=[(1487, 0.0), (1493, 0.0), (1499, 0.20), (1507, 0.18), (1508, 0.0)],
        iris_reflection=[(1419, None), (1493, pen_in_eye()), (1508, None)],
        reflection=[(1493, 0.0), (1498.5, 0.85), (1507, 0.85)],
        reflection_size=1.0,
        highlight=[(1487, 1.0), (1494, 1.0), (1499, 0.55), (1507, 0.55), (1508, 1.0)],
    )

    def show(o: bpy.types.Object, a: int, b: int) -> None:  # visible from a to b
        for f, v in ((1300, True), (a, False), (b + 1, True)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)

    show(p0, OFF_, F_ - 1)
    show(p1, F_, C_ - 1)
    show(p2, C_, 1600)  # picked up with the finger tips, then held like a wand, then like a pen

    # on the ground it blinks: light on the first half of every beat, a pale trace on the second. In the wide view it
    # is drawn a little longer, or nobody would find it
    # it burns steadily while her hand comes, and answers when the fingers close
    def on(f: float) -> float:
        return ((1.0 if ((f - 1419) / 11.25) % 1 < 0.55 else 0.10) if f < 1464 else 1.0) + (
            0.55 * math.exp(-(f - TAKE) / 1.7) if f >= TAKE else 0.0
        )

    lie = peel.LightLine(
        name="LYING",
        pts=[PEN0 - PDIR * 0.17, PEN0 + PDIR * 0.17],
        f0=A_ - 1,
        f1=B_,
        r=0.0045,
        px=4.2,
        halo=6.0,
        level=on,
        heart=0.12,
    )
    for o in lie.obs:
        show(o, 1400, B_ - 1)

    def near(f: float) -> Sequence[Vec]:
        return [PK - DK * 0.085, PK + DK * 0.085] if f < OFF_ else [pt(min(f, F_ - 1), 0), pt(min(f, F_ - 1), 1)]

    took = peel.LightLine("TAKEN", near, B_ - 1, F_, r=0.0045, px=4.2, halo=6.0, level=on, n=2, ember=True)
    bpy.data.objects.remove(took.obs.pop())
    ring = glow.Round(
        name="TAKEN_glow",
        pts=near,
        level=lambda f: on(f) if on(f) > 0.5 else 0.0,
        f0=B_,
        f1=F_ - 1,
        leave=[o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(("hand_R", "nails_R"))],
    )
    # its glow is whole on every side, on paper and before black cloth, and leaves her fingers free; between two
    # blinks there is only a warm trace on the paper (ember)
    for o in took.obs + ring.obs:
        show(o, B_, F_ - 1)
    wand = peel.LightLine(
        name="GLOW",
        pts=lambda f: [pt(max(f, F_), 0), pt(max(f, F_), 1)],
        f0=F_,
        f1=1556,
        r=0.0044,
        px=2.2,
        halo=5.0,
        n=6,
    )
    for o in wand.obs:
        show(o, F_, 1600)
    w0 = 1511
    tr = np.array([pt(w0 + q * 0.25, 0) for q in range(int((1556 - w0) * 4) + 1)])
    line = peel.LightLine(
        name="FIRST",
        pts=lambda f: tr[: max(2, int((min(f, 1556) - w0) * 4) + 1)] if f > w0 else np.stack([tr[0], tr[0] + 1e-4]),
        f0=C_,
        f1=1556,
        r=0.0022,
        px=3.4,
        halo=6.0,
        n=160,
        heart=0.25,
    )
    for o in line.obs:
        show(o, w0, 1600)
    _ = peel.last_points((-9, -7, 0.0), (9, 9, 5.5), 900, A_ - 26, A_ + 34)
    cam = camera((0, -15, 1.2), lens=40)
    cam_path(
        cam=cam,
        keys=[
            Framing(A_, (-12.6, -1.05, 1.15), (0, -1.05, 1.56), 38),
            Framing(B_ - 1, (-11.9, -0.95, 1.10), (0, -0.95, 1.50), 38),
        ],
    )
    # near and low: the hand and the light are what the picture is about
    cam_path(
        cam=cam,
        keys=[
            Framing(B_, (0.84, -1.52, 0.13), (0.03, -0.28, 0.235), 30),
            Framing(1458, (0.82, -1.505, 0.132), (0.022, -0.292, 0.228), 30.4),
            Framing(1470, (0.63, -1.355, 0.140), (-0.002, -0.368, 0.190), 33.6),
            Framing(1476, (0.565, -1.305, 0.143), (-0.012, -0.388, 0.178), 34.6),
            Framing(1479, (0.559, -1.30, 0.1445), (-0.0135, -0.3885, 0.1795), 34.6),
            Framing(F_ - 1, (0.545, -1.285, 0.161), (-0.018, -0.386, 0.222), 34.6),
        ],
    )
    # the lens is still when the light stands
    cam_path(
        cam=cam,
        keys=[
            Framing(F_, (0.55, -1.16, 0.835), (-0.025, -0.12, 0.845), 50),
            Framing(EYE, (0.515, -1.107, 0.844), (-0.029, -0.1155, 0.852), 51),
            Framing(C_ - 1, (0.513, -1.104, 0.8445), (-0.0295, -0.115, 0.8525), 51),
        ],
    )
    cam_path(
        cam=cam,
        keys=[
            Framing(C_, (3.1, -3.6, 1.30), (-1.15, -0.1, 1.46), 42),
            Framing(D_ - 1, (2.85, -3.45, 1.32), (-1.10, -0.1, 1.56), 42),
        ],
    )
    ks: list[Framing] = []
    # at the top of the stroke the picture holds its breath, only her hand still rises; then the lens falls back while
    # she goes down, so that the kneeling figure has room; S18 goes on from the last key
    for f in (D_, 1535, 1538, 1541, 1544, 1546, 1548, 1550, 1552, 1554):
        q = tip_at((1534.4 + 0.12 * (f - 1535) if f < 1536 else f) + 0.4, Vector((-0.10, -0.74, 0.003)), down)
        k = down(f)
        ks.append(
            Framing(
                f=f,
                loc=(q.x + 0.55 + 0.39 * k, q.y - 1.32 - 0.56 * k, max(0.17, q.z - 0.08 - 0.10 * k)),
                look=(q.x + 0.10 + 0.02 * k, q.y + 0.08 + 0.24 * k, q.z - 0.06 + 0.557 * k),
                lens=42 - 17 * k,
            )
        )
    cam_path(cam, ks)
    peel.hard_cuts([B_, F_, C_, D_])
    peel.blur_by(
        [(A_, 0.0), (1541, 0.04), (1542, 0.07), (1543, 0.10), (1550, 0.08), (1551, 0.06), (1552, 0.05), (1553, 0.04)]
    )
    # a short shutter, only while she comes down, shorter still where the camera falls fastest; S18 opens with .16.
    # Never switch use_deform_motion of her meshes per frame (peel.deform_blur): with persistent data Cycles does not
    # see the change, blurs only the fall of the camera and the face turns to soup
    peel.spp_by([(A_, shot.spp), (1540, 120)])

if __name__ == "__main__":
    S.run(build)  # S18 imports standing() from here: it begins in the pose this shot ends in
