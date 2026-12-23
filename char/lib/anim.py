from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import itertools
import json
import math
from math import degrees as deg, radians as rad
from pathlib import Path
import time
from typing import Final, NamedTuple, final

from char.lib import dyn, gait, life as life_, rig as char_rig
from char.lib.acting import Stroke, Sway
from char.lib.gait import Tempo
from char.modules import hands_geo as hand_space
from common.bl import cross, scene, skeleton
from common.kinds import F32, F64, Fingers, Ints, Point, Row, Vec, xyz
from common.say import say

import bpy
from mathutils import Matrix, Quaternion, Vector, noise as noise_
import numpy as np

type Ease = str | Callable[[float], float]
type Value = float | Callable[[float], float]
type Track = Callable[[float], Vector]
type Spot = Vec | Callable[[float], Vec]
type Twist = tuple[float | None, float | None, float | None]  # (pitch, roll, yaw); None leaves that angle alone
type Frame = tuple[Quaternion, Vector]  # how a bone is turned and where it begins
type Footing = tuple[Vector, float, float, bool]  # place on the ground, yaw, pitch, in the air?
type Joints = list[Quaternion]  # clavicle, upper arm, forearm, hand, each relative to its parent
type Reaching = Callable[[float, str, Figure], Joints]
type Hands = Fingers | None  # None: the pose of the sheet

FPS: Final[int] = 24
F0: Final[float] = 24.0
BAR: Final[float] = 45.0
BEAT: Final[float] = 11.25

def bar(n: float, beat: float = 1.0) -> float:
    return F0 + BAR * (n - 1) + BEAT * (beat - 1)

def hit(n: float, beat: float = 1.0) -> int:
    return math.floor(bar(n, beat) + 1e-6)  # the drawn frame of a beat: rather a hair early than late

def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else b if x > b else x

def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u

def version() -> str:
    """changes whenever body, walk or physics would come out differently: part of the name of every cached
    performance"""
    d = Path(__file__).resolve().parent
    return hashlib.md5(
        b"".join((d / q).read_bytes() for q in ("anim.py", "acting.py", "gait.py", "dyn.py", "life.py", "life.npz"))
    ).hexdigest()[:8]

# ---------------------------------------------------------------- easing
def ease(u: float, k: Ease = "io") -> float:
    u = clamp(u)
    if not isinstance(k, str):
        return k(u)
    if k == "io":
        return u * u * u * (u * (6 * u - 15) + 10)
    if k == "soft":
        return u * u * (3 - 2 * u)
    if k == "sine":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    if k == "in":
        return u * u * u
    if k == "in2":
        return u * u
    if k == "out":
        return 1 - (1 - u) ** 3
    if k == "out2":
        return 1 - (1 - u) ** 2
    if k == "expo":
        return (1 - 2 ** (-9 * u)) / (1 - 2**-9)
    if k == "over":
        return 1 + 2.15 * (u - 1) ** 3 + 1.15 * (u - 1) ** 2  # 5 % past the pose, then back
    if k == "heavy":
        return ease(u**1.35, "io")  # slow start, late speed
    if k == "land":
        return (
            stroke(u / 0.70, 0.86, 0.0, 0.05)
            if u < 0.70
            else 1.0
            + 0.05 * (1 + (u - 0.70) / 0.075) * math.exp(-(u - 0.70) / 0.075) * (1 - ease((u - 0.70) / 0.30, "soft"))
        )  # is there after 70 % of the window, goes on a little and settles: give it a window of (arrival - start)/.70
    return u

def stroke(u: float, skew: float = 0.86, ant: float = 0.0, over: float = 0.0) -> float:
    """How far a hand has come at the share u of its way, minimum jerk: starts without a jolt, is fastest a little
    before (skew < 1) or after the middle, lands with speed 0. ant: share of the way it first draws back;
    over: share by which it carries on past the end, to be taken back while it settles (see after)."""
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0 + over
    v = u**skew
    w = v * v * v * (v * (6 * v - 15) + 10)
    return (
        w
        - ant * 6.75 * u * (1 - u) ** 2 * (1 - ease((u - 0.30) / 0.30, "soft") if u > 0.30 else 1.0)
        + over * ease((u - 0.55) / 0.45, "soft")
    )

def after(t: float, over: float = 0.0, tau: float = 5.0) -> float:
    """what is left of the overshoot t frames after the landing: goes on, turns, comes to rest. 1 at t=0"""
    return over * (1 + t / tau) * math.exp(-t / tau) if t > 0 else over

_SH: Final[dict[tuple[float, float], list[float]]] = {}

def shape(u: float, a: float = 2.0, b: float = 2.0) -> float:
    """How far something has come at the share u of its time when its speed runs like u^a (1-u)^b. 2,2 is the bell of a
    minimum jerk move; a > b: slow start, late rush, short landing; a < b: leaves at once and takes its time to
    arrive."""
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    if (t := _SH.get((a, b))) is None:
        x = np.linspace(0, 1, 601)
        y = x**a * (1 - x) ** b
        c = np.r_[0, np.cumsum((y[1:] + y[:-1]) / 2)]
        t = _SH[a, b] = (c / c[-1]).tolist()
    q = u * 600
    i = int(q)
    return t[i] + (t[i + 1] - t[i]) * (q - i)

def ring(t: float, tau: float = 5.0, period: float = 2.7) -> float:
    """What is left of an overshoot t frames after the turning point: springs back, a little too far, comes to rest. 1
    at t=0 with speed 0; period in units of tau"""
    if t <= 0:
        return 1.0
    w = 2 * math.pi / (period * tau)
    return math.exp(-t / tau) * (math.cos(w * t) + math.sin(w * t) / (tau * w))

def spring(t: float, response: float = 0.35, zeta: float = 0.6) -> float:
    if t <= 0:
        return 0.0
    w = 2 * math.pi / response
    wd = w * math.sqrt(1 - zeta * zeta)
    return 1 - math.exp(-zeta * w * t) * (math.cos(wd * t) + zeta * w / wd * math.sin(wd * t))

def wob(t: float, seed: float, period: float) -> float:
    return noise_.noise(Vector((t / period, seed * 7.31, 0.5)))  # smooth noise, about -.5 .. .5

# ---------------------------------------------------------------- rotations
def rot(p: float = 0.0, r: float = 0.0, y: float = 0.0) -> Quaternion:
    return Quaternion((0, 0, 1), rad(y)) @ Quaternion((1, 0, 0), rad(p)) @ Quaternion((0, 1, 0), rad(r))

def _axes(u: Vector, n: Vector) -> Matrix:
    u = u.normalized()
    n = (n - u * n.dot(u)).normalized()
    return Matrix([xyz(u), xyz(n), xyz(cross(u, n))]).transposed()

def between(u0: Vector, n0: Vector, u: Vector, n: Vector) -> Quaternion:
    """the turn that brings the direction u0 with the normal n0 to u and n"""
    return (_axes(u, n) @ _axes(u0, n0).transposed()).to_quaternion()

def side_vec(sd: str, v: Vec) -> Vector:
    return Vector(((v[0] if sd == "L" else -v[0]), -v[1], v[2]))

def _slerp(a: Quaternion, b: Quaternion, w: float) -> Quaternion:
    if a.dot(b) < 0:
        b = b * -1
    if 0 <= w <= 1:
        return a.slerp(b, w)
    q = a.inverted() @ b
    ax, an = q.to_axis_angle()
    an = an - 2 * math.pi if an > math.pi else an
    return a @ Quaternion(ax, an * w)

FINGERS: Final[tuple[str, str, str, str, str]] = ("thumb", "index", "middle", "ring", "pinky")
# flexion of the three joints and sideways spread (+ away from the middle finger), degrees, 0 = straight finger. The
# thumb counts from its rest pose
HANDS: Final[dict[str, Hands]] = {
    # the pose of the sheet = rest pose of the bones
    "relaxed": None,
    "court": {
        "thumb": (2, 3, 3, 2),
        "index": (9, 13, 7, 2),
        "middle": (17, 19, 10, 0),
        "ring": (21, 21, 11, 0),
        "pinky": (15, 17, 9, 3),
    },
    "open": {
        "thumb": (-6, -2, -4, 10),
        "index": (4, 5, 2, 5),
        "middle": (2, 5, 2, 0),
        "ring": (4, 6, 3, 5),
        "pinky": (5, 7, 4, 11),
    },
    "spread": {
        "thumb": (-10, -4, -6, 20),
        "index": (-4, 2, 0, 12),
        "middle": (-5, 2, 0, 0),
        "ring": (-3, 3, 0, 10),
        "pinky": (-2, 4, 2, 20),
    },
    "elegant": {
        "thumb": (4, 4, 2, 0),
        "index": (8, 14, 7, 4),
        "middle": (26, 24, 12, 0),
        "ring": (24, 22, 11, 1),
        "pinky": (9, 14, 7, 8),
    },
    # fitted to the handle of blender/lib/baton.py and to hands_geo.GRIP['baton']: change one and the other two must
    # follow
    "baton": {
        "thumb": (-7, 12, 20, -10),
        "index": (24, 56, 29, -5),
        "middle": (57, 104, 59, 0),
        "ring": (71, 100, 51, -1),
        "pinky": (75, 95, 48, 0),
    },
    # half open round an upright line of light (S08, S17)
    "stroke": {
        "thumb": (5, -6, -10, -7),
        "index": (38, 44, 20, 1),
        "middle": (58, 60, 34, 0),
        "ring": (64, 68, 38, -1),
        "pinky": (64, 66, 36, 0),
    },
    "pointing": {
        "thumb": (11, 10, 30, 2),
        "index": (2, 3, 2, 0),
        "middle": (66, 78, 44, 0),
        "ring": (72, 82, 46, 0),
        "pinky": (74, 76, 44, 0),
    },
    "fist": {
        "thumb": (9, 14, 50, 4),
        "index": (74, 88, 50, 0),
        "middle": (78, 92, 54, 0),
        "ring": (80, 92, 54, 0),
        "pinky": (80, 86, 50, 0),
    },
    "cupped": {
        "thumb": (6, 6, 6, 4),
        "index": (20, 22, 12, 2),
        "middle": (24, 24, 13, 0),
        "ring": (26, 25, 14, 0),
        "pinky": (28, 25, 14, 2),
    },
    "pinch": {
        "thumb": (8, 9, 4, 8),
        "index": (46, 40, 18, 1),
        "middle": (38, 36, 16, 0),
        "ring": (32, 32, 14, 1),
        "pinky": (24, 28, 12, 5),
    },
    "pen": {
        "thumb": (3, -3, 11, 4),
        "index": (40, 42, 22, 1),
        "middle": (50, 52, 28, 0),
        "ring": (60, 64, 34, 0),
        "pinky": (62, 62, 34, 0),
    },
    # the grip of the pen with the last two fingers at ease
    "brush": {
        "thumb": (3, -3, 11, 4),
        "index": (40, 42, 22, 1),
        "middle": (44, 46, 24, 0),
        "ring": (40, 44, 22, 0),
        "pinky": (30, 36, 18, 4),
    },
    "touch": {
        "thumb": (-2, 2, 2, 6),
        "index": (8, 11, 8, 4),
        "middle": (6, 11, 8, 0),
        "ring": (12, 14, 9, 3),
        "pinky": (17, 17, 10, 8),
    },
    "press": {
        "thumb": (-8, -2, -4, 18),
        "index": (-10, 3, 2, 7),
        "middle": (-11, 3, 2, 0),
        "ring": (-10, 4, 2, 6),
        "pinky": (-8, 5, 3, 13),
    },
    "hold_cloth": {
        "thumb": (7, 2, 4, -3),
        "index": (40, 48, 24, 2),
        "middle": (46, 50, 26, 0),
        "ring": (48, 50, 26, 0),
        "pinky": (34, 40, 20, 6),
    },
}

@final
class Bell(NamedTuple):
    """The weight of a move runs like shape(a, b), goes past 1 by `over`, swings back (ring) and creeps on by the share
    `on` while it is held."""

    a: float
    b: float
    over: float
    tau: float
    on: float = 0.0

@final
@dataclass(slots=True)
class Layer[T]:
    """value or function of time, blended in over [t0,t1] and, if given, out over [o0,o1]."""

    v: T
    t0: float = -1e9
    t1: float = -1e9
    e: Ease = "io"
    o0: float | None = None
    o1: float | None = None
    eo: Ease = "io"
    add: bool = False
    lag: float = 0.0
    k: Bell | None = None
    fr: float = 1.0

    def w(self, t: float, lag: float | None = None, over: float | None = None) -> float:
        t = t - (self.lag if lag is None else lag)
        if (k := self.k) is not None and self.t1 - self.t0 < 1e5:
            ov = k.over if over is None else over
            a = (
                0.0
                if t <= self.t0
                else (1 + ov) * shape((t - self.t0) / (self.t1 - self.t0), k.a, k.b)
                if t < self.t1
                else 1 + ov * ring(t - self.t1, k.tau) + k.on * (1 - math.exp(-(t - self.t1) / 24.0))
            )
        else:
            a = 1.0 if t >= self.t1 else 0.0 if t <= self.t0 else ease((t - self.t0) / (self.t1 - self.t0), self.e)
        if self.o0 is not None and self.o1 is not None and a and t > self.o0:
            a *= 0.0 if t >= self.o1 else 1 - ease((t - self.o0) / max(self.o1 - self.o0, 1e-6), self.eo)
        return a

def now(v: Value, t: float) -> float:
    """a setting that may be a function of the frame"""
    return v(t) if callable(v) else v

LAG: Final[dict[str, float]] = {"root": 0.0, "hips": 0.0, "spine": 1.0, "chest": 2.0, "neck": 3.0, "head": 3.6}
ARM_LAG: Final[tuple[float, float, float, float]] = (-1.0, 0.0, 1.4, 2.8)  # clavicle, upper arm, forearm, hand
# ---- a move is never one joint: every part leaves and arrives in its own time (frames, for a move of 14 frames; longer
# moves stretch it) and swings past its place by its own share
CHAIN: Final[dict[str, tuple[float, float]]] = {
    "hips": (-2.0, 0.03),
    "spine": (-0.4, 0.06),
    "chest": (1.4, 0.09),
    "neck": (3.0, 0.07),
    "head": (4.2, 0.09),
}
ARMS: Final[tuple[tuple[float, float], ...]] = ((-2.4, 0.02), (-0.8, 0.03), (1.2, 0.05), (3.2, 0.09))
# easings that get this treatment: speed curve (see shape) and how much of the overshoot; every other easing stays what
# it says
FLOW: Final[dict[str, tuple[float, float, float]]] = {
    "io": (2.2, 2.3, 1.0),
    "soft": (1.2, 1.5, 0.7),
    "sine": (1.1, 1.35, 0.5),
}

def _flow(e: Ease, d: float) -> tuple[float, float, float] | None:
    return FLOW.get(e) if isinstance(e, str) and 4 <= d < 1e5 else None

def _stretch(d: float) -> float:
    return clamp(d / 14.0, 0.45, 1.7)

# how free the fingers are to move by themselves in this pose
GRIP: Final[dict[str, float]] = {
    "relaxed": 1.0,
    "court": 1.0,
    "open": 1.0,
    "spread": 0.8,
    "elegant": 1.0,
    "cupped": 0.35,
    "touch": 0.3,
    "press": 0.0,
    "baton": 0.0,
    "stroke": 0.0,
    "pen": 0.0,
    "brush": 0.0,
    "pinch": 0.2,
    "pointing": 0.25,
    "fist": 0.0,
    "hold_cloth": 0.0,
}

def _freedom(pose: str | Hands | Callable[[float], Fingers]) -> float:
    """How much the fingers may play by themselves in a pose: a grip holds still, an open hand is alive."""
    if isinstance(pose, str):
        return GRIP.get(pose, 0.5)
    if not pose:
        return 1.0
    if callable(pose):
        raise TypeError("a hand that changes with the frame has to say how free it is")
    return 0.35 * clamp((48 - float(np.mean([sum(pose[f][:2]) / 2 for f in FINGERS[1:]]))) / 20)

@final
@dataclass(slots=True, frozen=True)
class Limb:
    """Arm or leg at rest: length and direction of its two bones, the axis its middle joint bends about."""

    a: float
    b: float
    u0: Vector
    f0: Vector
    n0: Vector

@final
@dataclass(slots=True)
class Plant:
    """One place a foot stands on: down at frame t, off again at `lift`. land: pitch at the moment it touches, flat:
    frames until the whole sole is down; gait, tempo: frames of the stride and way of walking of the step that led here
    (see walk)."""

    t: float
    pos: Vector
    yaw: float
    lift: float | None
    h: float
    pitch: float
    carry: bool
    land: float
    flat: float
    gait: float | None = None
    tempo: Tempo | None = None

@final
@dataclass(slots=True)
class Figure:
    """Her body at one frame, as far as it is worked out: figure[bone] = (turn, place) in the space of the rig."""

    root: tuple[Vector, float]  # place in the world, yaw
    t: float
    shrug: float = 0.0
    girdle: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))  # left, right: up, forward
    off: Vector = field(default_factory=Vector)  # how far the hips are from their rest place
    bones: dict[str, Frame] = field(default_factory=dict)

    def __getitem__(self, bone: str) -> Frame:
        return self.bones[bone]

@final
@dataclass(slots=True, frozen=True)
class ArmPose:
    """An arm as a function of (frame, side, figure). world: the hand is bound to a point in the world, nothing of the
    engine may move it; own: it has a line of its own, the wrist does not trail by itself."""

    fn: Reaching
    world: bool = False
    own: bool = False

    def __call__(self, t: float, sd: str, c: Figure) -> Joints:
        return self.fn(t, sd, c)

@final
class _Arm(NamedTuple):
    layer: Layer[ArmPose]
    lock: bool
    lag: float

@final
class _Look(NamedTuple):
    layer: Layer[Track]
    w: float
    eyes: bool

@final
class _Trail(NamedTuple):
    """The hand at one frame as if the trunk stood still: wrist, normal of the palm, the direction across it, how much
    of
    it is bound to a point in the world."""

    at: F32
    palm: F32
    across: F32
    bound: float

@final
class _Step(NamedTuple):
    hip: Vector
    ankle: Vector
    yaw: float
    pitch: float
    bend: float

@final
@dataclass(slots=True)
class Answer:
    """What the body adds because of the hands: h.. hips, s.. spine, c.. chest, n.. neck, d.. head (y, r, p: yaw, roll,
    pitch), side, fwd, up in metres; lu, lf, ru, rf: shoulders up and forward; lx .. rz: way of the free hand; busy:
    speed
    of the two hands. In the order of the rows of _matrix."""

    side: float = 0.0
    fwd: float = 0.0
    up: float = 0.0
    hy: float = 0.0
    hr: float = 0.0
    hp: float = 0.0
    sy: float = 0.0
    sr: float = 0.0
    sp: float = 0.0
    cy: float = 0.0
    cr: float = 0.0
    cp: float = 0.0
    ny: float = 0.0
    nr: float = 0.0
    np: float = 0.0
    dy: float = 0.0
    dr: float = 0.0
    dp: float = 0.0
    lu: float = 0.0
    lf: float = 0.0
    ru: float = 0.0
    rf: float = 0.0
    lx: float = 0.0
    ly: float = 0.0
    lz: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    busy: tuple[float, float] = field(default=(0.0, 0.0), kw_only=True)

@final
@dataclass(slots=True)
class _Notes:
    """things worked out once; every new layer empties them"""

    pitch: dict[tuple[str, int], float] = field(default_factory=dict)
    going: dict[float, float] = field(default_factory=dict)
    lean: dict[float, Vector] = field(default_factory=dict)
    answer: dict[float, Answer] = field(default_factory=dict)
    trail: dict[tuple[str, float], _Trail] = field(default_factory=dict)
    curl: dict[tuple[str, bool, float], F64] = field(default_factory=dict)

    def clear(self) -> None:
        self.pitch.clear()
        self.going.clear()
        self.lean.clear()
        self.answer.clear()
        self.trail.clear()
        self.curl.clear()

# ---- what the hands do to the rest of her. Hands move, the body answers: it winds up the other way before, begins from
# the feet, passes the force on from joint to joint, swings a little past and sinks back slowly.
# One line = one channel of the body; the numbers are metres or degrees per metre that a hand travels: along x (to her
# left), y (back), z (up); own = the same side, off = the other side for the paired ones
_S: Final[F64] = np.arange(-13, 46).astype(float) + 0.5  # frames since a hand moved

def _answer(lead: float, ant: float, tau: float, rise: float = 3.2) -> F64:
    x = _S + lead
    u = np.clip((x + rise) / (2 * rise), 0, 1)
    return (
        -ant * np.exp(-(((x + 7.2) / 3.0) ** 2))
        + u * u * (3 - 2 * u) * np.exp(-np.maximum(0, x - 2.0) / tau)
        - 0.10 * np.exp(-(((x - 2.2 * tau) / (0.7 * tau)) ** 2))
    )

def _echo(tau: float = 5.0, t: float = 13.0) -> F64:
    """a stop goes through the body: it carries on, springs back, is still. As an answer to the speed of the hand: minus
    the slope of the spring"""

    def e(s: F64) -> F64:
        return np.where(s > 0, np.exp(-np.maximum(s, 0) / tau) * np.sin(2 * math.pi * s / t), 0.0)

    return -(e(_S + 0.5) - e(_S - 0.5))

def _matrix() -> tuple[F64, F64]:
    """limit of every channel of an Answer; what it gets from a hand: channel, side, axis, frame"""
    hip, spi, che, gir, nek, hed = (
        _answer(4.4, 0.55, 12.0),
        _answer(3.1, 0.52, 12.5),
        _answer(1.8, 0.48, 13.0),
        _answer(2.8, 0.24, 10.0),
        _answer(-1.2, 0.16, 12.5),
        _answer(-2.8, 0.06, 12.5),
    )
    up = _answer(4.8, 1.45, 7.5)
    arm = _answer(0.0, 0.25, 12.0)
    e = _echo()
    limits: list[float] = []
    rs: list[F64] = []

    def row(lim: float, ls: Row, rr: Row, r: F64, ec: Row = (0, 0, 0)) -> None:
        """ls, rr: what a way of the left and of the right hand along x, y, z does; ec: its echo"""
        limits.append(lim)
        rs.append(np.stack([np.outer(np.array(q, float), r) + np.outer(np.array(ec, float), e) for q in (ls, rr)]))

    row(0.040, (0.050, 0, 0), (0.050, 0, 0), hip, (0.12, 0, 0))  # side
    row(0.036, (0, -0.050, 0), (0, -0.050, 0), hip, (0, -0.12, 0))  # fwd
    row(0.046, (0, 0, 0.025), (0, 0, 0.025), up, (0, 0, 0.14))  # up
    row(9.0, (7.0, 5.5, 0), (7.0, -5.5, 0), hip)  # hy
    row(5.0, (-3.4, 0, -2.6), (-3.4, 0, 2.6), hip)  # hr
    row(4.0, (0, -1.5, -2.0), (0, -1.5, -2.0), hip)  # hp
    row(9.0, (8.0, 7.0, 0), (8.0, -7.0, 0), spi)  # sy
    row(5.0, (2.0, 0, -3.0), (2.0, 0, 3.0), spi)  # sr
    row(7.0, (0, -4.6, -5.0), (0, -4.6, -5.0), spi, (0, -11.0, -11.0))  # sp
    row(11.0, (11.0, 10.5, 0), (11.0, -10.5, 0), che, (14.0, 0, 0))  # cy
    row(6.0, (2.6, 0, -4.6), (2.6, 0, 4.6), che)  # cr
    row(9.0, (0, -6.0, -6.6), (0, -6.0, -6.6), che, (0, -22.0, -22.0))  # cp
    row(8.0, (-6.0, -5.0, 0), (-6.0, 5.0, 0), nek)  # ny
    row(5.0, (-2.4, 0, 3.4), (-2.4, 0, -3.4), nek)  # nr
    row(6.0, (0, 4.4, 4.8), (0, 4.4, 4.8), nek)  # np
    row(8.0, (-7.0, -6.5, 0), (-7.0, 6.5, 0), hed)  # dy
    row(5.0, (-2.0, 0, 3.6), (-2.0, 0, -3.6), hed)  # dr
    row(7.0, (0, 5.0, 5.8), (0, 5.0, 5.8), hed, (0, -18.0, -18.0))  # dp
    row(9.0, (3.0, 0, 15.0), (0, 0, -2.0), gir, (0, 0, 10.0))  # Lu
    row(8.0, (-4.0, -12.0, 0), (0, 3.0, 0), gir, (0, -10.0, 0))  # Lf
    row(9.0, (0, 0, -2.0), (-3.0, 0, 15.0), gir, (0, 0, 10.0))  # Ru
    row(8.0, (0, 3.0, 0), (4.0, -12.0, 0), gir, (0, -10.0, 0))  # Rf
    for own in (0, 1):  # the free hand is the counterweight of the busy one
        for i, (g, lim) in enumerate(((-0.10, 0.05), (-0.12, 0.05), (-0.05, 0.03))):
            v = [0.0, 0.0, 0.0]
            v[i] = g
            z = [0.0, 0.0, 0.0]
            row(lim, *((v, z) if own else (z, v)), arm)
    return np.array(limits), np.stack(rs)

_ROWS: Final[tuple[F64, F64]] = _matrix()
_DL: Final[F64] = _ROWS[0]
_DM: Final[F64] = _ROWS[1]

def _lagk(tau: float, n: int = 14) -> F64:
    s = np.arange(n) + 0.5
    k = s / tau * np.exp(1 - s / tau)
    return k / k.sum()

# how long each finger (thumb .. little finger) and the hand trail behind the wrist; the hand then swings a little past
_FK: Final[F64] = np.stack([_lagk(q) for q in (1.7, 1.6, 2.0, 2.5, 3.1)])
_HK: Final[F64] = _lagk(1.7) - 0.34 * np.r_[np.zeros(4), _lagk(1.9)[:-4]]
ROT: Final[tuple[str, str, str]] = ("pitch", "roll", "yaw")
BONES: Final[list[str]] = [
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    *(f"{b}.{s}" for s in "LR" for b in ("shoulder", "upperarm", "forearm", "hand", "thigh", "shin", "foot")),
]
TORSO: Final[tuple[tuple[str, float], ...]] = (("spine", 0.42), ("chest", 0.58))
FACE: Final[tuple[tuple[str, float], ...]] = (("neck", 0.40), ("head", 0.60))
ARM: Final[tuple[str, str, str, str]] = ("shoulder", "upperarm", "forearm", "hand")
OTHER: Final[dict[str, str]] = {"L": "R", "R": "L"}

# frames per change of weight
IDLE: Final[dict[str, float]] = {"calm": 135, "regal": 180, "proud": 180, "wind": 112, "listening": 150}

@final
@dataclass(slots=True, frozen=True)
class _Key:
    """A Stroke in which nothing is missing any more that goes on from key to key."""

    f: float
    go: float
    at: Point
    via: Sequence[Point]
    el: Point
    roll: float
    flex: float
    dev: float
    hand: str | Fingers | None
    snap: float | None
    skew: float | None
    ant: float | None
    pre: float | None
    over: float | None
    drift: Point | None

def _resolved(keys: Sequence[Stroke]) -> list[_Key]:
    ks: list[_Key] = []
    el: Point = (0.45, -0.45, -0.80)
    roll = flex = dev = 0.0
    for i, k in enumerate(keys):
        el = el if k.el is None else k.el
        roll = roll if k.roll is None else k.roll
        flex = flex if k.flex is None else k.flex
        dev = dev if k.dev is None else k.dev
        ks.append(
            _Key(
                f=k.f,
                go=k.go if k.go is not None else k.f - 11 if i else k.f,
                at=k.at,
                via=k.via,
                el=el,
                roll=roll,
                flex=flex,
                dev=dev,
                hand=k.hand,
                snap=k.snap,
                skew=k.skew,
                ant=k.ant,
                pre=k.pre,
                over=k.over,
                drift=k.drift,
            )
        )
    return ks

@final
class _Arc(NamedTuple):
    """The way of the wrist from one key to the next: a curve over 0..1, its length, the direction in which it ends."""

    a: _Key
    b: _Key
    c: Callable[[float], F64]
    length: float
    e: F64

def _line(points: Sequence[Point]) -> tuple[Callable[[float], F64], float, F64]:
    from scipy.interpolate import CubicSpline

    qs = np.array(points, float)
    if len(qs) == 2:  # no way points: a great circle round the shoulder, the elbow gives a little on the way
        a, b = qs
        rs = np.linalg.norm(qs, axis=1)
        w = math.acos(clamp(float(a @ b / (rs[0] * rs[1] + 1e-9)), -1, 1))
        u0, u1 = a / rs[0], b / rs[1]
        dip = 0.05 if b[2] - a[2] < -0.25 else 0.10  # a blow keeps the arm long, everything else lets the elbow give
        qs = np.array(
            [
                (
                    (math.sin((1 - x) * w) * u0 + math.sin(x * w) * u1) / math.sin(w)
                    if w > 0.05
                    else u0 * (1 - x) + u1 * x
                )
                * ((rs[0] * (1 - x) + rs[1] * x) * (1 - dip * min(w, 1.2) * math.sin(math.pi * x) ** 2))
                for x in np.linspace(0, 1, 7)
            ]
        )
    d: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(qs, axis=0), axis=1) + 1e-6)]
    spline = CubicSpline(d / d[-1], qs, bc_type="natural")

    def c(x: float) -> F64:
        return np.asarray(spline(x), float)

    e = c(1.0) - c(0.97)
    return c, float(d[-1]), e / (np.linalg.norm(e) + 1e-9)

@final
@dataclass(slots=True, frozen=True)
class _Temper:
    """The character of a stroke. a, b: its speed (see shape), over: how far it swings past, t0 .. t1: when it draws
    back,
    back: by how much; it does not go back and forth on one line, it draws a small loop."""

    a: float
    b: float
    over: float
    t0: float
    t1: float
    back: F64
    loop: F64

def _temper(arc: _Arc, since: float, hold: float) -> _Temper:
    """since: frame on which the hand came to rest before, hold: how long it rests afterwards"""
    a, b, c, length, _e = arc
    d = np.asarray(b.at, float) - np.asarray(a.at, float)
    sn = 1.0 if d[2] < -0.25 or (d[1] > 0.35 and d[1] > abs(d[0])) else 0.45 if d[2] > 0.35 else 0.65
    if b.snap is not None:
        sn = b.snap
    elif b.skew is not None:
        sn += 1.4 * (b.skew - 0.90)
    if hold < 2.5 and b.snap is None:
        sn = min(sn, 0.40)  # no hold after it: the hand rounds the turn instead of stopping
    sn = clamp(sn, 0.0, 1.6)
    gap = max(0.0, b.go - since)
    pre = b.pre if b.pre is not None else min(5.0, 0.5 * gap)
    an = b.ant if b.ant is not None else 0.05 + 0.02 * sn
    if b.ant is not None and an <= 0 and gap >= 5:
        an = 0.022
    e0 = c(0.0) - c(0.05)
    e0 = e0 / (np.linalg.norm(e0) + 1e-9)
    back = e0 * min(an * length * (1.0 if gap >= 3 else 0.5), 0.085)
    q = (
        np.array([0, -1.0, -0.5])
        if d[2] < -0.25
        else np.array([-0.7, -0.7, 0])
        if d[2] > 0.35
        else np.array([0, -0.3, -1.0])
    )
    q = q - e0 * float(q @ e0)
    return _Temper(
        a=2.0 + 1.5 * sn,
        b=2.2 - 0.62 * sn,
        over=(b.over if b.over is not None else 0.042) * 1.55 * min(1.0, 0.55 / max(length, 0.05)),
        t0=b.go - pre,
        t1=b.go + 0.52 * (b.f - b.go),
        back=back,
        loop=q / (np.linalg.norm(q) + 1e-9) * 0.42 * float(np.linalg.norm(back)),
    )

@final
class _Place(NamedTuple):
    """A Sway worked out for every channel of the trunk; over: times the usual overshoot."""

    f: float
    go: float
    v: dict[str, float]
    late: float
    over: float
    skew: float

@final
@dataclass(slots=True, frozen=True)
class Wrist:
    """How the hand is placed on a line that is written (see Actor.wristed)."""

    roll: Value = 0.0
    flex: Value = 0.0
    dev: Value = 0.0
    elbow: Spot = (0.8, -0.1, -0.6)
    shrug: float = 0.0

@final
@dataclass(slots=True, frozen=True)
class Doors:
    """Frames of Actor.push_doors; angle: how far the leaves stand open at a frame, degrees."""

    contact: int
    move: int
    end: int
    release: int
    angle: Callable[[float], float]

def _track_of(at: Spot | bpy.types.Object) -> Track:
    """a point in the world, an object or a function of the frame, always as a function of the frame"""
    if isinstance(at, bpy.types.Object):
        return lambda _t: at.matrix_world.translation.copy()
    if callable(at):
        return lambda t: Vector(xyz(at(t)))
    v = Vector(xyz(at))
    return lambda _t: v

@final
class Call:
    """The poses of a call, for the hand with the baton and for the open hand (out, forward, up from the shoulder in arm
    lengths)."""

    STRIKE: Final[Stroke] = Stroke(
        at=(-0.02, 0.84, -0.24), el=(0.70, -0.35, -0.62), roll=58, flex=2, dev=-20, over=0.05
    )
    SWEEP: Final[Stroke] = Stroke(
        at=(0.90, 0.32, 0.14),
        via=[(0.42, 0.74, -0.20)],
        el=(0.30, -0.55, -0.78),
        roll=50,
        flex=0,
        dev=-24,
        over=0.02,
        drift=(0, 0, 0.02),
    )
    HIGH: Final[Stroke] = Stroke(
        at=(0.40, 0.20, 0.88), el=(0.85, -0.45, -0.25), roll=30, flex=0, dev=-22, ant=0, over=0.01, skew=1.0
    )
    LOW: Final[Stroke] = Stroke(at=(0.22, 0.12, -0.93), el=(0.4, -0.9, -0.2), roll=10, flex=4, dev=-10)
    REST: Final[Stroke] = Stroke(
        at=(-0.28, 0.46, -0.50),
        el=(0.80, -0.30, -0.52),
        roll=28,
        flex=4,
        dev=0,
        hand="court",
        ant=0,
        over=0,
        skew=1.0,
    )
    OFFER: Final[Stroke] = Stroke(
        at=(0.60, 0.66, -0.34), el=(0.55, -0.45, -0.70), roll=-70, flex=-8, dev=0, hand="open"
    )

@final
class Trunk:
    """What the body does with it (she holds the baton in her right hand; mirrored for the left)."""

    STRIKE: Final[Sway] = Sway(
        side=0.022, fwd=0.022, up=-0.014, hips=(3, -2, 6), torso=(1, 0, 5), face=(-1, 0, -6), late=2
    )
    OFFER: Final[Sway] = Sway(
        side=0.028, fwd=0.010, up=-0.008, hips=(0, -4, 9), torso=(-2, 3, 8), face=(2, -1, 8), late=-3
    )
    SWEEP: Final[Sway] = Sway(
        side=-0.036, fwd=0.0, up=-0.004, hips=(0, 4, -11), torso=(-3, -3, -12), face=(-2, 1, -14), late=-3
    )
    HIGH: Final[Sway] = Sway(
        side=-0.022, fwd=0.0, up=0.006, hips=(0, 3, -7), torso=(-7, -2, -7), face=(-12, 0, 2), late=1
    )
    LOW: Final[Sway] = Sway(side=0.016, fwd=0.0, up=0.0, hips=(0, -2, 3), torso=(-3, 1, 1), face=(-2, 0, -2))

def _mirrored(y: Sway) -> Sway:
    def turned(v: Point | None) -> Point | None:
        return None if v is None else (v[0], -v[1], -v[2])

    return replace(
        y, side=None if y.side is None else -y.side, hips=turned(y.hips), torso=turned(y.torso), face=turned(y.face)
    )

@final
class Boot:
    """The boot at rest, measured on the mesh sk_soleL: nothing sinks into the floor."""

    ANKLE: Final[Vector] = Vector((0, 0.016, 0.095))
    BALL: Final[Vector] = Vector((-0.004, -0.1111, 0.0))  # the tip of the sole
    HEEL: Final[Vector] = Vector((-0.004, 0.0945, 0.0))  # its back edge, on which it stands with the toe up
    JOINT: Final[Vector] = Vector((-0.004, -0.052, 0.012))  # where the boot bends

@final
class Actor:
    def __init__(self, rig: bpy.types.Object, ground: float | Callable[[float, float], float] = 0.0) -> None:
        self.rig: bpy.types.Object = rig
        bs = skeleton(rig).bones
        self.toes: bool = "toe.L" in bs
        self.bones: list[str] = BONES + (["toe.L", "toe.R"] if self.toes else [])
        # how much of the bend of the boot the floor holds: all of it while it stands, straight again three frames after
        # it left
        self.held: dict[str, float] = {"L": 1.0, "R": 1.0}
        self.h: dict[str, Vector] = {n: bs[n].head_local.copy() for n in self.bones}
        self.tl: dict[str, Vector] = {n: bs[n].tail_local.copy() for n in self.bones}
        self.rests: dict[str, Quaternion] = {n: bs[n].matrix_local.to_quaternion() for n in self.bones}
        self._notes: _Notes = _Notes()
        self.flow: Value = 1.0
        self._plain: bool = False
        self._need: Vector | None = None
        self._far: Vector = Vector()
        self._bound: float = 0.0
        self._wt: float = 1e9
        self._poised: bool = False
        self._staged: list[tuple[float, float]] = []
        self.idler: life_.Life = life_.life(0)
        self.vary: life_.Vary = life_.Vary(0)
        self.loose: float = 1.0
        self.ch: dict[str, list[Layer[Value]]] = {}
        self.last: dict[str, Layer[Value]] = {}
        self.arms: dict[str, list[_Arm]] = {"L": [], "R": []}
        self.fing: dict[str, list[Layer[Hands | Callable[[float], Fingers]]]] = {"L": [], "R": []}
        self.looks: list[_Look] = []
        self.gaze: tuple[float, float] = (0.0, 0.0)  # what the eyes do beyond the head: down, to her left, degrees
        self.plants: dict[str, list[Plant]] = {"L": [], "R": []}
        self.hits: list[int] = []
        self.ground: Callable[[float, float], float] = ground if callable(ground) else (lambda _x, _y: ground)
        self.breath: tuple[float, float] = (1.0, 90.0)
        self.life: Value = 1.0
        # What a shot may replace by an answer of its own. lean: shift of the hips for a hand that falls short, going:
        # 0 standing .. 1 on her way, foot: where a foot is, breathing: 0 empty .. 1 full
        self.lean: Callable[[float], Vector] = self._lean
        self.going: Callable[[float], float] = self._going
        self.foot: Callable[[str, float], Footing] = self._foot
        self.breathing: Callable[[float], float] = self._breath
        # and what it may lay over the engine's answers. bent: (channel, frame, value) -> value, glance: (frame, gaze)
        # ->
        # gaze
        self.bent: Callable[[str, float, float], float] | None = None
        self.glance: Callable[[float, tuple[float, float]], tuple[float, float]] | None = None
        self.limb: dict[str, Limb] = {}
        for sd in "LR":
            m = 1 if sd == "L" else -1
            for kind, names, pole in (
                ("arm", ("upperarm", "forearm", "hand"), Vector((0.15 * m, 1, 0))),
                ("leg", ("thigh", "shin", "foot"), Vector((0, -1, 0))),
            ):
                a, b, c = (self.h[f"{n}.{sd}"] for n in names)
                ax = (c - a).normalized()
                e = (pole - ax * pole.dot(ax)).normalized()
                self.limb[kind + sd] = Limb(
                    a=(b - a).length,
                    b=(c - b).length,
                    u0=(b - a).normalized(),
                    f0=(c - b).normalized(),
                    n0=cross(e, ax),
                )
        self.armlen: float = self.limb["armL"].a + self.limb["armL"].b
        self.leglen: float = self.limb["legL"].a + self.limb["legL"].b
        self.has_fingers: list[str] = [f for f in FINGERS if f"{f}1.L" in bs]
        self.rest_curl: Fingers = hand_space.REST_CURL
        self.eyes: list[str] = [n for n in ("eye.L", "eye.R") if n in bs]
        self.hand0: dict[str, tuple[Vector, Vector]] = {}  # hand at rest: direction of the fingers, normal of the palm
        for sd in "LR":
            m = 1 if sd == "L" else -1
            f = Vector(hand_space.FDIR)
            f.x *= m
            f.normalize()
            p = Vector(hand_space.PALM)
            p.x *= m
            self.hand0[sd] = (f, (p - f * p.dot(f)).normalized())
        self.place((0, 0), 0.0)
        if "grabs" in rig:
            del rig["grabs"]

    def forget(self) -> None:
        """To be called after a change that the engine cannot see, in a function that it has been given."""
        self._notes.clear()

    # ------------------------------------------------------------ channels
    def ly(
        self,
        ch: str,
        v: Value,
        t0: float = -1e9,
        t1: float = -1e9,
        e: Ease = "io",
        o0: float | None = None,
        o1: float | None = None,
        eo: Ease = "io",
        add: bool = False,
        lag: float = 0.0,
        k: Bell | None = None,
    ) -> Layer[Value]:
        ls: Layer[Value] = Layer(v, t0, t1, e, o0, o1, eo, add, lag, k)
        q = self.ch.setdefault(ch, [])
        q.append(ls)
        q.sort(key=lambda x: (x.add, x.t0))
        self.forget()
        return ls

    def val(self, ch: str, t: float) -> float:
        """Moves blend in the order in which they start; additive motion (gait, breath) rides on top."""
        v = 0.0
        for item in self.ch.get(ch, ()):
            if w := item.w(t):
                x = now(item.v, t)
                v = v + x * w if item.add else v + (x - v) * w
        return v if self.bent is None else self.bent(ch, t, v)

    def pose(
        self,
        start: float,
        end: float,
        e: Ease = "io",
        until: float | None = None,
        out: float | None = None,
        eo: Ease = "io",
        lag: float = 1.0,
        over: float = 1.0,
        *,
        side: float | None = None,
        fwd: float | None = None,
        up: float | None = None,
        hips: Twist | None = None,
        spine: Twist | None = None,
        chest: Twist | None = None,
        neck: Twist | None = None,
        head: Twist | None = None,
        torso: Twist | None = None,
        face: Twist | None = None,
    ) -> float:
        """Blend the body to a pose over [start,end]. hips/spine/chest/neck/head=(pitch,roll,yaw); torso= spine+chest,
        face= neck+head together;
        side, fwd, up = hip shift in metres. until/out: hold until that frame, then fade back over `out` frames. None
        inside a tuple leaves that angle alone.
        The hips leave first, spine, chest, neck and head follow and arrive one after the other, each swings a little
        past its place (over=0: not at all) and settles. e='plain': the bell curve alone, without all that."""
        o0, o1 = (None, None) if until is None else (until, until + (out or 18))
        self.last = {}
        ds = end - start
        fl = _flow(e, ds)
        st = _stretch(ds)

        def lay(c: str, b: str, v: float, lim: float) -> None:
            if fl is None:
                self.last[c] = self.ly(
                    ch=c,
                    v=v,
                    t0=start,
                    t1=end,
                    e="io" if e == "plain" else e,
                    o0=o0,
                    o1=o1,
                    eo=eo,
                    lag=LAG[b] * lag if b != "hips" else 0.0,
                )
                return
            d = abs(v - self.val(c, start))
            g, o = CHAIN[b]
            # a long way does not mean a big overshoot
            self.last[c] = self.ly(
                ch=c,
                v=v,
                t0=start,
                t1=end,
                e=e,
                o0=o0,
                o1=o1,
                eo=eo,
                lag=g * st * lag if not (b == "hips" and lim < 0.1) else 0.0,
                k=Bell(
                    a=fl[0],
                    b=fl[1],
                    over=min(o * fl[2] * over, lim / max(d, 1e-6)),
                    tau=3.6 + 1.5 * st,
                    on=min(0.10, 1.3 / max(d, 1e-6)) * over if lim > 0.1 else 0.0,
                ),
            )

        def put(parts: Sequence[tuple[str, float]], v: Twist | None) -> None:
            for b, f in parts if v is not None else ():
                for a, x in zip(ROT, v or (), strict=True):
                    if x is not None:
                        lay(f"{b}.{a}", b, x * f, 1.6)

        for n, shift in (("side", side), ("fwd", fwd), ("up", up)):
            if shift is not None:
                lay("hips." + n, "hips", shift, 0.004)
        for b, turn in (("hips", hips), ("spine", spine), ("chest", chest), ("neck", neck), ("head", head)):
            put([(b, 1.0)], turn)
        put(TORSO, torso)
        put(FACE, face)
        return end

    def add(
        self,
        ch: str,
        fn: Callable[[float], float],
        start: float = -1e9,
        end: float | None = None,
        fade: float = 8.0,
        lag: float = 0.0,
    ) -> None:
        """Additive function of time on a channel, faded in and out."""
        _ = self.ly(ch, fn, start, start + fade, "soft", None if end is None else end - fade, end, "soft", True, lag)

    # ------------------------------------------------------------ root and feet
    def place(self, xy: Vec, yaw: float = 0.0, frame: float = -1e9, stance: float = 0.0) -> None:
        """Stand here from `frame` on (default: always)."""
        z = self.ground(xy[0], xy[1])
        for c, v in (("x", xy[0]), ("y", xy[1]), ("z", z), ("yaw", yaw)):
            _ = self.ly("root." + c, v, frame, frame, "lin")
        for sd in "LR":
            pos, fy = self.stand(sd, Vector((xy[0], xy[1], z)), yaw, stance)
            _ = self._plant(sd, frame, pos, fy, frame, reset=True)

    def root(self, t: float) -> tuple[Vector, float]:
        return Vector((self.val("root.x", t), self.val("root.y", t), self.val("root.z", t))), self.val("root.yaw", t)

    def stand(
        self, sd: str, p: Vector, yaw: float, wide: float = 0.0, fwd: float = 0.0, toe: float = 5.0
    ) -> tuple[Vector, float]:
        """where a foot goes when she stands at p, and its yaw"""
        m = 1 if sd == "L" else -1
        q = rot(0, 0, yaw)
        g = p + q @ Vector((m * (0.048 + wide), -fwd, 0))
        g.z = self.ground(g.x, g.y)
        return g, yaw + m * toe

    def _plant(
        self,
        sd: str,
        t: float,
        pos: Vector,
        yaw: float,
        lift: float,
        h: float = 0.05,
        reset: bool = False,
        pitch: float = 0.0,
        carry: bool = False,
        land: float | None = None,
        flat: float = 3.2,
    ) -> Plant:
        ps = self.plants[sd]
        self.forget()
        if reset:
            ps[:] = [p for p in ps if p.t < t - 1e-6]
        while ps and ps[-1].t >= lift - 1e-6 and not reset:
            _ = ps.pop()  # a later plan replaces the old one
        far = (ps[-1].pos - pos).length if ps and not reset and not carry else 0.0
        if ps and not reset:
            ps[-1].lift = lift
        plant = Plant(
            t=t,
            pos=pos.copy(),
            yaw=yaw,
            lift=None,
            h=h,
            pitch=pitch,
            carry=carry,
            land=land if land is not None else -9.0 * clamp(far / 0.6) if not pitch else pitch,
            flat=flat,
        )
        ps.append(plant)
        return plant

    def step(
        self,
        sd: str,
        lift: float,
        land: float,
        pos: Vector,
        yaw: float,
        h: float = 0.05,
        pitch: float = 0.0,
        touch: float | None = None,
        flat: float = 3.2,
    ) -> None:
        """One foot from where it stands to pos, off the floor at frame lift, down at frame land. pitch: stays standing
        with the heel raised; touch: heel raise at the moment it touches (+ toes first, for a step back), flat: frames
        until the whole sole is down."""
        _ = self._plant(sd, land, pos, yaw, lift, h, pitch=pitch, land=touch, flat=flat)

    def _bend(self, q: float, k: float = 1.0) -> float:
        """How far the boot bends at the ball (degrees) when the heel is up by q: the front of the sole stays flat on
        the floor up to about 30 degrees, from there on the tip carries her. k: 1 on the floor .. 0 in the air. A model
        without toe bones has stiff boots."""
        return (
            max(0.0, k * (q - 4.0 * math.log1p(math.exp((q - 33.0) / 4.0)))) if self.toes and q > 0 and k > 0 else 0.0
        )

    def _curves(self, g: Tempo) -> tuple[Callable[[float], float], Callable[[float], float]]:
        """roll of the foot on the floor and pitch in the air, for boots that bend or for stiff ones"""
        return (g.roll, g.tilt) if self.toes else (g.roll0, g.tilt0)

    def ankle(self, pos: Vector, yaw: float, pitch: float, k: float = 1.0) -> Vector:
        """Ankle position for a foot standing at pos, heel raised by pitch (toe raised when negative), bent at the ball
        as _bend says."""
        pv = Boot.BALL if pitch >= 0 else Boot.HEEL
        a = pv + rot(pitch) @ (Boot.ANKLE - pv)
        if b := self._bend(pitch, k):
            d = Boot.JOINT - pv
            a = a + rot(pitch - b) @ d - rot(pitch) @ d
        return pos + rot(0, 0, yaw) @ a

    def _foot(self, sd: str, t: float) -> Footing:
        """-> ground position, yaw, minimal pitch, swinging? (and self.held)"""
        ps = self.plants[sd]
        i = 0
        self.held[sd] = 1.0
        for k, p in enumerate(ps):
            if p.t <= t:
                i = k
        a = ps[i]
        if a.carry:
            r, y = self.root(t)
            return r + rot(0, 0, y) @ a.pos, y + a.yaw, a.pitch, True
        nx = ps[i + 1] if i + 1 < len(ps) else None
        gq = a.gait
        gn = nx.gait if nx else None
        if gn is not None or gq:
            gs = (nx.tempo if nx else None) or a.tempo or gait.MARCH
            roll, tilt = self._curves(gs)
            st = gq or gn or 1.0
            lift = a.lift if a.lift is not None else 1e9  # the way of walking of the step it is in
            if t <= lift or nx is None:  # heel, sole, ball: the foot rolls while the body travels over it
                q = min(0.0, self._curves(a.tempo or gs)[0](clamp((t - a.t) / st, 0, 0.2))) if gq else 0.0
                if lift < 1e8 and gn:
                    q += max(0.0, roll(clamp(gs.stance - (lift - t) / gn, 0.2, gs.stance)))
                return a.pos, a.yaw, q, False
            if gn:
                u = clamp((t - lift) / (nx.t - lift))
                pos = a.pos.lerp(nx.pos, gs.way(u))
                far = clamp((a.pos - nx.pos).length / 1.0, 0.35, 1.1)
                m = 1 if sd == "L" else -1
                pos = pos + rot(0, 0, lerp(a.yaw, nx.yaw, u)) @ Vector((m * gs.bow(u) * far, 0, 0))
                pos.z += gs.lift(u) * far**0.5 * nx.h
                q0 = self._heel_off(sd, i, lift, a, roll(gs.stance))
                self.held[sd] = 1 - ease((t - lift) / 3.0, "soft")
                q = tilt(u) + (q0 - tilt(0)) * (1 - ease(u / 0.5, "soft"))
                fy = lerp(a.yaw, nx.yaw, ease(u, "soft"))
                # in the air the boot turns about a point that wanders from its tip to its heel: no kink where the sole
                # passes the level
                d = (Boot.BALL - Boot.HEEL) * (ease((q + 10.0) / 40.0, "soft") - (1.0 if q >= 0 else 0.0))
                return pos + rot(0, 0, fy) @ (d - rot(q) @ d), fy, q, True
        if a.lift is None or t <= a.lift or nx is None:
            pitch = a.pitch + (a.land - a.pitch) * (1 - ease((t - a.t) / a.flat, "out2"))
            return a.pos, a.yaw, pitch, False
        u = (t - a.lift) / (nx.t - a.lift)
        q0 = self._heel_off(sd, i, a.lift, a, a.pitch)
        qe = nx.land
        # coming down toes first they give before they take the weight
        self.held[sd] = max(
            1 - ease((t - a.lift) / 3.0, "soft"), ease((t - nx.t + 3.0) / 3.0, "soft") if qe > 0 else 0.0
        )
        e = ease(u, "soft") * 0.6 + ease(u, "sine") * 0.4
        pos = a.pos.lerp(nx.pos, e)
        pos.z += nx.h * (math.sin(math.pi * u**0.8) ** 1.2)
        q = q0 * (1 - ease(u / 0.62, "soft")) + qe * ease((u - 0.45) / 0.5, "soft")
        return pos, lerp(a.yaw, nx.yaw, ease(u, "soft")), q, True

    def _heel_off(self, sd: str, i: int, t: float, a: Plant, q0: float) -> float:
        """Pitch with which foot i of this side leaves the floor at frame t."""
        if (sd, i) not in self._notes.pitch:
            self._notes.pitch[sd, i] = self._need_pitch(sd, t, a.pos, a.yaw, q0)
        return self._notes.pitch[sd, i]

    def _hipjoint(self, sd: str, t: float) -> Vector:
        p, y = self.root(t)
        q, o = self._hips(t)
        h = self.h["hips"]
        j = h + o + q @ (self.h[f"thigh.{sd}"] - h)
        return p + rot(0, 0, y) @ j

    def _need_pitch(self, sd: str, t: float, pos: Vector, yaw: float, q0: float, hip: Vector | None = None) -> float:
        """Heel raise needed so that the leg reaches a foot that stays on the floor. Only for a foot under or behind the
        hip: one that stands in front is reached by coming down (solve), never by standing on its toes."""
        joint = hip if hip is not None else self._hipjoint(sd, t)
        ls = self.leglen * 0.994
        an = self.ankle(pos, yaw, q0)
        if (joint - an).length <= ls:
            return q0
        f = rot(0, 0, yaw) @ Vector((0, -1, 0))
        k = 1 - ease(((an - joint).dot(f) - 0.03) / 0.10, "soft")
        if k <= 0:
            return q0

        def short(m: float) -> float:
            return (joint - self.ankle(pos, yaw, m)).length

        lo, hi = max(q0, 0.0), 64.0
        if self.toes:
            # the heel of a boot that bends brings the ankle up, but also forward: it goes only as far as the hip really
            # comes nearer, the rest is done by the hips, which come down (solve)
            g = [lo + (78.0 - lo) * (i / 14.0) ** 1.5 for i in range(15)]
            d = [short(m) for m in g]
            i = min(range(15), key=lambda i: d[i])
            hi = g[i]
            for j in range(i + 1):
                if d[j] <= ls:
                    hi = g[j]
                    lo = g[max(j - 1, 0)]
                    break
            else:
                return q0 + (hi - q0) * k * clamp((d[0] - d[i]) / max(d[0] - ls, 1e-6)) ** 2
        for _ in range(12):
            m = 0.5 * (lo + hi)
            if short(m) > ls:
                lo = m
            else:
                hi = m
        return q0 + (hi - q0) * k

    def alive_at(self, t: float) -> float:
        """how much of the life of a standing person she has at frame t (life.py): `life` is a number or a function of
        the frame, e.g. a hand that waits for something in a close-up is calm"""
        return now(self.life, t)

    def _hips(self, t: float, extra: float = 0.0) -> Frame:
        """-> shift and turn of the hips"""
        k = self.alive_at(t) * (1 - 0.68 * self.going(t))
        d = self._drive(t)
        z = self.idler.at(t)
        o = Vector(
            (
                self.val("hips.side", t) + d.side + k * (0.022 * wob(t, 21, 118) + z.side),
                -self.val("hips.fwd", t) - d.fwd + k * (0.013 * wob(t, 23, 97) - z.fwd),
                self.val("hips.up", t) + d.up + k * min(0.0, z.up) + extra,
            )
        ) + self.lean(t)
        # the balance of a standing person: never quite still (life.py)
        return rot(
            p=self.val("hips.pitch", t) + d.hp + k * z.hp,
            r=self.val("hips.roll", t) + d.hr + k * (2.2 * wob(t, 21, 118) + z.hr),
            y=self.val("hips.yaw", t) + d.hy + k * (2.4 * wob(t, 26, 131) + z.hy),
        ), o

    # ------------------------------------------------------------ the answer of the body
    def _going(self, t: float) -> float:
        """0 standing .. 1 on her way: a walking body has its own rhythm, the answers and the idle life step back"""
        if (w := self._notes.going.get(t)) is None:
            a, b = self.root(t + 2)[0], self.root(t - 2)[0]
            w = self._notes.going[t] = ease(((a - b).length / 4 - 0.004) / 0.008, "soft")
        return w

    def _lean(self, t: float) -> Vector:
        """A hand that is bound to a point in the world takes the trunk along when it cannot reach it: contacts come
        before everything else. -> shift of the hips"""
        if (
            self._plain
            or self._need is not None
            or not any(q.layer.v.world and q.layer.w(t, 0.0) > 0.01 for arms in self.arms.values() for q in arms)
        ):
            return Vector()
        if (r := self._notes.lean.get(t)) is None:
            self._need = Vector()
            try:
                _ = self._solve(t)
            finally:
                n, self._need = self._need, None
            r = self._notes.lean[t] = Vector(
                (0.07 * math.tanh(n.x / 0.07), 0.07 * math.tanh(n.y / 0.07), 0.04 * math.tanh(min(n.z, 0.0) / 0.04))
            )
        return r

    def _track(self, sd: str, t: float) -> _Trail:
        """wrist and palm normal at time t as if the trunk stood still: what the arm itself does, however it was
        written"""
        k = (sd, round(t, 3))
        if (r := self._notes.trail.get(k)) is None:
            c = Figure(
                root=self.root(t),
                t=t,
                bones={"hips": (Quaternion(), self.h["hips"]), "chest": (Quaternion(), self.h["chest"])},
            )
            p0, self._plain = self._plain, True
            try:
                q = self.arm_at(sd, t, c)
            finally:
                self._plain = p0
            qs = Quaternion()
            p = self.h["chest"].copy()
            prev = "chest"
            for b, x in zip(ARM, q, strict=True):
                n = f"{b}.{sd}"
                p = p + qs @ (self.h[n] - self.h[prev])
                qs = qs @ x
                prev = n
            f, pn = self.hand0[sd]
            r = self._notes.trail[k] = _Trail(
                at=np.array(p), palm=np.array(qs @ pn), across=np.array(qs @ cross(pn, f)), bound=self._bound
            )
        return r

    def _drive(self, t: float) -> Answer:
        """what every channel of the body adds at time t because of the hands (matrix _DM)"""
        if (d := self._notes.answer.get(t)) is not None:
            return d
        g = now(self.flow, t) * (1 - self.going(t)) if not self._plain else 0.0
        for a, b in self._staged:
            # where the body has been staged by hand (sway) the answer steps back a little
            g *= 1 - 0.32 * ease((t - a + 8) / 8, "soft") * (1 - ease((t - b) / 16, "soft"))
        if g <= 1e-3:
            d = self._notes.answer[t] = Answer()
            return d
        n = len(_S)
        xs = np.empty((2, n + 1, 3))
        es = np.zeros((2, n + 1, 1))
        for i, sd in enumerate("LR"):
            for j in range(n + 1):
                q = self._track(sd, t + 13 - j)
                xs[i, j] = q.at
                es[i, j] = q.bound
        vs = xs[:, :-1] - xs[:, 1:]
        v = np.linalg.norm(vs, axis=2, keepdims=True)
        # vs[side,j]: speed j-12.5 frames ago. A hand that is bound to a point in the world (pen on paper) moves the
        # body
        # less
        vs = vs * np.minimum(1.0, 0.16 / np.maximum(v, 1e-9)) * (1 - 0.55 * es[:, :-1])
        y: F64 = np.einsum("csaj,sja->c", _DM, vs)
        y = _DL * np.tanh(y / _DL) * g
        busy = v[:, 5:21, 0].mean(1)
        d = self._notes.answer[t] = Answer(*map(float, y), busy=(float(busy[0]), float(busy[1])))
        if d.up > 0:
            d.up = 0.004 * math.tanh(d.up / 0.004)  # legs are as long as they are
        return d

    def _breath(self, t: float) -> float:
        """0 empty .. 1 full: in a little faster than out, then a rest; no two breaths alike"""
        br, bp = self.breath
        x = t / bp
        p = x - math.floor(x)
        return (
            br
            * (1 + 0.22 * wob(t, 71, 170))
            * (ease(p / 0.40, "sine") if p < 0.40 else 1 - ease((p - 0.44) / 0.46, "sine"))
        )

    # ------------------------------------------------------------ limbs
    def _limb(self, k: str, a_all: Vector, w: Vector, pole: Vector) -> tuple[Quaternion, Quaternion, Vector]:
        """Two bones from a_all to w with a soft limit. -> delta rotations, end point reached"""
        limb = self.limb[k]
        a, b = limb.a, limb.b
        ls = a + b
        v = w - a_all
        d = max(v.length, 1e-6)
        ax = v / d
        ds = ls * (0.965 if k[:3] == "arm" else 0.9915)
        lm = ls * (0.9988 if k[:3] == "arm" else 0.9994)
        if d > ds:
            d = ds + (lm - ds) * (1 - math.exp(-(d - ds) / (lm - ds)))
        d = max(d, abs(a - b) + 0.02)
        e = pole - ax * pole.dot(ax)
        e = e.normalized() if e.length > 1e-4 else ax.orthogonal().normalized()
        c = clamp((a * a + d * d - b * b) / (2 * a * d), -1, 1)
        es = a_all + ax * (a * c) + e * (a * math.sqrt(max(0, 1 - c * c)))
        w2 = a_all + ax * d
        n = cross(e, ax)
        return between(limb.u0, limb.n0, es - a_all, n), between(limb.f0, limb.n0, w2 - es, n), w2

    def shoulder(self, sd: str, c: Figure) -> Vector:
        """where the shoulder joint is before the shoulder itself does anything"""
        q, p = c["chest"]
        return p + q @ (self.h[f"upperarm.{sd}"] - self.h["chest"])

    def arm_ik(
        self,
        sd: str,
        c: Figure,
        w: Vector,
        pole: Vector,
        qh: Quaternion | None = None,
        shrug: float = 0.0,
        rel: bool = False,
        local: Quaternion | None = None,
    ) -> Joints:
        """Joint rotations (clavicle, upper arm, forearm, hand), each relative to its parent, for a wrist at w (armature
        space; rel: measured from the shoulder joint)."""
        qc, pc = c["chest"]
        m = 1 if sd == "L" else -1
        d = qc.inverted() @ (w if rel else w - self.shoulder(sd, c))
        el = deg(math.asin(clamp(d.z / max(d.length, 1e-6), -1, 1)))
        r = clamp(d.length / self.armlen, 0, 1.1)
        gu, gf = c.girdle[0 if sd == "L" else 1]
        up = 21 * ease((el + 25) / 115, "soft") * ease((r - 0.45) / 0.5, "soft") + shrug + c.shrug + gu
        fw = 11 * clamp(-d.y / self.armlen, -0.5, 1) * ease((r - 0.4) / 0.5, "soft") + gf
        far = ease((r - 0.84) / 0.22, "soft")
        fw += 15 * far * clamp(-d.y / max(d.length, 1e-6), 0, 1)
        up += 8 * far * clamp(d.z / max(d.length, 1e-6) + 0.15, 0, 1)  # who reaches far reaches with the shoulder
        qs = qc @ rot(0, -m * up, -m * fw)
        ps = pc + qc @ (self.h[f"shoulder.{sd}"] - self.h["chest"])
        s = ps + qs @ (self.h[f"upperarm.{sd}"] - self.h[f"shoulder.{sd}"])
        if not rel:
            v = w - s
            e = v.length - 0.965 * self.armlen
            # what is missing to a point in the world
            self._far = v * ((e + math.sqrt(e * e + 1.2e-4)) / 2 / max(v.length, 1e-6))
        qu, qf, _w2 = self._limb("arm" + sd, s, s + w if rel else w, pole)
        f0 = self.limb["arm" + sd].f0
        if local is not None:
            qh = qf @ local
        if qh is None:
            qh = qf.copy()
        else:  # the forearm takes a share of the twist, the rest hides in the cuff
            q = qf.inverted() @ qh
            tw = 2 * math.atan2(Vector((q.x, q.y, q.z)).dot(f0), q.w)
            tw = (tw + math.pi) % (2 * math.pi) - math.pi
            qf = qf @ Quaternion(f0, 0.42 * tw)
        return [qc.inverted() @ qs, qs.inverted() @ qu, qu.inverted() @ qf, qf.inverted() @ qh]

    def hand_q(self, sd: str, fingers: Vector, palm: Vector) -> Quaternion:
        """Orientation of the hand from the direction of the fingers and of the palm (armature space vectors)."""
        f, p = self.hand0[sd]
        return between(f, p, fingers, palm)

    def target(
        self,
        at: Spot,
        elbow: Spot = (0.55, -0.6, -0.6),
        fingers: Spot | None = None,
        palm: Spot | None = None,
        space: str = "chest",
        shrug: float = 0.0,
        tip: str | None = None,
    ) -> ArmPose:
        """Arm pose from a wrist target -> function(t,side,figure). at=(out,forward,up) from the shoulder in arm lengths
        (|at|<=1), or a function of t.
        space: 'chest' moves with the torso, 'body' stays upright with the root, 'world' = metres in the world (at =
        point, vectors are world vectors).
        fingers / palm: directions of the fingers and of the palm normal. tip: finger name whose tip (instead of the
        wrist) goes to the target."""

        def fn(t: float, sd: str, c: Figure) -> Joints:
            p = at(t) if callable(at) else at
            f = fingers(t) if callable(fingers) else fingers
            n = palm(t) if callable(palm) else palm
            el = elbow(t) if callable(elbow) else elbow
            qc = c["chest"][0]
            if space == "world":
                r, y = c.root
                q = rot(0, 0, y).inverted()
                w = q @ (Vector(xyz(p)) - r)
                fs = q @ Vector(xyz(f)) if f is not None else None
                ns = q @ Vector(xyz(n)) if n is not None else None
                e = qc @ side_vec(sd, el)
            else:
                q = qc if space == "chest" else Quaternion()
                w = q @ side_vec(sd, p) * self.armlen
                fs = q @ side_vec(sd, f) if f is not None else None
                ns = q @ side_vec(sd, n) if n is not None else None
                e = q @ side_vec(sd, el)
            qh = self.hand_q(sd, fs, ns) if fs is not None and ns is not None else None
            if tip and qh is not None:
                w = w - qh @ self.tip_offset(sd, tip, t)
            return self.arm_ik(sd, c, w, e, qh, shrug, space != "world")

        return ArmPose(fn, world=space == "world")

    FLEX0: Final[float] = 18.5  # the hand of the design sheet is bent this far back against the forearm

    def wristed(
        self,
        at: Spot,
        elbow: Spot = (0.45, -0.45, -0.80),
        roll: Value = 0.0,
        flex: Value = 0.0,
        dev: Value = 0.0,
        space: str = "body",
        shrug: float = 0.0,
        tip: str | Vec | None = None,
    ) -> ArmPose:
        """Arm pose from a wrist target where the hand is placed the way a wrist works, so it can never fold: roll =
        turn of the forearm (0 thumb up when the arm points forward with the elbow down, + palm down, - palm up),
        flex + towards the palm, dev + towards the thumb; 0,0 = the hand continues the forearm. at=(out,forward,up) from
        the shoulder in arm lengths; every argument may be a function of t. space: 'body' upright with the root, 'chest'
        moves with the torso, 'world' = metres.
        tip: offset from the wrist (rest frame, see hold_prop) or finger name: this point goes to the target instead of
        the wrist."""

        def fn(t: float, sd: str, c: Figure) -> Joints:
            p = at(t) if callable(at) else at
            el = elbow(t) if callable(elbow) else elbow
            qc = c["chest"][0]
            if space == "world":
                r, y = c.root
                w = rot(0, 0, y).inverted() @ (Vector(xyz(p)) - r)
                e = qc @ side_vec(sd, el)
            else:
                q = qc if space == "chest" else Quaternion()
                w = q @ side_vec(sd, p) * self.armlen
                e = q @ side_vec(sd, el)
            loc = self.wrist(sd, now(roll, t), now(flex, t), now(dev, t))
            if tip is None:
                return self.arm_ik(sd, c, w, e, None, shrug, space != "world", local=loc)
            o = self.tip_offset(sd, tip, t) if isinstance(tip, str) else Vector(xyz(tip))
            v = w
            for _ in range(7):  # the hand turns with the forearm, the forearm depends on where the wrist is
                q = self.arm_ik(sd, c, v, e, None, shrug, space != "world", local=loc)
                qh = qc @ q[0] @ q[1] @ q[2] @ q[3]
                v = v + ((w - qh @ o) - v)
            return self.arm_ik(sd, c, v, e, None, shrug, space != "world", local=loc)

        return ArmPose(fn, world=space == "world")

    def wrist(self, sd: str, roll: float, flex: float, dev: float) -> Quaternion:
        """How the hand stands to the forearm: the three angles of `wristed`."""
        m = 1 if sd == "L" else -1
        f, pn = self.hand0[sd]
        a = cross(f, pn).normalized()
        th = (cross(pn, f) * m).normalized()
        return (
            Quaternion(self.limb["arm" + sd].f0, rad(m * roll))
            @ Quaternion(a, rad(flex + self.FLEX0))
            @ Quaternion(cross(f, th).normalized(), rad(dev))
        )

    def hang(
        self,
        swing: Value = 0.0,
        out: Value = 0.0,
        bend: Value = 0.0,
        twist: Value = 0.0,
        wrist: Value = 0.0,
        drop: Value = 0.0,
        girdle: Value = 0.0,
    ) -> ArmPose:
        """Hanging arm from joint angles (numbers or functions of t): swing + forward, out + away from the body, bend
        elbow, wrist + bends inward, drop of the shoulder, girdle + shoulder forward."""

        def fn(t: float, sd: str, c: Figure) -> Joints:
            m = 1 if sd == "L" else -1
            b = now(bend, t)
            gu, gf = c.girdle[0 if sd == "L" else 1]
            return [
                rot(0, m * (now(drop, t) - c.shrug - gu), -m * (gf + now(girdle, t))),
                rot(-now(swing, t), m * -now(out, t), -m * now(twist, t)),
                rot(-b, m * 0.10 * b, -m * 0.10 * b),
                rot(0.35 * now(wrist, t), m * now(wrist, t), 0),
            ]

        return ArmPose(fn)

    def arm(
        self,
        sd: str,
        fn: Reaching,
        start: float = -1e9,
        end: float = -1e9,
        e: Ease = "io",
        until: float | None = None,
        out: float | None = None,
        eo: Ease = "io",
        lock: bool = False,
        lag: float = 1.0,
    ) -> float:
        """Blend an arm pose in over [start,end]. lock: all joints arrive exactly at `end` (hits, contacts); otherwise
        shoulder, elbow, wrist and hand leave and arrive one after the other and the hand swings a little past.
        Poses in world space (contacts) are never swung past nor moved by the answers of the body."""
        d = end - start
        fl = _flow(e, d) if not lock else None
        pose = fn if isinstance(fn, ArmPose) else ArmPose(fn)
        self.forget()
        for q in sd:
            # both arms together: the left one comes a little later, she is no jumping jack
            late = 1.6 * _stretch(d) if fl and len(sd) == 2 and q == "L" and not pose.world else 0.0
            layer = Layer(
                v=pose,
                t0=start + late,
                t1=end + late,
                e="io" if e == "plain" else e,
                o0=until,
                o1=None if until is None else until + (out or 18),
                eo=eo,
                k=Bell(fl[0], fl[1], 0.0 if pose.world else fl[2], 3.4 + 1.6 * _stretch(d)) if fl else None,
            )
            self.arms[q].append(_Arm(layer, lock, lag))
            self.arms[q].sort(key=lambda x: x.layer.t0)
        return end

    def hand(
        self,
        sd: str,
        name: str | Hands | Callable[[float], Fingers],
        start: float = -1e9,
        end: float = -1e9,
        e: Ease = "io",
        until: float | None = None,
        out: float | None = None,
        free: float | None = None,
    ) -> float:
        """Finger pose: a name from HANDS or a dict like its entries. The hand opens from the index finger to the little
        finger and closes the other way round, every finger from its root to its tip.
        free 0..1: how much the fingers may play and trail by themselves in this pose (default GRIP: a grip holds still,
        an open hand is alive)."""
        v = HANDS[name] if isinstance(name, str) else name
        fr = free if free is not None else _freedom(name)
        self.forget()
        for q in sd:
            self.fing[q].append(Layer(v, start, end, e, until, None if until is None else until + (out or 14), fr=fr))
            self.fing[q].sort(key=lambda x: x.t0)
        return end

    def arm_at(self, sd: str, t: float, c: Figure) -> Joints:
        """the joints of one arm at frame t, everything that has been laid on it blended together"""
        out = [Quaternion() for _ in range(4)]
        ex = 0.0  # how much of the arm is bound to a point in the world
        own = 0.0  # how much of it looks after its hand itself
        for item, lock, lg in self.arms[sd]:
            ws: list[float] = []
            st = _stretch(item.t1 - item.t0) if item.k else 1.0
            for j, a in enumerate(ARM_LAG):
                if item.k:
                    ws.append(item.w(t, ARMS[j][0] * st * lg, ARMS[j][1] * item.k.over))
                    continue
                a = a * lg
                if lock:
                    d = max(item.t1 - item.t0, 1e-6)
                    q = clamp((t - item.t0 - max(a, 0) * min(1, d / 12)) / max(d - max(a, 0) * min(1, d / 12), 1e-6))
                    w = ease(q, item.e)
                    if item.o0 is not None and item.o1 is not None and t - a > item.o0:
                        w *= 0.0 if t - a >= item.o1 else 1 - ease((t - a - item.o0) / (item.o1 - item.o0), item.eo)
                else:
                    w = item.w(t, a)
                ws.append(w)
            if max(ws) <= 0:
                continue
            v = item.v(t, sd, c)
            out = [_slerp(o, x, w) if w != 1 else x for o, x, w in zip(out, v, ws, strict=True)]
            w = clamp(ws[1])
            ex += ((1.0 if item.v.world else 0.0) - ex) * w
            own += ((1.0 if item.v.own else 0.0) - own) * w
        self._bound = ex
        if self._need is not None and not self._plain:
            self._need += self._far * ex
            # not in the trial of _track: its reach does not count, or the hips jump for one frame when a foot leaves
            # the floor
            self._far = Vector()
        if self._plain or ex > 0.999:
            return out
        return self._alive(sd, t, c, out, 1 - ex, 1 - own)

    def _alive(self, sd: str, t: float, c: Figure, q: Joints, k: float, h: float) -> Joints:
        """The arm between the strokes: it is the counterweight of the other one, breathes, floats, and the hand hangs
        behind the wrist like a brush."""
        i = 0 if sd == "L" else 1
        m = 1 if i == 0 else -1
        d = self._drive(t)
        lf = self.alive_at(t) * k * (1 - 0.7 * self.going(t))
        calm = math.exp(-((d.busy[i] / 0.010) ** 1.5))
        qc, _pc = c["chest"]
        seed = 11 if i == 0 else 37
        o = (
            Vector((d.lx, d.ly, d.lz) if i == 0 else (d.rx, d.ry, d.rz)) * calm * k
            + Vector((0.008 * wob(t, seed, 83), 0.009 * wob(t, seed + 1, 71), 0.010 * wob(t, seed + 2, 64))) * lf
        )
        z = self.idler.at(t).arm(sd)
        qs = qc @ q[0]
        s = Vector()
        es = s + (qs @ q[1]) @ (self.h[f"forearm.{sd}"] - self.h[f"upperarm.{sd}"])
        ws = es + (qs @ q[1] @ q[2]) @ (self.h[f"hand.{sd}"] - self.h[f"forearm.{sd}"])
        r = ws.length
        if o.length > 1e-6 and r > 0.05:
            ax = cross(ws, o)
            n = ax.length
            dq = Quaternion(qs.inverted() @ (ax / max(n, 1e-9)), min(n / (r * r), 0.35))
            q = [q[0], dq @ q[1], q[2], q[3]]
        fs, p = self.hand0[sd]
        # what an arm does that somebody holds or lets hang (life.py): it swings about the shoulder, the elbow gives and
        # takes, turns a little round the arm, the hand nods
        if lf > 1e-3 and r > 0.05:
            ls = self.limb["arm" + sd]
            qu = qs @ q[1]
            u = ws / r
            e = cross(u, qu @ ls.n0)
            bend = deg(math.acos(clamp((qu @ ls.u0).dot(qu @ q[2] @ ls.f0), -1, 1)))
            lo = 3.0 - bend if bend > 3.0 else 0.0
            el = lf * 1.25 * z.el - lo
            el = lo + 0.5 * (el + math.sqrt(el * el + 2.0))
            if e.length > 0.2:
                e.normalize()
                b = cross(u, e) * m
                v = (
                    cross(u, e) * rad(lf * z.a1 + 0.47 * el)
                    + cross(u, b) * rad(lf * z.a2)
                    + u * m * rad(5.0 * math.tanh(lf * z.sw / (0.35 + 0.65 * math.sin(rad(bend))) / 5.0))
                )
                n = v.length
                if n > 1e-6:
                    q = [q[0], Quaternion(qs.inverted() @ (v / n), n) @ q[1], q[2], q[3]]
                q = [q[0], q[1], Quaternion(ls.n0, rad(el)) @ q[2], q[3]]
            th = (cross(p, fs) * m).normalized()
            q = [
                q[0],
                q[1],
                q[2],
                q[3]
                @ Quaternion(cross(fs, p).normalized(), rad(lf * (0.55 + 0.45 * h) * 1.3 * z.fx))
                @ Quaternion(cross(fs, th).normalized(), rad(-lf * (0.55 + 0.45 * h) * z.dv)),
            ]
        if h * k > 0.01:  # speed of the wrist some moments ago, along the palm and across it
            g = now(self.flow, t) * (1 - self.going(t))
            f = side = 0.0
            for j, w in enumerate(_HK):
                a0, a1 = self._track(sd, t - j), self._track(sd, t - j - 1)
                way = a0.at - a1.at
                f += w * float(way @ a0.palm)
                side += w * float(way @ a0.across)
            fx = -15 * math.tanh(150 * f / 15) * g * h * k
            dv = -9 * math.tanh(80 * side / 9) * g * h * k
            q = [q[0], q[1], q[2], q[3] @ Quaternion(cross(fs, p).normalized(), rad(fx)) @ Quaternion(p, rad(dv))]
        return q

    def _curl(self, sd: str, t: float) -> F64:
        """the angles of all fingers of a hand, as in HANDS, measured from the rest pose"""
        ks = (sd, self._plain, round(t, 3))
        if (known := self._notes.curl.get(ks)) is not None:
            return known.copy()
        curl = np.zeros((5, 4))
        rs = np.array([self.rest_curl[f] for f in FINGERS], float)
        free = 1.0
        for item in self.fing[sd]:
            if item.w(t, -3.0) <= 0 and item.w(t, 2.0) <= 0:
                continue
            pose = item.v(t) if callable(item.v) else item.v
            v = np.zeros((5, 4)) if pose is None else np.array([pose[f] for f in FINGERS], float) - rs
            ds = min(item.t1 - item.t0, 40.0)
            st = clamp(ds / 9.0, 0.0, 1.5) * (0.35 + 0.65 * item.fr)
            shut = float((v[1:, :2] - curl[1:, :2]).mean())
            z = clamp(0.5 + shut / 14.0)
            od = (1.4, 3 * z, 1 + z, 2 - z, 3 - 3 * z)  # opens from the index finger, closes from the little finger
            for i in range(5):
                for j in range(4):
                    a = 2.0 + st * (1.15 * od[i] - 1.6 + (0.75 * j if j < 3 else 0.0))
                    w = item.w(t, a)
                    if w > 0 and ds > 3 and t - a > item.t1 and item.fr and shut < 0 and item.o0 is None:
                        # an opening hand opens a little too far
                        w += 0.10 * (ring(t - a - item.t1, 3.6) - math.exp(-(t - a - item.t1) / 1.2))
                    if w:
                        curl[i, j] += (v[i, j] - curl[i, j]) * w
            free += (item.fr - free) * clamp(item.w(t, 1.0))
        if not self._plain and free > 0.01:
            k = free * self.alive_at(t) * (1 - 0.6 * self.going(t))
            g = now(self.flow, t) * free

            def speed(j: int) -> float:
                a, b = self._track(sd, t - j), self._track(sd, t - j - 1)
                return float((a.at - b.at) @ a.palm)

            d: F64 = _FK @ np.array([speed(j) for j in range(_FK.shape[1])])
            for i in range(5):
                x = k * (
                    4.6 * wob(t - 2.6 * i, 81 if sd == "L" else 91, 58)
                    + 0.55 * self.idler.at(t - 2.0 - 0.8 * i).arm(sd).fx
                ) * (0.5 if i == 0 else 1.0) - 13 * math.tanh(150 * float(d[i]) / 13) * g * (0.4 if i == 0 else 1.0)
                curl[i, 0] += 0.8 * x
                curl[i, 1] += 1.1 * x
                curl[i, 2] += 0.6 * x
        self._notes.curl[ks] = curl
        return curl.copy()

    def tip_offset(self, sd: str, finger: str, t: float) -> Vector:
        """Finger tip relative to the wrist in the rest frame of the hand, with the finger pose of frame t."""
        bs = skeleton(self.rig).bones
        if f"{finger}1.{sd}" not in bs:
            return self.hand0[sd][0] * 0.145
        c = self._curl(sd, t)[FINGERS.index(finger)]
        links = [bs[f"{finger}{k + 1}.{sd}"] for k in range(3)]
        q = Quaternion()
        h = links[0].head_local
        p = h - self.h[f"hand.{sd}"]
        for k, b in enumerate(links):
            if k:
                p = p + q @ (b.head_local - h)
                h = b.head_local
            r = b.matrix_local.to_quaternion()
            q = q @ (r @ self.joint(finger, k, c, sd) @ r.inverted())
        return p + q @ (links[2].tail_local - h)

    @staticmethod
    def joint(f: str, k: int, c: Row, sd: str) -> Quaternion:
        """Turn of joint k of a finger with the angles c: the bones have local X = flexion axis, Z = palm side
        (hands.py)."""
        m = 1 if sd == "L" else -1
        q = Quaternion((1, 0, 0), rad(c[k]))
        if k == 0:
            q = Quaternion((0, 0, 1), rad(m * c[3] * (1 if f in ("index", "thumb") else -1))) @ q
        return q

    # ------------------------------------------------------------ gaze
    def look(
        self,
        at: Spot | bpy.types.Object,
        start: float = -1e9,
        end: float = -1e9,
        e: Ease = "io",
        until: float | None = None,
        out: float | None = None,
        w: float = 1.0,
        eyes: bool = True,
    ) -> float:
        """Turn eyes, head (and a little of the chest) to a world point, an object or a function of t. The eyes arrive
        three frames before the head."""
        self.forget()
        layer: Layer[Track] = Layer(
            v=_track_of(at),
            t0=start,
            t1=end,
            e=e,
            o0=until,
            o1=None if until is None else until + (out or 18),
            k=Bell(1.9, 2.5, 0.035, 4.5) if _flow(e, end - start) else None,
        )
        self.looks.append(_Look(layer, w, eyes))
        return end

    # ------------------------------------------------------------ the whole body at time t
    def solve(self, t: float) -> tuple[dict[str, Quaternion], Figure]:
        """-> the turn of every bone against its parent, and the figure that results"""
        r = self._solve(t)
        if self.glance is not None:
            self.gaze = self.glance(t, self.gaze)
        return r

    def _solve(self, t: float) -> tuple[dict[str, Quaternion], Figure]:
        root, yaw = self.root(t)
        qi = rot(0, 0, yaw).inverted()
        rs: dict[str, Quaternion] = {}
        h = self.h
        extra = 0.0
        qh, o = Quaternion(), Vector()
        feet: dict[str, _Step] = {}
        for _ in range(3):  # hips come down when a leg cannot reach the floor any more
            qh, o = self._hips(t, extra)
            dz = 0.0
            for sd in "LR":
                pos, fy, q, sw = self.foot(sd, t)
                j = h["hips"] + o + qh @ (h[f"thigh.{sd}"] - h["hips"])
                jw = root + rot(0, 0, yaw) @ j
                q = q if sw else self._need_pitch(sd, t, pos, fy, q, jw)
                an = self.ankle(pos, fy, q, self.held[sd])
                feet[sd] = _Step(j, qi @ (an - root), fy - yaw, q, self._bend(q, self.held[sd]))
                dh = math.hypot(an.x - jw.x, an.y - jw.y)
                ls = self.leglen * 0.9985
                hi = an.z + math.sqrt(max(ls * ls - dh * dh, 0.01))
                dz = max(dz, jw.z - hi) if not sw else dz
            if dz < 1e-4:
                break
            extra -= dz
        go = self.going(t)
        life = self.alive_at(t) * (1 - 0.55 * go)
        b1 = self.breathing(t) * (1 - 0.6 * go)

        def wb(k: int, p: int) -> float:
            return life * wob(t, k, p)

        dr = self._drive(t)
        iz = self.idler.at(t)
        c = Figure(
            root=(root, yaw),
            t=t,
            shrug=3.3 * b1,
            girdle=(
                (dr.lu + life * iz.left.gu, dr.lf + life * iz.left.gf),
                (dr.ru + life * iz.right.gu, dr.rf + life * iz.right.gf),
            ),
            off=o,
        )
        ps = h["hips"] + o
        rs["hips"] = qh
        c.bones["hips"] = (qh, ps)
        qs = qh
        p = ps
        prev = "hips"
        # the weight wanders over the feet: the hips go, the ribs answer the other way
        for b, more in (
            (
                "spine",
                (
                    -0.65 * b1 + 0.42 * life * iz.cp + dr.sp,
                    -1.7 * wob(t - 4, 21, 118) * life + 0.42 * life * iz.cr + dr.sr,
                    1.2 * wb(3, 120) + 0.42 * life * iz.cy + dr.sy,
                ),
            ),
            (
                "chest",
                (
                    -2.1 * b1 + 0.58 * life * iz.cp + dr.cp,
                    -1.3 * wob(t - 7, 21, 118) * life + 0.58 * life * iz.cr + dr.cr,
                    1.1 * wb(6, 90) + 0.58 * life * iz.cy + dr.cy,
                ),
            ),
        ):
            r = rot(*(self.val(f"{b}.{a}", t) + more[i] for i, a in enumerate(ROT)))
            rs[b] = r
            p = p + qs @ (h[b] - h[prev])
            qs = qs @ r
            c.bones[b] = (qs, p)
            prev = b
        # head: joint channels blended with the look-at solution
        qc, pc = c["chest"]
        ang = [self.val(f"neck.{a}", t) + self.val(f"head.{a}", t) for a in ROT]
        ang[0] += 1.5 * b1 + 1.4 * wb(7, 75)
        ang[1] += 1.5 * wb(8, 100)
        ang[2] += 1.8 * wb(9, 85)
        eye = pc + qc @ (Vector((0, -0.05, 1.575)) - h["chest"])
        an2 = ang.copy()
        tilt = 0.0
        seen = 1.0

        def dirs(t: Vector, q: Quaternion) -> tuple[float, float]:
            d = q.inverted() @ (qi @ (t - root) - eye)
            return -deg(math.atan2(d.z, math.hypot(d.x, d.y))), deg(math.atan2(d.x, -d.y))

        for item, w, _ey in self.looks:
            k = item.w(t, 2.1) * w
            k2 = item.w(t, 4.3) * w  # the head turns, the neck follows it
            if k > 0 or k2 > 0:
                pi, ya = dirs(item.v(t - 1.5), qc)
                ya = 72 * math.tanh(ya * 0.92 / 72)
                pi = clamp((0.74 if pi > 0 else 0.84) * pi, -48, 34)
                far = ya - ang[2]
                z = 4 * clamp(k / max(w, 1e-6)) * (1 - clamp(k / max(w, 1e-6)))
                # a head never turns on a level: it dips a little and leans into the turn
                ang[0] = lerp(ang[0], pi + 0.3 * ang[0], k) + z * min(5.0, 0.11 * abs(far))
                tilt += z * clamp(0.05 * far, -3.5, 3.5)
                ang[2] = lerp(ang[2], ya + 0.3 * ang[2], k)
                an2[0] = lerp(an2[0], pi + 0.3 * an2[0], k2)
                an2[2] = lerp(an2[2], ya + 0.3 * an2[2], k2)
                seen *= 1 - clamp(k)
        hl = life * (0.72 + 0.28 * seen)
        iz2 = self.idler.at(t - 1.2)
        nr = rot(
            p=0.40 * an2[0] + 1.3 * b1 + dr.np * seen + 0.40 * hl * iz.np,
            r=0.40 * an2[1] + dr.nr + 0.40 * hl * iz.nr,
            y=0.40 * an2[2] + dr.ny * seen + 0.40 * hl * iz.ny,
        )
        hr = rot(
            p=0.60 * ang[0] - 1.3 * b1 + dr.dp * seen + 0.60 * hl * iz2.np,
            r=0.60 * ang[1] + tilt + dr.dr + 0.60 * hl * iz2.nr,
            y=0.60 * ang[2] + dr.dy * seen + 0.60 * hl * iz2.ny,
        )
        rs["neck"] = nr
        rs["head"] = hr
        p = pc + qc @ (h["neck"] - h["chest"])
        qn = qc @ nr
        c.bones["neck"] = (qn, p)
        p = p + qn @ (h["head"] - h["neck"])
        qd = qn @ hr
        c.bones["head"] = (qd, p)
        down = left = 0.0
        for item, w, ey in self.looks:
            ds = item.t1 - item.t0
            k = item.w(t, -1.0) if t >= item.t1 or not 5 < ds < 1e5 else ease((t + 1 - item.t0) / 5.0, "soft")
            k = clamp(k) * w * (1.0 if ey else 0.0)  # the eyes are there in five frames, the head comes after them
            if k > 0:
                pi, ya = dirs(item.v(t + 0.5), qd)
                down = lerp(down, clamp(pi, -20, 20), k)
                left = lerp(left, clamp(ya, -28, 28), k)
        self.gaze = (down + min(life, 1.0) * 0.9 * self._dart(t, 1), left + min(life, 1.0) * 1.5 * self._dart(t, 0))
        for sd in "LR":
            m = 1 if sd == "L" else -1
            prev, qs, p = "chest", qc, pc
            for b, x in zip(ARM, self.arm_at(sd, t, c), strict=True):
                n = f"{b}.{sd}"
                rs[n] = x
                p = p + qs @ (h[n] - h[prev])
                qs = qs @ x
                c.bones[n] = (qs, p)
                prev = n
            j, an, fy, fq, fb = feet[sd]
            qf = rot(0, 0, fy) @ rot(fq)
            pole = rot(0, 0, 0.5 * fy) @ Vector((0.06 * m, -1, 0))
            qt, qss, _end = self._limb("leg" + sd, j, an, pole)
            rs[f"thigh.{sd}"] = qh.inverted() @ qt
            rs[f"shin.{sd}"] = qt.inverted() @ qss
            rs[f"foot.{sd}"] = qss.inverted() @ qf
            c.bones[f"thigh.{sd}"] = (qt, j)
            c.bones[f"foot.{sd}"] = (qf, an)
            if self.toes:
                rs[f"toe.{sd}"] = rot(-fb)
                c.bones[f"toe.{sd}"] = (qf @ rot(-fb), an + qf @ (h[f"toe.{sd}"] - h[f"foot.{sd}"]))
        return rs, c

    @staticmethod
    def _dart(t: float, i: int) -> float:
        """eyes at rest are never at rest: they jump a hair's breadth every one or two seconds and stay there. -1 ..
        1"""
        p = 37.0
        x = t / p + 0.37 * math.sin(1.7 * t / p)
        k = math.floor(x)

        def a(n: int) -> float:
            return math.sin(127.1 * (n + 3 * i) + 311.7 * i) * 43758.5453 % 2 - 1

        return a(k - 1) + (a(k) - a(k - 1)) * ease((x - k) * p / 2.2, "soft")

    def point(self, t: float, bone: str, p: Vec | None = None) -> Vector:
        """World position of a rest-space point carried by a bone (default: its head) at time t."""
        _rs, c = self.solve(t)
        q, h = c[bone]
        r, y = c.root
        return r + rot(0, 0, y) @ (h + q @ ((Vector(xyz(p)) - self.h[bone]) if p is not None else Vector()))

    def fingertip(self, t: float, sd: str, finger: str = "index") -> Vector:
        _rs, c = self.solve(t)
        q, h = c[f"hand.{sd}"]
        r, y = c.root
        return r + rot(0, 0, y) @ (h + q @ self.tip_offset(sd, finger, t))

    def gaze_track(self, f0: float, f1: float, step: int = 2) -> dict[str, list[tuple[int, float]]]:
        """Where the eyes look (the part of a look the head does not cover) as keys for face.bake_face:
        {"gaze_x": [(frame, value), ...], "gaze_y": [...]}, -1..1."""
        xs: list[tuple[int, float]] = []
        ys: list[tuple[int, float]] = []
        for f in range(int(f0), int(f1) + 1, step):
            _ = self.solve(float(f))
            down, left = self.gaze
            xs.append((f, round(clamp(left / 26.0, -1, 1), 3)))
            ys.append((f, round(clamp(-down / 18.0, -1, 1), 3)))
        return {"gaze_x": xs, "gaze_y": ys}

    # ------------------------------------------------------------ keys
    def bake(self, f0: float, f1: float, on_twos: bool | int = False, root_on_ones: bool = True) -> Ints:
        """Key the base bones, fingers and the rig object. on_twos: held drawings that restart on every accent (call
        dyn.bake(..., on_twos=True) afterwards)."""
        t0 = time.time()
        f0, f1 = int(f0), int(f1)
        al: Ints = np.arange(f0, f1 + 1)
        fr = al
        rig = self.rig
        rig.rotation_mode = "XYZ"
        if on_twos:
            held = 2 if on_twos is True else int(on_twos)
            acc = sorted({int(h) for h in self.hits if f0 < h <= f1})
            fr = np.unique([x for a, b in itertools.pairwise([f0, *acc, f1 + 1]) for x in range(a, b, held)])
            rig["xsheet"] = json.dumps([int(x) for x in fr])
        elif "xsheet" in rig:
            del rig["xsheet"]
        st = len(fr) < len(al)
        rq = {n: np.empty((len(fr), 4)) for n in self.bones}
        loc = np.empty((len(fr), 3))
        fg = {(f, k, sd): np.empty((len(fr), 4)) for f in self.has_fingers for k in range(3) for sd in "LR"}
        gz = np.empty((len(fr), 2))
        bi = {n: self.rests[n].inverted() for n in self.bones}
        prev: dict[str, Quaternion] = {}
        for i, t in enumerate(fr):
            rs, c = self.solve(float(t))
            for n in self.bones:
                q = bi[n] @ rs[n] @ self.rests[n]
                q = q * -1 if n in prev and q.dot(prev[n]) < 0 else q
                prev[n] = q
                rq[n][i] = q[:]
            loc[i] = xyz(bi["hips"] @ c.off)
            gz[i] = self.gaze
            for sd in "LR":
                if self.has_fingers:
                    cs = self._curl(sd, float(t))
                    for f in self.has_fingers:
                        for k in range(3):
                            fg[f, k, sd][i] = self.joint(f, k, cs[FINGERS.index(f)], sd)[:]
        cb = dyn.channelbag(rig)
        w = dyn.write
        for n in self.bones:
            w(cb, f'pose.bones["{n}"].rotation_quaternion', fr, rq[n], st)
        w(cb, 'pose.bones["hips"].location', fr, loc, st)
        for (f, k, sd), v in fg.items():
            w(cb, f'pose.bones["{f}{k + 1}.{sd}"].rotation_quaternion', fr, v, st)
        ro = al if root_on_ones or not st else fr
        rt = [self.root(float(t)) for t in ro]
        w(cb, "location", ro, np.array([xyz(r[0]) for r in rt]))
        w(cb, "rotation_euler", ro, np.array([[0, 0, rad(r[1])] for r in rt]))
        for p in ("gaze_x", "gaze_y"):  # degrees: x + to her left, y + up. For eye materials or drivers
            if p not in rig:
                rig[p] = 0.0
        w(cb, '["gaze_x"]', fr, gz[:, 1:2], st)
        w(cb, '["gaze_y"]', fr, -gz[:, 0:1], st)
        for n in self.eyes:
            q0 = skeleton(rig).bones[n].matrix_local.to_quaternion()
            turns = np.array([q0.inverted() @ rot(float(g[0]), 0, float(g[1])) @ q0 for g in gz])
            w(cb, f'pose.bones["{n}"].rotation_quaternion', fr, turns, st)
        scene().frame_set(scene().frame_current)
        say(f"ANIM {f0}-{f1}: {len(fr)} drawings {time.time() - t0:.1f}s")
        return fr

    # ============================================================ PERFORMANCES
    def walk(
        self,
        path: Sequence[Row],
        start: float,
        end: float,
        beats_per_step: float | None = None,
        first: str = "R",
        sway: float = 1.0,
        arms: float | None = 1.0,
        run_in: bool = False,
        stop: bool = True,
        face: float | None = None,
        chin: float = 1.0,
        wide: float = 0.012,
        weight: float = 1.0,
        tempo: Tempo | None = None,
    ) -> list[int]:
        """The walk of the empress (gait.py) along world points [(x,y),...] from frame start to end; every foot fall
        sits on a beat grid counted from `start`.
        beats_per_step 1 = every step on a beat, 128 a minute, a step of .60 to .68 m (gait.MARCH); 2 = 64 a minute, .50
        to .58 m, for a moment that is held back (gait.SLOW); None: 1, or 2 if the way is so short that a step on every
        beat would be a trot of less than .40 m.
        run_in: already walking when the shot starts; stop=False: does not stop at the end.
        sway: hips, arms: swing of the arms (0 = quiet arms, use for carried props), chin: how high the head is carried,
        wide: distance of each foot from the middle line, weight: how deep she sinks into each step. -> foot fall
        frames"""
        if beats_per_step is None:
            way = sum(math.dist(p, q) for p, q in itertools.pairwise(path))
            beats_per_step = 1 if way / max((end - start) / BEAT, 1) >= 0.40 else 2
        ts = beats_per_step * BEAT
        n = max(2, round((end - start) / ts))
        ts = (end - start) / n
        gs = tempo or gait.tempo(ts)
        at, s, heading, ls, ln = self._path(path, start, end, ts, run_in, stop, face)
        a = start - (90 if run_in else 0)
        sd = first
        j0 = 1
        fly = 2 * ts * (1 - gs.stance)
        if run_in:
            j0 = -7
            for q in "LR":
                self.plants[q][:] = [p for p in self.plants[q] if p.t < start - 90]
            sd = first if (1 - j0) % 2 == 0 else OTHER[first]
        falls: list[int] = []
        jn = n if stop else n + 8
        for j in range(j0, jn + 1):  # the body passes over each foot in the middle of its stance
            c = start + j * ts
            last = stop and j == n
            d = s(c + gs.lead * ts) if not (stop and j >= n - 1) else (ls if last else ls - 0.035)
            g = at(d)
            y = heading(min(c + 0.5 * ts, end))
            w = wide * (1 + 0.25 * wob(c, 31, 40)) if not last else 0.046
            m = 1 if sd == "L" else -1
            p = Vector((g.x, g.y, 0)) + rot(0, 0, y) @ Vector((m * w, 0, 0))
            p.z = self.ground(p.x, p.y)
            plant = self._plant(sd, c, p, y + m * (4.5 + 1.2 * wob(c, 17, 50)), c - fly, h=1.0)
            plant.gait = 2 * ts
            plant.tempo = gs
            ps = self.plants[sd]
            if len(ps) > 1 and ps[-2].gait is None:
                ps[-2].gait = 0.0  # she sets off from a standing foot
            if start <= c <= end + 0.5:
                falls.append(int(c + 1e-6))
            sd = OTHER[sd]
        k = clamp(ln / gs.step, 0.35, 1.2)
        b = None if not stop else end + 0.35 * ts
        p1 = 0.0 if first == "L" else 0.5

        def ph(t: float) -> float:
            return (t - start - ts) / (2 * ts) + p1

        def env(t: float) -> float:
            return (1.0 if run_in else ease((t - start) / (0.9 * ts), "soft")) * (
                1.0 if not stop else 1 - ease((t - end + 0.8 * ts) / (1.15 * ts), "soft")
            )

        own = self.loose
        vs = self.vary

        def vary(t: float, i: int) -> float:
            # no two steps are quite alike: as much as in real people
            return 1 + own * gs.vary.amp * vs.at(f"a{i}", t, 34.0)

        def late(t: float, i: int) -> float:
            return own * gs.vary.phase * 2 * ts * vs.at(f"p{i % 4}", t, 40.0)

        def drift(t: float, ch: str) -> float:
            return own * gs.vary.mean.get(ch, 0.0) * vs.at("m" + ch, t, 46.0)

        def ad(ch: str, fn: Callable[[float], float]) -> None:
            _ = self.ly(ch, lambda t: fn(t) * env(t), a, a, "lin", b, None if b is None else b + 1, "lin", True)

        bs = gs.body

        def wave_at(ch: str, t: float, sc: float = 1.0, i: int = 0) -> float:
            return gait.wave(bs[ch], ph(t + (late(t, i) if i else 0.0)), sc * k * vary(t, i), 0.0) + (
                drift(t, ch) if ch in gait.TOP else 0.0
            )

        def mean(ch: str) -> float:
            return bs[ch][0]

        # deep: how far the pelvis stays below standing height: found further down, so that the landing leg just reaches
        # the floor. The fourth harmonic is the weight: a sharp trough where the new foot takes her, a float over the
        # standing leg
        deep = [0.012]
        up: gait.Wave = (0.0, [(h, q * (weight if h > 2 else 1.0), p) for h, q, p in gs.up[1]])
        ad("hips.up", lambda t: -deep[0] + gait.wave(up, ph(t), k * vary(t, 7)))
        ad("hips.side", lambda t: wave_at("hips.side", t, 1, 1))
        ad("hips.fwd", lambda t: wave_at("hips.fwd", t))
        ad("hips.yaw", lambda t: wave_at("hips.yaw", t, 1, 2))
        ad("hips.roll", lambda t: wave_at("hips.roll", t, sway, 3))
        ad("hips.pitch", lambda t: mean("hips.pitch") + wave_at("hips.pitch", t))

        def climb(ch: str, ax: str, sc: float, i: int, i0: int) -> None:
            """one kind of turn on its way from the hips (its number there: i0) through waist and chest to the head"""

            def low(t: float) -> float:
                return wave_at("hips." + ax, t, sc, i0)

            def high(t: float) -> float:
                return wave_at("chest." + ch, t, 1, i)

            def between_them(t: float) -> float:
                return high(t) - low(t)

            def waist(t: float) -> float:
                return wave_at("waist." + ch, t, sc, i) - low(t) if "waist." + ch in bs else 0.45 * between_them(t)

            def head(t: float) -> float:
                return wave_at("head." + ch, t, 1, i) - high(t)

            m0 = mean("chest." + ch)
            m1 = mean("head." + ch) * (chin if ch == "PITCH" else 1) - m0
            ad("spine." + ax, lambda t: 0.45 * m0 + waist(t))
            ad("chest." + ax, lambda t: 0.55 * m0 + between_them(t) - waist(t))
            ad("neck." + ax, lambda t: 0.45 * (m1 + head(t)))
            ad("head." + ax, lambda t: 0.55 * (m1 + head(t)))

        climb("YAW", "yaw", 1.0, 4, 2)
        climb("ROLL", "roll", sway, 5, 3)
        climb("PITCH", "pitch", 1.0, 6, 0)
        mid = start + (0 if run_in else 2 * ts)
        tt = [mid + 2 * ts * i / 36 for i in range(36)] if n > 3 else [start + ts * (1 + i / 12) for i in range(12)]
        for more in (0.0010, 0.0, 0.0):
            self.forget()
            deep[0] += max(0.0, max(self._short(t) for t in tt) + more)
        self.forget()
        self._lean_into_turns(start, end)

        def swinging(sd: str, o: float, arms: float) -> Reaching:
            """an arm that swings against its leg; o: where in the stride it is"""

            def f(c: str, sc: float, i: int = 0) -> Callable[[float], float]:
                m, h = gs.arm[c]
                return lambda t: (
                    (
                        m
                        + gait.wave(
                            spec=(0, h),
                            ph=ph(t + late(t, 10 + i)) + o,
                            scale=sc * k * vary(t, 10 + i + (5 if sd == "L" else 0)),
                        )
                        + drift(t, c + sd)
                    )
                    * env(t)
                )

            hang = self.hang(
                swing=f("swing", arms),
                bend=f("bend", arms, 1),
                wrist=f("wrist", max(arms, 0.5), 2),
                out=f("out", 1.0),
                twist=f("twist", arms),
                drop=f("drop", 1.0),
                girdle=f("girdle", max(arms, 0.6)) if "girdle" in gs.arm else 0.0,
            )
            sag: Value = f("sag", max(arms, 0.5), 3) if "sag" in gs.arm else 0.0

            def pose(t: float, side: str, c: Figure) -> Joints:
                r = hang(t, side, c)
                return [*r[:3], rot(now(sag, t)) @ r[3]]

            return pose

        if arms is not None:
            for q in "LR":
                pose = swinging(q, 0.0 if q == "L" else 0.5, arms)
                _ = self.arm(
                    sd=q,
                    fn=pose,
                    start=a - (0 if run_in else 2),
                    end=a if run_in else start + 0.8 * ts,
                    e="soft",
                    until=None if not stop else end + 0.2 * ts,
                    out=0.9 * ts,
                )
                _ = self.hand(
                    sd=q,
                    name="court",
                    start=a - 1,
                    end=a if run_in else start + 0.8 * ts,
                    until=None if not stop else end + 0.3 * ts,
                    out=0.8 * ts,
                )
        self.hits += falls
        return falls

    def _short(self, t: float) -> float:
        """how much too high the hip joints are for legs that have to reach the floor: the one in front (from the end of
        its flight on) and the one behind with the heel raise of its roll"""
        root, yaw = self.root(t)
        qh, o = self._hips(t)
        h = self.h
        out = -1.0
        for sd in "LR":
            pos, fy, q, sw = self.foot(sd, t)
            jw = root + rot(0, 0, yaw) @ (h["hips"] + o + qh @ (h[f"thigh.{sd}"] - h["hips"]))
            an = self.ankle(pos, fy, q, self.held[sd])
            d = an - jw
            if sw and (pos.z - self.ground(pos.x, pos.y) > 0.013 or (rot(0, 0, yaw).inverted() @ d).y > 0):
                continue
            ls = self.leglen * (0.9955 if not sw else 0.9975)
            out = max(out, -d.z - math.sqrt(max(ls * ls - d.x * d.x - d.y * d.y, 0.01)))
        return out

    def _path(
        self,
        path: Sequence[Row],
        start: float,
        end: float,
        ts: float,
        run_in: bool,
        stop: bool,
        face: float | None,
        ta: float | None = None,
        tb: float | None = None,
    ) -> tuple[Track, Callable[[float], float], Callable[[float], float], float, float]:
        """constant pace along a smooth path with a soft start and stop (ta, tb: how many frames they take) -> at(way),
        way(t), heading(t), length, step length"""
        p0, y0 = self.root(start)
        pts = [Vector((p[0], p[1], 0)) for p in path]
        here = Vector((p0.x, p0.y, 0))
        if (pts[0] - here).length > 0.01 and len(self.ch.get("root.x", ())) > 1:
            pts = [here, *pts]
        elif (pts[0] - here).length > 0.01:
            d = pts[1] - pts[0]
            y0 = deg(math.atan2(d.x, -d.y))
            self.place(pts[0], y0)
        ps = (
            char_rig.smooth_path(np.array(pts), 240)
            if len(pts) > 2
            else np.linspace(np.array(pts[0]), np.array(pts[1]), 240)
        )
        spots = [Vector(xyz(p)) for p in ps]
        ls = float(np.linalg.norm(np.diff(ps, axis=0), axis=1).sum())
        ds = end - start
        # a walk of two steps must not be all start and stop, or the middle becomes a sprint
        a = 0.0 if run_in else ta if ta is not None else min(1.25 * ts, 0.38 * ds)
        b = 0.0 if not stop else tb if tb is not None else min(1.35 * ts, 0.42 * ds)
        v = ls / (ds - a / 2 - b / 2)
        ln = v * ts
        if ln > 0.72:
            say(f"walk: step length {ln:.2f} m is long for her, try a path of {ls * 0.66 / ln:.1f} m")

        def way_at(t: float) -> float:
            t = t - start
            if t < 0:
                return v * t if run_in else 0.0
            if t < a:
                u = t / a
                return v * a * (u**3 - u**4 / 2)
            q = ds - t
            if q < 0:
                return ls if stop else ls + v * (-q)
            if q < b:
                u = q / b
                return ls - v * b * (u**3 - u**4 / 2)
            return v * (t - a / 2)

        def at(d: float) -> Vector:
            if d < 0:
                return spots[0] + (spots[1] - spots[0]).normalized() * d
            if d > ls:
                return spots[-1] + (spots[-1] - spots[-2]).normalized() * (d - ls)
            x = d / ls * 239
            i = min(int(x), 238)
            return spots[i].lerp(spots[i + 1], x - i)

        ways = np.linspace(0, ls, 120)
        g = [at(d + 0.12) - at(d - 0.12) for d in ways]
        hy: F64 = np.degrees(np.unwrap([math.atan2(w.x, -w.y) for w in g]))
        hy += 360 * round((y0 - float(hy[0])) / 360)

        def heading(t: float) -> float:
            y = float(np.interp(way_at(t), ways, hy))
            k = 1.0 if run_in else ease((t - start) / (1.6 * ts), "soft")
            return y0 + (y - y0) * k + (face or 0.0)

        def here_at(t: float) -> Vector:
            return at(way_at(min(max(t, start - 999 if run_in else start), end + (999 if not stop else 0))))

        q = start - (90 if run_in else 0)
        _ = self.ly("root.x", lambda t: here_at(t).x, q, q)
        _ = self.ly("root.y", lambda t: here_at(t).y, q, q)
        _ = self.ly("root.yaw", lambda t: heading(min(max(t, start - 90), end + (90 if not stop else 0))), q, q)
        _ = self.ly("root.z", lambda t: self._gz(at(way_at(min(t, end + (0 if stop else 90))))), q, q)
        return at, way_at, heading, ls, ln

    def _lean_into_turns(self, start: float, end: float) -> None:
        def deg_yaw(t: float) -> float:
            return self.val("root.yaw", t)

        def bend(t: float, i: float) -> float:
            return (deg_yaw(t + 5) - deg_yaw(t)) * i

        _ = self.ly(
            ch="head.yaw",
            v=lambda t: clamp(bend(t, 1.2), -28, 28),
            t0=start - 3,
            t1=start + 4,
            e="soft",
            o0=end,
            o1=end + 10,
            eo="soft",
            add=True,
        )
        _ = self.ly(
            ch="chest.yaw",
            v=lambda t: clamp(bend(t, 0.5), -14, 14),
            t0=start,
            t1=start + 4,
            e="soft",
            o0=end,
            o1=end + 10,
            eo="soft",
            add=True,
        )
        _ = self.ly(
            ch="hips.roll",
            v=lambda t: clamp(bend(t, -0.35), -6, 6),
            t0=start,
            t1=start + 4,
            e="soft",
            o0=end,
            o1=end + 10,
            eo="soft",
            add=True,
        )

    def walk_plain(
        self,
        path: Sequence[Row],
        start: float,
        end: float,
        beats_per_step: float = 1,
        first: str = "R",
        sway: float = 1.0,
        arms: float = 1.0,
        run_in: bool = False,
        stop: bool = True,
        face: float | None = None,
    ) -> list[int]:
        """Walk along world points [(x,y),...] from frame start to end. Every foot fall sits on a beat grid counted from
        `start`.
        run_in: already walking when the shot starts; stop=False: does not stop at the end. arms: swing factor (0 =
        quiet arms, use for carried props).
        -> list of foot fall frames. A step longer than about .62 m looks hurried: use fewer beats per step or a shorter
        path."""
        ts = beats_per_step * BEAT
        n = max(2, round((end - start) / ts))
        ts = (end - start) / n
        at, s, heading, ls, ln = self._path(
            path=path, start=start, end=end, ts=ts, run_in=run_in, stop=stop, face=face, ta=1.25 * ts, tb=1.35 * ts
        )
        # feet: the body passes over each foot in the middle of its stance
        sd = first
        dbl = 0.24
        wide = -0.012
        j0 = 1
        if run_in:
            j0 = -7
            for q in "LR":
                self.plants[q][:] = [p for p in self.plants[q] if p.t < start - 90]
            sd = first if (1 - j0) % 2 == 0 else OTHER[first]
        falls: list[int] = []
        jn = n if stop else n + 8
        for j in range(j0, jn + 1):
            c = start + j * ts
            last = stop and j == n
            d = s(c + 0.5 * ts) if not (stop and j >= n - 1) else (ls if last else ls - 0.035)
            g = at(d)
            y = heading(min(c + 0.5 * ts, end))
            pos, fy = self.stand(sd, Vector((g.x, g.y, 0)), y, wide if not last else -0.002, toe=4.0)
            _ = self._plant(sd, c, pos, fy, c - ts + dbl * ts, h=0.045 + 0.02 * clamp(ln / 0.6))
            sd = OTHER[sd]
            if start <= c <= end + 0.5:
                falls.append(int(c + 1e-6))
        # body
        k = clamp(ln / 0.52, 0.45, 1.25)
        s0 = -1 if first == "L" else 1  # foot that stands in the first interval: + left
        a = start - (90 if run_in else 0)
        b = None if not stop else end + 0.35 * ts

        def env(t: float) -> float:
            return (1.0 if run_in else ease((t - start) / (0.9 * ts), "soft")) * (
                1.0 if not stop else 1 - ease((t - end + 0.8 * ts) / (1.15 * ts), "soft")
            )

        def ph(t: float, late: float = 0.0) -> float:
            return math.pi * ((t - late - start) / ts)

        def ad(ch: str, fn: Callable[[float], float]) -> None:
            _ = self.ly(ch, lambda t: fn(t) * env(t), a, a, "lin", b, None if b is None else b + 1, "lin", True)

        hd = math.sqrt(max((self.leglen * 0.990) ** 2 - (ln / 2 * 0.93) ** 2, 0.2))
        drop = max(self.leglen - hd - 0.006, 0.0)
        dm = max(drop - 0.020 - 0.006 * k, 0.004)
        av = (drop + dm) / 2
        am = (drop - dm) / 2
        ad("hips.up", lambda t: -av - am * math.cos(2 * (ph(t) - 0.10 * math.pi)))
        ad("hips.side", lambda t: 0.026 * k * sway * s0 * math.sin(ph(t) + 0.12))
        ad("hips.fwd", lambda t: 0.010 * k * math.cos(2 * ph(t) + 0.6))
        ad("hips.yaw", lambda t: -6.0 * k * s0 * math.cos(ph(t)))
        ad("hips.roll", lambda t: -3.4 * k * sway * s0 * math.sin(ph(t) + 0.35))
        ad("hips.pitch", lambda t: 1.2 + 0.9 * math.cos(2 * ph(t)))
        ad("spine.yaw", lambda t: 4.3 * k * s0 * math.cos(ph(t, 1.2)))
        ad("chest.yaw", lambda t: 5.2 * k * s0 * math.cos(ph(t, 2.2)))
        ad("spine.roll", lambda t: 2.6 * k * sway * s0 * math.sin(ph(t, 1.2) + 0.35))
        ad("chest.roll", lambda t: 2.3 * k * sway * s0 * math.sin(ph(t, 2.4) + 0.35))
        ad("spine.pitch", lambda t: -1.0 - 0.5 * math.cos(2 * ph(t, 1.5)))
        ad("chest.pitch", lambda t: -1.4 + 0.9 * math.cos(2 * ph(t, 3.0)))
        ad("neck.yaw", lambda t: -2.8 * k * s0 * math.cos(ph(t, 3.2)))
        ad("neck.roll", lambda t: -0.9 * k * sway * s0 * math.sin(ph(t, 3.6)))
        ad("head.pitch", lambda t: 0.4 - 0.9 * math.cos(2 * ph(t, 4.2)))
        ad("head.roll", lambda t: 0.8 * k * sway * s0 * math.sin(ph(t, 6.0)))

        self._lean_into_turns(start, end)
        if arms:
            for q in "LR":
                z = -s0 if q == "L" else s0  # opposite to its own leg

                def swing(m: float, a: float, late: float, z: float = z) -> Callable[[float], float]:
                    return lambda t: (m + a * k * arms * z * math.cos(ph(t, late))) * env(t)

                _ = self.arm(
                    sd=q,
                    fn=self.hang(
                        swing=swing(2.5, 10.5, 1.6),
                        bend=swing(9, 7.5, 3.6),
                        wrist=swing(3, 6, 6.2),
                        out=lambda t: (1.5 + 1.6 * k * math.cos(2 * ph(t, 2.0))) * env(t),
                        twist=lambda t, z=z: 4 * z * arms * math.cos(ph(t, 2.0)) * env(t),
                    ),
                    start=a - (0 if run_in else 2),
                    end=a if run_in else start + 8,
                    e="soft",
                    until=None if not stop else end + 0.2 * ts,
                    out=14,
                )
        self.hits += falls
        return falls

    def _gz(self, p: Vector) -> float:
        return self.ground(p.x, p.y)

    # ------------------------------------------------------------ standing, breathing, turning
    def idle(
        self, start: float = 0, end: float | None = None, style: str = "calm", shift: float | None = None
    ) -> list[int]:
        """Living hold. calm: weight drifts from foot to foot; regal: hands folded before the waist; proud: chest up,
        arms a little back; wind: leaning into a breeze; listening: head tilted.
        shift: frames per change of weight. -> frames where the weight arrives on a foot."""
        end = start + 240 if end is None else end
        per = shift or IDLE.get(style, 135)
        o = None if end > 1e6 else end

        def w(t: float) -> float:
            return math.tanh(
                2.2 * math.sin(2 * math.pi * (t - start) / (2 * per))
            )  # stays on one leg, then passes over

        self.add("hips.side", lambda t: 0.022 * w(t), start, o, 24)
        self.add("hips.roll", lambda t: -2.4 * w(t), start, o, 24)
        self.add("spine.roll", lambda t: 2.0 * w(t - 2), start, o, 24)
        self.add("chest.roll", lambda t: 1.6 * w(t - 4), start, o, 24)
        self.add("chest.yaw", lambda t: 1.5 * w(t - 6), start, o, 24)
        self.add("head.roll", lambda t: -0.9 * w(t - 9), start, o, 24)
        self.add("hips.up", lambda t: -0.004 - 0.003 * w(t) ** 2, start, o, 24)
        b = start + 22
        u = None if o is None else end - 6
        if style == "regal":
            _ = self.pose(start, b, torso=(-2.5, 0, 0), face=(-2, 0, 0), until=u)
            _ = self.arm(
                sd="L",
                fn=self.wristed((-0.13, 0.60, -0.62), (0.80, -0.35, -0.48), roll=62, flex=10, dev=-8),
                start=start + 2,
                end=b + 4,
                until=u,
            )
            _ = self.arm(
                sd="R",
                fn=self.wristed((-0.10, 0.50, -0.67), (0.80, -0.35, -0.48), roll=50, flex=8, dev=-6),
                start=start,
                end=b + 2,
                until=u,
            )
            _ = self.hand("LR", "court", start, b, until=u)
        if style == "proud":
            _ = self.pose(start, b, torso=(-4, 0, 0), face=(-4, 0, 0), until=u)
            _ = self.arm("LR", self.hang(swing=-9, out=2, bend=16, twist=4, wrist=5, drop=2), start, b + 4, until=u)
            _ = self.hand("LR", "court", start, b, until=u)
        if style == "wind":
            _ = self.pose(start, b, torso=(1.5, 3, 3), face=(2, -3, 6), until=u)
        if style == "listening":
            _ = self.pose(start, b, torso=(1, 1, 0), face=(5, 7, 4), until=u)
        return [
            int(start + per * (k + 0.5)) for k in range(int((end - start) / per) + 1) if start + per * (k + 0.5) <= end
        ]

    def look_up(
        self,
        start: float,
        end: float,
        amount: float = 1.0,
        until: float | None = None,
        out: float = 24,
        to: Vec | None = None,
    ) -> int:
        """Eyes first, then head, then the chest opens. to: world point (else straight up and ahead). -> arrival
        frame"""
        if to is not None:
            _ = self.look(to, start, end, until=until, out=out)
        else:

            def ahead(t: float) -> Vector:
                r, y = self.root(t)
                return r + rot(0, 0, y) @ Vector((0, -3.0, 1.58 + 3 * math.tan(rad(min(50 * amount, 75)))))

            _ = self.look(ahead, start, end, until=until, out=out, w=0.92)
        _ = self.pose(
            start=start + 1,
            end=end + 3,
            torso=(-7.5 * amount, None, None),
            fwd=0.012 * amount,
            up=0.004,
            until=until,
            out=out,
        )
        self.hits.append(int(end))
        return int(end)

    def step_back(
        self,
        to: Row,
        falls: Sequence[float],
        first: str = "R",
        lead: float = 15,
        settle: float = 6,
        h: float = 0.030,
    ) -> list[int]:
        """A few quiet steps backwards to the point `to`: every foot lands on a frame of `falls`, toes first, then the
        heel; the body moves at one even pace from `lead` frames before the first landing until `settle` frames after
        the last one. -> falls"""
        a, b = falls[0] - lead, falls[-1] + settle
        r0, y = self.root(a)
        p0 = Vector((r0.x, r0.y, 0))
        p1 = Vector((to[0], to[1], 0))
        d = b - a
        ta, tb = min(18.0, 0.38 * d), min(22.0, 0.42 * d)
        v = 1 / (d - ta / 2 - tb / 2)
        ts = (falls[-1] - falls[0]) / max(len(falls) - 1, 1) or 11.25
        n = len(falls)
        sd = first
        m0 = 1 if first == "L" else -1

        def way_at(t: float) -> float:
            t = t - a
            q = d - t
            if t <= 0:
                return 0.0
            if q <= 0:
                return 1.0
            if t < ta:
                u = t / ta
                return v * ta * (u**3 - u**4 / 2)
            if q < tb:
                u = q / tb
                return 1 - v * tb * (u**3 - u**4 / 2)
            return v * (t - ta / 2)

        def at(t: float) -> Vector:
            return p0.lerp(p1, way_at(t))

        _ = self.ly("root.x", lambda t: at(t).x, a, a)
        _ = self.ly("root.y", lambda t: at(t).y, a, a)
        _ = self.ly("root.z", lambda t: self._gz(at(t)), a, a)
        for j, c in enumerate(falls):
            p, fy = self.stand(sd, p0.lerp(p1, way_at(c + 0.45 * ts) if j < n - 2 else 1.0), y, 0.002)
            self.step(sd, c - 0.80 * ts, c, p, fy, h=h, touch=17, flat=6)
            sd = OTHER[sd]
        self.add(
            ch="hips.side",
            fn=lambda t: sum(
                (m0 if j % 2 == 0 else -m0) * 0.011 * math.exp(-(((t - c - 0.5 * ts) / (0.50 * ts)) ** 2))
                for j, c in enumerate(falls)
            ),
            start=a,
            end=b + 10,
            fade=6,
        )
        self.add("hips.up", lambda t: -0.011, a, b + 8, 10)
        self.add(
            ch="hips.yaw",
            fn=lambda t: sum(
                (m0 if j % 2 == 0 else -m0) * 2.0 * math.exp(-(((t - c) / (0.55 * ts)) ** 2))
                for j, c in enumerate(falls)
            ),
            start=a,
            end=b + 10,
            fade=6,
        )
        self.hits += [int(c) for c in falls]
        return [int(c) for c in falls]

    def turn_to(self, angle: float, start: float, end: float, step: float = 52.0, head: float = 1.0) -> list[int]:
        """Turn on the spot to a world heading (0 = facing -Y, + = to her left), the short way round. The eyes and head
        go first, the hips carry, small steps follow, the skirt comes last.
        -> frames of the foot falls"""
        r0, y0 = self.root(start)
        d = (angle - y0 + 180) % 360 - 180
        y1 = y0 + d
        n = max(2, math.ceil(abs(d) / step))
        ds = end - start
        e = "io" if ds > 16 else "soft"
        _ = self.ly("root.yaw", y1, start, end, e)

        def yw(t: float) -> float:
            return self.val("root.yaw", t)

        self.add(
            ch="head.yaw",
            fn=lambda t: clamp(yw(t + 0.24 * ds + 1) - yw(t), -46, 46) * 0.80 * head,
            start=start - 0.30 * ds - 2,
            end=end + 6,
            fade=5,
        )
        self.add(
            ch="chest.yaw",
            fn=lambda t: clamp(yw(t + 0.11 * ds + 0.5) - yw(t), -24, 24) * 0.7,
            start=start - 0.15 * ds - 1,
            end=end + 6,
            fade=4,
        )
        self.add("hips.roll", lambda t: -clamp((yw(t + 2) - yw(t - 2)) * 0.28, -5, 5), start, end + 4, 4)
        self.add("hips.up", lambda t: -0.020 * math.sin(math.pi * clamp((t - start) / ds)), start, end + 1, 2)
        self.add("head.pitch", lambda t: 3.5 * math.sin(math.pi * clamp((t - start) / ds)), start, end + 1, 2)
        falls: list[int] = []
        sd = "L" if d > 0 else "R"
        ts = ds / (n + 0.6)
        for k in range(n):
            c = start + (k + 1.25) * ts
            yy = yw(min(c + 0.7 * ts, end)) if k < n - 2 else y1
            p, fy = self.stand(sd, r0, yy, 0.004)
            self.step(sd, c - 0.95 * ts, c, p, fy, h=0.028)
            falls.append(int(c))
            sd = OTHER[sd]
        self.hits += falls[-1:]
        return falls

    def spin(self, start: float, end: float, turns: float = 1.0, arms: bool = True) -> tuple[int, int, int]:
        """Pirouette on the ball of the foot: wind-up, whip, long settle. + turns to her left. Arms close for speed and
        open for the stop. -> (release, fastest frame, stop)"""
        r0, y0 = self.root(start)
        d = end - start
        a = min(10, 0.18 * d)
        sg = 1 if turns > 0 else -1
        q = start + a
        tot = 360 * turns

        def f(u: float) -> float:
            x = clamp(u) ** 0.86
            return x * x * x * (x * (6 * x - 15) + 10)

        _ = self.ly(
            ch="root.yaw",
            v=lambda t: (
                y0 - sg * 17 * ease((t - start) / a, "sine")
                if t < q
                else y0 - sg * 17 + (tot + sg * 17) * f((t - q) / (end - q))
            ),
            t0=start,
            t1=start,
        )
        pivot = "L" if sg > 0 else "R"
        for sd in "LR":
            p, fy = self.stand(sd, Vector((0, 0, 0)), 0, -0.010, 0.0 if sd == pivot else -0.05)
            _ = self._plant(sd, q, Vector((p.x, p.y, 0)), fy, start + 2, pitch=26 if sd == pivot else 40, carry=True)
        for sd in "LR":
            p, fy = self.stand(sd, r0, y0 + tot)
            _ = self._plant(sd, end - 1, p, fy, end - 5, h=0.02)
        _ = self.pose(start, q, up=-0.030, torso=(3, 0, -sg * 9), face=(3, 0, -sg * 6), e="soft", until=q, out=6)
        _ = self.pose(
            start=q, end=q + 7, up=0.022, torso=(-3.5, 0, sg * 3), face=(-5, 0, sg * 9), e="soft", until=end - 6, out=14
        )
        _ = self.pose(end - 4, end + 3, up=-0.014, e="soft", until=end + 3, out=16)
        if arms:
            _ = self.arm(
                sd="LR",
                fn=self.target((0.62, 0.42, -0.22), (0.7, -0.3, -0.7), (0.75, 0.55, -0.15), (0.1, 0.5, -0.85)),
                start=start,
                end=q,
                e="soft",
            )
            m = 0.5 * (q + end)
            _ = self.arm(
                sd="LR",
                fn=self.target((-0.30, 0.66, -0.06), (0.95, -0.1, -0.45), (-0.85, 0.45, 0.18), (-0.35, -0.90, 0.10)),
                start=q,
                end=q + 0.34 * (end - q),
            )
            _ = self.arm(
                sd="LR",
                fn=self.target((0.78, 0.30, -0.30), (0.6, -0.4, -0.7), (0.90, 0.30, -0.12), (0.0, 0.35, -0.9)),
                start=m - 2,
                end=end - 1,
                e="io",
            )
            _ = self.arm("LR", self.hang(), end + 6, end + 34)
            _ = self.hand("LR", "elegant", start, q, until=end + 10, out=20)
        self.hits += [int(q), int(end)]
        return int(q), int(q + 0.45 * (end - q)), int(end)

    # ------------------------------------------------------------ arms and gestures
    def rest_arms(self, start: float, end: float, sides: str = "LR", body: bool = True) -> int:
        """Everything back to the quiet stance."""
        _ = self.arm(sides, self.hang(), start, end)
        _ = self.hand(sides, "relaxed", start, end)
        if body:
            _ = self.pose(start, end, torso=(0, 0, 0), face=(0, 0, 0), side=0.0, fwd=0.0, up=0.0, hips=(0, 0, 0))
        return int(end)

    def raise_right_arm(
        self,
        start: float,
        hit: float,
        sd: str = "R",
        lean: float = 1.0,
        hand: str = "baton",
        until: float | None = None,
        out: float = 24,
    ) -> int:
        """The arm rises in an arc before the body, elbow first, the wrist opens last; the baton ends pointing at the
        sky. -> frame of arrival"""
        d = hit - start
        m = 1 if sd == "L" else -1
        o = OTHER[sd]
        _ = self.hand(sd, hand, start - 4, start + 4)
        land = start + 0.18 * d + (hit + 1 - start - 0.18 * d) / 0.70
        _ = self.pose(
            start=start,
            end=start + 0.32 * d,
            up=-0.024,
            fwd=-0.008,
            torso=(7.0, 0, m * 4),
            face=(6, 0, m * 2),
            e="soft",
            until=land,
            out=2,
        )
        _ = self.pose(
            start=start + 0.18 * d,
            end=land,
            up=0.007,
            side=-m * 0.024,
            fwd=0.010,
            hips=(0, m * 3.0, -m * 5),
            torso=(-7 * lean, -m * 4, -m * 9),
            face=(-22 * lean, m * 3, m * 6),
            e="land",
            until=until,
            out=out,
        )
        _ = self.gesture(
            sd=sd,
            keys=[
                Stroke(f=start + 0.34 * d, at=(0.30, 0.44, -0.70), el=(0.75, -0.60, -0.30), roll=34, flex=10, dev=-8),
                Stroke(
                    f=hit,
                    go=start + 0.16 * d,
                    at=(0.29, 0.13, 0.935),
                    via=[(0.50, 0.58, -0.12), (0.52, 0.40, 0.46)],
                    el=(0.85, -0.45, -0.28),
                    roll=30,
                    flex=0,
                    dev=-20,
                    ant=0,
                    over=0.018,
                    skew=0.92,
                    drift=(-0.01, 0, 0.012),
                ),
            ],
            start=start,
            until=until,
            out=out,
            body=0.0,
        )
        _ = self.arm(
            sd=o,
            fn=self.hang(swing=-9, out=1, bend=17, twist=4, wrist=5, drop=2),
            start=start + 0.2 * d,
            end=hit + 3,
            until=until,
            out=out,
        )
        _ = self.hand(o, "court", start + 0.2 * d, hit, until=until, out=out)
        return int(hit)

    def strike_down(
        self,
        hit: float,
        sd: str = "R",
        power: float = 1.0,
        until: float | None = None,
        out: float = 26,
        anticipate: float = 8,
        bow: float = 1.0,
        lunge: float = 0.0,
        other: Reaching | None = None,
    ) -> int:
        """From a raised arm: wind up, four frames of fall, dead stop on `hit`, two frames of recoil, settle. bow: how
        far the back goes along (less = she strikes and stays a queen);
        lunge: metres by which the foot of the striking side goes forward, it lands with the stroke and the weight
        follows; other: arm pose the free hand flies back to and stays in. -> hit"""
        a = hit - 4
        b = a - anticipate
        m = 1 if sd == "L" else -1
        o = OTHER[sd]
        p = power
        if lunge:
            r, y = self.root(b)
            f = rot(0, 0, y) @ Vector((0, -1, 0))
            k = lunge * 0.42

            def w(t: float) -> float:
                return k * (0.88 * clamp((t - hit + 7) / 7.5) ** 2.3 + 0.12 * ease((t - hit - 0.5) / 14, "out2"))

            _ = self.ly("root.x", lambda t: r.x + f.x * w(t), b, b)
            _ = self.ly("root.y", lambda t: r.y + f.y * w(t), b, b)
            _ = self.ly(
                ch="hips.up",
                v=lambda t: (
                    -lunge * 0.20 * (0.85 * clamp((t - hit + 4) / 4.5) ** 2 + 0.15 * ease((t - hit - 0.5) / 7, "out2"))
                ),
                t0=hit - 6,
                t1=hit - 5,
                e="lin",
                o0=until,
                o1=None if until is None else until + out,
                eo="io",
                add=True,
            )
            g, fy = self.stand(sd, r + f * lunge, y, 0.0)
            self.step(sd, hit - 8.5, hit, g, fy, h=0.055, touch=-14, flat=2.4)
        _ = self.pose(
            start=b,
            end=a,
            up=0.012 * p,
            fwd=-0.012 * p,
            torso=(-9 * p, -m * 5, -m * 14),
            face=(-10 * p, 0, m * 4),
            e="soft",
            lag=0.5,
            until=hit,
            out=1,
        )
        _ = self.pose(
            start=a - 1,
            end=hit,
            up=-0.050 * p,
            fwd=0.034 * p,
            side=m * 0.012,
            hips=(4 * p, 0, m * 4),
            torso=(19 * p * bow, m * 3, m * 16),
            face=((bow - 1) * 14 * p, 0, -m * 10),
            e="in2",
            lag=0.0,
            until=hit + 4,
            out=2,
        )
        _ = self.pose(
            start=hit,
            end=hit + 3,
            up=-0.062 * p,
            torso=(23 * p * bow, m * 3, m * 18),
            face=(6 * p * bow + (bow - 1) * 17 * p, 0, -m * 11),
            e="out",
            lag=0.6,
            until=hit + 20,
            out=2,
        )
        _ = self.pose(
            start=hit + 3,
            end=hit + 18,
            up=-0.020 * p,
            fwd=0.018,
            torso=(8 * p * bow, m * 1, m * 9),
            face=(-3 + (bow - 1) * 7 * p, 0, -m * 7),
            e="io",
            until=until,
            out=out,
        )
        up = self.target((0.24, -0.16, 0.95), (1, -0.35, 0.0), (0.10, -0.55, 0.85), (-0.45, 0.70, 0.45), space="body")
        dn = self.target(
            at=(-0.02, 0.87, -0.36),
            elbow=(0.80, -0.10, -0.6),
            fingers=(-0.08, 0.93, -0.34),
            palm=(-0.18, -0.34, -0.93),
            space="body",
        )
        lo = self.target(
            at=(-0.04, 0.80, -0.52),
            elbow=(0.80, -0.10, -0.6),
            fingers=(-0.08, 0.80, -0.60),
            palm=(-0.15, -0.58, -0.80),
            space="body",
        )
        en = self.target(
            at=(0.02, 0.86, -0.32),
            elbow=(0.75, -0.15, -0.65),
            fingers=(-0.06, 0.98, -0.16),
            palm=(-0.18, -0.16, -0.96),
            space="body",
        )
        _ = self.arm(sd, up, b, a, "soft", lag=0.4, until=hit + 1, out=1)
        _ = self.arm(sd, dn, a, hit, "in", lock=True, lag=0.35, until=hit + 4, out=1)
        _ = self.arm(sd, lo, hit, hit + 3, "out", lag=0.0, until=hit + 15, out=2)
        _ = self.arm(sd, en, hit + 3, hit + 13, "io", until=until, out=out, lag=0.5)
        if other is not None:
            _ = self.arm(
                sd=o,
                fn=other,
                start=a - 1.5,
                end=hit + 1.5,
                e=lambda u: stroke(u, 1.25, 0.0, 0.0),
                until=until,
                out=out,
                lag=0.5,
            )
            _ = self.hand(o, "court", a, hit + 4, until=until, out=out)
        else:
            _ = self.arm(
                sd=o,
                fn=self.hang(swing=-20 * p, out=16 * p, bend=24 * p, twist=-8),
                start=a - 1,
                end=hit + 1,
                e="in2",
                until=hit + 27,
                out=2,
            )
            _ = self.arm(o, self.hang(swing=-6, out=9, bend=12), hit + 5, hit + 22, until=until, out=out)
        _ = self.hand(sd, "baton", b, a)
        self.hits.append(int(hit))
        return int(hit)

    # per beat: where the ictus lies (out, up), then the turning point (out, up) on the way to the next one
    PATTERN: Final[tuple[tuple[float, float, float, float], ...]] = (
        (-0.06, -0.42, -0.30, 0.16),
        (-0.40, -0.30, -0.02, 0.20),
        (0.46, -0.28, 0.30, 0.22),
        (0.14, -0.14, 0.08, 0.54),
    )

    def beat_path(self, t: float, b0: float, energy: float) -> Point:
        """4/4 pattern of the right hand at frame t; b0 = frame of the first downbeat. -> out, up (arm lengths),
        vertical speed"""

        def place_at(t: float) -> tuple[float, float]:
            def fr(k: int) -> int:
                return math.floor(b0 + k * BEAT + 1e-6)

            k = math.floor((t - b0) / BEAT)
            k = k + 1 if t > fr(k + 1) else k
            u = clamp((t - fr(k)) / (fr(k + 1) - fr(k)))  # the ictus sits on the drawn frame, not between two frames
            ox, oy, tx, ty = self.PATTERN[k % 4]
            nx, ny, _tx, _ty = self.PATTERN[(k + 1) % 4]
            g = 0.60 + 0.55 * energy
            hard = clamp(0.25 + 0.6 * energy)
            r = 0.46

            def h(v: float) -> float:
                # rises fast off the ictus, hangs, falls with growing speed
                return (1 - hard) * math.sin(math.pi / 2 * v) + hard * (1 - (1 - v) ** 2)

            if u < r:
                v = u / r
                y = oy + (ty - oy) * h(v)
                xx = ox + (tx - ox) * ease(v, "soft")
            else:
                v = (1 - u) / (1 - r)
                y = ny + (ty - ny) * h(v)
                xx = tx + (nx - tx) * ease(1 - v, "soft")
            mid = -0.18
            return xx * g, mid + (y - mid) * g

        x, y = place_at(t)
        return x, y, (place_at(t + 0.6)[1] - place_at(t - 0.6)[1]) / 1.2

    def conduct(
        self,
        start_bar: float,
        bars: int = 4,
        energy: float = 0.6,
        left: str = "auto",
        sd: str = "R",
        release: bool = True,
    ) -> list[int]:
        """4/4 with a real beat pattern: 1 down, 2 across, 3 out, 4 up; every ictus is the lowest, fastest-turning point
        and lies on the drawn frame of its beat.
        energy 0..1.2: size, sharpness and how much the body goes along. left: 'rest','sustain','mirror' or 'auto'.
        Starts with a preparatory beat before the bar. -> list of beat frames"""
        b0 = bar(start_bar)
        beats = [math.floor(b0 + k * BEAT + 1e-6) for k in range(4 * bars + 1)]
        end = beats[-1]
        e = energy
        left = ("rest" if e < 0.4 else "sustain" if e < 0.8 else "mirror") if left == "auto" else left
        o = OTHER[sd]
        m = 1 if sd == "L" else -1
        i0, i1 = b0 - 1.9 * BEAT, b0 - 0.62 * BEAT
        u = end if release else None

        def place_at(t: float) -> Point:
            return self.beat_path(min(t, end + BEAT), b0, e)

        def at(t: float) -> Point:
            x, y, _v = place_at(t)
            return (x + 0.02, 0.66 + 0.05 * e - 0.10 * abs(x) - 0.10 * max(y, 0), y)

        def fing(t: float) -> Point:
            x, _y, v = place_at(t - 1.3)
            return (-0.18 + 0.25 * x, 1.0, clamp(0.12 - v * 3.4 * (0.7 + 0.5 * e), -0.42, 0.62))

        _ = self.arm(
            sd=sd,
            fn=self.target(
                at=at,
                elbow=lambda t: (0.62, -0.22, -0.85 + 0.35 * place_at(t)[1]),
                fingers=fing,
                palm=(-0.42, -0.05, -1.0),
                space="body",
            ),
            start=i0,
            end=i1,
            e="soft",
            until=u,
            out=20,
            lag=0.4,
            lock=True,
        )
        _ = self.hand(sd, "baton", i0, i1)
        if left == "mirror":

            def at2(t: float) -> Point:
                x, y, z = at(t - 0.6)
                return (x * 0.92, y * 0.96, z * 0.92 - 0.03)

            def fing2(t: float) -> Point:
                x, y, z = fing(t - 0.8)
                return (x, y, z * 0.8 + 0.06)

            _ = self.arm(
                sd=o,
                fn=self.target(at2, (0.62, -0.22, -0.85), fing2, (-0.45, -0.05, -1.0), space="body"),
                start=i0 + 3,
                end=i1 + 3,
                e="soft",
                until=u,
                out=22,
                lag=0.6,
            )
            _ = self.hand(o, "open", i0, i1, until=u)
        elif left == "sustain":

            def ph(t: float) -> float:
                return 0.5 - 0.5 * math.cos(2 * math.pi * (t - b0) / (2 * BAR))

            _ = self.arm(
                sd=o,
                fn=self.target(
                    at=lambda t: (0.16 + 0.16 * ph(t), 0.66, -0.30 + 0.34 * ph(t)),
                    elbow=(0.9, -0.2, -0.65),
                    fingers=lambda t: (0.05 + 0.15 * ph(t), 0.95, 0.20 + 0.35 * ph(t)),
                    palm=lambda t: (-0.35, 0.25, 0.90 - 0.2 * ph(t)),
                    space="body",
                ),
                start=i0 + 4,
                end=i1 + 8,
                until=u,
                out=24,
            )
            _ = self.hand(o, "elegant", i0, i1 + 6, until=u)
        else:
            _ = self.arm(
                sd=o,
                fn=self.target((-0.50, 0.46, -0.52), (0.75, -0.35, -0.55), (-0.95, 0.25, -0.10), (-0.10, -0.35, -0.92)),
                start=i0 + 2,
                end=i1 + 8,
                until=u,
                out=24,
            )
            _ = self.hand(o, "elegant", i0, i1 + 6, until=u)

        def pu(t: float, k: float = 3.2) -> float:
            """pulse on each ictus"""
            return sum(math.exp(-(((t - f) / k) ** 2)) * (1.0 if i % 4 == 0 else 0.55) for i, f in enumerate(beats))

        def ad(ch: str, fn: Callable[[float], float]) -> None:
            self.add(ch, fn, i0, end + 14 if release else None, 10)

        ad("hips.up", lambda t: -(0.004 + 0.013 * e) * pu(t))
        ad("spine.pitch", lambda t: (0.5 + 2.6 * e) * pu(t - 1) - 0.8 * e)
        ad("chest.pitch", lambda t: (0.6 + 3.2 * e) * pu(t - 1.6) - 1.2 * e)
        ad("head.pitch", lambda t: (0.8 + 3.4 * e) * pu(t - 2.6) - 1.5 * e)
        # the shoulder follows the hand across
        ad("chest.yaw", lambda t: m * (9 * e + 2) * place_at(t - 1)[0])
        ad("spine.yaw", lambda t: m * (5 * e + 1) * place_at(t - 0.5)[0])
        ad("hips.side", lambda t: m * (0.004 + 0.016 * e) * place_at(t + 1)[0])
        ad("head.yaw", lambda t: 4 * m * e * place_at(t - 3)[0])
        self.hits += beats[:-1]
        return beats[:-1]

    def command(
        self,
        start_bar: float,
        bars: int = 3,
        size: float = 1.0,
        sd: str = "R",
        left: bool = True,
        lead: float = 2.2,
        tail: float | None = None,
    ) -> list[int]:
        """She does not beat time, she commands: few movements, each one a pose that lands on its beat and is held. In
        every bar the hand with the baton strikes on 1 and sweeps wide open on 3, gliding on upwards through 4;
        the other hand is still while that one speaks and answers on 2 with a line of its own: it opens, offers, and
        closes again during 4. One hand moves, one hand rests; hips and chest begin, the head looks first.
        lead: beats of preparation before the first downbeat; tail: frame from which the arms are released to later
        layers. -> list of beat frames"""
        b0 = bar(start_bar)
        beats = [math.floor(b0 + k * BEAT + 1e-6) for k in range(4 * bars + 1)]

        def pose(key: Stroke, f: float, go: float | None = None) -> Stroke:
            """size opens or closes the poses, never the timing"""
            x, y, z = key.at
            return replace(key, at=(x * (size if x > 0.3 else 1), y, z), f=f, go=go)

        i0 = int(b0 - lead * BEAT)
        b = beats[0]
        rs = [
            replace(pose(Call.LOW, i0), hand="baton"),
            replace(pose(Call.HIGH, b - 10, i0), via=[(0.36, 0.40, -0.50), (0.60, 0.52, 0.15)]),
        ]
        ls = [pose(Call.REST, i0)]
        ys = [replace(Trunk.LOW, f=i0), replace(Trunk.HIGH, f=b - 10, go=i0)]
        for n in range(bars):
            one, two, three, four, nx = beats[4 * n : 4 * n + 5]
            rs += [
                pose(Call.STRIKE, one, one - 9),
                pose(Call.SWEEP, three, three - 11),
                pose(Call.HIGH, nx - 10, three + 2),
            ]
            ls += [pose(Call.OFFER, two, two - 10), pose(Call.REST, nx + 2, four + 1)]
            ys += [
                replace(Trunk.STRIKE, f=one, go=one - 9),
                *([replace(Trunk.OFFER, f=two, go=two - 9)] if left else []),
                replace(Trunk.SWEEP, f=three, go=three - 10),
                replace(Trunk.HIGH, f=nx - 10, go=three + 2),
            ]
        if sd == "L":
            ys = [_mirrored(y) for y in ys]
        _ = self.gesture(sd, rs, until=tail, out=20, body=0.7 * size)
        if left:
            _ = self.gesture(OTHER[sd], ls, until=tail, out=24, body=0.4 * size, seed=9)
        _ = self.sway(ys, until=tail, out=24)
        self.hits += beats[:-1]
        return beats[:-1]

    # ------------------------------------------------------------ gestures made of strokes and holds
    def gesture(
        self,
        sd: str,
        keys: Sequence[Stroke],
        start: float | None = None,
        until: float | None = None,
        out: float = 24,
        body: float = 1.0,
        space: str = "body",
        drag: float = 1.0,
        seed: int = 0,
    ) -> list[int]:
        """An arm as strokes and holds. keys, in order: Stroke(f=frame of arrival, at=(out,forward,up), go=frame of
        departure (default 11 before the arrival), via=[points the hand passes], el=elbow pole, roll=, flex=, dev= (see
        wristed),
        hand=finger pose, snap=0..1.5 how hard the stroke is: 0 an even glide, 1 slow start, late rush, short stop on f
        (default by its direction: blows and thrusts 1, sweeps .65, what rises .45), ant=.06 share of the way it first
        draws back,
        pre=frames before `go` in which the drawing back begins (default: half of the hold before, at most 5), over=.045
        swings past the end, drift=(out,forward,up) how far it glides on during the hold, skew: another name for snap
        (above .9 harder, below softer)). The first key is the pose it starts from.
        The turning point of every stroke lies on f. The hand travels on arcs round the shoulder, the elbow leads, the
        wrist follows, the fingers come last; body: how much hips, chest and head stay with the hand while it is held.
        Winding up, weight, shoulders and the echo of the stop come by themselves (Actor.flow). -> arrival frames"""
        ks = _resolved(keys)
        m = 1 if sd == "L" else -1
        seg = [_Arc(a, b, *_line([a.at, *b.via, b.at])) for a, b in itertools.pairwise(ks)]
        t0 = ks[0].f if start is None else start
        how = [
            _temper(
                arc=arc,
                since=arc.a.f if i else arc.a.f - 10.0,
                hold=seg[i + 1].b.go - arc.b.f if i + 1 < len(seg) else 99.0,
            )
            for i, arc in enumerate(seg)
        ]

        def where(t: float) -> tuple[int, float]:
            """-> segment, share of the way (0..1 plus overshoot)"""
            i = 0
            for j, arc in enumerate(seg):
                if t >= arc.b.go:
                    i = j
            b = seg[i].b
            return i, (t - b.go) / max(b.f - b.go, 1e-6)

        def way(i: int, t: float) -> F64:
            """stroke i alone, relative to its goal: before f what is still to come, after it the swing back and the
            slow glide of a hand that is held"""
            _a, b, c, ls, e = seg[i]
            q = how[i]
            dt = t - b.f
            if dt < 0:
                w = (1 + q.over) * shape((t - b.go) / max(b.f - b.go, 1e-6), q.a, q.b)
                return (c(w) if w <= 1 else c(1.0) + e * ls * (w - 1)) - c(1.0)
            n = (seg[i + 1].b.go - b.f) if i + 1 < len(seg) else 60.0
            g = np.array(b.drift, float) if b.drift is not None else e * 0.034 + np.array([0, 0, -0.022])
            return e * ls * q.over * ring(dt, 4.4) + g * (1 - math.exp(-dt / max(0.45 * n, 6.0)))

        known: dict[float, F64] = {}

        def place_at(t: float) -> F64:
            if (p := known.get(t)) is not None:
                return p
            if not seg:
                return np.array(ks[0].at, float)
            i, u = where(t)
            p = seg[i].c(1.0) + way(i, t)
            if i and u < 1:
                p = p + way(i - 1, t) * (1 - ease(u / 0.7, "soft"))  # the hold before is left without a jolt
            for q in how[i : i + 2]:
                if q.t0 < t < q.t1:
                    x = ((t - q.t0) / (q.t1 - q.t0)) ** 0.9
                    g = math.sin(math.pi * x) ** 2
                    p = p + q.back * g + q.loop * math.sin(2 * math.pi * x) * min(1.0, 1.6 * g)
            br = min(1.0, abs(u - 0.5) * 2) if u < 1 else 1.0
            p = known[t] = p + br * np.array(
                [
                    0.006 * wob(t, seed + 61 + m, 47),
                    0.006 * wob(t, seed + 63 + m, 53),
                    0.009 * wob(t, seed + 65 + m, 61),
                ]
            )
            return p

        def passing(values: Sequence[float] | Sequence[Point], t: float) -> F64:
            """a value of the keys at frame t, carried on from stroke to stroke"""
            v = np.asarray(values[0], float)
            for (_a, b, *_), goal, q in zip(seg, values[1:], how, strict=True):
                if t > b.go:
                    v = v + (np.asarray(goal, float) - v) * shape(
                        u=(t - b.go) / max(b.f - b.go, 1e-6), a=q.a - 0.4, b=q.b + 0.1
                    )
            return v

        rolls, flexes, devs = [k.roll for k in ks], [k.flex for k in ks], [k.dev for k in ks]
        els = [k.el for k in ks]

        def vel(t: float) -> F64:
            return place_at(t + 0.5) - place_at(t - 0.5)

        def drawn(t: float) -> F64:
            # speed of the wrist some moments ago: the hand hangs behind the wrist like a brush, and when the wrist
            # stops
            # it swings a little past
            return sum((w * vel(t - j) for j, w in enumerate(_HK)), np.zeros(3)) * 1.3

        def soft(x: float, most: float) -> float:
            return most * math.tanh(x / most)

        def flex(t: float) -> float:
            v = drawn(t)
            r = rad(float(passing(rolls, t - 1.8)))
            return float(passing(flexes, t - 2.6)) + drag * soft(210 * (v[2] * math.sin(r) - v[0] * math.cos(r)), 24.0)

        def dev(t: float) -> float:
            v = drawn(t)
            r = rad(float(passing(rolls, t - 1.8)))
            return float(passing(devs, t - 2.3)) - drag * soft(130 * v[2] * math.cos(r), 14.0)

        fn = self.wristed(
            at=place_at,
            elbow=lambda t: passing(els, t + 2.4),
            roll=lambda t: float(passing(rolls, t - 1.5)),
            flex=flex,
            dev=dev,
            space=space,
        )
        first = ks[0].f
        _ = self.arm(
            sd=sd,
            fn=replace(fn, own=True),
            start=t0 - (1 if start is None else 0),
            end=t0 if start is None else first,
            e="io",
            until=until,
            out=out,
            lag=0.0 if start is None else 0.5,
        )
        if ks[0].hand:
            _ = self.hand(sd, ks[0].hand, t0 - 1, t0, until=until, out=out)
        for _a, b, *_ in seg:
            if b.hand:
                _ = self.hand(sd, b.hand, b.go + 0.25 * (b.f - b.go), b.f + 2.5, "io", until=until, out=out)
        if body and seg:
            x0, z0 = 0.25, -0.60

            def way_x(t: float) -> float:
                return float(place_at(t)[0]) - x0

            def way_z(t: float) -> float:
                return float(place_at(t)[2]) - z0

            a0, a1 = t0 - (14 if start is None else 0), t0 if start is None else first
            k = body

            def ad(ch: str, g: Callable[[float], float]) -> None:
                o1 = None if until is None else until + out
                _ = self.ly(ch, g, a0, max(a1, a0 + 1), "soft", until, o1, "soft", True)

            ad("hips.side", lambda t: m * 0.016 * k * way_x(t + 3))
            ad("hips.up", lambda t: 0.0050 * k * way_z(t + 2))
            ad("hips.yaw", lambda t: m * 1.8 * k * way_x(t + 2))
            ad("hips.roll", lambda t: -m * 1.1 * k * way_x(t + 3))
            ad("spine.yaw", lambda t: m * 3.4 * k * way_x(t + 0.6))
            ad("chest.yaw", lambda t: m * 5.0 * k * way_x(t - 0.6))
            ad("chest.roll", lambda t: -m * (2.2 * way_z(t - 0.3) - 0.8 * way_x(t - 0.3)) * k)
            ad("spine.pitch", lambda t: -1.6 * k * way_z(t))
            ad("chest.pitch", lambda t: -2.2 * k * way_z(t - 1))
            ad("neck.yaw", lambda t: m * 1.4 * k * way_x(t - 2))
            ad("head.yaw", lambda t: m * 2.6 * k * way_x(t - 3))
            ad("head.pitch", lambda t: -1.6 * k * way_z(t - 2.6))
            for arc in seg:  # she breathes in before a stroke and lets the weight down with it
                self._breathe_in(arc.b.go, arc.b.f, min(1.0, arc.length / 0.9) * k)
        hits = [int(arc.b.f) for arc in seg]
        self.hits += hits
        return hits

    def _breathe_in(self, g0: float, g1: float, h: float) -> None:
        self.add(
            ch="hips.up",
            fn=lambda t: (
                h * (0.0035 * math.exp(-(((t - g0 - 1) / 4.0) ** 2)) - 0.0045 * math.exp(-(((t - g1 - 2) / 5.0) ** 2)))
            ),
            start=g0 - 14,
            end=g1 + 22,
            fade=8,
        )
        self.add(
            ch="chest.pitch",
            fn=lambda t: (
                h * (-1.3 * math.exp(-(((t - g0 - 1.5) / 4.5) ** 2)) + 0.7 * math.exp(-(((t - g1 - 2.5) / 5.0) ** 2)))
            ),
            start=g0 - 14,
            end=g1 + 22,
            fade=8,
        )

    def beats(
        self,
        hits: Sequence[float],
        sd: str = "R",
        at: Point = (0.20, 0.36, 0.62),
        size: float = 0.17,
        start: float | None = None,
        until: float | None = None,
        out: float = 20,
        el: Point = (0.55, -0.48, -0.68),
        roll: float = 40,
        flex: float = 6,
        dev: float = -22,
        loop: float = 0.75,
        snap: float = 1.0,
        hand: str = "baton",
        rise: Point = (0.0, 0.0, 0.0),
    ) -> list[int]:
        """Small beats at the frames `hits` (any distances): the hand springs off every hit, floats up in a loop, hangs,
        and falls into the next one with growing speed; never up and down on one line, no two loops alike, long gaps
        give larger ones.
        at: where the hits lie, size: how high it springs (arm lengths, for a gap of one beat), loop: how round,
        rise=(out,forward,up): how far the place of the hits travels from the first to the last. The trunk, the wrist
        and the baton answer by themselves. -> the hits"""
        hs = [float(h) for h in hits]
        a = hs[0] - BEAT * 1.1 if start is None else start
        xs = [a, *hs]
        n = len(xs)
        gs = [y - x for x, y in itertools.pairwise(xs)] + [1.4 * BEAT]
        big = [size * clamp((g / BEAT) ** 0.6, 0.45, 1.5) * (1 + 0.16 * wob(x, 51, 23)) for g, x in zip(gs, xs)]

        def place_at(t: float) -> Point:
            k = max(0, min(n - 1, sum(1 for x in xs if x <= t) - 1))
            g = gs[k]
            b = big[k]
            w = clamp((t - xs[k]) / g)
            fall = min(0.52, (4.6 + 1.2 * (1 - snap)) / g)
            top = 1 - fall
            if k == 0:  # the first one is a preparation: it rises from rest
                h = ease(w / top, "sine") * (1.0 if w < top else 1 - ((w - top) / fall) ** 2.2)
            elif w < top:
                v = w / top
                h = (1 - (1 - v) ** 2.6) * (1 + 0.06 * math.sin(math.pi * v))
            else:
                h = 1 - ((w - top) / fall) ** (2.0 + 0.5 * snap)
            if k == n - 1:
                h = 0.62 * (1 - math.exp(-(t - xs[k]) / 3.2))  # after the last one it springs up once and stays
            z = 1.0 if (k + (0 if sd == "R" else 1)) % 2 else -1.0
            q = (
                (math.sin(math.pi * w) if k < n - 1 else 0.55 * (1 - math.exp(-(t - xs[k]) / 5.0)))
                * z
                * loop
                * b
                * 0.62
            )
            c = math.sin(2 * math.pi * w) * 0.20 * loop * b if k < n - 1 else 0.0
            r = clamp((t - hs[0]) / max(hs[-1] - hs[0], 1.0))
            j = 0.020 * math.sin(2.4 * k)
            return (at[0] + q + j + rise[0] * r, at[1] - 0.42 * b * h + c + rise[1] * r, at[2] + b * h + rise[2] * r)

        def flex_at(t: float) -> float:
            return lerp(
                a=flex + 13,
                b=flex - 10,
                u=clamp(
                    (place_at(t - 1.2)[2] - at[2] - rise[2] * clamp((t - hs[0]) / max(hs[-1] - hs[0], 1.0))) / size
                ),
            )

        _ = self.hand(sd, hand, a - 3, a + 2, until=until, out=out)
        _ = self.arm(
            sd=sd,
            fn=self.wristed(place_at, el, roll=roll, flex=flex_at, dev=dev),
            start=a - 8,
            end=a,
            e="soft",
            until=until,
            out=out,
            lock=True,
        )
        self.hits += [int(h) for h in hs]
        return [int(h) for h in hs]

    def sway(
        self, keys: Sequence[Sway], start: float | None = None, until: float | None = None, out: float = 24
    ) -> list[int]:
        """The same for the body: poses it moves through, on top of whatever runs below. keys: Sway(f=arrival,
        go=departure, side=, fwd=, up= in metres, hips=, torso=, face=(pitch,roll,yaw), late=frames the head stays
        behind (minus: it looks first)).
        What a key does not name stays as it was. The hips begin, spine and chest follow, the head comes last or looks
        first; after the landing everything settles a little further."""
        cur = {"hips.side": 0.0, "hips.fwd": 0.0, "hips.up": 0.0}
        cur |= {f"{b}.{x}": 0.0 for b in ("hips", "spine", "chest", "neck", "head") for x in ROT}
        ks: list[_Place] = []
        for k in keys:
            cur = cur.copy()
            for n, shift in (("side", k.side), ("fwd", k.fwd), ("up", k.up)):
                if shift is not None:
                    cur["hips." + n] = shift
            for parts, turn in (((("hips", 1.0),), k.hips), (TORSO, k.torso), (FACE, k.face)):
                if turn is not None:
                    for b, w in parts:
                        for x, v in zip(ROT, turn, strict=True):
                            cur[f"{b}.{x}"] = v * w
            ks.append(
                _Place(
                    f=k.f,
                    go=k.f - 12 if k.go is None else k.go,
                    v=cur,
                    late=k.late,
                    over=k.over / 0.05,
                    skew=k.skew,
                )
            )
        first = ks[0]
        if len(ks) > 1:
            self._staged.append((ks[1].go, ks[-1].f + 6 if until is None else min(until, ks[-1].f + 6)))
        t0 = first.f if start is None else start

        def through(c: str) -> Callable[[float], float]:
            b, turn = c.split(".")
            g, o = CHAIN[b]
            lim = 0.004 if turn in ("side", "fwd", "up") else 1.7

            def fn(t: float) -> float:
                v = first.v[c]
                for a, k in itertools.pairwise(ks):
                    d = k.v[c] - a.v[c]
                    if not d:
                        continue
                    ds = max(k.f - k.go, 1e-6)
                    q = t - (g - 0.6) * _stretch(ds) - (k.late if b in ("neck", "head") else 0.0)
                    if q >= k.go:
                        ov = min(1.2 * o * k.over, lim / abs(d))
                        n = 1.6 * (k.skew - 0.88)
                        v += d * (
                            (1 + ov) * shape((q - k.go) / ds, 2.1 + n, 2.4 - n)
                            if q < k.f
                            else 1.0
                            + ov * ring(q - k.f, 5.4)
                            + min(0.12, (0.004 if lim < 0.1 else 1.6) / abs(d)) * (1 - math.exp(-(q - k.f) / 22.0))
                        )
                return v

            return fn

        for c, v0 in first.v.items():
            if abs(v0) < 1e-9 and all(abs(k.v[c] - v0) < 1e-9 for k in ks):
                continue
            o1 = None if until is None else until + out
            _ = self.ly(c, through(c), t0 - 1, t0, "soft", until, o1, "soft", True)
        return [int(k.f) for k in ks[1:]]

    def weight(
        self,
        sd: str,
        start: float,
        end: float,
        amount: float = 1.0,
        until: float | None = None,
        out: float = 30,
        e: Ease = "sine",
    ) -> int:
        """Contrapposto: the weight goes over one foot. The hip on that side comes up and out, the other knee lets go,
        the shoulders answer the other way, the head stays."""
        m = 1 if sd == "L" else -1
        k = amount
        o1 = None if until is None else until + out
        # whoever says where her weight is, says it alone
        if own := self._poised:
            start = end = min(start, 1e8)
        else:
            self._wt = min(self._wt, start)

        def until_moved(v: float) -> Callable[[float], float]:
            return lambda t: v if t < self._wt else 0.0

        for ch, v, lg in (
            ("hips.side", m * 0.030 * k, 0),
            ("hips.up", -0.009 * k, 0),
            ("hips.roll", -m * 3.6 * k, 0),
            ("hips.yaw", -m * 3.0 * k, 1),
            ("spine.roll", m * 2.4 * k, 2),
            ("chest.roll", m * 2.2 * k, 3.5),
            ("chest.yaw", m * 1.6 * k, 3),
            ("neck.roll", -m * 0.9 * k, 5),
            ("head.roll", -m * 0.6 * k, 6),
        ):
            _ = self.ly(ch, until_moved(v) if own else v, start, end, e, until, o1, e, True, lg)
        return int(end)

    def echo(
        self,
        f: float,
        k: float = 1.0,
        dir: Point = (0.0, 0.6, -1.0),
        tau: float = 5.0,
        period: float = 13.0,
    ) -> int:
        """A blow goes through her at frame f, also one that does not come from her own hands (a landing, a gust, a
        door): the body is carried on along dir=(to her left, forward, up), springs back and is still after some fifteen
        frames; hips first,
        head last, so hair and cloth swing from it by themselves. k: how hard (1 = about a centimetre at the hips and
        four degrees in the chest). What her own hands do echoes without this."""
        x, y, z = dir

        def shaken(size: float, lag: float) -> Callable[[float], float]:
            return lambda t: (
                size * (math.exp(-max(t - f - lag, 0.0) / tau) * math.sin(2 * math.pi * max(t - f - lag, 0.0) / period))
            )

        a, b = f - 0.5, f + 6 * tau
        for ch, g, lag in (
            ("hips.side", 0.013 * x, 0.0),
            ("hips.fwd", 0.013 * y, 0.0),
            ("hips.up", 0.015 * min(z, 0.0), 0.0),
            ("hips.yaw", 2.4 * x, 0.0),
            ("spine.pitch", 1.9 * (y - z) * 0.6, 0.7),
            ("chest.pitch", 3.4 * (y - z) * 0.6, 1.4),
            ("spine.roll", -1.6 * x, 0.7),
            ("chest.yaw", 3.6 * x, 1.4),
            ("neck.pitch", -1.3 * (y - z) * 0.6, 2.4),
            ("head.pitch", 2.6 * (y - z) * 0.6, 3.4),
            ("head.roll", 1.6 * x, 3.4),
        ):
            if abs(g) > 1e-9:
                _ = self.ly(ch, shaken(g * k, lag), a, a, "lin", b, b + 6, "soft", True)
        return int(f)

    def poise(
        self,
        sd: str = "R",
        fwd: float = 0.075,
        wide: float = 0.012,
        toe: float = 20.0,
        frame: float | None = None,
        back: float = 9.0,
        weight: float = 0.5,
    ) -> None:
        """How she stands when she stands: one foot a little in front and turned out, its heel near the arch of the
        other one. Two parallel boots belong to a doll. Changes the feet of the last place() without a step (or of the
        pose from `frame` on).
        weight: how much of her weight rests on the foot behind (see weight(); a call of weight() for the same time
        takes its place)."""
        for q in "LR":
            ps = self.plants[q][-1] if frame is None else [p for p in self.plants[q] if p.t <= frame][-1]
            m = 1 if q == "L" else -1
            y = ps.yaw - m * 5.0
            f = rot(0, 0, y) @ Vector((m * wide if q == sd else m * 0.004, -fwd if q == sd else 0.012, 0))
            g = ps.pos + f
            g.z = self.ground(g.x, g.y)
            ps.pos = g
            ps.yaw = y + m * (toe if q == sd else back)
        if weight:
            self._poised = True
            _ = self.weight(
                sd="L" if sd == "R" else "R",
                start=-1e9 if frame is None else frame,
                end=-1e9 if frame is None else frame,
                amount=weight,
            )
            self._poised = False
        self.forget()

    def spread_arms(
        self,
        start: float,
        end: float,
        height: float = 0.0,
        until: float | None = None,
        out: float = 30,
        hand: str = "open",
    ) -> int:
        """Gather, then open both arms to the world, palms forward and up, chest rising. height: 0 = shoulder level, .6
        = high V, -.4 = low and welcoming. -> frame of the full spread"""
        d = end - start
        land = start + 0.20 * d + (end + 1 - start - 0.20 * d) / 0.70
        _ = self.pose(
            start=start,
            end=start + 0.34 * d,
            up=-0.030,
            fwd=-0.010,
            torso=(9, 0, 2),
            face=(8, 0, 0),
            e="soft",
            until=land,
            out=2,
        )
        _ = self.pose(
            start=start + 0.20 * d,
            end=land,
            up=0.006,
            fwd=0.018,
            side=-0.014,
            hips=(-1, 2, -3),
            torso=(-10, -2, -4),
            face=(-9, 1, 3),
            e="land",
            until=until,
            out=out,
        )

        def c(h: float) -> float:
            return math.sqrt(max(0.05, 0.93 - h**2))

        for q, lg, h in (("R", 0.0, height + 0.05), ("L", 0.09 * d + 1.0, height - 0.05)):
            _ = self.gesture(
                sd=q,
                keys=[
                    Stroke(
                        f=start + 0.36 * d + lg,
                        at=(0.04, 0.50, -0.66),
                        el=(0.85, -0.45, -0.25),
                        roll=10,
                        flex=10,
                        hand="elegant",
                    ),
                    Stroke(
                        f=end + lg,
                        go=start + 0.24 * d + lg,
                        at=(0.90 * c(h), 0.30 * c(h), h),
                        via=[(0.34, 0.74, -0.34 + 0.30 * h)],
                        el=(0.45, -0.50, -0.75),
                        roll=-48,
                        flex=-8,
                        hand=hand,
                        ant=0,
                        over=0.02,
                        drift=(0, -0.02, 0.03),
                    ),
                ],
                start=start + lg,
                until=until,
                out=out,
                body=0.0,
                seed=3 if q == "L" else 0,
            )  # one hand leads and stands a little higher, the weight goes to that side: open arms, not a cross
        return int(end)

    # ------------------------------------------------------------ contact with the world
    def _reach(self, sd: str, frame: float, w: Vector, limit: float = 0.93, mx: float = 20.0) -> tuple[float, float]:
        """Torso pitch and forward shift that bring a world wrist point within reach."""

        def d(p: float, f: float) -> float:
            qs = rot(p * 0.42) @ rot(p * 0.58)
            r, y = self.root(frame)
            q = rot(0, 0, y).inverted() @ (w - r)
            h = self.h
            o = Vector((self.val("hips.side", frame), -self.val("hips.fwd", frame) - f, self.val("hips.up", frame)))
            s = h["spine"] + o + rot(p * 0.42) @ (h["chest"] - h["spine"]) + qs @ (h[f"upperarm.{sd}"] - h["chest"])
            return (q - s).length / self.armlen

        for k in range(21):
            u = k / 20
            if d(mx * u, 0.10 * u) <= limit:
                return mx * u, 0.10 * u
        return mx, 0.10

    def _make_contact(
        self,
        frame: float,
        sd: str,
        finger: str,
        p: Vector,
        ls: dict[str, Layer[Value]],
        steps: dict[str, float],
        tol: float = 0.003,
        n: int = 16,
    ) -> float:
        """Lean / sink a little further (layers ls, increments per step) until the finger tip really is at p."""
        best = math.inf
        kept: dict[str, Value] = {}
        for _ in range(n):
            self.forget()
            er = (self.fingertip(frame, sd, finger) - p).length
            if er < best - 1e-5:
                best = er
                kept = {c: item.v for c, item in ls.items()}
            if er < tol:
                return er
            for c, item in ls.items():
                if c in steps and not callable(item.v):
                    item.v = item.v + steps[c]
        for c, v in kept.items():
            ls[c].v = v
        self.forget()
        if best > 0.012:
            say(
                f"contact at frame {frame}: the finger tip stays {best * 100:.0f} cm short of the target.",
                "Bring her closer.",
            )
        return best

    def touch_forward(
        self,
        point: Vec,
        frame: float,
        start: float | None = None,
        normal: Vec | None = None,
        sd: str = "R",
        finger: str = "middle",
        until: float | None = None,
        out: float = 24,
        hand: str = "touch",
        up: float = 0.75,
        look: bool = True,
    ) -> int:
        """The finger tip meets `point` (world) exactly at `frame`: quick departure, slow careful arrival, then the hand
        gives a little. normal: surface normal towards her
        (default: from the point to her). The body leans in as far as needed. -> frame"""
        start = frame - 26 if start is None else start
        ps = Vector(xyz(point))
        r, y = self.root(frame)
        n = Vector(xyz(normal)) if normal is not None else (r - ps) * Vector((1, 1, 0))
        n.normalize()
        u = Vector((0, 0, 1))
        u = (u - n * u.dot(n)).normalized()
        f = (-n * (1 - up) + u * up).normalized()
        pl = (-n * up - u * (1 - up)).normalized()
        d = frame - start
        _ = self.hand(sd, hand, start + 0.25 * d, frame - 2, until=until, out=out)

        begin = start

        def at(t: float) -> Vector:
            g = 1 - ease((t - begin) / d, "out")
            return ps + n * (0.16 * g if t < frame else 0.0)

        wq = self.hand_q(sd, rot(0, 0, y).inverted() @ f, rot(0, 0, y).inverted() @ pl)
        w = ps - rot(0, 0, y) @ (wq @ self.tip_offset(sd, finger, frame))
        p, fw = self._reach(sd, frame, w)
        m = 1 if sd == "L" else -1
        fn = self.target(at, (0.75, -0.15, -0.65), f, pl, space="world", tip=finger)
        _ = self.arm(
            sd=sd,
            fn=self.target((0.0, 0.42, -0.42), (0.75, -0.4, -0.5), (-0.15, 0.75, 0.35), (-0.4, 0.7, -0.5)),
            start=start,
            end=start + 0.5 * d,
            e="soft",
            until=frame,
            out=2,
        )
        _ = self.arm(sd, fn, start + 0.22 * d, frame - 3, "io", until=until, out=out, lock=True)
        _ = self.pose(start + 2, frame, torso=(p, 0, -m * 5), fwd=fw, e="io", until=until, out=out, lag=0.5)
        ls = self.last
        _ = self.pose(frame, frame + 10, face=(2, 0, 0), e="soft", until=until, out=out)
        if look:
            _ = self.look(ps, start - 4, start + 0.6 * d, until=until, out=out)
        _ = self._make_contact(frame, sd, finger, ps, ls, {"spine.pitch": 1.0, "chest.pitch": 1.4, "hips.fwd": 0.007})
        self.hits.append(int(frame))
        return int(frame)

    def write_line(
        self,
        stroke: Sequence[Vec],
        start: float,
        end: float,
        normal: Vec | None = None,
        sd: str = "R",
        finger: str = "index",
        tip: Vec | None = None,
        lead: float = 16,
        until: float | None = None,
        out: float = 22,
        hand: str | Fingers = "pointing",
        up: float = 0.45,
        wrist: Wrist | None = None,
    ) -> Track:
        """The finger tip (or the tip of a held tool: tip = offset vector from hold_prop) writes along world points; the
        pen slows down in corners. The line is drawn from `start` to `end`.
        wrist: Wrist(roll=,flex=,dev=,elbow=) places the hand the way a wrist works (see wristed) instead of by the
        directions of fingers and palm.
        -> function(t) -> world point on the stroke, so the ink can follow; self.hits gets start and end"""
        qs = (
            char_rig.smooth_path(np.array([xyz(p) for p in stroke], float), 160)
            if len(stroke) > 2
            else np.linspace(np.array(xyz(stroke[0]), float), np.array(xyz(stroke[-1]), float), 160)
        )
        d = np.linalg.norm(np.diff(qs, axis=0), axis=1)
        ts = np.diff(qs, axis=0) / (d[:, None] + 1e-9)
        k = np.r_[0, np.arccos(np.clip((ts[1:] * ts[:-1]).sum(1), -1, 1))]
        k = np.convolve(k, np.ones(9) / 9, "same") / (d.mean() + 1e-9)
        w = d * (1 + 0.05 * np.minimum(k, 40))
        x = np.r_[0, np.cumsum(w)]
        x /= x[-1]

        def ink(t: float) -> Vector:
            u = ease((t - start) / (end - start), "sine") * 0.7 + clamp((t - start) / (end - start)) * 0.3
            return Vector([float(np.interp(u, x, qs[:, i])) for i in range(3)])

        r, y = self.root(start)
        n = Vector(xyz(normal)) if normal is not None else (r - Vector(xyz(qs.mean(0)))) * Vector((1, 1, 0))
        n.normalize()
        u = Vector((0, 0, 1))
        f = (-n * (1 - up) + u * up).normalized()
        pl = (-n * up - u * (1 - up)).normalized()
        _ = self.hand(sd, hand, start - lead, start - 3, until=until or end + 2, out=out)
        o = self.tip_offset(sd, finger, start) if tip is None else Vector(xyz(tip))
        iq = rot(0, 0, y).inverted()

        def off(t: float) -> Vector:
            """how far the tip is from the surface before and after the line"""
            g = 1 - ease((t - start + lead) / lead, "out")
            z = ease((t - end) / 8, "soft")
            return n * (0.10 * g + 0.05 * z)

        def at(t: float) -> Vector:
            qh = self.hand_q(sd, iq @ f, iq @ pl)
            return ink(t) + off(t) - rot(0, 0, y) @ (qh @ o)

        ws = [at(start + (end - start) * q) for q in (0, 0.5, 1)]
        p, fw = max(self._reach(sd, start, w) for w in ws)
        fn = (
            self.target(at, (0.8, -0.1, -0.6), f, pl, space="world")
            if wrist is None
            else self.wristed(
                at=lambda t: ink(t) + off(t),
                elbow=wrist.elbow,
                roll=wrist.roll,
                flex=wrist.flex,
                dev=wrist.dev,
                shrug=wrist.shrug,
                space="world",
                tip=o,
            )
        )
        _ = self.arm(sd, fn, start - lead, start - 2, "io", until=until or end + 3, out=out, lock=True)
        _ = self.pose(start - lead, start, torso=(p, 0, 0), fwd=fw, until=until or end + 3, out=out)
        _ = self.look(ink, start - lead, start - 2, until=until or end + 4, out=out, w=0.8)
        self.hits += [int(start), int(end)]
        return ink

    def push_doors(
        self,
        contact: float,
        move: float,
        end: float,
        centre: Row,
        width: float = 1.1,
        z: float = 1.24,
        angle: float = 80.0,
        start: float | None = None,
        follow: float = 0.9,
        normal: Point = (0, 1, 0),
    ) -> Doors:
        """Two heavy leaves that open away from her. centre: world point (x,y) where they meet, she stands about .62 m
        before it, width: of one leaf, normal: from the door to her.
        Palms land on `contact`, the body loads, nothing moves until `move`, then the doors give and she walks in with
        them until `end`."""
        n = Vector((normal[0], normal[1], 0)).normalized()
        e = Vector((-n.y, n.x, 0))
        c = Vector((centre[0], centre[1], 0))
        begin = contact - 20 if start is None else start
        r0, y0 = self.root(begin)
        off = 0.19

        def ang(t: float) -> float:
            u = clamp((t - move) / (end - move))
            return angle * (u * u * (1.9 - 0.9 * u))  # slow break-away, then the mass runs

        her = rot(0, 0, y0) @ Vector((1, 0, 0))
        sg = 1 if e.dot(her) > 0 else -1  # e points to her left

        def leaf(sd: str, t: float) -> tuple[Vector, Vector]:
            """-> where the palm lies on its leaf, normal of the leaf"""
            m = (1 if sd == "L" else -1) * sg
            h = c + e * (m * width)
            a = rad(ang(t))
            d = (-e * m) * math.cos(a) - n * math.sin(a)
            nn = n * math.cos(a) + (-e * m) * math.sin(a)
            return h + d * (width - off) + Vector((0, 0, z)), nn

        def palm_on(sd: str) -> ArmPose:
            def at(t: float) -> Vector:
                p, nn = leaf(sd, t)
                g = 1 - ease((t - begin) / (contact - begin), "out")
                return p + nn * (0.030 + 0.14 * g) + Vector((0, 0, -0.066))

            return self.target(
                at=at,
                elbow=(0.85, -0.25, -0.45),
                fingers=lambda t: Vector((0, 0, 1)) + leaf(sd, t)[1] * 0.12,
                palm=lambda t: -leaf(sd, t)[1],
                space="world",
            )

        rel = move + 0.62 * (end - move)
        for sd in "LR":
            _ = self.arm(
                sd=sd,
                fn=self.target((0.0, 0.40, -0.40), (0.8, -0.4, -0.4), (-0.1, 0.5, 0.8), (-0.1, 0.9, -0.3)),
                start=begin,
                end=begin + 0.55 * (contact - begin),
                e="soft",
                until=contact + 1,
                out=2,
            )
            _ = self.arm(sd, palm_on(sd), begin + 0.25 * (contact - begin), contact, "io", until=rel, out=20, lock=True)
        _ = self.hand("LR", "press", begin, contact, until=rel, out=14)
        _ = self.pose(begin, contact, torso=(6, 0, 0), fwd=0.02, e="soft", until=end - 6, out=26)
        _ = self.pose(
            start=contact,
            end=move,
            up=-0.028,
            fwd=0.055,
            torso=(15, 0, 0),
            face=(-7, 0, 0),
            e="soft",
            until=move + 0.45 * (end - move),
            out=22,
        )
        ls = follow
        g = -n
        n_ = max(2, round((end - move) / BEAT))
        ts = (end - move) / n_

        def mv(t: float) -> float:
            return ls * ease((t - move) / (end - move), "sine")

        _ = self.ly("root.x", lambda t: r0.x + g.x * mv(t), move, move)
        _ = self.ly("root.y", lambda t: r0.y + g.y * mv(t), move, move)
        sd = "R"
        for k in range(1, n_ + 1):
            f = move + k * ts
            q = r0 + g * (mv(min(f + 0.5 * ts, end)) if k < n_ - 1 else ls - (0.03 if k < n_ else 0))
            p, fy = self.stand(sd, q, y0)
            self.step(sd, f - 0.78 * ts, f, p, fy, h=0.04)
            sd = OTHER[sd]
        self.hits += [int(contact), int(move)]
        return Doors(contact=int(contact), move=int(move), end=int(end), release=int(rel), angle=ang)

    def hold_petal(
        self,
        start: float,
        end: float,
        sd: str = "L",
        until: float | None = None,
        out: float = 28,
        height: float = 0.0,
        look: bool = True,
        gather: bool = True,
    ) -> int:
        """Open palm raised before the heart, eyes on it. palm(t,side) gives the world point where something may lie.
        -> frame when the hand is still"""
        m = 1 if sd == "L" else -1
        d = end - start
        _ = self.hand(sd, "cupped", start + 0.2 * d, end, until=until, out=out)
        _ = self.arm(
            sd=sd,
            fn=self.target((0.02, 0.42, -0.55), (0.75, -0.4, -0.55), (-0.1, 0.85, 0.1), (-0.55, 0.1, 0.8)),
            start=start,
            end=start + 0.5 * d,
            e="soft",
            until=end + 4,
            out=2,
        )
        _ = self.arm(
            sd=sd,
            fn=self.target(
                at=(-0.22, 0.66, -0.13 + height),
                elbow=(0.60, -0.25, -0.80),
                fingers=(-0.46, 0.86, 0.10),
                palm=(0.0, -0.16, 0.98),
            ),
            start=start + 0.22 * d,
            end=end,
            e="io",
            until=until,
            out=out,
        )
        _ = self.pose(start, end + 2, torso=(1.5, m * 1.5, -m * 3), face=(2, m * 3, -m * 2), until=until, out=out)
        if gather:
            o = OTHER[sd]
            _ = self.arm(o, self.hang(swing=4, bend=12, out=2), start, end, until=until, out=out)
        if look:
            _ = self.look(lambda t: self.palm(t, sd, fast=True), start + 0.1 * d, end - 2, until=until, out=out, w=0.9)
        self.hits.append(int(end))
        return int(end)

    def palm(self, t: float, sd: str = "L", lift: float = 0.012, fast: bool = False) -> Vector:
        """World point just above the middle of the palm."""
        f, p = self.hand0[sd]
        w = f * 0.062 + p * (0.018 + lift)
        if fast:  # used inside the gaze: arms only, no recursion through the head
            r, y = self.root(t)
            lk, self.looks = self.looks, []
            try:
                _rs, c = self.solve(t)
            finally:
                self.looks = lk
        else:
            _rs, c = self.solve(t)
            r, y = c.root
        q, h = c[f"hand.{sd}"]
        return r + rot(0, 0, y) @ (h + q @ w)

    def curtsy(self, start: float, end: float, depth: float = 1.0, hold: float = 0.18) -> tuple[int, int]:
        """One foot glides behind, the hands lift the skirt a little, head last down and last up. -> (deepest frame,
        end)"""
        d = end - start
        a = start + d * (0.5 - hold / 2)
        b = start + d * (0.5 + hold / 2)
        r, y = self.root(start)
        p, fy = self.stand("R", r, y, -0.075, -0.20 * depth)
        self.step("R", start + 0.06 * d, start + 0.34 * d, p, fy - 14, h=0.02, pitch=34 * depth)
        q, fz = self.stand("R", r, y)
        self.step("R", b + 0.12 * d, end - 0.04 * d, q, fz, h=0.02)
        _ = self.pose(
            start=start + 0.10 * d,
            end=a,
            up=-0.165 * depth,
            fwd=-0.016,
            side=0.014,
            torso=(16 * depth, 0, 0),
            face=(15 * depth, 0, 0),
            e="io",
            until=b,
            out=end - b,
            lag=1.3,
        )
        _ = self.arm(
            sd="LR",
            fn=self.target((0.22, 0.18, -0.88), (0.60, -0.75, -0.3), (0.10, 0.25, -0.95), (-0.90, -0.1, -0.2)),
            start=start,
            end=start + 0.24 * d,
            e="soft",
            until=a + 4,
            out=2,
        )
        _ = self.arm(
            sd="LR",
            fn=self.target((0.60, 0.22, -0.56), (0.55, -0.70, -0.5), (0.42, 0.20, -0.85), (-0.80, -0.1, -0.45)),
            start=start + 0.18 * d,
            end=a,
            e="io",
            until=b,
            out=end - b + 4,
        )
        self.grab("LR", start + 0.23 * d, b + 0.55 * (end - b))
        _ = self.hand("LR", "hold_cloth", start, start + 0.2 * d, until=b + 0.5 * (end - b), out=12)
        self.hits += [int(a), int(end)]
        return int(a), int(end)

    def grab(self, sides: str, f0: float, f1: float, group: str = "skirt") -> None:
        """The hand takes hold of the cloth next to it from f0 to f1; dyn.bake picks this up from the rig."""
        ls = json.loads(self.rig.get("grabs", "[]")) + [
            {"bone": f"hand.{q}", "f0": float(f0), "f1": float(f1), "group": group} for q in sides
        ]
        self.rig["grabs"] = json.dumps(ls)

    def sit_on_step(
        self,
        start: float,
        end: float,
        height: float = 0.38,
        back: float = 0.40,
        hands: bool = True,
        until: float | None = None,
        out: float = 34,
    ) -> tuple[int, int]:
        """Sit down on an edge behind her: she looks back a little, folds forward, lowers with control, then grows tall
        again. Give dyn.bake(floor=actor.step_floor(start,height)) so the skirt drapes over the step.
        -> (touch-down, upright)"""
        d = end - start
        t1 = start + 0.72 * d
        dz = -(self.h["hips"].z - (height + 0.115))
        _ = self.pose(start, start + 0.42 * d, torso=(20, 0, 0), face=(-6, 0, -12), e="soft")
        _ = self.ly("hips.up", dz, start + 0.10 * d, t1, "io", until, None if until is None else until + out)
        _ = self.ly(
            ch="hips.fwd",
            v=-back,
            t0=start + 0.05 * d,
            t1=t1 - 0.05 * d,
            e="io",
            o0=until,
            o1=None if until is None else until + out,
        )
        _ = self.pose(t1 - 0.08 * d, end, torso=(3, 0, 0), face=(2, 0, 0), hips=(-4, 0, 0), until=until, out=out)
        self.add(
            ch="hips.up",
            fn=lambda t: -0.012 * math.exp(-max(t - t1, 0) / 3.0) * math.sin(max(t - t1, 0) * 0.9),
            start=t1,
            end=end + 10,
            fade=1,
        )
        if hands:
            _ = self.arm(
                sd="L",
                fn=self.target((-0.33, 0.61, -0.515), (0.85, -0.3, -0.45), (-0.72, 0.68, -0.14), (-0.05, -0.35, -0.93)),
                start=start + 0.35 * d,
                end=end,
                until=until,
                out=out,
            )
            _ = self.arm(
                sd="R",
                fn=self.target((-0.29, 0.65, -0.465), (0.85, -0.3, -0.45), (-0.72, 0.68, -0.16), (-0.05, -0.35, -0.93)),
                start=start + 0.30 * d,
                end=end - 3,
                until=until,
                out=out,
            )
            _ = self.hand("LR", "elegant", start, end, until=until, out=out)
        self.hits += [int(t1), int(end)]
        return int(t1), int(end)

    def step_floor(self, frame: float, height: float, edge: float = 0.12) -> Callable[[F64], F64]:
        """Floor function for dyn.bake: floor in front, a step of `height` behind her that begins `edge` metres behind
        the ankles."""
        r, y = self.root(frame)
        b = rot(0, 0, y) @ Vector((0, 1, 0))
        g = self.ground(r.x, r.y)
        return lambda p: np.where((p[:, 0] - r.x) * b.x + (p[:, 1] - r.y) * b.y > edge, g + height, g)

    def kneel_and_pick_up(
        self,
        point: Vec,
        start: float,
        pick: float,
        end: float | None = None,
        sd: str = "R",
        finger: str = "index",
        rise: bool = True,
        keep: str = "hold",
        approach: bool = True,
    ) -> tuple[int, int]:
        """One step towards it and down on one knee, back long, the hand takes something small from the floor exactly at
        `pick`, she looks at it and rises. point: world.
        approach: she moves so that the thing lies beside her front foot (.27 m to the side, .38 m ahead); without it
        she bends as far as needed. -> (pick, end)"""
        ps = Vector(xyz(point))
        m = 1 if sd == "L" else -1
        o = OTHER[sd]
        end = pick + 44 if end is None else end
        r, y = self.root(start)
        d = pick - start
        k = start + 0.62 * d
        q = rot(0, 0, y)
        r1 = r.copy()
        if approach:
            v = ps - (r + q @ Vector((m * 0.27, -0.38, 0)))
            v.z = 0
            v = v if v.length < 0.75 else v * (0.75 / v.length)
            r1 = r + v
            for c, a in (("x", r1.x), ("y", r1.y)):
                _ = self.ly("root." + c, a, start + 0.02 * d, start + 0.60 * d, "io")
        r1.z = self.ground(r1.x, r1.y)
        far = (r1 - r).length
        p, fy = self.stand(o, r1, y, 0.012)
        self.step(o, start + 0.04 * d, start + 0.36 * d, p, fy, h=0.035 if far > 0.05 else 0.012)
        p, fy = self.stand(sd, r1, y, 0.02, -0.33)
        self.step(sd, start + 0.36 * d, start + 0.62 * d, p, fy, h=0.03, pitch=58)
        _ = self.pose(start, k, up=-0.50, fwd=0.02, side=-m * 0.012, e="io", torso=(8, 0, 0), face=(5, 0, 0))
        f = q @ Vector((m * 0.06, -0.22, -0.97))
        pl = q @ Vector((-m * 0.55, 0.70, -0.20))
        fn = self.target(
            at=lambda t: ps + Vector((0, 0, 0.12 * (1 - ease((t - start) / (pick - start), "out")) + 0.006)),
            elbow=(0.8, -0.25, -0.35),
            fingers=f,
            palm=pl,
            space="world",
            tip=finger,
            shrug=-7,
        )
        _ = self.pose(
            start=k - 0.20 * d,
            end=pick,
            up=-0.60,
            fwd=0.0,
            hips=(2, 0, 0),
            torso=(22, m * 13, -m * 8),
            face=(5, 0, 0),
            e="io",
            lag=0.4,
        )
        ls = self.last
        _ = self.arm(sd, fn, start + 0.38 * d, pick - 1, "io", until=pick + 3, out=16, lock=True)
        _ = self.hand(sd, "open", start + 0.3 * d, pick - 6)
        _ = self.hand(sd, "pinch", pick - 5, pick + 1, "soft")
        _ = self.arm(
            sd=o,
            fn=self.target((0.02, 0.62, -0.66), (0.9, -0.2, -0.4), (-0.35, 0.85, -0.35), (-0.1, -0.3, -0.95)),
            start=start + 0.2 * d,
            end=k + 4,
            until=pick + 10,
            out=20,
        )
        _ = self.look(ps, start, k, until=pick + 6, out=14)
        _ = self._make_contact(
            frame=pick,
            sd=sd,
            finger=finger,
            p=ps + Vector((0, 0, 0.006)),
            ls=ls,
            steps={"hips.up": -0.007, "hips.pitch": 0.5, "spine.pitch": 1.0, "chest.pitch": 1.3},
            n=16 if approach else 26,
        )
        if rise:
            t = pick + 5
            _ = self.pose(t, end, up=0.0, fwd=0.0, side=0.0, hips=(0, 0, 0), torso=(2, 0, 0), face=(4, 0, 0), e="io")
            p, fz = self.stand(sd, r1, y)
            self.step(sd, t + 0.45 * (end - t), t + 0.88 * (end - t), p, fz, h=0.03)
        else:
            _ = self.pose(pick + 5, end, hips=(0, 0, 0), torso=(6, 0, 0), face=(6, 0, 0))
        if keep == "hold":
            _ = self.arm(
                sd=sd,
                fn=self.target((-0.30, 0.58, -0.16), (0.7, -0.25, -0.7), (-0.45, 0.80, 0.42), (-0.40, -0.35, 0.80)),
                start=pick + 4,
                end=min(end, pick + 34),
            )
            _ = self.look(lambda t: self.palm(t, sd, fast=True), pick + 8, pick + 26, w=0.85)
        self.hits += [int(pick), int(end)]
        return int(pick), int(end)

# ---------------------------------------------------------------- props
def hold_prop(
    rig: bpy.types.Object,
    obj: bpy.types.Object,
    bone: str = "hand.R",
    grip: str | tuple[Point, Point, Point] = "baton",
    scale: float = 1.0,
) -> Callable[[float], Vector]:
    """Parent obj to a hand. The object's origin is where it is held, its +Z runs along the prop (baton: towards the
    tip), +Y is its top side. grip: baton, pen, petal, pinch or (point, direction, top) in hand space.
    Use Actor.hand('R','baton') for the matching fingers. -> function(z) = offset from the wrist (rest frame) of a
    point z metres up the prop: feed it to write_line(tip=...)."""
    p, d, u = hand_space.GRIP[grip] if isinstance(grip, str) else grip
    m = 1 if bone.endswith(".L") else -1
    mir = np.array([m, 1, 1.0])
    ps = hand_space.world(p) * mir
    z = (np.array(d, float) @ hand_space.M.T) * mir
    z /= np.linalg.norm(z)
    y: F64 = (np.array(u, float) @ hand_space.M.T) * mir
    y = y - z * y.dot(z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    g = Matrix(((x[0], y[0], z[0], ps[0]), (x[1], y[1], z[1], ps[1]), (x[2], y[2], z[2], ps[2]), (0, 0, 0, 1)))
    b = skeleton(rig).bones[bone]
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    obj.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
    obj.matrix_basis = g @ Matrix.Scale(scale, 4)
    w = b.head_local
    return lambda h: Vector(xyz(ps)) + Vector(xyz(z)) * h - w
