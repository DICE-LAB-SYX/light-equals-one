from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
import hashlib
import inspect
import json
import math
import os
import time
from typing import Final, NamedTuple

from blender.lib import opus_lib
from blender.lib.opus_lib import area, camera, world
from blender.lib.shot import R, Shot
from blender.shots import act_a as aa, act_kit, cathedral, lod, nx, water_fx
from blender.shots.cathedral import Cathedral
from blender.shots.once import once
from char.lib import anim, dyn, face, facedraw, gait, toon
from char.lib.anim import Actor
from char.lib.dyn import Air
from common import bl
from common.bl import area_lamp, lamp, mesh, scene_cycles
from common.kinds import F64, Fingers, Point
from common.say import say

import bpy
from mathutils import Euler, Quaternion, Vector
import numpy as np
from scipy.interpolate import CubicSpline

S: Final[Shot] = Shot(
    id="S07", f0=474, f1=743, spp=44, vol_bounces=0, bounces=3, mblur="--nomb" not in opus_lib.args(), shutter=0.42
)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.6
T_: Final[cathedral.Timeline] = cathedral.TIMELINE
# ----------------------------------------------------------------
# her way: one long step on every beat; on f654 her foot comes down exactly in the middle of the sun flower of the floor
STEP: Final[float] = 0.66
V0: Final[float] = STEP / 11.25
Y0: Final[float] = cathedral.FLOOR_C - gait.MARCH.lead * STEP - V0 * (654 - 474)

def her_y(f: float) -> float:
    return Y0 + V0 * (f - 474)

# ---------------------------------------------------------------- camera
class Key(NamedTuple):
    """frame, azimuth round her, radius, height, lens, anchor (x, y from her, z), picture position of the anchor,
    roll"""

    f: float
    az: float
    radius: float
    z: float
    lens: float
    anchor: Point
    nx: float
    ny: float
    roll: float

class Flight(NamedTuple):
    """the same with the place of the camera in world metres"""

    f: float
    x: float
    y: float
    z: float
    lens: float
    anchor: Point
    nx: float
    ny: float
    roll: float

class Eye(NamedTuple):
    pos: Vector
    anchor: Vector
    lens: float
    nx: float
    ny: float
    roll: float

def _polar(keys: list[Key], flight: Sequence[Flight]) -> list[Key]:
    """the keys of the flight follow: azimuth (unwrapped, always clockwise) and radius round her"""
    out = list(keys)
    for k in flight:
        dy = k.y - her_y(k.f)
        a = math.degrees(math.atan2(dy, k.x))
        a -= 360 * math.ceil((a - out[-1].az - 1) / 360)
        out.append(Key(k.f, a, math.hypot(k.x, dy), k.z, k.lens, k.anchor, k.nx, k.ny, k.roll))
    return out

# the flight: out of the nave between piers 6 and 7, down the side aisle, back in between 4 and 3. Piers hide her on 676
# and 688; the last one uncovers the sun on 699
K: Final[list[Key]] = _polar(
    keys=[
        Key(474, -90, 4.6, 0.55, 20, (0, 0, 1.55), 0.00, 0.14, 0),
        Key(485, -92.5, 4.5, 0.48, 20, (0, 0, 1.55), 0.00, 0.13, 0),
        Key(496, -97, 4.35, 0.44, 20, (0, 0, 1.55), -0.02, 0.06, 0),
        Key(508, -104, 4.2, 0.42, 19.5, (0, 0, 1.52), -0.05, -0.08, 0),
        Key(519, -113, 4.0, 0.42, 18.5, (0, 0, 1.50), 0.00, -0.36, 0),
        Key(530, -126, 3.75, 0.45, 17.5, (0, 0, 1.50), 0.09, -0.56, 0),
        Key(541, -143, 3.35, 0.60, 20, (0, 0, 1.50), 0.13, -0.42, 0),
        Key(553, -165, 2.65, 0.95, 33, (0, 0, 1.54), 0.14, 0.02, 0),
        Key(564, -187, 2.20, 1.19, 49, (0, 0, 1.56), 0.10, 0.15, 0),
        Key(575, -203, 2.02, 1.24, 55, (0, 0, 1.56), 0.05, 0.18, 0),
        Key(586, -215, 1.98, 1.23, 56, (0, 0, 1.56), 0.00, 0.18, 0),
        Key(598, -227, 2.02, 1.15, 51, (0, 0, 1.56), -0.02, 0.14, 0),
        Key(609, -242, 2.08, 0.95, 36, (0, 0, 1.54), 0.00, 0.02, 0),
        Key(620, -257, 2.12, 0.76, 24, (0, 0, 1.54), 0.00, -0.18, 0),
        Key(631, -270, 2.20, 0.68, 18.5, (0, 0, 1.54), 0.00, -0.32, 0),
        Key(643, -291, 3.0, 0.80, 17.5, (0, 0, 1.50), 0.03, -0.40, 0),
        Key(654, -318, 6.0, 1.9, 19, (0, 0, 1.20), 0.05, -0.30, 0),
    ],
    flight=[
        Flight(659, 8.0, 128.0, 2.9, 19.5, (0, 0, 1.15), 0.05, -0.18, 0),
        Flight(664, 12.5, 126.6, 4.0, 20, (0, 0, 1.10), 0.04, -0.10, 0),
        Flight(669, 16.4, 121.5, 5.0, 20, (0, 0, 1.10), 0.02, -0.14, 1.2),
        Flight(675, 19.2, 113.0, 6.0, 20, (0, 0, 1.10), 0.00, -0.22, 2.4),
        Flight(680.5, 19.8, 102.6, 7.0, 19.6, (0, 0, 1.05), -0.01, -0.31, 2.6),
        Flight(686, 18.6, 92.2, 8.0, 19, (0, 0, 1.0), -0.02, -0.40, 2.0),
        Flight(691, 16.0, 84.2, 8.8, 18.4, (0, 0, 0.95), -0.02, -0.47, 1.2),
        Flight(697, 11.6, 77.7, 9.7, 17.7, (0, 0, 0.90), 0.00, -0.545, 0.5),
        Flight(703, 7.1, 74.7, 10.4, 17.1, (0, 0, 0.88), 0.00, -0.59, 0.1),
        Flight(709, 3.8, 73.9, 10.9, 16.8, (0, 0, 0.86), 0.00, -0.62, 0),
        Flight(716, 1.4, 73.7, 11.2, 16.65, (0, 0, 0.86), 0.00, -0.638, 0),
        Flight(724, 0.25, 73.75, 11.42, 16.6, (0, 0, 0.86), 0.00, -0.648, 0),
        Flight(733, 0.0, 73.8, 11.5, 16.6, (0, 0, 0.86), 0.00, -0.65, 0),
        Flight(746, 0.0, 73.7, 11.54, 16.6, (0, 0, 0.86), 0.00, -0.65, 0),
    ],
)

@cache
def _path() -> CubicSpline:
    return CubicSpline(
        x=np.array([k.f for k in K], float),
        y=np.array(
            [[k.az, math.log(k.radius), math.log(k.z), math.log(k.lens), *k.anchor, k.nx, k.ny, k.roll] for k in K]
        ),
        bc_type="natural",
    )

def cam_state(f: float) -> Eye:
    a, lr, lz, ll, ax, ay, az, nx_, ny_, ro = _path()(max(470.0, min(749.0, f)))
    r = math.exp(lr)
    a = math.radians(a)
    y = her_y(f)
    return Eye(
        pos=Vector((r * math.cos(a), y + r * math.sin(a), math.exp(lz))),
        anchor=Vector((ax, y + ay, az)),
        lens=math.exp(ll),
        nx=nx_,
        ny=ny_,
        roll=ro,
    )

def frame_rot(eye: Eye) -> Quaternion:
    """rotation that puts the anchor at its picture position (-1..1, -1..1), horizon level before roll"""
    asp, sw = 2560 / 1072, 36.0
    d = eye.anchor - eye.pos
    az = math.atan2(d.y, d.x)
    el = math.atan2(d.z, math.hypot(d.x, d.y))
    tx = eye.nx * sw / 2 / eye.lens
    ty = eye.ny * sw / 2 / asp / eye.lens
    n = math.sqrt(1 + tx * tx + ty * ty)
    p = math.asin(max(-1, min(1, math.sin(el) * n / math.hypot(1, ty)))) - math.atan2(ty, 1)
    w = az + math.atan2(tx, math.cos(p) - ty * math.sin(p))
    return (
        Quaternion((0, 0, 1), w - math.pi / 2)
        @ Quaternion((1, 0, 0), p + math.pi / 2)
        @ Quaternion((0, 0, 1), math.radians(eye.roll))
    )

class Hit(NamedTuple):
    t: float
    x: float
    y: float
    strength: float

@cache
def _hits() -> list[Hit]:
    out: list[Hit] = []
    stones = ((T_.col, 13, 0, 1.0), (T_.aisle, 28, 0, 0.45), (T_.pylon, 46, 0, 0.5), (T_.arc, 13, 7.5, 0.35))
    for tab, x, y, g in stones:
        out += [Hit(t, s_ * x, cathedral.row(k) + y, g) for k, t in tab.items() for s_ in (-1, 1)]
    out += [Hit(t, 0, cathedral.row(k), 0.5) for k, t in T_.rib.items()]
    return [*out, Hit(T_.rose, 0, 150, 1.4)]

def tremor(f: int, eye: Eye) -> Point:
    """every blow shakes the lens: strength falls with the distance of the stone, dies within a beat"""
    xs = ys = z = 0.0
    for n, hit in enumerate(_hits()):
        q = f - hit.t + 0.5
        if 0 <= q < 16:
            d = math.hypot(eye.pos.x - hit.x, eye.pos.y - hit.y)
            a = hit.strength * 0.0052 * min(1.4, 18 / (d + 4)) * math.exp(-q / 3.4) * (20 / eye.lens) ** 0.55
            w = 1.9 + 0.23 * (n % 5)
            xs += a * math.sin(q * w + n) * 0.6
            ys += a * math.cos(q * (w + 0.35)) * 1.0
            z += a * math.sin(q * 1.4 + n * 2.1) * 0.5
    k = min(1, 0.0075 / (math.hypot(xs, ys) + 1e-9))
    return xs * k, ys * k, z * k

def make_camera() -> None:
    cam = camera((0, 0, 0), rot=(0, 0, 0), fstop=2.2, focus=3)
    cam.rotation_mode = "QUATERNION"
    prev: Quaternion | None = None
    data = bl.lens(cam)
    dof = data.dof
    for f in range(S.f0 - 4, S.f1 + 5):
        eye = cam_state(f)
        sx, sy, sr = tremor(f, eye)
        q = frame_rot(eye) @ Euler((sy, sx, sr)).to_quaternion()
        pos = eye.pos + Vector((0, 0, -sy * 1.2))
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        prev = q.copy()
        cam.location = pos
        cam.rotation_quaternion = q
        data.lens = eye.lens
        for p in ("location", "rotation_quaternion"):
            _ = cam.keyframe_insert(p, frame=f)
        _ = data.keyframe_insert("lens", frame=f)
        dof.focus_distance = max(0.5, (eye.anchor - pos).dot(q @ Vector((0, 0, -1))))
        _ = dof.keyframe_insert("focus_distance", frame=f)

# ---------------------------------------------------------------- performance
class Gust(NamedTuple):
    f: float
    strength: float
    side: float
    up: float

GUST: Final[list[Gust]] = [
    Gust(474, 0.45, 0.3, 0.2),
    Gust(485, 0.30, -0.3, 0.2),
    Gust(496, 0.30, 0.3, 0.2),
    Gust(508, 0.30, -0.2, 0.2),
    Gust(519, 0.45, 0.5, 0.3),
    Gust(530, 0.40, -0.2, 0.3),
    Gust(541, 0.40, 0.4, 0.4),
    Gust(553, 0.55, 0.2, 0.6),
    Gust(564, 1.25, 0.6, 1.0),
    Gust(575, 0.7, -0.3, 1.0),
    Gust(586, 1.1, 0.5, 1.0),
    Gust(598, 0.9, 0.2, 1.0),
    Gust(609, 0.8, -0.3, 0.8),
    Gust(620, 0.6, 0.3, 0.5),
    Gust(631, 0.7, 0.0, 0.5),
    Gust(643, 0.6, 0.3, 0.4),
    Gust(654, 1.1, 0.0, 0.6),
    Gust(676, 0.6, -0.4, 0.3),
    Gust(699, 0.7, 0.3, 0.3),
    Gust(721, 0.5, 0.0, 0.2),
]

def make_wind() -> Air:
    """a steady breath out of the sun; every blow of the stone reaches her two frames after the kick, lifts hair and
    capelet, and lets go again"""
    base = dyn.sea_breeze((0.10, -1, 0.02), k=1.0)
    face_ = dyn.strong_side((0.16, -1, 0.10), k=0.62, wave=7.5, wave_len=0.62, wave_speed=1.9, turb=1.6, lift=0.8)
    steady = dyn.mix((430, base), (552, base), (566, face_), (606, face_), (628, base), (760, base))

    def w(t: float, xs: F64) -> F64:
        f = t * 24
        a = steady(t, xs)
        for k, g, side, up in GUST:
            q = f - k - 2.0
            if 0 < q < 26:
                e = (1 - math.exp(-q / 1.4)) * math.exp(-q / 6.5)
                # the front of the gust runs along the hair and bends it
                a = (
                    a
                    + np.array([side * 3.2, -8.0, 2.6 * up])
                    * (g * e * (1 + 0.35 * np.sin(xs[:, 2:3] * 7 + xs[:, 1:2] * 6 + q * 0.9)))
                    + np.array([0, 0, 1.0]) * (up * g * e * 7.0 * np.sin(xs[:, 1:2] * 8.5 + q * 1.1))
                )
        return a

    return w

def act(actor: Actor) -> None:
    """What she does while she walks. She does not look at what rises at her feet, but she is in it:
    the wall of water bursts behind her and the gust comes (564): chin and lids go down, one hand holds the brooch and
    then smooths the tie; she looks up again (575), her eyes find us, the head after them (587-600);
    then the hand leaves the collar, gets under the vault and lifts it until it locks (609-631), she looks up at it; the
    arm comes down in one wide arc, with her foot: the floor lights up (654). (For a day her open hands trailed through
    the light on the way there: seen from behind she looked like a penguin)."""
    _ = actor.walk([(0, her_y(474)), (0, her_y(744))], 474, 744, first="R", run_in=True, stop=False)
    low = (0.42, -0.74, -0.52)
    opens: Fingers = {
        "thumb": (-2, 2, 2, 14),
        "index": (4, 8, 5, 6),
        "middle": (9, 12, 7, 0),
        "ring": (13, 14, 8, 3),
        "pinky": (12, 13, 8, 9),
    }
    rest: Fingers = {
        "thumb": (2, 6, 8, 8),
        "index": (16, 18, 10, 5),
        "middle": (20, 20, 10, 0),
        "ring": (26, 24, 12, 2),
        "pinky": (28, 28, 14, 8),
    }
    soft: Fingers = {
        "thumb": (4, 6, 4, 6),
        "index": (14, 20, 10, 4),
        "middle": (22, 25, 12, 1),
        "ring": (27, 27, 13, 1),
        "pinky": (24, 25, 12, 5),
    }
    # ---- the right hand: swings with the walk like the other one until the gust comes, then holds the collar, goes out
    # from it, gets under the vault, lifts it up and away from her, and comes down in one wide arc on the floor
    slide: Fingers = {
        "thumb": (4, 8, 8, 6),
        "index": (12, 15, 8, 3),
        "middle": (15, 17, 9, 0),
        "ring": (20, 21, 11, 1),
        "pinky": (22, 23, 12, 5),
    }
    lift: Fingers = {
        "thumb": (4, 6, 6, 5),
        "index": (9, 13, 8, 2),
        "middle": (12, 15, 9, 0),
        "ring": (15, 17, 10, 1),
        "pinky": (17, 17, 10, 3),
    }
    calm: Fingers = {
        "thumb": (2, 5, 4, 5),
        "index": (8, 12, 7, 3),
        "middle": (12, 16, 9, 0),
        "ring": (15, 17, 9, 1),
        "pinky": (14, 16, 9, 5),
    }
    _ = aa.arm(
        actor=actor,
        sd="R",
        keys=[
            aa.Reach(f=548, at=(0.24, 0.12, -0.92), el=low, roll=36, flex=2, hand=soft),
            aa.Reach(f=555.5, at=(0.18, 0.32, -0.82), el=(0.62, -0.60, -0.50), roll=34, flex=12, hand=rest),
            aa.Reach(f=564, at=(-0.10, 0.47, -0.53), el=(0.86, -0.34, -0.38), roll=34, flex=30, hand=slide),
            aa.Reach(f=575, at=(-0.31, 0.50, -0.16), el=(0.80, -0.24, -0.60), roll=4, flex=16, dev=6),
            aa.Reach(f=590, at=(-0.30, 0.50, -0.19), roll=4, flex=16, dev=6, hand=slide),
            aa.Reach(f=599, at=(-0.22, 0.48, -0.36), roll=12, flex=14, dev=3),
            aa.Reach(f=605.5, at=(-0.02, 0.46, -0.58), el=(0.80, -0.46, -0.40), roll=24, flex=10, dev=0, hand=calm),
            aa.Reach(f=612.5, at=(0.34, 0.35, -0.72), el=(0.58, -0.62, -0.52), roll=20, flex=-6),
            aa.Reach(f=622, at=(0.69, 0.50, -0.20), el=(0.42, -0.52, -0.74), roll=-46, flex=-14, hand=lift),
            aa.Reach(f=631.5, at=(0.74, 0.46, 0.40), el=(0.46, -0.40, -0.80), roll=-84, flex=-24),
            aa.Reach(f=638, at=(0.82, 0.34, 0.42), el=(0.44, -0.46, -0.78), roll=-78, flex=-20),
            aa.Reach(f=646.5, at=(0.88, 0.18, -0.06), el=(0.38, -0.60, -0.70), roll=-18, flex=20, hand=soft),
            aa.Reach(f=654.2, at=(0.62, 0.16, -0.72), el=(0.44, -0.70, -0.56), roll=40, flex=-24, hand=opens),
            aa.Reach(f=666, at=(0.36, 0.10, -0.88), roll=38, flex=-8, hand=soft),
        ],
        space="chest",
        soft=1.8,
        start=546,
        end=558,
        until=666,
        out=22,
        lead=2.4,
    )
    # three finger tips find the brooch, press it while the gust tears at the cape, then smooth the tie down from it: a
    # hand that has done what it came for
    tie = aa.curve(
        keys=[
            (560, (-0.080, -0.238, 1.308)),
            (567, (-0.038, -0.168, 1.366)),
            (575.5, (0.004, -0.095, 1.400)),
            (581, (0.011, -0.088, 1.407)),
            (588, (0.007, -0.089, 1.396)),
            (595, (0.003, -0.092, 1.366)),
            (601, (-0.010, -0.112, 1.322)),
            (608, (-0.045, -0.175, 1.275)),
        ],
        soft=1.6,
    )
    _ = actor.arm(
        sd="R",
        fn=aa.tool(
            actor=actor,
            at=tie,
            elbow=(0.80, -0.26, -0.58),
            roll=lambda t: 6.0,
            flex=aa.curve([(570, 18.0), (577, 12.0), (586, 15.0), (598, 20.0)], 1.5),
            dev=aa.curve([(572, 5.0), (582, 8.0), (598, 4.0)], 1.5),
            tip="middle",
            on="chest",
        ),
        start=562,
        end=575,
        e="sine",
        until=600,
        out=10,
    )
    # ---- the left one goes on walking; under the vault it is the weight on the other side
    _ = aa.arm(
        actor=actor,
        sd="L",
        keys=[
            aa.Reach(f=606, at=(0.32, 0.06, -0.90), el=low, roll=36, flex=-2, hand=soft),
            aa.Reach(f=618, at=(0.34, 0.02, -0.90), roll=28, flex=-10, hand=calm),
            aa.Reach(f=631, at=(0.40, -0.02, -0.86), roll=22, flex=-16),
            aa.Reach(f=643, at=(0.38, 0.02, -0.88), roll=30, flex=-10),
            aa.Reach(f=654.5, at=(0.40, 0.12, -0.86), roll=44, flex=-24),
        ],
        space="chest",
        soft=1.8,
        start=602,
        end=614,
        until=660,
        out=22,
        lead=2.4,
    )
    # ---- the trunk carries what the hands do, the head has a mind of its own (on top of the walk). Under the vault it
    # goes up only so far that chin and jaw stay one line for the low lens; the rest is looked with the eyes (with 10
    # degrees more the under side of the chin folded into the face)
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=476, hips=(0, 0, 0), torso=(0, 0, 0), face=(0, 0, 0)),
            aa.Stance(f=489, torso=(-1, -1.5, -4), face=(-2, 1, -3)),
            aa.Stance(f=503, torso=(-1, 1.5, 4), face=(-3, -1, 9)),
            aa.Stance(f=517, torso=(-2, -1.5, -4), face=(-5, 1, 5)),
            aa.Stance(f=533, torso=(-1, 1, 3), face=(-3, 0, -4)),
            aa.Stance(f=548, torso=(-1.5, 0, 0), face=(-5, 0, -3)),
            aa.Stance(f=560, torso=(-1, 0, -2), face=(-4, 1, 0)),
            aa.Stance(f=568.5, torso=(4.5, 1, 6), face=(10, 3, -4), hips=(1, 0, 2)),
            aa.Stance(f=577, torso=(-3, -1, 5), face=(-9, -2, -6), hips=(0, 0, 1)),
            aa.Stance(f=585, torso=(-3.5, -1.5, 4), face=(-8, -3, -2)),
            aa.Stance(f=594, torso=(-1.5, -1, 2), face=(-3, -4, 4)),
            aa.Stance(f=602, torso=(-0.5, 0, -1), face=(-1, -1, 0)),
            aa.Stance(f=610, torso=(3, 2, -5), face=(2, 1, 0), hips=(1, 1, -2)),
            aa.Stance(f=621, torso=(-4, -2, -7), face=(-6, -1, 4), hips=(0, -1, -3)),
            aa.Stance(f=632, torso=(-6.5, -4.5, -8), face=(-5.5, -3, 2), hips=(-1, -2, -3)),
            aa.Stance(f=641, torso=(-3, -2, -4), face=(-4, -1, 0)),
            aa.Stance(f=648, torso=(-1, 0, -1), face=(4, 0, -1)),
            aa.Stance(f=655, torso=(5, 1, 2), face=(9, 0, 0), hips=(1, 0, 0)),
            aa.Stance(f=664, torso=(-1, 0, 0), face=(-4, 0, 0)),
            aa.Stance(f=680, hips=(0, 0, 0), torso=(0, 0, 0), face=(0, 0, 0)),
        ],
        soft=1.7,
    )
    # she notices us: the eyes are there first, the head comes half of the way and no more
    _ = actor.look(at=lambda t: cam_state(t).pos, start=586.5, end=596, until=600.5, out=12, w=0.46)

def remembered(rig: bpy.types.Object, path: str, again: bool, name: str, bake: Callable[[], None]) -> None:
    """a performance is baked once: her keys come from the file, or are made now and put there"""
    if os.path.exists(path) and not again:
        with bl.library(path) as (there, here):
            here.actions = list(there.actions)[:1]
        bl.perform(rig, bl.brought(here.actions, bpy.types.Action)[0])
        rig.rotation_mode = "XYZ"
        return
    bake()
    if (data := rig.animation_data) is None or data.action is None:
        raise RuntimeError(f"nothing was baked for {name}")
    data.action.name = name
    bpy.data.libraries.write(path + ".tmp.blend", {data.action}, fake_user=True)
    os.replace(path + ".tmp.blend", path)

def her(shot: Shot) -> tuple[bpy.types.Object, Actor]:
    """performance, physics and face, baked once (shots/_cache/S07), --rebake does it again"""
    d_all = R + "/shots/_cache/S07"
    os.makedirs(d_all, exist_ok=True)
    rig = shot.cast()
    a = anim.Actor(rig)
    act(a)
    a0, a1 = shot.f0 - 3, shot.f1 + 4
    src = os.path.getmtime(
        R
        + ("/char/proxy.blend" if shot.proxy or not os.path.exists(R + "/char/claude.blend") else "/char/claude.blend")
    )
    own = repr(K) + repr(GUST) + inspect.getsource(make_wind) + inspect.getsource(act)
    h = hashlib.md5((own + str(int(src)) + anim.version() + aa.ver()).encode()).hexdigest()[:8]
    p = f"{d_all}/her_{h}.blend"

    def bake() -> None:
        _ = a.bake(a0 - 44, a1)
        t = time.time()
        _ = dyn.bake(rig, a0, a1, wind=make_wind(), gain=gait.CLOTH, preroll=44)
        say("PHYSICS", round(time.time() - t, 1), "s")

    with once(p):
        remembered(rig, p, "--rebake" in shot.args, "HER_S07", bake)
        if not shot.proxy and "face" in bpy.data.materials:
            d = f"{d_all}/face_{h}"
            if not os.path.exists(d + "/face.json"):

                def on(x: float, dy: float, z: float) -> Callable[[float], Point]:
                    return lambda f: (x, her_y(f) + dy, z)

                def hand(_f: float) -> Vector:
                    return rig.matrix_world @ bl.pose(rig).bones["hand.R"].tail

                # FACE5: where she looks. The eyes are always there before the head; the long blink is the gust, the
                # others hide a change of thought
                g = act_kit.eyes(
                    rig=rig,
                    plan=[
                        (530, on(0, 12, 2.6)),
                        (557, on(-1.5, 9, 4.6), 3),
                        (565, on(0, 3, 0.9), 3),
                        (573.5, on(0, 10, 4.2), 3),
                        (586.5, lambda f: cam_state(f).pos, 2),
                        (601.5, on(1.2, 6, 1.6), 3),
                        (607.5, hand, 3),
                        (622, on(0, 5, 13.0), 4),
                        (636.5, on(0, 5, 0.2), 4),
                        (656, on(0, 12, 2.2), 3),
                    ],
                    f0=540,
                    f1=668,
                )
                _ = face.bake_face(
                    track=dict(
                        blink=[
                            *((564, 0.0), (567.5, 0.55), (569.5, 1.0), (572, 1.0), (577, 0.10), (580, 0.0)),
                            *face.blinks([601, 636, 655]),
                        ],
                        squint=[(560, 0.0), (566, 0.30), (574, 0.12), (580, 0.0), (588, 0.10), (599, 0.10), (604, 0.0)],
                        wide=[(574, 0.0), (580, 0.16), (588, 0.0), (618, 0.0), (624, 0.26), (634, 0.20), (638, 0.0)],
                        brow_raise=[
                            (562, 0.10),
                            (568, 0.02),
                            (578, 0.20),
                            (590, 0.12),
                            (616, 0.12),
                            (625, 0.24),
                            (638, 0.10),
                        ],
                        brow_angle=0.08,
                        **g,
                        eye_glow=[(540, 0.12), (572, 0.30), (610, 0.32), (640, 0.2)],
                        iris_reflection=[(0, facedraw.sun16())],
                        reflection=[(540, 0.0), (566, 0.55), (612, 0.55), (630, 0.2)],
                        mouth=[
                            (0, "neutral"),
                            (586, "neutral"),
                            (593, {"neutral": 0.8, "faint": 0.2}),
                            (601, "neutral"),
                        ],
                    ),
                    f0=a0,
                    f1=a1,
                    outdir=d,
                    px=2048,
                )
            o = next(
                o
                for o in bpy.data.objects
                if o.type == "MESH"
                and any(m and m.node_tree and bl.find(m.node_tree.nodes, "FACE") for m in mesh(o).materials)
            )
            _ = face.apply_face(o, d)
            _ = face.see_through()
    return rig, a

def her_light() -> None:
    """her own light follows the sun; for the close-up it steps a little to the side of the camera and higher, so that
    the shadow of the fringe draws the face"""
    for f, d, key, shade, level, rim, line in (
        (470, (0, -0.95, -0.30), "#FFF1E2", "#6E6880", 0.95, 1.15, 1.0),
        (530, (0.05, -0.95, -0.32), "#FFF1E2", "#6E6880", 0.95, 1.15, 0.95),
        (553, (0.20, -0.90, -0.36), "#FFF3E4", "#A99FB4", 1.0, 1.0, 0.72),
        (566, (0.08, -0.90, -0.42), "#FFF6EA", "#A79DB2", 1.06, 0.32, 0.55),
        (600, (0.04, -0.90, -0.46), "#FFF6EA", "#A79DB2", 1.06, 0.32, 0.55),
        (622, (0.10, -0.90, -0.42), "#FFF3E4", "#A79DB2", 1.03, 0.4, 0.62),
        (640, (0, -0.92, -0.38), "#FFF1E2", "#A99FB4", 1.0, 0.9, 0.8),
        (665, (-0.05, -0.94, -0.34), "#FFF1E2", "#A59DB4", 1.0, 1.1, 1.1),
        (700, (0, -0.96, -0.28), "#FFF1E2", "#918DA8", 1.0, 1.4, 1.3),
        (748, (0, -0.96, -0.28), "#FFF1E2", "#918DA8", 1.0, 1.4, 1.3),
    ):
        _ = toon.set_key(
            direction=d,
            key=key,
            shade=shade,
            level=level,
            rim=rim,
            rim_col="#FFB877",
            line=line,
            frame=f,
            trans=0.26 if f < 550 else 0.5 if f < 560 else 1.0,
            sky="#A6B2D4",
            ground="#E2A862" if f < 550 else "#D2A478",
            amb=1.45,
            kick=0.25,
        )

def events() -> None:
    """what breaks the sea and what locks, for fx/s07.py"""

    def both(tab: dict[int, float], x: float) -> list[list[float]]:
        return [[float(t), s_ * x, cathedral.row(k)] for k, t in tab.items() for s_ in (-1, 1)]

    key = cathedral.SPR + cathedral.ARISE - 0.3
    arcs = [
        [float(t), s_ * cathedral.W / 2, cathedral.row(k) + cathedral.BAY / 2, key]
        for k, t in T_.arc.items()
        for s_ in (-1, 1)
    ]
    ribs = [[float(t), 0, cathedral.row(k), cathedral.H + cathedral.RISE - 1.2] for k, t in T_.rib.items()]
    os.makedirs(R + "/shots/S07", exist_ok=True)
    with open(R + "/shots/S07/events.json", "w") as f:
        json.dump(
            obj={
                "sun": [0, 0.985, 0.17],
                "haze": [0.30, 0.17, 0.085],
                "col": both(T_.col, cathedral.W / 2),
                "aisle": both(T_.aisle, cathedral.AX),
                "pylon": both(T_.pylon, cathedral.PX),
                "ring": [[float(T_.ring), x, cathedral.ROSE_Y] for x in (-8.5, 0.0, 8.5)],
                "lock": [*arcs, *ribs],
            },
            fp=f,
        )

# ----------------------------------------------------------------
# the last two beats (721-743): light comes down the nave
LENS_Y: Final[float] = 73.8  # where the camera stands at the end

def head_y(f: float) -> float:
    """metres: a pair of piers every three frames, at the end every two; the last pair on 742, on 743 it is five metres
    before the lens"""
    t = max(0.0, f - 721.0)
    return cathedral.ROSE_Y - 1.0 - (4.4 * t + 0.0658 * t * t)

def head_at(y: float) -> float:
    return 721.0 + (math.sqrt(19.36 + 0.2632 * max(0.0, cathedral.ROSE_Y - 1.0 - y)) - 4.4) / 0.1316

def up(f: float, a: float, b: float) -> float:
    u = max(0.0, min(1.0, (f - a) / (b - a)))
    return u * u * (3 - 2 * u)

def billow(name: str) -> bpy.types.GeometryNodeTree:
    """the air that runs before the light lifts the cloth, from the hem upwards; it stays a little full"""
    g, x, i, out, geo = nx.gn(name, [("t0", 0.0), ("gain", 1.0)])
    z = x.xyz(x(g.nodes.new("GeometryNodeInputPosition").outputs[0]))[2]
    v = x.sat(z * (-1.0 / 20.0))
    t = nx.frame(x) - i["t0"]
    e = x.smooth(-3.0, 2.5, t) * (0.45 + 0.55 * x.exp(x.max(t - 1.5, 0.0) * -0.20))
    w = v * v * 0.95 + x.sin(v * 2.9) * 0.32 + x.sin(v * 7.5 - t * 0.42) * 0.15 * v
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    x.put(n.inputs["Offset"], x.vec(0.0, e * w * i["gain"] * -1.0, 0.0))
    _ = g.links.new(n.outputs[0], out)
    return g

def glow(o: bpy.types.Object, name: str, fn: Callable[[int], float], a: int = 696) -> None:
    """a property of her surroundings, frame by frame until the cut"""
    for f in range(a, 746):
        o[name] = float(fn(f))
        _ = o.keyframe_insert(f'["{name}"]', frame=f)

def shine(ls: bpy.types.Object, keys: Sequence[tuple[float, float]]) -> None:
    """strength of a lamp: (frame, watts)"""
    for f, q in keys:
        lamp(ls).energy = q
        _ = lamp(ls).keyframe_insert("energy", frame=f)

def surge(c: Cathedral, air_: bpy.types.Object) -> None:
    """From the rose to the lens: behind the running light every pair of piers keeps an edge of light, brass and lances
    burn on, the banners stand out. Nothing goes dark again, it is one single crescendo into the cut.
    head = a tall strip of light on the axis, over her: one lamp for the haze (the head you see), one for the things
    before it, one for the things it has passed; ROW lamps stand behind their own pair of piers and reach nothing else,
    so the edges stay edges"""

    def strip(name: str, y: float, look: float, w: float, h: float, col: str, z: float = 15) -> bpy.types.Object:
        ls = area((0, y, z), (0, look, z), w, 1.0, col, "RECTANGLE")
        area_lamp(ls).size_y = h
        ls.name = name
        ls.visible_camera = False
        return ls

    def far(f: int) -> float:
        return max(3.0, head_y(f) - LENS_Y)

    def haze(f: int) -> float:
        return 22000.0 * up(f, 720, 727) * min(1.0, (far(f) / 62.0) ** 1.1)

    def ahead(f: int) -> float:
        return 9000.0 * up(f, 720, 727) * min(1.0, (far(f) / 60.0) ** 0.7)

    def past(f: int) -> float:
        return 7500.0 * up(f, 722, 743)

    run = range(696, 746)
    for n, to, e in (("SURGE_AIR", -1, haze), ("SURGE_KEY", -1, ahead), ("SURGE_PAST", 1, past)):
        ls = strip(n, 200, 200 + 10 * to, 1.6, 24, "#FFE3B4", 21.0)
        for f in run:
            ls.location = (0, head_y(f), 21.0)
            _ = ls.keyframe_insert("location", frame=f)
        shine(ls, [(f, e(f)) for f in run])
        if n.endswith("AIR"):
            cathedral.air_only(ls)
        else:
            ls.visible_volume_scatter = False
    for k in range(12, 3, -1):
        y = cathedral.row(k)
        t = head_at(y)
        nr = math.exp(-(y - LENS_Y - 12.0) / 24.0)
        q = bpy.data.collections.new(f"ROW{k}")
        for d in (c.col, c.arc, c.gal, c.key, c.ban, c.aisle):
            for kk, o in d.items():
                if kk[1] == k:
                    _ = q.objects.link(o)
        ls = strip(f"ROW{k}_RIM", y + 8 + 13 * nr, y - 14, 1.4, 27, "#FFD9A0")
        ls.visible_volume_scatter = False
        ls.light_linking.receiver_collection = q
        shine(
            ls=ls,
            keys=[(f, 9000.0 * (1 + 0.9 * nr) * (0.16 * nr * up(f, 697, 712) + up(f, t - 4.0, t + 2.0))) for f in run],
        )

        def kept(g: float, t: float = t) -> Callable[[int], float]:
            return lambda f: g * up(f, t - 2.5, t + 1.5)

        for d, g in ((c.col, 0.55), (c.arc, 0.6), (c.gal, 0.7), (c.key, 2.0)):
            for kk, o in d.items():
                if kk[1] == k:
                    glow(o, "glow", kept(g), int(t) - 4)
        for (n_, _h), o in c.rib.items():
            if n_ == k:
                glow(o, "glow", kept(1.2), int(t) - 4)
        if k in c.star:
            glow(c.star[k], "glow", kept(1.5), int(t) - 4)
        for s in (-1, 1):
            _ = nx.use(c.ban[(s, k)], nx.group("C_billow", billow), t0=float(t + (1.0 if s < 0 else 0.0)), gain=1.0)
    # the lances light the cloth from below: it rakes over the folds and the gold thread. The piers wait for the run
    for s in (-1, 1):
        q = bpy.data.collections.new(f"SIDE{s:+d}")
        for (s_, k), o in c.ban.items():
            if s_ == s and k > 3:
                _ = q.objects.link(o)
        ls = cathedral.ray((s * 0.80, 0.30, 0.52), 0.0, "#FFD09A", 0.12, False)
        ls.name = f"LANCES{s:+d}"
        ls.light_linking.receiver_collection = q
        shine(ls, [(T_.light - 2, 0.0), (T_.light + 12, 4.0), (743, 5.0)])
    for (_s, i), o in c.lance.items():
        y = cathedral.row(0) + cathedral.BAY / 8 + i * cathedral.BAY / 4
        t = head_at(y)
        f2 = round(T_.light + i * T_.light_run)

        def burn(f: int, t: float = t, f2: int = f2) -> float:
            lit = 9.0 + 16 * math.exp(-(f - f2) / 5.0) if f >= f2 else 0.0
            return lit * (1.0 + 0.6 * up(f, t - 1.5, t + 2.0))

        if y > LENS_Y - 3:
            glow(o, "glow", burn, 716)
    for o in c.floor:
        glow(o, "surge", head_y, 716)
        glow(o, "slit", lambda f: up(f, 720, 724), 716)
    shine(air_, [(728, 5.0), (736, 5.8), (743, 9.5)])  # the haze keeps some of it

def build(shot: Shot) -> None:
    _rig, a = her(shot)
    _ = lod.fine([(470, False), (556, True), (621, False)])
    her_light()
    shot.scene.frame_start = shot.f0
    ev, so = cathedral.water_events(T_)
    wet = (water_fx.simulate(R + "/shots/_cache/S07/water", ev, so, 470, 748), 470, 748)
    c = cathedral.raise_cathedral(water=wet)
    _ = water_fx.step_rings([(p.t, (p.pos.x, p.pos.y)) for q in "RL" for p in a.plants[q] if 460 <= p.t <= 744])
    events()
    lights = cathedral.light_drop1()
    v, _w = cathedral.haze_drop1(water=wet)
    _ = world("#1c120e", 0.35)
    make_camera()
    # the sea comes to rest: at the end she stands in the mirrored sun
    for f, q in ((474, 1.0), (640, 0.9), (700, 0.30), (728, 0.03), (748, 0.0)):
        c.sea["swell"] = q
        _ = c.sea.keyframe_insert('["swell"]', frame=f)
    # and runs off the floor: wet slabs at the sides, one long still pool down the middle
    for f, q in ((474, 0.0), (668, 0.0), (700, 0.6), (726, 1.0)):
        c.sea["film"] = q
        _ = c.sea.keyframe_insert('["film"]', frame=f)
    # models the stone while we look away from the sun, and rakes over the slabs and the brass under the skin of water
    b = cathedral.ray((0.62, -0.74, -0.26), 1.0, "#FFE9D2", 0.05, False)
    lamp(b).use_shadow = False
    dry = bpy.data.collections.new("NO_WATER")
    for o in bpy.data.collections["NO_SEA"].objects:
        if o.name.startswith("SEA"):
            _ = dry.objects.link(o)
    for item in dry.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    b.light_linking.receiver_collection = dry
    shine(b, [(474, 0.0), (545, 0.0), (562, 3.4), (640, 3.4), (690, 1.1), (712, 0.0)])
    # the low sun between the piers: bands of light and long shadows over the slabs while the map lies open under her
    fs = cathedral.ray((-0.42, -0.87, -0.24), 0.0, "#FFE0B4", 0.022, False)
    fs.name = "FLOORSUN"
    fs.visible_glossy = True
    fl = bpy.data.collections.new("FLOOR_ONLY")
    for o in c.floor:
        _ = fl.objects.link(o)
    fs.light_linking.receiver_collection = fl
    # only the stones stand in its way: through a kilometre of haze nothing would be left of it
    pr = bpy.data.collections.new("PIERS")
    for o in bpy.data.objects:
        if o.type == "MESH" and any(m and m.name == "C_stone" for m in mesh(o).materials):
            _ = pr.objects.link(o)
    fs.light_linking.blocker_collection = pr
    shine(fs, [(474, 0.0), (634, 0.0), (650, 26.0), (676, 26.0), (698, 5.0), (720, 0.0)])
    # more cool light on the shaded stone while the arches close
    shine(lights.fill, [(474, 2.0), (500, 2.6), (545, 2.6), (565, 1.6), (690, 1.6), (725, 2.0)])
    surge(c, lights.air)
    es = next(n for n in bl.tree(bpy.data.materials["C_sun"]).nodes if n.type == "EMISSION").inputs[1]
    for f, q in ((474, 9.0), (700, 9.0), (728, 5.2)):  # so that the tracery reads against it
        bl.put(es, q)
        _ = es.keyframe_insert("default_value", frame=f)
    if "--vb" in shot.args:
        scene_cycles(shot.scene).volume_biased = True
        scene_cycles(shot.scene).volume_step_rate = float(shot.opt("--vb"))
    for f, q in ((474, 1.0), (690, 1.0), (728, 0.55), (748, 0.5)):  # and the air clears
        v["clear"] = q
        _ = v.keyframe_insert('["clear"]', frame=f)

if __name__ == "__main__":
    S.run(build)
