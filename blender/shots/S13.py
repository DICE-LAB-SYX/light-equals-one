from __future__ import annotations

import functools
import math
from types import ModuleType
from typing import TYPE_CHECKING, Final

from blender.lib import baton
from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, seq
from blender.shots.flora import Haze
from blender.shots.worlds import galaxy, keyed, sky, water
from char.lib import anim, face, toon
from common import bl
from common.bl import scene_cycles
from common.kinds import Point, xyz

from mathutils import Vector
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from blender.shots.ndsl import G, X
    from char.lib.anim import Actor

# belongs to the name of the baked performance, see seq.heroine
KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S13", 1104, 1148, spp=64, mblur=False)
HZ: Final[Haze] = Haze((0.020, 0.0095, 0.0035, 1), 2600, 1.0)
# frame, x, distance, height, lens, vertical shift
KEYS: Final[list[tuple[float, float, float, float, float, float]]] = [
    (1103, 9.6, 30.0, 1.30, 24, 0.107),
    (1106, 9.45, 29.4, 1.30, 24, 0.107),
    (1113, 6.6, 19.5, 1.32, 24, 0.105),
    (1120, 2.2, 7.6, 1.38, 24, 0.098),
    (1127, 0.02, 2.85, 1.45, 24.5, 0.088),
    (1137, -0.31, 1.78, 1.485, 25, 0.082),
    (1149, -0.33, 1.52, 1.495, 25.5, 0.080),
]

@functools.cache
def _ways() -> list[CubicSpline]:
    """x, logarithm of the distance, height, lens and shift as functions of the frame"""
    t = [k[0] for k in KEYS]
    return [CubicSpline(t, [(math.log(k[2]) if i == 2 else k[i]) for k in KEYS]) for i in (1, 2, 3, 4, 5)]

def lens(f: float) -> tuple[Point, float, float]:
    """-> place, focal length, vertical shift of the camera (it looks along +Y)"""
    x, far, z, focal, shift = (float(way(f)) for way in _ways())
    return (x, -math.exp(far), z), focal, shift

def heart(f: float, s: Vector, on: float = 0.10) -> Vector:
    """the point on the line from the lens to the heart of the galaxy that passes her shoulder s most closely, `on`
    metres farther: a baton tip there stands exactly on the heart"""
    c = Vector(lens(f)[0])
    d = (Vector(seq.GAL.center) - c).normalized()
    return c + d * ((s - c).dot(d) + on)

def act(actor: Actor) -> None:
    """She throws the baton round in one large circle, the way the arms of the galaxy run, and on beat 3 (f1126) the
    tip catches its heart. Then she turns the whole wheel, slowly, with her weight: from one foot over to the other,
    the arm behind it."""
    aa.own(actor)
    actor.place(seq.HER13, yaw=-56, stance=0.030)
    actor.poise("L", fwd=0.075, wide=0.03, toe=18)
    _ = actor.hand("R", "baton")
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=1089, side=0.012, up=-0.050, hips=(5, 2, 8), torso=(8, 2, 15), face=(-1, 2, 6)),
            aa.Stance(f=1094, side=-0.016, fwd=0.012, up=-0.010, hips=(0, -2, -6), torso=(-4, 2, -6), face=(-8, 0, -6)),
            # where S12 let go of her
            aa.Stance(f=1102, side=-0.034, up=0.006, hips=(-1, -4, -9), torso=(-8, 5, -13), face=(-10, -3, -8)),
            aa.Stance(f=1109, side=0.010, up=-0.022, hips=(1, 0, 3), torso=(-1, 2, 10), face=(-2, 1, 3)),
            aa.Stance(f=1115, side=0.026, fwd=0.006, up=-0.058, hips=(6, 2, 2), torso=(9, -2, 9), face=(-2, 1, 0)),
            aa.Stance(f=1120.5, side=0.002, up=-0.030, hips=(3, -1, -6), torso=(1, -2, -6), face=(-7, 0, -4)),
            aa.Stance(
                f=1126.4, side=-0.034, fwd=0.014, up=0.016, hips=(-2, -5, -7), torso=(-11, 8, -10), face=(-9, -4, 0)
            ),
            aa.Stance(f=1130, side=-0.030, fwd=0.006, up=0.002, hips=(-1, -4, -6), torso=(-8, 7, -9), face=(-9, -3, 0)),
            aa.Stance(f=1138, side=0.004, fwd=0.0, up=-0.014, hips=(1, 1, -3), torso=(-7, 1, -13), face=(-9, 2, 3)),
            aa.Stance(f=1149, side=0.040, fwd=-0.010, up=-0.004, hips=(1, 4, 3), torso=(-9, -5, -15), face=(-10, 5, 7)),
            aa.Stance(f=1158, side=0.046, up=-0.002, torso=(-9, -6, -14), face=(-10, 5, 7)),
        ],
        soft=1.4,
    )
    _ = aa.arm(
        actor=actor,
        sd="R",
        keys=[
            aa.Reach(f=1089, at=(0.14, 0.56, -0.72), el=(0.70, -0.55, -0.45), roll=34, flex=10, dev=-8),
            aa.Reach(f=1093, at=(0.62, 0.70, -0.26), el=(0.50, -0.45, -0.74), roll=16, flex=0, dev=-14),
            aa.Reach(f=1097.5, at=(0.86, 0.40, 0.30), flex=-4),
            aa.Reach(f=1103, at=(0.70, 0.36, 0.60), el=(0.6, -0.45, -0.66), roll=20, flex=-6, dev=-16),
            aa.Reach(f=1107, at=(0.30, 0.46, 0.80), el=(0.72, -0.45, -0.50), roll=34),
            aa.Reach(f=1110.7, at=(-0.14, 0.76, 0.42), el=(0.80, -0.35, -0.50), roll=56, flex=4, dev=-12),
            aa.Reach(f=1114, at=(-0.06, 0.82, -0.28), el=(0.80, -0.45, -0.40), roll=48, flex=8),
            aa.Reach(f=1117, at=(0.40, 0.62, -0.62), el=(0.62, -0.55, -0.52), roll=26, flex=4, dev=-18),
            aa.Reach(f=1120, at=(0.86, 0.38, -0.16), el=(0.42, -0.55, -0.72), roll=14, flex=0, dev=-22),
            aa.Reach(f=1123, at=(0.76, 0.26, 0.52), el=(0.60, -0.50, -0.62), roll=20),
            aa.Reach(f=1126.2, at=(0.38, 0.14, 0.90), el=(0.80, -0.45, -0.35), roll=30, flex=0, dev=-20),
            aa.Reach(f=1129.5, at=(0.33, 0.12, 0.92), flex=-4),
            aa.Reach(f=1138, at=(0.42, 0.13, 0.89), el=(0.76, -0.48, -0.40), roll=28, flex=2),
        ],
        soft=1.25,
        until=1137.6,
        out=1,
    )
    sh = Vector((-0.025, 0.105, 1.440))
    tip = Vector(aa.STICK["baton"]) + Vector((-0.28296, 0.00955, 0.88284)) - actor.h["hand.R"]
    ts = aa.curve(
        keys=[(f, xyz(actor.point(f, "hand.R", tip + actor.h["hand.R"]))) for f in range(1119, 1131)]
        + [(f, xyz(heart(f, sh, 0.10))) for f in (1137.8, 1140, 1142.5, 1145, 1147.5, 1150, 1156)],
        soft=0.5,
    )

    def ph(t: float) -> float:
        return (t - 1138) * 0.115

    # beat 4 (f1137.75): the tip stands on the heart of the galaxy and stays there, the hand circles under it, the
    # whole of her goes with it
    def c(t: float) -> float:
        return anim.ease((t - 1134) / 8.0, "soft")

    _ = actor.arm(
        sd="R",
        fn=aa.tool(
            actor=actor,
            at=lambda t: Vector(ts(t)),
            elbow=lambda t: (0.78 - 0.10 * math.sin(ph(t)) * c(t), -0.45, -0.38),
            roll=lambda t: 28 + 7 * math.sin(ph(t)) * c(t),
            flex=lambda t: -2 + 13 * c(t) * math.sin(ph(t)),
            dev=lambda t: -31 + 10 * c(t) * (1 - math.cos(ph(t))),
            tip=tip,
        ),
        start=1125.0,
        end=1129.0,
        e="soft",
        lag=0.0,
    )
    _ = aa.arm(
        actor=actor,
        sd="L",
        keys=[
            aa.Reach(f=1089, at=(0.38, 0.14, -0.88), el=(0.62, -0.70, -0.30), roll=28, flex=8),
            aa.Reach(f=1097, at=(0.60, -0.14, -0.74), roll=30, flex=-10),
            aa.Reach(f=1108, at=(0.40, 0.10, -0.88), flex=8),
            aa.Reach(f=1115, at=(0.34, 0.34, -0.84), roll=36, flex=14),
            aa.Reach(f=1123, at=(0.58, -0.16, -0.76), roll=28, flex=-6),
            aa.Reach(f=1130, at=(0.52, -0.12, -0.82), flex=0),
            aa.Reach(f=1149, at=(0.40, 0.16, -0.88), roll=34, flex=10),
        ],
        soft=1.6,
    )
    _ = actor.hand("L", "elegant", -1e9, 1000)
    _ = actor.look((3, 150, 45), 1000, 1001, until=1106, out=10, w=0.8)
    _ = actor.look((-130, 900, 300), 1106, 1122, w=0.62)

def beat(g: G) -> X:
    """the disc flares on the downbeat and answers every beat"""
    flares = ((1104, 1.15), (1115, 0.22), (1126, 0.40), (1138, 0.22), (1143, 0.16))
    return keyed(
        g=g, keys=[(f, 1.0 + sum(a * math.exp(-(f - h) / 3.2) for h, a in flares if f >= h)) for f in range(1100, 1154)]
    )

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).use_denoising = False
    _ = sky(
        [
            (-8, (0.0012, 0.0008, 0.0006)),
            (0, (0.020, 0.0095, 0.0035)),
            (9, (0.0065, 0.0034, 0.0018)),
            (28, (0.0020, 0.0012, 0.0009)),
            (70, (0.0008, 0.0006, 0.0006)),
        ]
    )
    q = seq.GAL
    _ = galaxy(
        n=shot.count("--n", 2600000),
        radius=q.radius,
        center=q.center,
        tilt=q.tilt,
        arms=q.arms,
        a=q.a,
        pitch=q.pitch,
        spin=seq.spin_nodes,
        level=lambda g: beat(g) * 2.6,
        gas_level=beat,
    )
    if "--nowater" not in shot.args:
        _ = water(rough=0.028, ripple=0.022, size=7000, haze=HZ, color=(0.0008, 0.0006, 0.0005, 1))
    _ = seq.dust_ring()
    rig, _a = seq.heroine(
        shot=shot,
        key="S13b",
        act=act,
        wind=aa.stream(),
        f0=shot.f0,
        f1=shot.f1,
        track={
            "blink": face.blinks([1119]),
            "gaze_x": [(1100, 0.0), (1126, 0.15)],
            "gaze_y": [(1100, 0.1), (1124, 0.45)],
            "iris_reflection": [(0, None)],
        },
    )
    _ = baton.hold(rig, "R", power=5.0)
    for f, lv, rm, item in (
        (1104, 0.10, 1.5, 1.7),
        (1114, 0.20, 1.4, 1.2),
        (1124, 0.62, 1.1, 0.62),
        (1148, 0.80, 1.0, 0.5),
    ):
        _ = toon.set_key(
            direction=(0.78, 0.34, -0.46),
            key="#FFE4B8",
            shade="#6E667E",
            rim=rm,
            rim_col="#FFC877",
            level=lv,
            line=item,
            frame=f,
            sky="#B6B8CC",
            ground="#D8A878",
            soft=0.04,
            mid=0.60,
            deep=0.75,
            amb=1.4,
            pen=1.1,
            occ=1.2,
            kick=0.40,
        )
    cam = camera((0, -3, 1.5), look=(0, 0, 1.5), lens=24)
    for f in range(shot.f0 - 1, shot.f1 + 2):
        p, ln, sh = lens(f)
        seq.set_cam(cam, f, p, Vector((0, 1, 0)), ln)
        bl.lens(cam).shift_y = sh
        _ = bl.lens(cam).keyframe_insert("shift_y", frame=f)

S.run(build)
