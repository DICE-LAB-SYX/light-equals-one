from __future__ import annotations

from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import Framing, area, cam_path, camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, peel
from char.lib.acting import FaceTrack
from common.bl import scene_cycles
from common.kinds import F64

from mathutils import Vector
import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor

    import bpy

S: Final[Shot] = Shot("S09", 789, 833, spp=64, bounces=3)
# comp: 806 ink, 811 print, 817 pixels, 823 water, 828 cel
CUTS: Final[list[tuple[int, peel.Stage]]] = [(789, "wire"), (797, "clay"), (806, "final")]
# the eyes open on the lens, before the body has come round, and stay there
FACE: Final[FaceTrack] = {
    "blink": [(789, 0.0), (800, 0.0), (803, 1.0), (805, 1.0), (808.5, 0.0), (833, 0.0)],
    "gaze_x": [
        (789, -0.9),
        (806, -0.8),
        (809, -0.45),
        (811, 0.0),
        (814, 0.22),
        (818, 0.12),
        (824, -0.14),
        (833, -0.26),
    ],
    "gaze_y": [(789, -0.3), (806, -0.3), (810, 0.0), (816, -0.12), (824, -0.20), (833, -0.12)],
    "brow_angle": [(789, -0.40), (812, -0.38), (828, -0.24)],
    "wide": [(805, 0.0), (810, 0.16), (818, 0.04), (828, 0.10)],
    "highlight_size": [(789, 1.3)],
}
YAW: Final[list[tuple[float, float]]] = [
    (774, 216),
    (781, 213),
    (789, 203),
    (794, 190),
    (798, 171),
    (802, 143),
    (806, 107),
    (810, 69),
    (813.5, 41),
    (817, 24),
    (821, 14),
    (826, 9.5),
    (834, 8),
]

def perform(rig: bpy.types.Object) -> Actor:
    """One movement, one reason for it: she turns to us and lifts the baton. The eyes find the lens first and stay on
    it, the hips whip round, the arm hangs behind, falls through its lowest point just as the ink sets in (806-810),
    and swings out and up into one line from the left hand to the tip of the baton. The weight goes down with the arm
    and up with the arm."""
    from char.lib import anim, dyn

    a = anim.Actor(rig)
    aa.own(a, 0.4)
    end = 8.0
    yaw = aa.curve(YAW, 1.6)
    a.place((0, 0), YAW[0][1])
    _ = a.ly("root.yaw", yaw, -1e8, -1e8, "lin")

    def st(sd: str, y: float, w: float, f: float, toe: float = 5.0) -> tuple[Vector, float]:
        return a.stand(sd, Vector((0, 0, 0)), y, w, f, toe)

    # feet: she opens over the left foot, the right one travels round, the left one closes, the right one sets the
    # stance: a small lunge to the side of the arm
    a.step("R", 783, 794, *st("R", YAW[0][1] - 78, 0.05, 0.05), h=0.05)
    a.step("L", 795, 804, *st("L", YAW[0][1] - 136, 0.02, 0.0), h=0.05)
    a.step("R", 803, 812, *st("R", end + 14, 0.06, 0.07), h=0.05)
    a.step("L", 811.5, 819, *st("L", end + 4, 0.085, -0.04), h=0.035)
    a.step("R", 818, 826, *st("R", end, 0.058, 0.060, 16.0), h=0.022)
    aa.flow(
        actor=a,
        keys=[
            aa.Stance(f=770, side=0.0, up=-0.020, hips=(2, 0, 3), torso=(3, 2, 6), face=(3, 0, -6)),
            aa.Stance(f=787, side=-0.012, fwd=0.0, up=-0.040, hips=(4, 1, -9), torso=(7, 5, 12), face=(4, 3, -26)),
            aa.Stance(f=797, side=-0.020, up=-0.046, hips=(5, 2, -13), torso=(8, 5, 13), face=(1, 3, -52)),
            aa.Stance(f=805, side=-0.006, up=-0.054, hips=(6, 1, -10), torso=(9, 2, 10), face=(0, 1, -58)),
            aa.Stance(f=811, side=0.020, up=-0.060, hips=(5, -2, -3), torso=(8, -4, 4), face=(0, 1, -42)),
            aa.Stance(f=816, side=0.044, up=-0.034, hips=(2, -4, 4), torso=(2, 3, -5), face=(-1, -2, -16)),
            aa.Stance(f=821.5, side=0.052, up=-0.018, hips=(0, -6, 7), torso=(-5, 10, -10), face=(4, -7, -1)),
            aa.Stance(f=828, side=0.056, up=-0.007, hips=(-1, -6, 8), torso=(-9, 11, -11), face=(7, -10, 3)),
            aa.Stance(f=836, side=0.052, up=-0.010, hips=(-1, -5.5, 7), torso=(-8, 10, -10), face=(7, -9, 3)),
        ],
        soft=1.6,
    )
    ks = [
        aa.Reach(f=770, at=(0.74, -0.16, -0.60), el=(0.45, -0.70, -0.50), roll=20, flex=4, dev=-18),
        aa.Reach(f=786, at=(0.80, -0.06, -0.56), roll=18, flex=4, dev=-20),
        aa.Reach(f=796, at=(0.80, 0.20, -0.50), el=(0.50, -0.65, -0.55), roll=16, flex=2),
        aa.Reach(f=802, at=(0.66, 0.38, -0.58), roll=14, flex=0),
        aa.Reach(f=807.5, at=(0.38, 0.38, -0.82), el=(0.62, -0.62, -0.40), roll=10, flex=-2, dev=-20),
        aa.Reach(f=812, at=(0.30, 0.22, -0.915), el=(0.62, -0.66, -0.36), roll=6, flex=0),
        aa.Reach(f=816, at=(0.66, 0.20, -0.70), el=(0.50, -0.60, -0.60), roll=8, flex=0, dev=-22),
        aa.Reach(f=819.5, at=(0.95, 0.18, -0.14), el=(0.35, -0.55, -0.76), roll=14, flex=2),
        aa.Reach(f=823, at=(0.89, 0.17, 0.34), roll=20, flex=4),
        aa.Reach(f=828, at=(0.75, 0.14, 0.62), el=(0.50, -0.50, -0.70), roll=26, flex=4, dev=-25),
        aa.Reach(f=838, at=(0.70, 0.12, 0.685), roll=28, flex=3, dev=-25),
    ]
    _ = aa.arm(a, "R", ks, soft=1.4, drag=1.0)
    _ = a.hand("R", "baton", -1e8, -1e8)
    ls = [
        aa.Reach(f=770, at=(0.46, 0.02, -0.84), el=(0.75, -0.60, -0.20), roll=14, flex=10, dev=0),
        aa.Reach(f=789, at=(0.56, -0.12, -0.76), roll=20, flex=6),
        aa.Reach(f=800, at=(0.44, 0.10, -0.84), roll=26, flex=8),
        aa.Reach(f=808, at=(0.34, 0.34, -0.82), el=(0.75, -0.55, -0.35), roll=40, flex=14),
        aa.Reach(f=815, at=(0.62, 0.40, -0.60), roll=60, flex=12),
        aa.Reach(f=822, at=(0.88, 0.24, -0.30), el=(0.45, -0.55, -0.70), roll=72, flex=2, dev=4),
        aa.Reach(f=829, at=(0.93, 0.10, -0.18), roll=74, flex=-6, dev=6),
        aa.Reach(f=840, at=(0.92, 0.06, -0.22), roll=74, flex=-9, dev=6),
    ]
    _ = aa.arm(a, "L", ls, soft=1.7, drag=0.9)
    _ = a.hand("L", "elegant", -1e8, -1e8)
    _ = a.look(lambda t: Vector((-0.20, -4.6, 0.86)), 800, 811, w=0.88)
    _ = a.bake(740, 842)
    _ = dyn.bake(
        rig=rig,
        f0=783,
        f1=840,
        wind=dyn.mix(
            (783, dyn.calm((0.6, -0.3, 0))),
            (792, aa.astern(a, 0.62)),
            (809, aa.astern(a, 0.62)),
            (818, dyn.strong_side((1, 0.30, 0.08), k=0.90)),
            (828, dyn.strong_side((1, 0.25, 0.06), k=0.72)),
            (842, dyn.sea_breeze((1, 0.2, 0.05), k=1.4)),
        ),
        preroll=40,
    )
    return a

def build(shot: Shot) -> None:
    rig = shot.cast()
    from char.lib import toon

    for f, m, d in ((805, 0.42, 0.55), (806, 0.0, 0.0), (822, 0.0, 0.0), (823, 0.42, 0.55)):
        # ink, print and pixels want two clean tones
        _ = toon.set_key(
            direction=(0.55, 0.62, -0.56),
            key="#FFFFFF",
            shade="#FFF2EC",
            level=1.0,
            rim=0.0,
            line=1.15,
            mid=m,
            deep=d,
            frame=f,
        )
    scene_cycles(shot.scene).transparent_max_bounces = 64
    peel.curve_shape()
    _ = peel.paper_world(light=0.30)
    _ = peel.paper_ground(dark=0.985, ao=0.9)
    a = perform(rig)
    _ = aa.play_face("S09", FACE, 789, 833)
    peel.pass_setup(rig)
    _ = peel.pass_schedule(rig, CUTS)
    b, tip, butt = peel.light_baton(rig, "R")

    def pt(f: float, q: Vector) -> F64:
        return np.array(a.point(f, "hand.R", q))

    _ = peel.LightLine(
        name="BGLOW",
        pts=lambda f: [pt(f, butt), pt(f, tip)],
        f0=789,
        f1=833,
        r=0.0046,
        px=3.0,
        halo=5.0,
        n=6,
        heart=lambda f: 0.0 if 806 <= f < 828 else 0.18,
    )
    # on ivory a white-hot stick would vanish: the baton is one firm orange line, with a little light in its core
    # outside the drawn styles
    b.hide_render = True
    _ = area((-2.6, -3.2, 4.2), (0, 0, 1.1), 1.4, 290, "#FFFFFF")
    _ = area((3.2, 1.6, 2.4), (0, 0, 1.2), 1.2, 70, "#FFFFFF")
    cam = camera((0, -4, 1.2), look=(0, 0, 1.2), lens=50)
    cam_path(
        cam=cam,
        keys=[
            Framing(786, (0.50, -5.20, 1.02), (0.10, 0, 1.16), 50),
            Framing(800, (0.34, -5.00, 1.00), (0.05, 0, 1.21), 50),
            Framing(815, (0.0, -4.70, 0.99), (-0.12, 0, 1.36), 50),
            Framing(828, (-0.28, -4.50, 1.02), (-0.27, 0, 1.50), 50),
            Framing(838, (-0.34, -4.42, 1.03), (-0.29, 0, 1.52), 50),
        ],
    )

S.run(build)
