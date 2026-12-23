from __future__ import annotations

import math
from types import ModuleType
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, seq
from blender.shots.ndsl import shader
from blender.shots.worlds import ink_mountains, paper_world, seal
from char.lib import anim, dyn, toon
from char.lib.anim import Actor
from common.bl import lens, mesh, picked, scene_cycles

import bpy
from mathutils import Vector
import numpy as np
from scipy.interpolate import CubicSpline

# belongs to the name of the baked performance, see seq.heroine
KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S12", 1014, 1103, spp=40, mblur=True, shutter=0.24)
HZ: Final[float] = 1.30  # height of the drawn line = height of the camera = horizon
RISE: Final[dict[str, int]] = {"far2": 1035, "far1": 1046, "left": 1052, "main": 1058, "near": 1066}
SEAL: Final[int] = 1081
# she stands on the right, looks left; the pen runs from X0 to X1
HER: Final[tuple[float, float]] = (0.66, -0.44)
X0: Final[float] = 0.02
X1: Final[float] = 0.46
T0: Final[int] = 1014
T1: Final[int] = 1025
CAM0: Final[seq.Stand] = (0.20, 2.55, 38, 0.030)
NIB: Final[float] = -0.10  # the writing end of the pen, metres from her grip

def act(actor: Actor) -> None:
    """One stroke is the horizon. She draws it like a bow, not with the hand but with the back: the weight stands over
    the right foot where the line begins and is over the left one where it ends (f1025), the wrist flicks the pen off
    the paper.
    She looks along what she has written, breathes, gets her hand under it, and lifts the mountains out of the line
    (f1058). The hand comes down once, exactly with the seal (f1081), gathers, and throws the arc of ink into the sky
    (f1092-1101)."""
    aa.own(actor)
    actor.place(HER, yaw=-56, stance=0.030)
    p = seq.anim_prop(actor)
    actor.poise("L", fwd=0.075, wide=0.03, toe=18)
    w = aa.curve
    wr = anim.Wrist(
        roll=w([(T0 - 14, 52), (T0 - 1, 48), (T0 + 5, 43), (T1 - 2, 37), (T1 + 3, 30)]),
        flex=w([(T0 - 14, 20), (T0 - 2, 17), (T0 + 4, 12), (T1 - 3, 6), (T1, -2), (T1 + 3, -16)]),
        dev=w([(T0 - 8, 6), (T0 + 4, 3), (T1 - 1, 0), (T1 + 3, -8)]),
        elbow=w([(T0 - 8, (0.10, -0.26, -0.12)), (T0 + 4, (0.02, -0.30, -0.05)), (T1, (0.06, -0.34, 0.04))]),
    )
    ink = actor.write_line(
        stroke=[(X0 - 0.05, 0, HZ), (X1, 0, HZ)],
        start=T0 - 1,
        end=T1,
        normal=(0.25, -1, 0),
        tip=p(NIB),
        hand="pen",
        lead=14,
        until=T1 + 6,
        out=2,
        wrist=wr,
    )
    for item in actor.last.values():
        item.v = 0.0  # the trunk goes there by itself, see flow
    n = Vector((0.25, -1, 0)).normalized()
    # the same line, the nib exactly on it
    _ = actor.arm(
        sd="R",
        fn=aa.tool(
            actor=actor,
            at=lambda t: (
                ink(t)
                + n * (0.10 * (1 - anim.ease((t - T0 + 15) / 14, "out")) + 0.05 * anim.ease((t - T1) / 8, "soft"))
            ),
            elbow=wr.elbow,
            roll=wr.roll,
            flex=wr.flex,
            dev=wr.dev,
            tip=p(NIB),
        ),
        start=T0 - 15,
        end=T0 - 4,
        e="io",
        until=T1 + 6,
        out=2,
        lock=True,
    )
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=T0 - 12, side=-0.030, up=-0.010, hips=(1, -2, -3), torso=(0, -4, -2), face=(-3, 3, -2)),
            aa.Stance(
                f=T0 - 1, side=-0.060, fwd=0.010, up=-0.022, hips=(2, -5, -7), torso=(1, -9, -7), face=(-5, 6, -3)
            ),
            aa.Stance(
                f=T0 + 5, side=-0.016, fwd=0.002, up=-0.028, hips=(2, -1, -5), torso=(1, -3, -9), face=(-5, 3, 0)
            ),
            aa.Stance(f=T1, side=0.050, fwd=-0.010, up=-0.016, hips=(0, 3, -3), torso=(-3, 3, -14), face=(-4, 0, 6)),
            aa.Stance(
                f=T1 + 4, side=0.064, fwd=-0.014, up=0.004, hips=(-1, 4, 0), torso=(-6, 4, -13), face=(-4, -2, 8)
            ),
            aa.Stance(
                f=T1 + 10, side=0.052, fwd=-0.004, up=-0.004, hips=(0, 3, 3), torso=(-3, 2, -4), face=(-2, -1, 5)
            ),
            aa.Stance(f=1038, side=0.020, fwd=0.006, up=-0.030, hips=(3, 1, -1), torso=(5, 1, 2), face=(3, 2, 0)),
            aa.Stance(f=1043, side=-0.004, fwd=0.010, up=-0.056, hips=(6, 0, -6), torso=(9, -3, -6), face=(-2, 2, -4)),
            aa.Stance(f=1050, side=-0.010, up=-0.022, hips=(2, 0, -5), torso=(0, 1, -8), face=(-8, 1, -4)),
            aa.Stance(
                f=1058.5, side=-0.022, fwd=0.012, up=0.014, hips=(-2, -3, -5), torso=(-11, 7, -8), face=(-12, -4, 0)
            ),
            aa.Stance(f=1070, side=-0.026, up=0.004, hips=(-1, -3.5, -6), torso=(-8, 7, -9), face=(-10, -3, 0)),
            aa.Stance(f=1077, side=0.0, fwd=0.0, up=0.010, hips=(-1, 0, 0), torso=(-9, 2, 2), face=(-9, 0, 4)),
            aa.Stance(f=1081, side=0.024, fwd=0.020, up=-0.034, hips=(5, 2, 7), torso=(10, -1, 12), face=(5, 1, 4)),
            aa.Stance(f=1084, side=0.020, fwd=0.012, up=-0.018, torso=(5, 0, 9), face=(1, 1, 3)),
            aa.Stance(f=1089, side=0.012, up=-0.050, hips=(5, 2, 8), torso=(8, 2, 15), face=(-1, 2, 6)),
            aa.Stance(f=1094, side=-0.016, fwd=0.012, up=-0.010, hips=(0, -2, -6), torso=(-4, 2, -6), face=(-8, 0, -6)),
            aa.Stance(f=1101, side=-0.034, up=0.006, hips=(-1, -4, -9), torso=(-8, 5, -13), face=(-10, -3, -8)),
            aa.Stance(f=1108, side=-0.030, up=0.004, hips=(0, -3, -8), torso=(-6, 3, -10), face=(-8, -1, -5)),
        ],
        soft=1.3,
    )
    ks = [
        aa.Reach(f=T1 - 2, at=aa.here(actor, T1 - 2), el=(0.06, -0.34, 0.04), roll=36, flex=3, dev=0),
        aa.Reach(f=T1, at=aa.here(actor, T1), el=(0.08, -0.36, 0.00), roll=34, flex=-2, dev=-2),
        aa.Reach(f=T1 + 3, at=(0.60, 0.06, 0.14), el=(0.18, -0.50, -0.30), roll=30, flex=-14, dev=-6),
        aa.Reach(f=T1 + 6, at=(0.68, 0.34, 0.20), el=(0.32, -0.60, -0.56), roll=28, flex=-8, dev=-6),
        aa.Reach(f=T1 + 9, at=(0.56, 0.50, 0.10), el=(0.42, -0.62, -0.64), roll=26, flex=6),
        aa.Reach(f=1038, at=(0.40, 0.58, -0.24), el=(0.44, -0.62, -0.66), roll=26, flex=20, dev=-2),
        aa.Reach(f=1042.5, at=(0.44, 0.52, -0.66), el=(0.55, -0.62, -0.52), roll=10, flex=14, dev=-6),
        aa.Reach(f=1049, at=(0.72, 0.56, -0.14), el=(0.42, -0.55, -0.72), roll=2, flex=6),
        aa.Reach(f=1053.5, at=(0.60, 0.36, 0.60), el=(0.60, -0.50, -0.62), roll=14, flex=2, dev=-12),
        aa.Reach(f=1058.5, at=(0.32, 0.16, 0.92), el=(0.85, -0.45, -0.28), roll=28, flex=0, dev=-18),
        aa.Reach(f=1070, at=(0.26, 0.10, 0.94), roll=30, flex=-3),
        aa.Reach(f=1075.5, at=(0.36, 0.34, 0.80), el=(0.75, -0.45, -0.45), roll=36, flex=-10, dev=-14),
        aa.Reach(f=1081, at=(0.34, 0.86, -0.20), el=(0.60, -0.35, -0.72), roll=62, flex=16, dev=-6),
        aa.Reach(f=1083.5, at=(0.33, 0.84, -0.12), flex=8),
        aa.Reach(f=1089, at=(0.14, 0.56, -0.72), el=(0.70, -0.55, -0.45), roll=34, flex=10, dev=-8),
        aa.Reach(f=1093, at=(0.62, 0.70, -0.26), el=(0.50, -0.45, -0.74), roll=16, flex=0, dev=-14),
        aa.Reach(f=1097.5, at=(0.86, 0.40, 0.30), roll=16, flex=-4),
        aa.Reach(f=1103, at=(0.70, 0.36, 0.60), el=(0.6, -0.45, -0.66), roll=20, flex=-6, dev=-16),
    ]
    _ = aa.arm(actor, "R", ks, soft=1.05, start=T1 - 0.4, end=T1 + 2.2)
    # the free arm is the weight on the other side: it trails low behind her while the chest opens with the stroke.
    # (If it held the sleeve of the writing hand, this lens would not see the hand, only two white sleeves in one
    # lump)
    _ = aa.arm(
        actor=actor,
        sd="L",
        keys=[
            aa.Reach(f=T0 - 12, at=(0.30, 0.04, -0.91), el=(0.54, -0.76, -0.36), roll=16, flex=8),
            aa.Reach(f=T0 + 2, at=(0.36, 0.06, -0.89), roll=24),
            aa.Reach(f=T1 + 3, at=(0.54, -0.20, -0.78), el=(0.55, -0.72, -0.40), roll=30, flex=-6),
            aa.Reach(f=T1 + 14, at=(0.36, -0.04, -0.90), flex=8),
            aa.Reach(f=1044, at=(0.34, 0.22, -0.88), roll=30, flex=14),
            aa.Reach(f=1060, at=(0.52, -0.16, -0.80), roll=28, flex=-8),
            aa.Reach(f=1074, at=(0.44, -0.10, -0.86), flex=2),
            aa.Reach(f=1082, at=(0.36, 0.20, -0.88), flex=10),
            aa.Reach(f=1096, at=(0.60, -0.14, -0.74), roll=30, flex=-10),
            aa.Reach(f=1108, at=(0.50, -0.10, -0.82), flex=0),
        ],
        soft=1.6,
    )
    _ = actor.hand("L", "court", -1e9, 900)
    _ = actor.hand("L", "elegant", T1 - 2, T1 + 5)
    _ = actor.hand("R", "pen", -1e9, T0 - 30)
    _ = actor.look((-1.5, -1.15, 1.30), T0 - 24, T0 - 12, until=1027, out=9, w=0.8)
    _ = actor.look((-9.0, 1.2, 1.42), 1026, 1033, until=1040, out=14, w=0.85)
    _ = actor.look((3, 150, 45), 1036, 1048, w=0.9)  # the pen, then along the line, then what grows out of it

def wash_under_her() -> bpy.types.Object:
    """she stands on the paper: a pale wash of ink under her hem that runs off to the side away from the light, with
    the dry edge a real wash has"""
    _ = bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=2, y_subdivisions=2, size=1, location=(HER[0] + 0.34, HER[1] + 0.22, 0.003)
    )
    o = picked()
    o.name = "wash"
    o.scale = (3.4, 2.4, 1)
    o.rotation_euler = (0, 0, math.radians(22))
    m, g, done = shader("wash")
    p = g.tc("Object")
    n = g.noise(p, 2.6, detail=5)
    x, y = p.x * 2.0 + 0.18, p.y * 2.0
    r = (x * x + y * y) ** 0.5 + (n - 0.5) * 0.52
    pool = 1.0 - g.step(0.12, 0.80, r)
    rim = g.step(0.66, 0.74, r) * (1.0 - g.step(0.74, 0.86, r))
    d = ((p.x * 2.0 + 0.38) ** 2 + (p.y * 2.0 + 0.14) ** 2) ** 0.5
    foot = 1.0 - g.step(0.02, 0.30, d)
    a = g.sat(pool * 0.42 + rim * 0.13 + foot * 0.50)
    c = 1.0 - a
    _ = done(g.transparent(g.xyz(c, c * 1.0, c * 0.995)))
    _ = mesh(o).materials.append(m)
    for v in ("visible_shadow", "visible_diffuse", "visible_glossy"):
        setattr(o, v, False)
    return o

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).use_denoising = False
    _ = paper_world()
    _ = ink_mountains(RISE, origin=(10.26, 0, HZ))
    _ = seal((-39.3, 300, HZ + 111.2), 16.5, SEAL)
    rig, a = seq.heroine(
        shot=shot,
        key="S12b",
        act=act,
        wind=dyn.mix((980, dyn.calm((1, 0.3, 0), k=0.7)), (1022, dyn.calm((1, 0.3, 0))), (1040, aa.stream())),
        f0=shot.f0,
        f1=shot.f1,
        track={
            "blink": [(1013, 0.12), (1025, 0.14), (1026.5, 0.14), (1029, 1.0), (1030, 1.0), (1034, 0.0)],
            "squint": [(1013, 0.22), (1025, 0.22), (1030, 0.0)],
            "gaze_x": [(1013, -0.55), (1025, -0.60), (1029, -0.35), (1036, -0.25), (1046, 0.0)],
            "gaze_y": [(1013, -0.35), (1025, -0.45), (1031, -0.05), (1036, 0.05), (1046, 0.30)],
            "brow_angle": [(1013, -0.38), (1025, -0.38), (1032, -0.05)],
            "brow_raise": [(1028, 0.0), (1042, 0.18)],
        },
    )
    for f, item in ((1014, 0.55), (1030, 0.6), (1046, 1.0), (1064, 1.7), (1090, 2.0)):
        _ = toon.set_key((0.62, 0.52, -0.58), key="#FFFFFF", shade="#EFE4DC", rim=0, level=1.0, line=item, frame=f)
    _ = wash_under_her()
    pen = seq.light_stick("pen", length=0.30, r=0.0050, col="#F0962E", strength=2.2, flip=True)
    _ = anim.hold_prop(rig, pen, "hand.R", "pen")
    # frame, distance, lens, vertical shift, x ; the last one is the first camera of S13
    ks = [
        (1013, 2.55, 38, 0.030, 0.20),
        (1022, 2.52, 38, 0.031, 0.24),
        (1030, 2.9, 36, 0.038, 0.42),
        (1037, 4.6, 32, 0.054, 1.1),
        (1046, 8.6, 28.5, 0.077, 2.7),
        (1059, 18.0, 25, 0.100, 6.2),
        (1072, 24.5, 24.2, 0.105, 8.4),
        (1088, 28.6, 24, 0.107, 9.7),
        (1104, 30.46, 24, 0.107, 10.26),
    ]
    t = [k[0] for k in ks]
    d = CubicSpline(t, np.log([k[1] for k in ks]))
    l_ = CubicSpline(t, [k[2] for k in ks])
    sh = CubicSpline(t, [k[3] for k in ks])
    xx = CubicSpline(t, [k[4] for k in ks])
    _ = seq.ink_line(HZ, (X0, X1), (T0, T1), CAM0, [(f, float(xx(f))) for f in range(1013, 1105)])
    _ = seq.ink_spray(HZ, T0, cam0=CAM0)
    _ = seq.pen_glow(a, T0, 1034, NIB)
    cam = camera((0, -3.4, HZ), look=(0, 0, HZ), lens=33)
    for f in range(shot.f0 - 1, shot.f1 + 2):
        seq.set_cam(cam, f, (float(xx(f)), -math.exp(float(d(f))), HZ), Vector((0, 1, 0)), float(l_(f)))
        lens(cam).shift_y = float(sh(f))
        _ = lens(cam).keyframe_insert("shift_y", frame=f)
    _ = seq.arc_of_ink(cam, 1092, 1101, lambda f: math.exp(float(d(min(f, 1104)))))

S.run(build)
