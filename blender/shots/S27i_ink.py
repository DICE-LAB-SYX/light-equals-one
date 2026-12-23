from __future__ import annotations

from dataclasses import replace
import math
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import act_kit, poster_act, seq
from blender.shots.worlds import RANGES, ink_mountains, paper_world, seal
from char.lib import anim, dyn, toon
from char.lib.acting import Stroke
from char.lib.anim import Actor
from common.bl import lens, scene_cycles, skeleton

import bpy
from mathutils import Vector

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=40, mblur=True, shutter=0.16)
S.only = set(range(2510, 2533))
CUT: Final[int] = 2521

def act(actor: Actor) -> None:
    """2521-32: a stroke written into the air: the pen comes down across the picture and is flicked off to the side,
    the other hand holds the wide sleeve back, as one does with a brush; her eyes go with the point and then find us,
    with a small smile about what stands there now"""
    p = act_kit.pose
    actor.place((0, 0), yaw=-24)
    _ = actor.hand("R", "pen", -1e9, 2490)
    _ = actor.gesture(
        sd="R",
        keys=[
            Stroke(f=2500, at=(0.10, 0.62, -0.20), el=(0.70, -0.30, -0.70), roll=-30, flex=6, dev=2),
            Stroke(
                f=2519,
                go=2506,
                at=(0.02, 0.62, 0.10),
                el=(0.72, -0.36, -0.60),
                roll=-72,
                flex=-6,
                dev=36,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2524.5,
                go=2519.4,
                at=(0.16, 0.66, -0.16),
                via=[(-0.10, 0.70, -0.04)],
                el=(0.70, -0.34, -0.63),
                roll=-70,
                flex=8,
                dev=22,
                ant=0,
                over=0.05,
                snap=0.8,
            ),
            Stroke(
                f=2529.5,
                go=2524.8,
                at=(0.34, 0.58, 0.10),
                via=[(0.30, 0.66, -0.10)],
                el=(0.62, -0.40, -0.68),
                roll=-70,
                flex=-10,
                dev=34,
                ant=0,
                over=0.07,
                snap=0.7,
            ),
            Stroke(
                f=2537,
                go=2530,
                at=(0.36, 0.56, 0.14),
                el=(0.62, -0.40, -0.68),
                roll=-72,
                flex=-12,
                dev=36,
                ant=0,
                over=0,
                snap=0.0,
            ),
        ],
        body=0.4,
    )
    _ = actor.sway(
        [
            p((2, 4, -11), f=2500),
            p((-2, 3, 0), f=2519, go=2505, up=0.004, side=0.010, hips=(0, -2, 6), torso=(-2, 1, 8), late=1),
            p((10, -2, -10), f=2525, go=2519, up=-0.014, side=-0.012, hips=(2, 1, -2), torso=(6, -1, -2), late=0.0),
            p(
                head=(-6, 4, -16),
                f=2531,
                go=2525.5,
                up=0.0,
                side=-0.024,
                hips=(0, 3, -5),
                torso=(-3, -3, -8),
                late=0.0,
                over=0.08,
            ),
        ]
    )
    b = skeleton(actor.rig).bones
    arm = act_kit.line(actor, "forearm.R", b["forearm.R"].head_local, b["hand.R"].head_local, 2490, 2537)
    _ = actor.arm("L", actor.hang(swing=-5, out=2, bend=18, twist=4, wrist=5, drop=2), -1e9, 2490)
    _ = actor.hand("L", "court", -1e9, 2490)
    act_kit.stroke(
        actor=actor,
        sd="L",
        where=arm,
        f0=2512,
        f1=2600,
        u=[(2510, 0.66), (2521, 0.70), (2536, 0.74)],
        el=(0.66, -0.20, -0.72),
        roll=-6,
        flex=18,
        dev=-4,
        hand="hold_cloth",
        lead=16,
        off=(0.012, -0.026, -0.060),
    )

def build(shot: Shot) -> None:
    s = shot.scene
    s.render.motion_blur_position = "START"
    scene_cycles(s).use_denoising = False
    _ = paper_world()
    z = 1.3
    a = {
        "far2": replace(RANGES["far2"], y=300, w=700, rise=8, wet=8.0),
        "far1": replace(RANGES["far1"], y=205, w=500, x=-40, rise=8, wet=8.0),
        "left": replace(RANGES["left"], y=140, w=370, x=30, rise=7, wet=8.0),
        "main": replace(RANGES["main"], y=84, w=285, x=-42, rise=7, wet=8.0),
        "near": replace(RANGES["near"], y=30, w=112, x=8, z=-1.2, rise=6, wet=7.0),
    }
    a1 = ink_mountains(
        t0={"far2": 2499, "far1": 2503, "left": 2505, "main": 2508, "near": 2511},
        origin=(0, 0, z),
        ranges=a,
        overshoot=1.6,
    )
    b = {
        "far1": replace(RANGES["far1"], y=150, w=300, x=-26),
        "main": replace(RANGES["main"], y=74, w=172, x=-38, z=-9),
    }
    a2 = ink_mountains({}, origin=(0, 0, z), names=("far1", "main"), ranges=b)
    sl = seal((-16.6, 70, z - 4.7), 2.6, 2400, name="seal2")

    def show(o: bpy.types.Object, on: bool) -> None:
        for f in (2508, CUT - 1, CUT):
            o.hide_render = not ((f < CUT) == on)
            _ = o.keyframe_insert("hide_render", frame=f)

    for o in a1.values():
        show(o, True)
    for o in (*a2.values(), sl):
        show(o, False)
    rig, _a_all = seq.heroine(
        shot=shot,
        key="S27i",
        act=act,
        wind=seq.wind_mix([(2480, "strong_side", (1, 0.25, 0.05), 0.75)]),
        f0=CUT,
        f1=CUT + 11,
        track={
            "blink": [(2521, 0.30), (2524, 0.44), (2526.8, 0.52), (2529.4, 0.14), (2532, 0.20)],
            "wide": [(2527, 0.0), (2529.6, 0.10)],
            "mouth": [(2520, poster_act.ICE)],
            "brow_angle": [(2521, 0.09), (2525, 0.09), (2530, 0.09)],
            "gaze_x": [(2521, -0.30), (2524, -0.42), (2526.5, -0.20), (2529, 0.05)],
            "gaze_y": [(2521, 0.05), (2524.5, -0.45), (2526.5, -0.20), (2529, 0.0)],
            "brow_raise": [(2521, 0.16), (2529, 0.10)],
            "squint": [(2526, 0.0), (2530, 0.04)],
        },
        px=3072,
    )
    pen = seq.light_stick("pen", length=0.26, r=0.0045, col="#F0962E", strength=2.0)
    _ = anim.hold_prop(rig, pen, "hand.R", "pen")
    for o in (rig, *rig.children_recursive, pen):
        show(o, False)
    _ = toon.set_key((0.45, 0.72, -0.52), key="#FFFFFF", shade="#EADCD6", rim=0, level=1.0, line=0.30)
    _ = seq.ink_dots(2503, 2521)
    cam = camera((0, -3, z), look=(0, 0, z), lens=30)
    for f in range(2507, 2535):
        if f < CUT:
            u = (f - 2510) / 10
            seq.set_cam(
                cam=cam,
                f=f,
                loc=Vector((-14 + 17 * u, -22 + 24 * u, z)),
                d=Vector((-0.10 + 0.08 * u, 1, 0)),
                lens=24,
                roll=math.radians(5 - 5 * u),
            )
            lens(cam).shift_y = 0.215
        else:
            u = (f - CUT) / 11
            seq.set_cam(cam, f, Vector((-0.20 + 0.07 * u, -1.28 + 0.07 * u, 1.50)), Vector((0.055, 1, 0.0)), 46)
            lens(cam).shift_y = 0.035
        _ = lens(cam).keyframe_insert("shift_y", frame=f)
    for fc in dyn.channelbag(cam).fcurves:
        for p in fc.keyframe_points:
            p.interpolation = "CONSTANT" if int(p.co[0]) == CUT - 1 else "LINEAR"

S.run(build)
