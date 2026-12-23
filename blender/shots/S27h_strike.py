from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Final

from blender.lib import backdrop, baton
from blender.lib.opus_lib import aim, camera, lin, world
from blender.lib.shot import Shot, ease, hold_cuts
from blender.shots import act_kit, loose, peel
from char.lib import anim, dyn, toon
from char.lib.acting import Stroke
from char.lib.gain import Gain
from common import bl
from common.bl import put, setup, tree
from common.kinds import Point, xyz
from common.say import say

import bpy
from mathutils import Vector

# frame, place of the camera, what it looks at, lens, roll
type View = tuple[int, Point, Point, float, float]

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=84, mblur=True, shutter=0.35)
S.only = set(range(2656, 2679))
HIT: Final[int] = 2668

def build(shot: Shot) -> None:
    # the shutter opens on the frame: centred, the hit (2668) would be half the close view, half the silhouette
    shot.scene.render.motion_blur_position = "START"
    rig = shot.cast()
    f0, f1 = 2612, 2680
    a_all = anim.Actor(rig)
    a_all.place((0, 0), yaw=0)
    p = act_kit.pose
    a_all.poise("R", fwd=0.05, wide=0.010)
    r0 = Vector((0, 0, 0))
    # 2656-63 the baton goes back over the shoulder, the whole of her is drawn like a bow over the rear foot; from
    # 2663.5 foot, hip, shoulder, elbow, wrist, tip, one after the other, all of them there on 2668
    _ = a_all.gesture(
        sd="R",
        keys=[
            Stroke(f=2636, at=(0.24, 0.16, -0.92), el=(0.4, -0.9, -0.2), roll=10, flex=4, dev=-10, hand="baton"),
            Stroke(
                f=2655,
                go=2638,
                at=(0.36, 0.16, 0.89),
                via=[(0.60, 0.52, -0.20), (0.66, 0.46, 0.40)],
                el=(0.85, -0.46, -0.26),
                roll=28,
                flex=-2,
                dev=-22,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2663.5,
                go=2655,
                at=(0.20, -0.30, 0.90),
                el=(0.86, -0.50, -0.08),
                roll=16,
                flex=-22,
                dev=-40,
                ant=0,
                over=0,
                skew=1.05,
            ),
            Stroke(
                f=HIT - 0.1,
                go=2663.4,
                at=(0.02, 0.93, -0.36),
                via=[(0.52, 0.26, 0.72), (0.46, 0.78, 0.26)],
                el=(0.62, -0.24, -0.74),
                roll=58,
                flex=2,
                dev=-33,
                ant=0,
                over=0.20,
                snap=1.3,
            ),
            Stroke(
                f=HIT + 3,
                go=HIT,
                at=(0.02, 0.93, -0.27),
                el=(0.62, -0.24, -0.74),
                roll=56,
                flex=-4,
                dev=-22,
                ant=0,
                over=0,
                skew=0.8,
            ),
            Stroke(
                f=HIT + 8,
                go=HIT + 3,
                at=(0.02, 0.94, -0.33),
                el=(0.62, -0.24, -0.74),
                roll=58,
                flex=2,
                dev=-30,
                ant=0,
                over=0,
                drift=(0, 0.004, -0.02),
            ),
        ],
        body=0.35,
        drag=0.55,
    )
    _ = a_all.gesture(
        sd="L",
        keys=[
            Stroke(f=2636, at=(0.20, 0.12, -0.94), el=(0.5, -0.86, -0.1), roll=16, flex=6, hand="court"),
            Stroke(f=2655, go=2640, at=(0.44, 0.48, -0.50), el=(0.62, -0.50, -0.60), roll=30, flex=0, ant=0, over=0),
            Stroke(
                f=2663,
                go=2655,
                at=(0.40, 0.74, -0.16),
                el=(0.60, -0.40, -0.70),
                roll=40,
                flex=-14,
                hand="open",
                ant=0,
                over=0,
            ),
            Stroke(
                f=HIT + 0.5,
                go=2663.2,
                at=(0.44, -0.76, 0.02),
                via=[(0.66, 0.34, -0.52), (0.66, -0.34, -0.50)],
                el=(0.50, -0.10, -0.86),
                roll=40,
                flex=-18,
                dev=-4,
                hand="court",
                ant=0,
                over=0.05,
                skew=1.2,
            ),
        ],
        body=0.25,
        seed=9,
    )
    _ = a_all.sway(
        [
            p((0, 0, 0), f=2636),
            p((-6, 0, 0), f=2655, go=2638, side=-0.010, up=0.004, hips=(-2, 2, -5), torso=(-6, 1, -8)),
            p(
                head=(-7, 2, 3),
                f=2663,
                go=2654.5,
                side=-0.026,
                fwd=-0.075,
                up=0.016,
                hips=(-7, 3, -18),
                torso=(-17, 2, -28),
                late=-1,
            ),
            p(
                head=(0, -1, 1),
                f=HIT - 0.3,
                go=2662.4,
                side=0.004,
                fwd=0.05,
                up=-0.030,
                hips=(12, 0, 18),
                torso=(20, 0, 22),
                late=-2.5,
                over=0.10,
                skew=1.2,
            ),
            p(
                head=(-3, 0, 1),
                f=HIT + 10,
                go=HIT + 3,
                side=0.004,
                fwd=0.045,
                up=-0.020,
                hips=(11, 0, 16),
                torso=(16, 0, 20),
            ),
        ]
    )
    # the lunge: the right foot flies forward and lands with the stroke, the weight goes three quarters of the way
    # with it, the rear leg stays long behind her
    lunge, go_ = 0.62, 0.36

    def w(t: float) -> float:
        flies = anim.clamp((t - 2662.8) / (HIT - 2662.8)) ** 2.1
        return go_ * (0.93 * flies + 0.07 * anim.ease((t - HIT) / 12, "out2"))

    _ = a_all.ly("root.y", lambda t: -w(t), 2655, 2655)
    _ = a_all.ly(
        ch="hips.up",
        v=lambda t: -0.125 * (anim.clamp((t - 2663.5) / (HIT + 0.8 - 2663.5)) ** 1.7),
        t0=2656,
        t1=2657,
        e="lin",
        add=True,
    )
    g, fy = a_all.stand("R", r0 + Vector((0, -lunge, 0)), 0, -0.004, toe=4.0)
    a_all.step("R", 2662.4, HIT, g, fy, h=0.075, touch=-15, flat=2.0)
    g, fy = a_all.stand("L", r0, 0, 0.004, toe=34.0)
    a_all.step("L", 2650, 2654, g, fy, h=0.02)
    _ = a_all.bake(f0, f1)
    b, _, _ = baton.hold(rig, "R")
    _ = baton.ink(b, [(2656, 0), (HIT, 1)])
    # on the hit it is one thin dark line in her silhouette; the first two silhouettes are sharp, the recoil would
    # smear the line into a grey fan
    peel.blur_by([(2656, 0.30), (2664, 0.22), (HIT - 1, 0.20), (HIT, 0.0), (HIT + 2, 0.30)])
    # the locks beside the face stay behind the cheek: in the silhouette they would hang from the chin like a beard
    _ = dyn.bake(
        rig=rig,
        f0=f0,
        f1=f1,
        wind=act_kit.air(
            w=dyn.mix(
                (0, dyn.sea_breeze((1, 0.5, 0.1))),
                (2650, dyn.sea_breeze((0.4, 1, 0.05))),
                (HIT - 0.5, dyn.storm((0.15, 1, -0.35), k=0.65, lift=0.0)),
                (HIT + 1.5, dyn.storm((0.12, 1, -0.12), k=1.3, lift=0.0)),
                (HIT + 5, dyn.storm((0.12, 1, -0.02), k=2.3, lift=0.0)),
            ),
            ls=[(2666.0, (0, 12, -34), 2.2, 2.5)],
        ),
        preroll=30,
        tip=0.25,
        gain={
            "skirt": Gain(wind=0.45),
            "hair": Gain(damp=2.2, visc=1.5),
            "hair_s": Gain(damp=2.6, visc=1.5, wind=2.4, grav=0.45),
            "hair_c": Gain(stiff=2.5, damp=2.6, visc=1.5, wind=0.5),
            "hair_f": Gain(stiff=3.0, damp=2.4, visc=1.5, wind=0.4),
            "hair_i": Gain(damp=2.4, visc=1.5, wind=1.8, grav=0.6),
        },
    )
    loose.fall(rig, HIT, f1)
    loose.press(rig, HIT, f1)
    _ = loose.make(rig, HIT, f1)
    # the silhouette: the skirt sinks in one long line to a point, the points of the fringe on her brow, nose, lips
    # and chin free, a few hairs that part from the long ones and move with them
    loose.tuck(HIT)
    _ = act_kit.paint(
        name="strike",
        track={
            "blink": [(2654, 0.0), (2668, 0.0)],
            "mouth": [(2654, act_kit.proud(0.35))],
            "brow_raise": [(2654, 0.15), (2661, 0.16), (2665, 0.10)],
            "brow_angle": [(2654, 0.09), (2660, -0.04), (2665, -0.04)],
            "squint": [(2654, 0.0), (2661, 0.04), (2666, 0.04)],
            "blink_l": [(2654, 0.0)],
            "wide": [(2654, 0.12), (2661, 0.14), (2665, 0.10)],
            "open": [(2654, 0.0)],
            "eye_glow": [(2654, 0.14), (2666, 0.24)],
            **act_kit.eyes(rig, [(2654, (0.12, -1.45, 1.98))], 2654, 2668),
        },
        f0=2654,
        f1=2668,
    )
    bg = world("#000000", 1.0)
    cam = camera((0, -2, 1), look=(0, 0, 1.4), lens=28)
    eye = bl.lens(cam)

    def swing(i: int) -> float:
        return math.exp(-i / 2.2) * math.cos(i * 2.0)  # the hit throws the lens

    h0 = a_all.point(2661.0, "head", (0, -0.05, 1.58))

    def ride(f: int) -> View:
        """the close view: a slow creep while she draws herself back; when she throws herself at us the lens gives way
        with her head, so the face stays a face and only arm and light fly past"""
        u = ease((f - 2656) / 7.0)
        d = (a_all.point(float(f), "head", (0, -0.05, 1.58)) - h0) * (0.92 * ease((f - 2661) / 2.0))
        return (
            f,
            xyz(Vector((0.16 - 0.04 * u, -1.46 + 0.07 * u, 2.02 - 0.04 * u)) + d),
            xyz(Vector((-0.05, 0.02 - 0.02 * u, 1.58 - 0.02 * u)) + d),
            26,
            0.16 - 0.10 * ease((f - 2656) / 11.0),
        )

    def cut(a: int, z: int, col: str, views: Sequence[View], lit: Callable[[int], bpy.types.Object]) -> None:
        for g in (a, z):
            put(bg.inputs[0], lin(col))
            _ = bg.inputs[0].keyframe_insert("default_value", frame=g)
            _ = lit(g)
        for g, loc, look, wide, roll in views:
            cam.location = loc
            _ = aim(cam, look, roll)
            eye.lens = wide
            _ = cam.keyframe_insert("location", frame=g)
            _ = cam.keyframe_insert("rotation_quaternion", frame=g)
            _ = eye.keyframe_insert("lens", frame=g)

    cut(
        a=2656,
        z=2667,
        col="#A82E0C",
        views=[ride(f) for f in range(2656, 2668)],
        lit=lambda g: toon.set_key(
            frame=g,
            direction=(-0.55, 0.75, -0.55),
            key="#FFF0DC",
            shade="#7A2C1C",
            rim=1.0,
            rim_col="#FFC587",
            level=1.05,
            line=0.42,
        ),
    )
    cut(
        a=HIT,
        z=f1,
        col="#FFFFFF",
        views=[
            (
                HIT + i,
                (
                    -5.4 + 0.40 * i / (f1 - HIT) + 0.16 * swing(i),
                    -1.0 + 0.05 * i / (f1 - HIT),
                    0.80 + 0.02 * i / (f1 - HIT) + 0.018 * swing(i),
                ),
                (0, -0.34, 0.93 + 0.028 * swing(i)),
                50,
                0.010 * swing(i),
            )
            for i in range(f1 - HIT + 1)
        ],
        lit=lambda g: toon.set_key(
            frame=g,
            direction=(0.9, 0.3, -0.3),
            key="#140D0B",
            shade="#0B0706",
            rim=0,
            level=1.0,
            line=0.8,
            amb=0.0,
            grain=0.0,
            trans=0.0,
        ),
    )
    wall = backdrop.silk_wall().inputs["Strength"]
    damask = bl.node_of(bl.fed(wall)).outputs[0]
    sky = tree(bl.world())
    m = setup(sky.nodes.new("ShaderNodeMix"), data_type="FLOAT")
    put(m.inputs[3], 1.0)
    _ = sky.links.new(damask, m.inputs[2])
    # damask while it falls, plain white for the silhouette
    _ = sky.links.new(m.outputs[0], wall)
    for g, v in ((2656, 0.0), (2667, 0.0), (HIT, 1.0), (f1, 1.0)):
        put(m.inputs[0], v)
        _ = m.inputs[0].keyframe_insert("default_value", frame=g)
    for fc in bl.fcurves(sky):
        for k in fc.keyframe_points:
            if round(k.co.x) == 2667:
                k.interpolation = "CONSTANT"
    loose.black(HIT)
    say("held", hold_cuts([2667]))

S.run(build)
