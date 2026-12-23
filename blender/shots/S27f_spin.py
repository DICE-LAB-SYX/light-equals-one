from __future__ import annotations

from typing import Final

from blender.lib import backdrop
from blender.lib.opus_lib import aim, camera, lin, world
from blender.lib.shot import Shot
from blender.shots import act_kit
from char.lib import anim, dyn, toon
from char.lib.acting import Stroke
from common import bl
from common.bl import put

# a longer shutter turns her shoulders into glass
S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=110, mblur=True, shutter=0.17)

def build(shot: Shot) -> None:
    rig = shot.cast()
    f0, f1 = 2584, 2626
    a_all = anim.Actor(rig)
    a_all.place((0, 0), yaw=0)
    _ = a_all.spin(2594, 2628, turns=1.0, arms=False)
    # the arms: thrown to one side for the start, drawn in while she whips round, then they open to a slant: one hand
    # high, the other low (both empty, there is no baton in this picture)
    _ = a_all.gesture(
        sd="R",
        keys=[
            Stroke(f=2590, at=(0.30, 0.30, -0.60), el=(0.7, -0.5, -0.5), roll=30, flex=6, hand="court"),
            Stroke(f=2600, go=2590, at=(0.74, 0.10, -0.24), el=(0.5, -0.6, -0.6), roll=40, flex=-6, ant=0, over=0),
            Stroke(
                f=2609,
                go=2600,
                at=(-0.24, 0.52, -0.20),
                el=(0.88, -0.10, -0.46),
                roll=26,
                flex=12,
                hand="elegant",
                ant=0,
                over=0,
            ),
            Stroke(
                f=2623,
                go=2614,
                at=(0.56, 0.20, 0.66),
                via=[(0.16, 0.66, 0.00), (0.52, 0.52, 0.36)],
                el=(0.78, -0.48, -0.40),
                roll=2,
                flex=-20,
                hand="open",
                ant=0,
                over=0.03,
            ),
        ],
        body=0.3,
    )
    _ = a_all.gesture(
        sd="L",
        keys=[
            Stroke(f=2590, at=(0.10, 0.44, -0.60), el=(0.8, -0.4, -0.4), roll=30, flex=6, hand="court"),
            Stroke(f=2600, go=2590, at=(-0.20, 0.60, -0.30), el=(0.86, -0.2, -0.46), roll=30, flex=4, ant=0, over=0),
            Stroke(
                f=2609,
                go=2600,
                at=(-0.18, 0.48, -0.34),
                el=(0.88, -0.10, -0.46),
                roll=20,
                flex=12,
                hand="elegant",
                ant=0,
                over=0,
            ),
            Stroke(
                f=2616,
                go=2609.5,
                at=(0.46, 0.50, -0.36),
                el=(0.62, -0.50, -0.60),
                roll=10,
                flex=-10,
                hand="open",
                ant=0,
                over=0,
            ),
            Stroke(
                f=2621,
                go=2616.2,
                at=(-0.20, 0.42, -0.13),
                el=(0.78, -0.36, -0.51),
                roll=58,
                flex=26,
                dev=0,
                hand="elegant",
                ant=0,
                over=0.05,
            ),
        ],
        body=0.3,
        seed=5,
    )
    _ = a_all.bake(f0, f1)
    _ = dyn.bake(rig, f0, f1, wind=dyn.spin(), preroll=24)
    lens = (0.44, -1.0, 1.49)
    # like a dancer: her eyes are on us before the head has come round
    _ = act_kit.paint(
        name="spin",
        track={
            "blink": [(2609, 0.60), (2616, 0.56), (2619.5, 0.12), (2624, 0.24)],
            "wide": [(2617, 0.0), (2620, 0.10), (2623, 0.0)],
            "mouth": [(2609, act_kit.proud(0.4))],
            "squint": [(2615, 0.0), (2621, 0.04)],
            "brow_angle": [(2609, 0.09), (2620, 0.09)],
            "brow_raise": [(2609, 0.10)],
            "eye_glow": [(2609, 0.08), (2620, 0.20)],
            **act_kit.eyes(rig, [(2609, lens)], 2609, 2624),
        },
        f0=2609,
        f1=2624,
    )
    bg = world("#000000", 1.0)
    cam = camera((0, -2, 1), look=(0, 0, 1.4), lens=28)

    for q in (2611, 2622):
        put(bg.inputs[0], lin("#E9A55A"))
        _ = bg.inputs[0].keyframe_insert("default_value", frame=q)
        _ = toon.set_key(
            frame=q,
            direction=(-0.6, 0.55, -0.5),
            key="#FFF3E0",
            shade="#A05A38",
            rim=0.9,
            rim_col="#FFE0B0",
            level=1.0,
            line=0.38,
        )
    eye = bl.lens(cam)
    for q, loc, look, roll in (
        (2611, (0.55, -1.05, 1.46), (-0.10, 0, 1.50), 0.06),
        (2622, (0.40, -0.98, 1.50), (-0.02, 0, 1.52), -0.05),
    ):
        cam.location = loc
        _ = aim(cam, look, roll)
        eye.lens = 30
        _ = cam.keyframe_insert("location", frame=q)
        _ = cam.keyframe_insert("rotation_quaternion", frame=q)
        _ = eye.keyframe_insert("lens", frame=q)
    _ = backdrop.silk_wall(pool=0.30, fold=0.08)

S.run(build)
