from __future__ import annotations

from typing import Final

from blender.lib.opus_lib import aim, camera
from blender.lib.shot import Shot, ease
from blender.shots import adagio
from blender.shots.rose_hall import rose_hall
from blender.shots.window import (
    SEAT,
    WIN,
    dust,
    steps_ground,
    steps_height,
)
from char.lib import anim, dyn

S: Final[Shot] = Shot("S15", 1194, 1283, spp=48, vol_bounces=0)

def build(shot: Shot) -> None:
    rig, _, p = rose_hall(shot)
    cam = camera((0, 178, 3.6), lens=19.6)
    a = anim.Actor(rig, ground=steps_ground)
    a.place((SEAT[0], SEAT[1]), yaw=180)
    _ = adagio.alone(a)
    _ = a.bake(shot.f0, shot.f1)
    _ = dyn.bake(rig, shot.f0, shot.f1, wind=dyn.calm((0.3, -1, 0)), preroll=100, floor=steps_height)
    # quiet dust: bright hard specks on the piers look like noise
    _ = dust(
        beam=p,
        box0=(-13, 196, 0.3),
        box1=(13, 228, 24),
        n=600,
        size=(0.004, 0.014),
        gain=0.75,
        ambient=0.03,
        px=0.00024,
        pmax=0.0006,
    )
    _ = dust(
        beam=None,
        box0=(-24, 186, 0.2),
        box1=(30, 232, 26),
        n=3200,
        size=(0.003, 0.012),
        lit=0.50,
        ambient=0.004,
        px=0.00022,
        pmax=0.00045,
        seed=9,
        color="#EEF2F6",
        name="MOTES",
    )
    for f in range(shot.f0, shot.f1 + 1):
        u = (f - shot.f0) / (shot.f1 - shot.f0)
        e = ease(u) * 0.35 + u * 0.65
        y = 177.0 + 4.4 * e
        cam.location = (0, y, 3.5 - 0.2 * e)
        _ = aim(cam, (0, WIN[1], 13.4))
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)

S.run(build)
