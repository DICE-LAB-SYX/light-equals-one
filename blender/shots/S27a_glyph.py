from __future__ import annotations

import math
from typing import Final

from blender.lib import backdrop, baton
from blender.lib.opus_lib import aim, camera, lin, world
from blender.lib.shot import Shot, hold_cuts
from blender.shots import poster_act
from blender.shots.poster_act import POSTERS, F
from char.lib import anim, dyn, toon
from common import bl
from common.bl import put
from common.kinds import Point
from common.say import say

from mathutils import Vector

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=72, mblur=True, shutter=0.20)
S.only = {f + i for f in F for i in range(11)} - set(range(2589, 2600))  # the '6' has its own timing: S27l_six.py

def build(shot: Shot) -> None:
    # seven pictures in one script: a centred shutter would open on the picture before
    shot.scene.render.motion_blur_position = "START"
    rig = shot.cast()
    a_all = anim.Actor(rig)
    a_all.place((0, 0), yaw=0)
    f0, f1 = shot.f0 - 4, shot.f1
    b, tip, butt = baton.hold(rig, "R")
    _ = poster_act.play(a_all, tip, butt)
    _ = a_all.bake(f0, f1)
    # on the ivory poster its golden rim has to carry it
    _ = baton.keys(b, "PAPER", [(2360, 0.3), (2499, 1.5), (2544, 0.6), (2634, 0.3)])
    _ = dyn.bake(rig, f0, f1, wind=poster_act.wind(), preroll=30, gain=poster_act.GAIN)
    bg = world("#000000", 1.0)
    cam = camera((0, -3, 1), look=(0, 0, 1.2), lens=45)
    eye = bl.lens(cam)
    for f, p in zip(F, POSTERS, strict=True):
        a = math.radians(p.turn)
        dr = Vector((math.sin(a), -math.cos(a), 0))
        sd = Vector((math.cos(a), math.sin(a), 0))
        for g, k in poster_act.push(f):
            put(bg.inputs[0], lin(p.wall))
            _ = bg.inputs[0].keyframe_insert("default_value", frame=g)
            ls = -dr * 0.55 + sd * 0.75 + Vector((0, 0, -0.62))
            _ = toon.set_key(
                direction=ls,
                key=p.key,
                shade=p.shade,
                rim=0.9,
                rim_col=p.rim,
                level=1.0,
                line=p.line,
                frame=g,
                soft=0.03,
                mid=0.52,
                amb=1.25,
                pen=1.1,
                kick=0.45 if sum(lin(p.wall)[:3]) < 0.12 else 0.18,
            )
            cam.location = Vector((0, 0, p.height)) + dr * p.away * k + sd * p.aside
            _ = aim(cam, Vector((0, 0, p.look)) + sd * p.aside * 0.6)
            eye.lens = p.lens
            _ = cam.keyframe_insert("location", frame=g)
            _ = cam.keyframe_insert("rotation_quaternion", frame=g)
            _ = eye.keyframe_insert("lens", frame=g)

    def stand(f: int) -> Point:
        k = min(6, max(0, int((f - F[0] + 20) // 45)))
        p = POSTERS[k]
        a = math.radians(p.turn)
        q = p.away * (1 - 0.07 * min(1.0, max(0.0, (f - F[k]) / 10)))
        return (math.sin(a) * q + math.cos(a) * p.aside, -math.cos(a) * q + math.sin(a) * p.aside, p.height)

    _ = poster_act.face(rig, stand)
    _ = backdrop.silk_wall()
    say("held", hold_cuts([f + 10 for f in F]))

S.run(build)
