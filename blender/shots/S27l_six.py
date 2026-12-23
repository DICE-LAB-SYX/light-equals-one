from __future__ import annotations

import math
from typing import Final

from blender.lib import backdrop, baton
from blender.lib.opus_lib import aim, camera, lin, world
from blender.lib.shot import Shot
from blender.shots import poster_act
from char.lib import anim, dyn, toon
from common import bl
from common.bl import put
from common.kinds import Point, xyz

from mathutils import Vector

SIX: Final[int] = 5  # its place in the row of posters
F0: Final[int] = poster_act.F[SIX]
S: Final[Shot] = Shot("S27", F0, F0 + 10, full=True, spp=80, mblur=True, shutter=0.20)

def build(shot: Shot) -> None:
    shot.scene.render.motion_blur_position = "START"
    rig = shot.cast()
    a_all = anim.Actor(rig)
    a_all.place((0, 0), yaw=0)
    f0, f1 = F0 - 22, F0 + 16
    _, tip, butt = baton.hold(rig, "R")
    _ = poster_act.play(a_all, tip, butt)
    _ = a_all.bake(f0 - 10, f1)
    _ = dyn.bake(rig, f0, f1, wind=poster_act.wind(), preroll=30, gain=poster_act.GAIN)
    bg = world("#000000", 1.0)
    cam = camera((0, -3, 1), look=(0, 0, 1.2), lens=45)
    eye = bl.lens(cam)
    p = poster_act.POSTERS[SIX]
    a = math.radians(p.turn)
    dr = Vector((math.sin(a), -math.cos(a), 0))
    sd = Vector((math.cos(a), math.sin(a), 0))
    for g, k in poster_act.push(F0):
        put(bg.inputs[0], lin(p.wall))
        _ = bg.inputs[0].keyframe_insert("default_value", frame=g)
        _ = toon.set_key(
            direction=-dr * 0.55 + sd * 0.75 + Vector((0, 0, -0.62)),
            key=p.key,
            shade=p.shade,
            rim=0.9,
            rim_col=p.rim,
            level=1.0,
            line=p.line,
            frame=g,
            sky="#B2B8CC",
            ground="#C9A78E",
            soft=0.05,
            mid=0.60,
            deep=0.80,
            amb=1.5,
            pen=1.2,
            occ=1.3,
            kick=0.5,
        )
        cam.location = Vector((0, 0, p.height)) + dr * p.away * k + sd * p.aside
        _ = aim(cam, Vector((0, 0, p.look)) + sd * p.aside * 0.6)
        eye.lens = p.lens
        _ = cam.keyframe_insert("location", frame=g)
        _ = cam.keyframe_insert("rotation_quaternion", frame=g)
        _ = eye.keyframe_insert("lens", frame=g)

    def stand(f: int) -> Point:
        near = 1 - 0.07 * min(1.0, max(0.0, (f - F0) / 10))
        return xyz(Vector((0, 0, p.height)) + dr * p.away * near + sd * p.aside)

    _ = poster_act.face(rig, stand, k=SIX)
    _ = backdrop.silk_wall(pool=0.55)

S.run(build)
