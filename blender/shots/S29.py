from __future__ import annotations

from typing import Final

from blender.lib.shot import Shot
from blender.shots import S30, offer, pull
from common.bl import lens

from mathutils import Quaternion

S: Final[Shot] = Shot("S29", 2724, 2768, full=True, spp=96)

def build(shot: Shot) -> None:
    sc = shot.scene
    _ = S30.city()
    ps = offer.stage(shot, shot.f0, shot.f1 + 3)
    cam = S30.new_cam(85, 0.004, 3e5)
    prev: Quaternion | None = None
    d = lens(cam).dof
    d.use_dof = True
    d.aperture_fstop = 5.0
    d.aperture_blades = 0
    for f in range(shot.f0 - 1, shot.f1 + 2):
        S30.cam_world(cam, f, ps.palm)
        prev = S30.keycam(cam, f, prev)
        sc.frame_set(f)
        p = ps.petal.location
        d.focus_distance = max(0.02, (cam.location - p).dot(pull.axis(f)))
        _ = d.keyframe_insert("focus_distance", frame=f)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.4

if __name__ == "__main__":
    S.run(build)
