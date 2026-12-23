from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import seq
from blender.shots.ndsl import G, X
from blender.shots.worlds import galaxy, no_blur, sky
from common.bl import scene_cycles

from mathutils import Vector

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=64, mblur=True, shutter=0.45)
S.only = set(range(2555, 2566))
R: Final[float] = 600.0

def spin(_g: G, fr: X) -> X:
    return (fr - 2555.0) * -0.016

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).use_denoising = False
    _ = sky(
        [
            (-60, (0.0012, 0.0008, 0.0007)),
            (-8, (0.0030, 0.0016, 0.0010)),
            (0, (0.0060, 0.0028, 0.0014)),
            (8, (0.0030, 0.0016, 0.0010)),
            (60, (0.0010, 0.0008, 0.0008)),
        ]
    )
    g_ = galaxy(
        n=2600000,
        radius=R,
        center=(0, 0, 0),
        tilt=(0, 0, 0),
        spin=spin,
        level=3.4,
        gas_level=1.15,
        thick=0.012,
        gas_core=0.10,
        slices=5,
    )
    _ = no_blur(g_.stars)
    _ = seq.near_stars(R, spin)
    cam = camera((0, -500, 40), look=(0, 0, 0), lens=20)

    def place_at(t: float) -> Vector:
        r = 486 - 118 * t
        a = math.radians(-104 + 15 * t)
        return Vector((r * math.cos(a), r * math.sin(a), 58 - 22 * t))

    for f in range(2553, 2568):
        t = (f - 2555) / 10
        loc = place_at(t)
        look = (Vector((-40, 46, -8)) - loc).normalized()
        seq.set_cam(cam, f, loc, look, 21, roll=math.radians(-15 + 12 * t))

S.run(build)
