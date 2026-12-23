from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import camera, empty
from blender.lib.shot import Shot
from blender.shots.sea import (
    Flare,
    Footfall,
    G,
    Waves,
    X,
    bake,
    both,
    contacts,
    hair_light,
    heroine,
    light_mat,
    monolith,
    motes,
    night_mirror,
    rail,
    sea,
    splashes,
    step_rings,
    toon_uplight,
    train,
    world_setup,
)
from char.lib import gait, toon
from common.bl import lens
from common.kinds import Point
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Wind

    import bpy

S: Final[Shot] = Shot("S03", 159, 248, spp=80)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.55
F0_: Final[int] = 159
F1_: Final[int] = 248
Y0: Final[float] = -6.0
STEP: Final[float] = 0.66
V: Final[float] = STEP / 11.25  # metres per frame

def hy(f: float) -> float:
    return Y0 + V * (f - F0_)

# frame, camera relative to her (x,y,z), yaw (+ = to the left), horizon, lens
KEYS: Final[list[tuple[int, Point, float, float, float]]] = [
    (159, (0.64, -1.38, 0.10), 14.0, 0.33, 24),
    (181, (0.60, -1.28, 0.12), 14.0, 0.33, 24),
    (198, (0.56, -1.26, 0.22), 13.0, 0.34, 24),
    (214, (0.56, -1.62, 0.72), 11.5, 0.37, 24),
    (230, (0.68, -2.75, 1.00), 9.5, 0.41, 24),
    (249, (0.88, -3.95, 0.90), 8.5, 0.43, 24),
]

def choreo(rig: bpy.types.Object) -> Actor:
    """her walk; the only place that knows about the performance"""
    from char.lib import anim

    a = anim.Actor(rig)
    a.place((0, Y0), yaw=180)
    _ = a.walk([(0, Y0), (0, Y0 + STEP * 8)], F0_, F0_ + 90, run_in=True, stop=False)
    return a

def wind() -> Wind:
    from char.lib import dyn

    return dyn.sea_breeze((0.22, -1, 0.02), k=0.85, base=1.7, gust=0.7, wave=1.1)

def build(shot: Shot) -> None:
    _rig, a_all = heroine(shot, choreo, F0_, F1_, wind, (Y0, STEP, F0_), gain=gait.CLOTH)
    hair_light(0.7, rim=0.12, glow=0.45)
    st = contacts(a_all, F0_ - 26, F1_ + 1)
    say("STEPS", [(round(q.t, 1), round(q.x, 2), round(q.y, 2)) for q in st])
    cam = camera((0, -8, 0.2), lens=24, fstop=2.0, focus=1.6)
    rel = rail(cam, KEYS)

    def beside(f: float) -> tuple[Point, float, float, float]:
        (x, y, z), yaw, horizon, focal = rel(f)
        return (x, y + hy(f), z), yaw, horizon, focal

    _ = rail(cam, beside, F0_, F1_)
    foc = empty("FOCUS")
    bake(foc, "location", lambda f: (0, hy(f) + 0.1, 0.9), F0_, F1_)
    lens(cam).dof.focus_object = foc
    lm = light_mat("LIGHT", cam=1.5, scene=1.75, silk=(26, 7, 150))
    _ = monolith(lm)
    _ = world_setup()
    _ = night_mirror(2.4)

    def calm(g: G, x: X, _y: X, _t: X) -> X:
        return g.smooth(g.abs(x), 1.2, 9, 0.05, 1)

    def short(g: G, x: X, _y: X, _t: X) -> X:
        return g.smooth(g.abs(x), 0.5, 7, 0.62, 1)

    _ = sea(
        cam=cam,
        f0=F0_,
        f1=F1_,
        waves=Waves(seed=7, amp=1.0, slow=0.75, fine=True),
        hcam=0.6,
        calm=calm,
        calm_short=short,
        half=0.90,
        yaw=11,
        cols=400,
        rows=560,
        tail=False,
        rings=both(
            step_rings(
                steps=[Footfall(q.t, q.x, q.y, bright(q.t)) for q in st],
                slope=0.22,
                flash=0.45,
                wave=Flare(*map(float, shot.opt("--wave", "5.0,.62,.36,.21,2.4,.5,1.9").split(","))),
            ),
            train(lambda f: hy(f) - 0.16, F0_, F1_, beat=lambda f: 0.72 + 0.55 * math.exp(-((f - 24) % 11.25) / 3.4)),
        ),
    )
    _ = motes("MOTE", cam, F0_, F1_, n=60, near=0.6, far=9, strength=0.9, lens=24, size=(0.0006, 0.0022))
    splashes([q for q in st if q.t > 150])
    # the sea lights up under her foot and shines up her dress
    toon_uplight(lambda g: sum_pulse(g, st), reach=1.0, gain=0.55, wrap=0.95)
    for f, sh in ((F0_ - 1, "#63718A"), (200, "#63718A"), (216, "#4E5B71"), (F1_ + 1, "#4E5B71")):
        # more light on the embroidery while the hem fills the frame
        _ = toon.set_key(
            direction=(-0.34, -1, -0.20),
            key="#FFEBD2",
            shade=sh,
            rim=1.9,
            rim_col="#FFEAD2",
            line=0.7,
            frame=f,
            trans=0.40,
            amb=1.35,
            occ=1.3,
            rimb=0.22,
            rimw=0.85,
            sky="#9FB0CE",
            ground="#C7A07A",
        )

def key(f: float, *k: tuple[float, float]) -> float:
    x, y = zip(*k, strict=True)
    return float(np.interp(f, x, y))

def bright(f: float) -> float:
    # the farther the lens draws back, the stronger a step has to light the sea to be seen
    return key(
        f, (159, 0.40), (170, 0.44), (181.5, 0.50), (193, 0.66), (204, 1.3), (215, 2.0), (226.5, 2.4), (249, 2.5)
    )

def sum_pulse(g: G, st: Sequence[Footfall]) -> X:
    return g.curve(
        fn=lambda f: sum(
            key(q.t, (159, 0.28), (190, 0.32), (204, 0.46), (215, 0.9), (226.5, 1.5)) * math.exp(-(f - q.t) / 4.6)
            for q in st
            if f >= q.t - 0.5
        ),
        f0=F0_ - 1,
        f1=F1_ + 1,
    )

if __name__ == "__main__":
    S.run(build)
