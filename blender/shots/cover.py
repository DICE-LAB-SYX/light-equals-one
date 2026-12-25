from __future__ import annotations

from typing import Final

from blender.lib import baton
from blender.lib.opus_lib import camera, obj
from blender.lib.shot import R, Shot
from blender.shots import S06, act_kit, petal
from blender.shots.sea import G, Waves, X, card, sea
from char.lib import anim, dyn, face, toon
from char.lib.acting import FaceValue
from common.bl import find, lens
from common.kinds import xyz

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("COVER", 440, 444, full=True, spp=256, mblur=False)
F: Final[int] = 440
E: Final[int] = 444
SX: Final[float] = 118.0
# petals that only peep out behind her hair, her cuff and the baton
PEEPING: Final[frozenset[int]] = frozenset({20, 29, 38})

def build(shot: Shot) -> None:
    rig = shot.cast()
    a = anim.Actor(rig, ground=-0.02)
    a.place((0, 0), yaw=-24)
    f0 = 380
    _ = a.pose(f0, f0 + 10, torso=(-3, 3, 6), face=(-1, -5, 15))
    _ = a.arm(
        sd="R",
        fn=a.target(
            (0.34, 0.40, 0.36), elbow=(0.75, -0.5, -0.55), fingers=(-0.25, 0.80, 0.55), palm=(-0.75, 0.30, -0.35)
        ),
        start=f0,
        end=f0 + 10,
    )
    _ = a.hand("R", "baton", f0, f0 + 10)
    _ = a.arm(
        sd="L",
        fn=a.target(
            at=(0.56, 0.20, -0.44), elbow=(0.75, -0.45, -0.50), fingers=(0.70, 0.30, -0.64), palm=(-0.30, 0.72, 0.62)
        ),
        start=f0,
        end=f0 + 10,
    )
    _ = a.hand("L", "relaxed", f0, f0 + 10)
    _ = a.bake(f0 - 1, E + 2)
    b, _, _ = baton.hold(rig, "R")
    _ = baton.keys(b, "PAPER", [(F, 0.15)])
    d = (0.94, 0.16, 0.30)
    _ = dyn.bake(
        rig=rig,
        f0=f0,
        f1=E + 2,
        wind=dyn.mix((f0, dyn.sea_breeze(d)), (f0 + 14, dyn.strong_side(d, k=0.85)), (E, dyn.strong_side(d, k=0.75))),
        preroll=30,
    )
    # her great moment, as in S24-S27: eyes open and on whoever looks at the picture, amber, the mouth level
    gx, gy = face.gaze_to(rig, Vector((-0.50, -3.75, 0.98)), F)
    fd = f"{R}/shots/_cache/COVER_face"

    def hold(v: FaceValue) -> list[tuple[float, FaceValue]]:
        return [(F - 4, v), (E + 4, v)]

    _ = face.bake_face(
        track={
            "mouth": hold(act_kit.proud(0.85)),
            "wide": hold(0.44),
            "eye_glow": hold(0.22),
            "highlight_size": hold(1.3),
            "brow_angle": hold(-0.10),
            "blush": hold(0.30),
            "blink": hold(0.0),
            "gaze_x": hold(max(-0.6, min(0.6, gx))),
            "gaze_y": hold(max(-0.5, min(0.45, gy))),
        },
        f0=F - 1,
        f1=F + 1,
        outdir=fd,
        px=4096,
    )
    _ = face.apply_face(find(bpy.data.objects, "head"), fd)
    _ = face.see_through(amount=0.12)
    rig.parent = None
    cam = camera((-0.50, -3.75, 0.98), look=(-0.60, 0, 1.285), lens=50)
    lens(cam).dof.use_dof = True
    lens(cam).dof.focus_distance = 3.72
    lens(cam).dof.aperture_fstop = 5.6
    _ = sea(cam, F, E, Waves(seed=11, amp=0.8, slow=0.8), hcam=0.98, half=0.66)

    def halo(g: G, x: X, _y: X, z: X) -> tuple[X, X]:
        x = x - SX
        s, col, mist, _r = S06.rays(g, x, z, 1.0, 0.31, 1.0)
        n = g.noise(g.xyz(x * 0.0050, 0.0, (z - 150.0) * 0.0064), 1.0, 6, 0.58, w=3.0, dist=0.7)
        n2 = g.noise(g.xyz(x * 0.019, 0.3, z * 0.024), 1.0, 4, 0.6, dist=0.4)
        den = (
            g.smooth(n, 0.24, 0.78, 0.42, 1.40)
            * g.smooth(n2, 0.20, 0.80, 0.72, 1.28)
            * (0.66 + 0.5 * g.exp(z * (-1 / 80.0)))
        )
        foot = g.exp((x / 220.0) * (x / 220.0) * -1.0) * g.exp(g.max(z, 0.0) * (-1 / 14.0)) * 0.30
        h = (mist * 0.85 + foot) * den
        w = g.max(h + s, 1e-4)
        return g.mixc(S06.colour(g, h), col, g.clamp(s * 1.6 / w)), h + s * 1.25

    _ = card("HALO", halo, (0, 935, 500), (5200, 2100))
    # petals in the wind
    rng = np.random.default_rng(8)
    me = petal.mesh(unit=1.0, nu=41, nv=81)
    m = toon.toon("PETAL", "#E4601F", "#8E2F10", rim=1.0)
    me.materials.append(m)
    longest = max(v.co.length for v in me.vertices)
    for k in range(46):
        y = float(rng.choice([rng.uniform(-3.0, -1.4), rng.uniform(-1.2, 5.0)], p=[0.0, 1.0]))
        dist = y + 3.75
        x = -0.5 + dist * rng.uniform(-0.38, 0.38)
        z = 0.98 + dist * rng.uniform(-0.13, 0.27)
        if y < 0.7 and -0.02 < (x + 0.5) / dist < 0.36 and (z - 0.98) / dist < 0.17:
            continue  # none before her
        if (x + 0.5) / dist < -0.13 and -0.06 < (z - 0.98) / dist < 0.20:
            continue  # keep the title clear
        if -0.135 < (x + 0.5) / dist < -0.050 and 0.005 < (z - 0.98) / dist < 0.075:
            continue  # and the last character of the 4:3 crop
        o = obj(f"P{k}", me, loc=(x, y, z))
        o.rotation_euler = xyz(rng.uniform(0, 6.28, 3))
        size = 0.050 / longest * float(rng.uniform(0.8, 1.25))
        o.scale = (size, size, size)
        o.hide_render = k in PEEPING
    _ = toon.set_key(
        direction=(0.42, 0.80, -0.38),
        key="#FFF3E2",
        shade="#7E7894",
        rim=1.35,
        rim_col="#FFD08E",
        line=0.60,
        mid=0.50,
        deep=0.6,
        soft=0.03,
        sky="#A9B3D2",
        ground="#D9A468",
        amb=1.45,
        pen=1.0,
        occ=1.2,
        kick=0.35,
    )

S.run(build)
