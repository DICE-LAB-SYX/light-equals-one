from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Final, final

from blender.lib.opus_lib import camera, sun
from blender.lib.shot import R, Shot
from blender.lib.stream import Stream
from blender.shots import act_kit, seq
from blender.shots.bigsea import dawn, wave_mat
from blender.shots.ndsl import X, lin, shader
from char.lib.acting import Stroke
from common.bl import find, lens, scene, scene_cycles
from common.kinds import Fingers
from fx import plan27

import bpy
from mathutils import Matrix, Quaternion

if TYPE_CHECKING:
    from char.lib.anim import Actor

C: Final[str] = R + "/cache/s27/"

@final
@dataclass(slots=True, frozen=True)
class Look:
    """One cut of the breaking wave. glow, rim: of the sky (bigsea.dawn), sun: strength of the lamp, height of the
    wave, through: how much sun comes through it; the rest as in bigsea.wave_mat."""

    glow: float
    rim: float
    sun: float
    haze: tuple[float, float, float]
    height: float
    through: float
    veins: float
    veil: float
    strand: float
    foot: float = 1.0
    fine: float = 1.0
    soft: float = 0.03

LOOKS: Final[dict[str, Look]] = {
    "T": Look(
        glow=2.1,
        rim=0.13,
        sun=5.0,
        haze=(420.0, 1.4, 0.8),
        height=plan27.HT,
        through=1.5,
        veins=1.15,
        veil=1.0,
        strand=1.0,
        fine=0.34,
        soft=0.16,
    ),
    "W": Look(
        glow=1.2,
        rim=0.0,
        sun=7.0,
        haze=(950.0, 1.5, 0.85),
        height=plan27.HW,
        through=1.0,
        veins=1.0,
        veil=0.85,
        strand=3.0,
    ),
    "K": Look(
        glow=1.25,
        rim=0.10,
        sun=7.0,
        haze=(820.0, 1.5, 0.85),
        height=plan27.HK,
        through=1.15,
        veins=0.40,
        veil=0.85,
        strand=3.0,
        foot=0.0,
    ),
}

def act_w(actor: Actor) -> None:
    """2476-87, small before the wall, from behind: her arm is thrown up as the wave breaks on itself behind her, she
    rises with it"""
    p = act_kit.pose
    actor.place((0, 0), 180)
    actor.poise("L", fwd=0.12)
    _ = actor.hand("R", "court", -1e9, 2440)
    _ = actor.gesture(
        sd="R",
        keys=[
            Stroke(f=2440, at=(0.24, 0.30, -0.84), el=(0.60, -0.78, -0.10), roll=16, flex=14, hand="court"),
            Stroke(f=2473.5, go=2462, at=(0.18, 0.48, -0.78), el=(0.76, -0.62, -0.10), roll=20, flex=20, ant=0, over=0),
            Stroke(
                f=2480,
                go=2473.5,
                at=(0.50, 0.04, 0.84),
                via=[(0.66, 0.60, -0.24), (0.76, 0.42, 0.34)],
                el=(0.72, -0.50, -0.46),
                roll=-20,
                flex=-16,
                hand="open",
                ant=0,
                over=0.05,
                skew=1.05,
                drift=(0.02, -0.02, 0.03),
            ),
            Stroke(
                f=2488,
                go=2481,
                at=(0.74, -0.08, 0.62),
                el=(0.55, -0.60, -0.58),
                roll=-34,
                flex=-20,
                ant=0,
                over=0,
                snap=0.0,
            ),
        ],
        body=0.6,
    )
    _ = actor.gesture(
        sd="L",
        keys=[
            Stroke(f=2440, at=(0.20, 0.12, -0.94), el=(0.5, -0.86, -0.10), roll=16, flex=6, hand="court"),
            Stroke(f=2474, go=2462, at=(0.30, 0.40, -0.72), el=(0.70, -0.60, -0.38), roll=10, flex=10, ant=0, over=0),
            Stroke(
                f=2481,
                go=2474,
                at=(0.74, -0.20, -0.52),
                el=(0.50, -0.72, -0.48),
                roll=34,
                flex=-20,
                hand="open",
                ant=0,
                over=0.05,
            ),
        ],
        body=0.3,
        seed=5,
    )
    _ = actor.sway(
        [
            p((4, 0, 0), f=2440),
            p((14, 0, -8), f=2473.5, go=2461, side=0.020, fwd=0.030, up=-0.075, hips=(8, -2, 10), torso=(12, 2, 12)),
            p(
                head=(-26, 0, 6),
                f=2480,
                go=2472,
                side=-0.026,
                fwd=0.0,
                up=0.022,
                hips=(-4, 4, -10),
                torso=(-12, -4, -14),
                late=-1,
                over=0.08,
            ),
            p(
                head=(-22, 0, -14),
                f=2489,
                go=2480,
                side=-0.040,
                fwd=-0.01,
                up=0.012,
                hips=(-3, 5, -18),
                torso=(-10, -5, -24),
                late=-1,
            ),
        ]
    )

def act_k(actor: Actor) -> None:
    """2488-98, close: eyes shut, one hand beside her cheek; she snaps her fingers, the lids go up, and it is she who
    has called what roars behind her. The other hand rests on her hip"""
    p = act_kit.pose
    actor.place((0, 0), 0)
    _ = actor.gesture(
        sd="R",
        keys=[
            Stroke(f=2440, at=(0.16, 0.46, -0.30), el=(0.66, -0.40, -0.64), roll=-6, flex=0, hand="pinch"),
            Stroke(
                f=2487,
                go=2462,
                at=(0.40, 0.52, -0.02),
                el=(0.56, -0.40, -0.72),
                roll=-24,
                flex=6,
                dev=8,
                hand=SNAP0,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2490,
                go=2487.2,
                at=(0.38, 0.50, 0.02),
                el=(0.56, -0.40, -0.72),
                roll=-28,
                flex=16,
                dev=10,
                ant=0,
                over=0,
                snap=0.0,
            ),
            Stroke(
                f=2492,
                go=2490,
                at=(0.46, 0.54, -0.04),
                el=(0.56, -0.40, -0.72),
                roll=-20,
                flex=-8,
                dev=-4,
                hand=SNAP1,
                ant=0,
                over=0.12,
                snap=1.3,
            ),
            Stroke(
                f=2499,
                go=2492.6,
                at=(0.50, 0.50, -0.10),
                el=(0.56, -0.42, -0.71),
                roll=-30,
                flex=-4,
                dev=0,
                hand="elegant",
                ant=0,
                over=0,
                snap=0.3,
            ),
        ],
        body=0.3,
    )
    _ = actor.gesture(
        sd="L",
        keys=[Stroke(f=2440, at=(0.10, 0.10, -0.56), el=(0.86, -0.50, 0.0), roll=40, flex=20, hand="court")],
        body=0.0,
        seed=5,
    )
    _ = actor.sway(
        [
            p((8, -2, -16), f=2440, side=-0.016, hips=(0, 2, -4), torso=(3, -1, -6)),
            p((9, -2, -16), f=2490, go=2470, side=-0.018, hips=(0, 2, -4), torso=(4, -1, -7)),
            p(
                head=(-9, 3, -6),
                f=2495,
                go=2489.6,
                side=0.022,
                up=0.004,
                hips=(0, -4, 4),
                torso=(-4, 2, 6),
                late=-0.5,
                over=0.09,
            ),
        ]
    )

SNAP0: Final[Fingers] = {
    "thumb": (16, 14, 24, 6),
    "index": (38, 44, 22, 1),
    "middle": (46, 52, 26, 0),
    "ring": (66, 78, 42, 0),
    "pinky": (68, 76, 40, 0),
}
SNAP1: Final[Fingers] = {
    "thumb": (4, 4, 8, 10),
    "index": (6, 8, 5, 3),
    "middle": (76, 90, 52, 0),
    "ring": (74, 86, 48, 0),
    "pinky": (62, 72, 40, 2),
}

def burst(
    cam_xy: tuple[float, float],
    y: float = 20.0,
    w: float = 70.0,
    h: float = 40.0,
    rs: float = 21.0,
    f0: int = 2476,
    strength: float = 1.10,
) -> bpy.types.Object:
    """The wave breaks on itself straight behind her and throws up a fan of water with the sun in it: bright paper for
    a dark head. One card in polar coordinates round the foot of the splash (angle, distance): every jet has its own
    length, towards the tips it tears into threads,
    beyond them fly drops, all of it moves outwards while the fan grows, and falls over in parabolas. y: how far
    behind her, rs: height in metres"""
    m, g, done = shader("BURST")
    o = g.tc("Object")
    x = o.x * w
    z = (o.y + 0.5) * h + 1.5
    t = (g.frame() - f0) / 11.0
    r = g.len(g.xyz(x, z, 0.0))
    th = g.atan2(x, z + r * r * 0.015)
    u = 1.0 - g.sat(t)

    def nz(k: float, q: X, o_: float, d: int = 2) -> X:
        return g.noise(g.xyz(th * k, q, o_), 1.0, detail=d, rough=0.6)

    ls = (
        (1.04 - 0.30 * u * u)
        * rs
        * g.mix(0.36, 1.0, g.step(1.50, 0.15, g.abs(th + 0.06)))
        * (
            0.56
            + 0.36 * g.step(0.28, 0.72, nz(2.6, t * 0.35, 3.0))
            + 0.50 * (nz(8.5, t * 0.5, 7.0) - 0.5)
            + 0.42 * (nz(30.0, r * 0.03 + t * 0.6, 11.0) - 0.5)
        )
    )
    e = r / ls
    a = g.step(0.34, 0.48, nz(44.0, r * 0.10 - t * 3.0, 17.0, 3) - (e - 0.60) * 0.80) * g.step(1.08, 0.97, e)
    vo = g.voronoi(g.xyz(th * 24.0, r * 0.55 - t * 6.0, 0.0), 1.0, dims="2D")
    a = g.max(
        a=a,
        b=g.step(0.24, 0.15, vo)
        * g.step(1.60, 0.98, e)
        * g.step(0.80, 0.98, e)
        * g.step(0.44, 0.56, nz(9.0, r * 0.2 - t * 1.4, 23.0)),
    )
    ln = g.step(0.50, 0.68, nz(34.0, r * 0.085 - t * 2.4, 29.0, 3)) * g.step(5.0, 13.0, r)
    ts = strength * (1.0 - 0.50 * ln - 0.22 * g.step(0.0, 1.1, th) * g.step(6.0, 15.0, r))
    _ = done(
        g.mixsh(g.sat(a), g.transparent(), g.emission(g.mix(lin("#E3CFAE"), lin("#FFF7E8"), g.step(0.45, 1.0, ts)), ts))
    )
    x0 = -cam_xy[0] * (y / -cam_xy[1])
    me = bpy.data.meshes.new("BURST")
    me.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    b = bpy.data.objects.new("BURST", me)
    scene().collection.objects.link(b)
    b.location = (x0, y, h / 2)
    b.scale = (w, h, 1)
    b.rotation_euler = (math.pi / 2, 0, 0)
    b.visible_shadow = False
    b.visible_diffuse = False
    return b

def soft_shutter(length: float) -> None:
    """the shutter opens and closes like an eyelid: what flies past the lens leaves streaks with pointed ends, not
    bars with square ones. length: frames, longer than with a hard shutter because its first and last third count
    little"""
    r = scene().render
    r.motion_blur_shutter = length
    m = r.motion_blur_shutter_curve
    c = m.curves[0]
    while len(c.points) > 2:
        c.points.remove(c.points[1])
    c.points[0].location = (0.0, 0.0)
    c.points[1].location = (1.0, 0.0)
    for x, y in ((0.16, 0.22), (0.34, 0.80), (0.50, 1.0), (0.66, 0.80), (0.84, 0.22)):
        _ = c.points.new(x, y)
    m.update()

def shot(cut: str) -> None:
    s = Shot("S27", 2364, 2678, full=True, spp=48, mblur=True, shutter=0.30)
    s.only = set(range(plan27.CUTS[cut][0], plan27.CUTS[cut][1] + 1))
    s.run(lambda s: build(s, cut))

def build(shot: Shot, cut: str) -> None:
    s = shot.scene
    scene_cycles(s).max_bounces = 5
    scene_cycles(s).transparent_max_bounces = 16
    at = ("X", "S", "u", "up", "ridge", "lip", "thick")
    how = LOOKS[cut]
    sd = dawn(plan27.SUNS[cut], glow=how.glow, clouds=0.75, rim=how.rim)
    ls = sun((0, 0, 0), how.sun, "#FFE4BE", 0.012)
    ls.rotation_mode = "QUATERNION"
    ls.rotation_quaternion = (-sd).to_track_quat("-Z", "Y")
    f0, f1 = plan27.CUTS[cut]
    _ = Stream(
        name="wave",
        pattern=C + cut + "/wave_{f:04d}.npz",
        mat=wave_mat(
            name="wave",
            hs=how.height,
            haze=how.haze,
            glow=how.through,
            veins=how.veins,
            veil=how.veil,
            strand=how.strand,
            foot=how.foot,
            fine=how.fine,
            soft=how.soft,
        ),
        attrs=at,
        frames=(f0, f1),
    )
    _ = Stream(
        name="near",
        pattern=C + cut + "/near_{f:04d}.npz",
        mat=wave_mat("near", how.height, k=0.24, near=True, haze=how.haze),
        attrs=at,
        frames=(f0, f1),
        flip=True,
    )
    cam = camera((0, -5, 1), lens=16, clip=6000)
    cam.rotation_mode = "QUATERNION"
    lens(cam).clip_start = 0.05
    pq: Quaternion | None = None
    for f in range(f0 - 1, f1 + 2):
        m, ln = plan27.CAMS[cut](f)
        m = Matrix(m.tolist())
        cam.location = m.translation
        q = m.to_quaternion()
        if pq is not None and pq.dot(q) < 0:
            q.negate()
        pq = q.copy()
        cam.rotation_quaternion = q
        lens(cam).lens = ln
        for k in ("location", "rotation_quaternion"):
            _ = cam.keyframe_insert(k, frame=f)
        _ = lens(cam).keyframe_insert("lens", frame=f)
    if cut == "T":
        soft_shutter(0.34)
        return
    from char.lib import toon

    if cut == "W":
        _ = burst((1.17, -5.55))
        _rig, _a = seq.heroine(
            shot=shot,
            key="S27W",
            act=act_w,
            wind=seq.wind_mix([(2420, "strong_side", (0.45, -1.0, 0.10), 1.1)]),
            f0=f0,
            f1=f1,
        )
        _ = toon.set_key(-sd, key="#FFF2DE", shade="#6E7A90", level=1.0, rim=2.4, rim_col="#FFE2B0", line=1.15)
    else:
        lens(cam).dof.use_dof = True
        lens(cam).dof.aperture_fstop = 5.6
        lens(cam).dof.focus_distance = 1.12
        _rig, _a = seq.heroine(
            shot=shot,
            key="S27K",
            act=act_k,
            wind=seq.wind_mix([(2430, "storm", (-1, -0.28, 0.10), 0.80)]),
            f0=f0,
            f1=f1,
            track={
                "blink": [(2487, 1.0), (2490.4, 1.0), (2492.6, 0.04), (2498, 0.20)],
                "wide": [(2490, 0.0), (2493, 0.20), (2497, 0.06)],
                "brow_angle": [(2488, 0.09), (2493, 0.09)],
                "mouth": [(2488, {"neutral": 0.6, "faint": 0.4})],
                "squint": [(2492, 0.0), (2496, 0.04)],
                "gaze_x": [(2488, 0.10), (2493, 0.24)],
                "gaze_y": [(2488, -0.30), (2492, 0.16), (2495, 0.06)],
                "brow_raise": [(2488, 0.16), (2492, 0.14)],
                "eye_glow": [(2488, 0.06), (2491, 0.15), (2498, 0.22)],
                "highlight_size": [(2488, 1.3)],
            },
            px=3072,
        )
        if stray := find(bpy.data.objects, "hair_stray"):
            stray.hide_render = True  # in this wind the stray lock stands off her cheek like a cut thread
        for f, item in ((f0, 0.94), (f1, 1.04)):
            _ = toon.set_key(
                direction=(0.42, 0.62, -0.48),
                key="#F4F6F2",
                shade="#9AA8C2",
                level=item,
                rim=1.15,
                rim_col="#FFEBCB",
                line=0.27,
                frame=f,
            )
