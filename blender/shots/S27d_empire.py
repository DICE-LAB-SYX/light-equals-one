from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import itertools
import math
from typing import Final, final

from blender.lib import opus_lib
from blender.lib.opus_lib import BEAT, aim, camera
from blender.lib.shot import Shot
from blender.shots import (
    S24,
    S25,
    act_kit,
    empire,
    empire_answers,
    empire_base,
    empire_city,
    empire_far,
    empire_kit,
    empire_life,
    empire_mats,
    empire_terrace,
    flora_inlay,
    peel,
)
from blender.shots.last_arc import View
from char.lib import dyn, face, toon
from char.lib.acting import Stroke, Sway
from char.lib.anim import Actor
from common.bl import lens, mesh, scene
from common.kinds import F64, Point, xyz

import bpy
from mathutils import Quaternion, Vector
import numpy as np

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=72, mblur=True, shutter=0.35)
# first and last frame of the three pictures
A0: Final[int] = 2533
A1: Final[int] = 2543
B0: Final[int] = 2600
B1: Final[int] = 2610
C0: Final[int] = 2623
C1: Final[int] = 2633
S.only = {*range(A0, A1 + 1), *range(B0, B1 + 1), *range(C0, C1 + 1)}
LOW: Final[bool] = "--low" in opus_lib.args()  # which of the two set-ups the last cut uses
# the balcony hangs on the south front, over the water, looking north at the whole city
BAL: Final[Vector] = Vector((0.0, 968.0, 176.0))

def balcony() -> bpy.types.Object:
    bs = empire_kit.MB(27)
    rt = 5.4
    n = 40
    a = np.linspace(0, math.pi, n)
    ps = [(rt * math.cos(q), 1.2 + rt * 0.62 * math.sin(q)) for q in a]
    ps = [(rt, -9.0), *ps, (-rt, -9.0)]
    empire_kit.prism(bs, ps, -1.1, 0, empire_kit.TR, top=empire_kit.PV, bot=True)
    empire_kit.cornice(bs, ps, -1.15, 1.05, 0.45)
    empire_kit.band(bs, empire_kit.offset(ps, 0.05), -0.62, 0.14, 0.40, empire_kit.GO)
    qs = [(q[0] * 0.955, 1.2 + (q[1] - 1.2) * 0.93) for q in ps[1:-1]]
    qs = [(qs[0][0], -8.8), *qs, (qs[-1][0], -8.8)]
    l_ = np.r_[0, np.cumsum([math.hypot(b[0] - a_[0], b[1] - a_[1]) for a_, b in itertools.pairwise(qs)])]

    def at(x: float) -> tuple[float, float]:
        return float(np.interp(x, l_, [q[0] for q in qs])), float(np.interp(x, l_, [q[1] for q in qs]))

    for p, q in itertools.pairwise(qs):
        empire_kit.bar(bs, (*p, 0.10), (*q, 0.10), 0.34, empire_kit.TR, 0.20)
        empire_kit.bar(bs, (*p, 0.90), (*q, 0.90), 0.34, empire_kit.TR, 0.14)
        empire_kit.bar(bs, (*p, 0.99), (*q, 0.99), 0.24, empire_kit.GO, 0.04)
    m = int(l_[-1] / 0.30)
    for i in range(m):
        x, y = at((i + 0.5) * l_[-1] / m)
        empire_kit.lathe(
            bs=bs,
            prof=[
                (0.075, 0.18),
                (0.085, 0.26),
                (0.045, 0.32),
                (0.065, 0.52),
                (0.045, 0.74),
                (0.075, 0.80),
                (0.075, 0.84),
            ],
            n=6,
            mat=empire_kit.TR,
            cx=x,
            cy=y,
        )
    for t in (0.02, 0.24, 0.76, 0.98):
        x, y = at(t * l_[-1])
        empire_kit.box(bs, x, y, 0, 0.50, 0.50, 1.14, empire_kit.TR)
        empire_kit.band(bs, empire_kit.rect(x, y, 0.50, 0.50), 1.0, 0.14, 0.05, empire_kit.GO)
        # the lamps of her terrace, smaller
        _ = empire_base.put(f"bal_lamp{t}", empire_terrace.lamp_mesh(), xyz(BAL + Vector((x, y, 1.14))), 0.0, 0.74)

    # half a sunflower on dark stone: long and short petals in turn, 24 to the full circle
    def ell(q: float, r_: float, w: float = 0.0) -> tuple[float, float]:
        return (math.cos(q) * r_ - math.sin(q) * w, 0.2 + (math.sin(q) * r_ + math.cos(q) * w) * 0.62)

    slab = [(-4.75, 0.2, 0.004), (-4.75, -8.8, 0.004), (4.75, -8.8, 0.004), (4.75, 0.2, 0.004)]
    bs.add(slab, [(0, 1, 2, 3)], empire_kit.PV)
    o = empire_base.put("balcony", empire_mats.mesh_from(bs.freeze(), "balcony"), xyz(BAL))
    _ = flora_inlay.balcony(BAL, ell)
    return o  # onyx, marble, gold wire, a film of water

def act(shot: Shot) -> bpy.types.Object:
    """two short performances on one rig: 2520-2545 facing us, right hand rising; 2606-2636 facing the city, the left
    hand opens and travels"""
    rig = shot.cast()
    p = act_kit.pose
    a = Actor(rig)
    a.place((-0.95, 0.35), yaw=0)
    a.poise("L", fwd=0.12)
    # 2533-43, small and in pixels: from the hip in one swing to the sky, the whole of her turns open with it
    _ = a.gesture(
        sd="R",
        keys=[
            Stroke(f=2500, at=(0.20, 0.20, -0.92), el=(0.5, -0.85, -0.1), roll=14, flex=6, dev=-10, hand="baton"),
            Stroke(
                f=2530.5,
                go=2516,
                at=(-0.26, 0.44, -0.66),
                el=(0.80, -0.50, -0.30),
                roll=36,
                flex=16,
                dev=-6,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2537,
                go=2530.5,
                at=(0.40, 0.02, 0.90),
                via=[(0.34, 0.80, -0.24), (0.76, 0.52, 0.26)],
                el=(0.84, -0.48, -0.24),
                roll=28,
                flex=-6,
                dev=-26,
                ant=0,
                over=0.04,
                skew=1.05,
                drift=(-0.02, -0.03, 0.01),
            ),
        ],
        until=2560,
        out=8,
        body=0.6,
    )
    _ = a.gesture(
        sd="L",
        keys=[
            Stroke(f=2500, at=(0.24, 0.10, -0.93), el=(0.5, -0.85, -0.1), roll=14, flex=6, hand="court"),
            Stroke(f=2530.5, go=2516, at=(0.34, 0.44, -0.44), el=(0.76, -0.50, -0.40), roll=0, flex=10, ant=0, over=0),
            Stroke(
                f=2538,
                go=2531,
                at=(0.78, 0.02, -0.50),
                el=(0.46, -0.60, -0.65),
                roll=36,
                flex=-22,
                hand="open",
                ant=0,
                over=0.04,
            ),
        ],
        until=2560,
        out=8,
        body=0.3,
        seed=4,
    )
    _ = a.sway(
        keys=[
            p((2, 0, 0), f=2500),
            p((12, 2, 30), f=2530.5, go=2514, side=0.026, up=-0.085, hips=(6, -3, 24), torso=(12, 2, 20)),
            p(
                head=(-16, -1, -2),
                f=2538,
                go=2529.5,
                side=-0.026,
                up=0.020,
                hips=(-4, 4, -12),
                torso=(-10, -4, -14),
                late=-1,
                over=0.08,
            ),
        ],
        until=2560,
        out=8,
    )
    _ = a.look(lambda t: Vector((-0.4, -6, 1.7)), 2500, 2510, until=2560, out=8, w=0.5)
    # 2623-33, over her shoulder: the hand strokes the horizon like the back of a great animal, wrist first, fingers
    # after it
    a.place((0.10, 1.75), yaw=180, frame=2570)
    a.poise("R", fwd=0.08, frame=2575)

    def q(t: float) -> float:
        v = S25.u_(t, 2616, 2637)
        return v * v * (3 - 2 * v)

    _ = a.arm("R", a.hang(swing=-5, out=1, bend=18, twist=4, wrist=5, drop=2), 2571, 2580)
    _ = a.gesture(
        sd="L",
        keys=[
            Stroke(f=2604, at=(0.02, 0.62, -0.42), el=(0.70, -0.35, -0.62), roll=40, flex=10, hand="court"),
            Stroke(f=2614, at=(-0.16, 0.86, -0.16), el=(0.64, -0.35, -0.68), roll=58, flex=12, hand="open"),
            Stroke(
                f=2624,
                go=2614,
                at=(0.24, 0.92, -0.02),
                el=(0.54, -0.40, -0.74),
                roll=44,
                flex=-10,
                hand="open",
                ant=0,
                over=0,
                skew=1.0,
            ),
            Stroke(
                f=2633.5,
                go=2623,
                at=(0.86, 0.40, 0.10),
                via=[(0.62, 0.74, 0.02)],
                el=(0.40, -0.50, -0.77),
                roll=-34,
                flex=-20,
                hand="open",
                ant=0,
                over=0.03,
                skew=0.95,
            ),
        ],
        body=0.75,
    )
    _ = a.sway(
        [
            Sway(f=2606),
            Sway(f=2618, go=2606, side=-0.020, up=-0.012, hips=(1, 2, -6), torso=(3, -1, -8), face=(2, 0, -4)),
            Sway(
                f=2635,
                go=2617,
                side=0.042,
                up=0.006,
                hips=(0, -4, 12),
                torso=(-4, 3, 14),
                face=(-3, -1, 10),
                late=-2,
                over=0.0,
            ),
        ]
    )
    _ = a.look(lambda t: Vector((-2 - 24 * q(t), 40, -3)), 2590, 2600)
    _ = a.bake(2500, 2640)
    _ = dyn.bake(
        rig=rig,
        f0=2524,
        f1=2546,
        wind=act_kit.air(dyn.strong_side((1, 0.30, 0.06), k=0.85), [(2536, (5, 3, 5), 2.5, 5.0)]),
        preroll=44,
    )
    _ = dyn.bake(rig, 2616, 2636, wind=dyn.strong_side((1, 0.25, 0.06), k=0.75), preroll=44)
    _ = peel.light_baton(rig, "R")
    if any(m and m.name == "face" for o in bpy.data.objects if o.type == "MESH" for m in mesh(o).materials):
        _ = face.see_through()
    e = bpy.data.objects.new("STAGE", None)
    scene().collection.objects.link(e)
    e.location = BAL
    rig.parent = e
    return rig

def bells() -> None:
    """a wall of five open arches in the canal south-west of the citadel, each with a bell of five tons that swings
    through the wall"""
    t, piv = empire_city.bell_wall(82, 5, 15.0)
    hub = bpy.data.objects.new("HUB", None)
    scene().collection.objects.link(hub)
    hub.location = xyz(empire_base.CC)
    hub.rotation_euler = (0, 0, math.radians(-45))
    _ = empire_base.put("bellwall", empire_mats.mesh_from(t, "bellwall"), (0, -300, 0), parent=hub)
    for i, p in enumerate(piv):
        at = (p[0], -300 + p[1], p[2] + 0.2)
        b = empire_base.put(f"gbell{i}", bpy.data.meshes["emp_bell"], at, sc=1.22, parent=hub)
        for f in range(B0 - 3, B1 + 4):
            b.rotation_euler = (
                math.radians(56 - 4 * abs(i - 2))
                * math.cos((f - B0 + (i - 2) * 1.1) * math.pi / BEAT + (0 if i % 2 == 0 else math.pi)),
                0,
                0,
            )
            _ = b.keyframe_insert("rotation_euler", frame=f)

@final
@dataclass(slots=True, frozen=True)
class Picture:
    """One of the three: its name, first and last frame and its camera in the space of the world."""

    name: str
    start: int
    end: int
    view: Callable[[float], View]

def build(shot: Shot) -> None:
    # three pictures with a camera each: a centred shutter would open while the camera before is still running
    shot.scene.render.motion_blur_position = "START"
    _ = act(shot)
    h = empire.empire(window=False, front=False)
    S24.way_out(h.plan)
    bpy.data.objects["eye"].hide_render = True
    for o in list(bpy.data.objects):  # the great window itself stands behind these cameras
        if o.name.startswith(
            (
                "PANE",
                "LEAD",
                "GOLD",
                "SPLAY",
                "NOSE",
                "NLINE",
                "SP",
                "RING",
                "STUDS",
                "SUNLET",
                "sl",
                "south_front",
                "eye",
            )
        ):
            o.animation_data_clear()
            o.hide_render = True
    _ = balcony()
    _ = empire_far.far()
    bells()
    fr = np.arange(A0 - 2, C1 + 3, dtype=float)

    # the answer of the city: flowers open where the hand passes (azimuth seen from the balcony)
    def born(x: F64, y: F64) -> F64:
        az = np.degrees(np.arctan2(x - BAL.x, y - BAL.y))
        return C0 - 2.0 + (26 - az) / 60 * 10.0 + np.random.default_rng(1).uniform(-0.6, 0.6, len(x))

    bloom = empire_answers.roof_flowers(name="s27_bloom", born=born, face=(BAL.x, BAL.y), tilt=34)
    S25.show([bloom], [(C0, C1)])
    # birds: a slow flock across the first picture, a flock that bursts between the bells, one that lifts behind the
    # hand
    fs = len(fr)
    _ = empire_life.birds(
        name="s27_f1",
        ps=S24.flock(70, fr - 2533 + 2016, (40, 1240, 190), 70, 0.030, 61, 30),
        f0=fr[0],
        span=1.25,
        seed=61,
        orange=0.10,
    )
    r = np.random.default_rng(5)
    c, s = math.cos(math.radians(-45)), math.sin(math.radians(-45))
    n = 60
    p = np.c_[r.uniform(-34, 34, n), -300 + r.uniform(-9, 14, n), r.uniform(34, 62, n)]
    v = np.c_[r.normal(size=n) * 0.35, -0.25 - 0.3 * r.random(n), 0.45 + 0.5 * r.random(n)]
    ps = p[:, None] + v[:, None] * (fr[None, :, None] - B0) + empire_life.smooth_noise(n, fs, 6, 40) * 0.8
    cx, cy = empire_base.CC[0], empire_base.CC[1]
    qs = np.stack([cx + ps[..., 0] * c - ps[..., 1] * s, cy + ps[..., 0] * s + ps[..., 1] * c, ps[..., 2]], -1)
    _ = empire_life.birds("s27_f2", qs, fr[0], span=0.95, seed=62, orange=0.12, rate=(3.0, 4.4), glide=0.05)
    _ = empire_life.birds(
        name="s27_f3",
        ps=S24.flock(80, fr - 2623 + 2016, (-160, 1330, 150), 80, 0.034, 63, 34),
        f0=fr[0],
        span=1.3,
        seed=63,
        orange=0.05,
    )
    _ = S24.ribbons("s27_ban", A0, C1)

    # cameras
    def on_balustrade(x: float, y: float, z: float) -> Point:
        return xyz(BAL + Vector((x, y, z)))

    def wr(x: float, y: float, z: float) -> Point:
        return empire_base.CC[0] + x * c - y * s, empire_base.CC[1] + x * s + y * c, z

    def from_below(f: float) -> View:
        u = S25.u_(f, C0, C1)
        return View(
            loc=on_balustrade(-1.27 + 0.13 * u, -2.02 + 0.20 * u, 1.25 + 0.05 * u),
            look=on_balustrade(0.40 + 0.13 * u, 8.0, 1.33),
            lens=27.5,
            roll=0,
        )

    def over_her_shoulder(f: float) -> View:
        u = S25.u_(f, C0, C1)
        return View(
            loc=on_balustrade(-0.58 - 0.06 * u, 0.50 + 0.10 * u, 1.60),
            look=on_balustrade(0.32, 6.0, 1.12),
            lens=27,
            roll=-1.5,
        )

    # the lens just above the rail: she stands before the whole city, head to foot, six tenths of the picture high
    cuts = [
        Picture(
            name="A",
            start=A0,
            end=A1,
            view=lambda f: View(
                loc=on_balustrade(0.62 - 0.34 * S25.u_(f, A0, A1), -4.4 + 0.25 * S25.u_(f, A0, A1), 2.25),
                look=on_balustrade(0.36, 0, 1.60),
                lens=25,
                roll=0,
            ),
        ),
        Picture(
            name="B",
            start=B0,
            end=B1,
            view=lambda f: View(
                loc=wr(-15.0 + 2.2 * S25.u_(f, B0, B1), -300 - 25.0, 15.0 + 1.2 * S25.u_(f, B0, B1)),
                look=wr(1.5, -300, 54.5),
                lens=31,
                roll=-11 + 4 * S25.u_(f, B0, B1),
            ),
        ),
        Picture(name="C", start=C0, end=C1, view=from_below if LOW else over_her_shoulder),
    ]
    sc = scene()
    for cut in cuts:
        cam = camera((0, 0, 0), look=(0, 1, 0), lens=30, clip=200000)
        cam.name = "CAM_" + cut.name
        lens(cam).clip_start = 0.05
        prev: Quaternion | None = None
        for f in range(cut.start - 2, cut.end + 3):
            loc, look, le, rl = cut.view(f)
            cam.location = loc
            q = aim(cam, look, math.radians(rl))
            if prev and prev.dot(q) < 0:
                q.negate()
                cam.rotation_quaternion = q
            prev = q.copy()
            _ = cam.keyframe_insert("location", frame=f)
            _ = cam.keyframe_insert("rotation_quaternion", frame=f)
            lens(cam).lens = le
            _ = lens(cam).keyframe_insert("lens", frame=f)
        m = sc.timeline_markers.new(cut.name, frame=cut.start)
        m.camera = cam
    with S25.stepping():
        _ = toon.set_key(
            direction=(0.74, 0.52, -0.42),
            key="#FFF1DC",
            shade="#C6B2CC",
            rim=0.6,
            rim_col="#FFE2B4",
            level=1.0,
            line=0.9,
            frame=A0 - 3,
        )
        _ = toon.set_key(
            direction=(0.90, -0.06, -0.43) if LOW else (0.86, 0.10, -0.50),
            key="#FFF1DC",
            shade="#BBA8C6",
            rim=1.25 if LOW else 0.9,
            rim_col="#FFE2B4",
            level=1.0,
            line=0.62 if LOW else 0.42,
            frame=2580,
        )

if __name__ == "__main__":
    S.run(build)
