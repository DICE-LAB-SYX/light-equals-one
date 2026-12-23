from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import camera, sun
from blender.lib.shot import Shot, hold_cuts
from blender.shots import act_kit, flora, poster_act, seq
from blender.shots.flora import Haze
from blender.shots.worlds import GOLDEN, arm_hue, flowers, heart_lamps, pollen_burst, sky, water
from char.lib import dyn, toon
from char.lib.acting import Stroke
from char.lib.anim import Actor
from common.bl import lamp, lens, scene_cycles, skeleton, tree
from common.kinds import F64, Fingers, Ints, Point, xyz

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=64)
S.only = set(range(2420, 2454))
CUTB: Final[int] = 2431
CUTC: Final[int] = 2443
C: Final[float] = 0.62
PH: Final[float] = math.pi / 2 - GOLDEN
HER: Final[tuple[float, float]] = (0.0, C)

def births(n: Ints) -> F64:
    t = np.full(len(n), -900.0)
    t[n == 0] = 2415.4
    return t

BLOW: Final[float] = 2433.0

def palms(rig: bpy.types.Object, actor: Actor) -> Point:
    w = skeleton(rig).bones["hand.R"].head_local
    q = w + actor.hand0["R"][0] * 0.095 + actor.hand0["R"][1] * 0.030
    return xyz(actor.point(BLOW, "hand.R", q))

def act(actor: Actor) -> None:
    """2431-42: petals lie on one palm, the other hand carries the elbow; head turned away, lids down, she sends them
    off with one breath into the dark half of the picture. The hand turns over and sinks, the head hardly follows: it
    is the eyes that come round to us, cold."""
    p = act_kit.pose
    actor.place(HER, yaw=-16)
    actor.poise("L", fwd=0.08)
    _ = actor.gesture(
        sd="R",
        keys=[
            Stroke(f=2380, at=(0.20, 0.40, -0.50), el=(0.60, -0.60, -0.50), roll=-50, flex=-10, hand="cupped"),
            Stroke(
                f=2429,
                go=2408,
                at=(0.40, 0.50, -0.02),
                el=(0.30, -0.42, -0.86),
                roll=-92,
                flex=-34,
                dev=-6,
                hand=TRAY,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2434,
                go=2430,
                at=(0.41, 0.54, 0.015),
                el=(0.30, -0.42, -0.86),
                roll=-92,
                flex=-38,
                dev=-6,
                ant=0,
                over=0,
                snap=0.0,
            ),
            Stroke(
                f=2439.5,
                go=2434.8,
                at=(0.60, 0.60, -0.10),
                via=[(0.52, 0.62, 0.04)],
                el=(0.46, -0.46, -0.76),
                roll=-30,
                flex=-4,
                dev=-2,
                hand="elegant",
                ant=0,
                over=0.05,
                snap=0.4,
            ),
            Stroke(
                f=2446,
                go=2440,
                at=(0.62, 0.56, -0.20),
                el=(0.50, -0.48, -0.72),
                roll=0,
                flex=8,
                hand="elegant",
                ant=0,
                over=0,
                snap=0.1,
            ),
        ],
        body=0.3,
    )
    _ = actor.gesture(
        sd="L",
        keys=[
            Stroke(f=2380, at=(-0.10, 0.44, -0.60), el=(0.70, -0.50, -0.50), roll=0, flex=8, hand="court"),
            Stroke(
                f=2429,
                go=2408,
                at=(-0.30, 0.60, -0.36),
                el=(0.84, -0.02, -0.54),
                roll=-40,
                flex=6,
                hand="cupped",
                ant=0,
                over=0,
            ),
            Stroke(
                f=2440,
                go=2434.5,
                at=(-0.26, 0.58, -0.34),
                el=(0.80, -0.12, -0.58),
                roll=-14,
                flex=8,
                hand="elegant",
                ant=0,
                over=0.03,
                snap=0.3,
            ),
            Stroke(
                f=2447,
                go=2440.5,
                at=(-0.25, 0.56, -0.30),
                el=(0.80, -0.14, -0.58),
                roll=-6,
                flex=10,
                ant=0,
                over=0,
                snap=0.1,
            ),
        ],
        body=0.15,
        seed=3,
    )
    _ = actor.sway(
        [
            p((4, 0, -2), f=2380),
            p((-2, 2, -50), f=2430.5, go=2412, side=0.010, fwd=-0.026, up=0.010, hips=(-2, -2, -8), torso=(-5, 0, -12)),
            p(
                head=(7, -1, -54),
                f=2434.4,
                go=2430.8,
                side=-0.016,
                fwd=0.040,
                up=-0.018,
                hips=(3, 2, -12),
                torso=(8, -2, -18),
                late=-0.5,
                over=0.10,
            ),
            p(
                head=(-7, 2, -28),
                f=2441,
                go=2435.4,
                side=-0.034,
                fwd=0.016,
                up=0.0,
                hips=(0, 4, -8),
                torso=(-4, -3, -10),
                late=0.5,
            ),
        ]
    )

TRAY: Final[Fingers] = {
    "thumb": (-2, 0, 2, 12),
    "index": (7, 8, 4, 2),
    "middle": (10, 10, 5, 0),
    "ring": (14, 12, 6, 0),
    "pinky": (18, 14, 7, 3),
}

def card(name: str, _mat: bpy.types.Material) -> bpy.types.Mesh:
    return flora.petal_card(name, haze=None, glow=False, level=1.5)

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).diffuse_bounces = 2
    hz = Haze((0.055, 0.018, 0.005, 1), 130, 1.3, 60.0)
    _ = sky(
        [
            (-6, (0.020, 0.007, 0.003)),
            (0, (0.060, 0.020, 0.006)),
            (6, (0.018, 0.007, 0.004)),
            (20, (0.006, 0.003, 0.003)),
            (60, (0.003, 0.002, 0.002)),
        ]
    )
    live = [(2419, 1.0), (CUTB - 1, 1.0), (CUTB, 0.0)]
    m = flora.flower_mats(
        name="flower",
        haze=hz,
        level=1.25,
        live=live,
        matte=[(2419, 1.0), (CUTB - 1, 1.0), (CUTB, 0.0)],
        far_glow=0.004,
        gain=[(2419, 1.0), (CUTB - 1, 1.0), (CUTB, 2.1), (CUTC - 1, 2.1), (CUTC, 1.0)],
    )
    f_all = flowers(
        births=births,
        nmax=150000,
        c=C,
        phase=PH,
        size=0.70,
        mat=m,
        lod=(70, 2584),
        dur=(11, 8),
        seed=4,
        pulses=[(2442.0, 3.0, 3.0, 3.4), (2447, 3.0, 2.2, 2.2)],
        hue=lambda n: np.where(n < 14, 0.05, arm_hue(n)),
    )
    _ = heart_lamps(f_all, range(6), range(2418, CUTB), power=1.6)

    def show(o: bpy.types.Object, spans: list[tuple[int, int]]) -> None:
        for f in range(2419, 2455):
            v = any(a <= f <= b for a, b in spans)
            o.hide_render = not v
            _ = o.keyframe_insert("hide_render", frame=f)

    show(f_all.objects[2], [(CUTB, CUTC - 1)])
    _ = water(
        rings=[(0, 0, 2418.5, 0.085, 0.012, 3.0, 14), (0, 0, 2422, 0.080, 0.010, 1.6, 14)],
        haze=hz,
        ripple=0.03,
        size=3000,
        color=(0.0012, 0.0009, 0.0009, 1),
    )
    # a low sun from behind, on flowers and pollen only: it shines through the far petals and lays the shadow of one
    # on the next
    bk = sun((0, 0, 0), 2.2, color=(1.0, 0.76, 0.44, 1), angle=0.035)
    bk.rotation_mode = "QUATERNION"
    bk.rotation_quaternion = Vector((0.46, -0.80, -0.17)).to_track_quat("-Z", "Y")
    bk.visible_glossy = False
    _ = lamp(bk).keyframe_insert("energy", frame=CUTB - 1)
    lamp(bk).energy = 0.0
    _ = lamp(bk).keyframe_insert("energy", frame=CUTB)
    _ = hold_cuts([CUTB - 1], [lamp(bk), *[tree(q) for q in m]])
    _ = pollen_burst((0, 0, 0.10), 2418.0)
    pts = seq.petal_wind(2425, card, center=HER)
    show(pts, [(CUTB, CUTC - 1)])
    rig, a_all = seq.heroine(
        shot=shot,
        key="S27c",
        act=act,
        wind=act_kit.air(
            w=seq.wind_mix([(2370, "strong_side", (1, 0.25, 0), 0.9), (2431, "strong_side", (1, 0.30, 0), 1.15)]),
            ls=[(2434, (-5, -3, 2), 2.0, 4.0)],
        ),
        f0=CUTB,
        f1=CUTC + 10,
        track={
            "blink": [(2430, 0.56), (2433, 0.62), (2436, 0.50), (2438.4, 0.16), (2442, 0.22)],
            "brow_angle": [(2431, 0.09)],
            "brow_raise": [(2431, 0.12)],
            "gaze_x": [(2431, -0.10), (2435.5, -0.15), (2438.2, 0.62), (2442, 0.60)],
            "gaze_y": [(2431, -0.40), (2435, -0.10), (2438, 0.02)],
            "squint": [(2436, 0.0), (2440, 0.04)],
            "mouth": [
                (2430, {"neutral": 0.7, "blow": 0.3}),
                (2432, {"blow": 0.75, "neutral": 0.25}),
                (2435.4, {"blow": 0.75, "neutral": 0.25}),
                (2437.6, poster_act.ICE),
            ],
        },
    )
    a = math.radians(-16 - 54)
    br = seq.petal_breath(BLOW, palms(rig, a_all), (math.sin(a), -math.cos(a) * 0.8, 0.16), card)
    show(br, [(CUTB, CUTC - 1)])
    for f, l_ in ((2420, 0.4), (CUTB, 1.0), (CUTC - 1, 1.0), (CUTC, 2.6)):
        _ = toon.set_key(
            direction=(0.55, 0.72, -0.30),
            key="#FFF3E2",
            shade="#C08A70",
            rim=0.8,
            rim_col="#FFC27A",
            level=1.0,
            line=l_,
            frame=f,
        )
    k = toon.key_light()
    for fc in dyn.channelbag(k).fcurves:
        for p in fc.keyframe_points:
            p.interpolation = "CONSTANT"
    for o in [rig, *rig.children_recursive]:
        for f in (2419, CUTB - 1, CUTB):
            o.hide_render = f < CUTB
            _ = o.keyframe_insert("hide_render", frame=f)
    for f, n in ((2419, 0.66), (CUTB - 1, 0.66), (CUTB, 1.0), (2455, 1.0)):
        scene_cycles(s).samples = max(16, round(shot.spp * n))
        # real light through real petals: it is dear, so two thirds of the samples have to do, the denoiser does the
        # rest
        _ = s.keyframe_insert("cycles.samples", frame=f)
    _ = hold_cuts([2419, CUTB - 1, CUTB, 2455], [s])
    cam = camera((0, -1, 1), look=(0, 0, 0), lens=50)
    lens(cam).dof.use_dof = True
    for f in range(2419, 2455):
        if f < CUTB:
            u = (f - 2420) / 10
            a = math.radians(-104 + 26 * u)
            el = math.radians(44 + 10 * u)
            ds = 1.02 + 0.34 * u
            loc = Vector((ds * math.cos(a) * math.cos(el), ds * math.sin(a) * math.cos(el), 0.10 + ds * math.sin(el)))
            d = Vector((0, 0, 0.10)) - loc
            seq.set_cam(cam, f, loc, d, 42, roll=math.radians(-9 + 7 * u))
            fd, fs = ds, 4.0
        elif f < CUTC:
            u = (f - CUTB) / 11
            loc = Vector((-0.52 + 0.18 * u, HER[1] - 1.50 + 0.14 * u, 1.24))
            d = seq.look_dir(math.radians(4.2), math.radians(12.0 - 3.4 * u))
            seq.set_cam(cam, f, loc, d, 36)
            fd, fs = 1.44, 3.2
        else:
            u = (f - CUTC) / 10
            loc = Vector((0, -0.6, 80 + 10 * u))
            d = Vector((0, 0.006, -1))
            seq.set_cam(cam, f, loc, d, 27, roll=math.radians(-34 + 52 * u))
            fd, fs = 85, 22
        lens(cam).dof.focus_distance = fd
        lens(cam).dof.aperture_fstop = fs
        _ = lens(cam).dof.keyframe_insert("focus_distance", frame=f)
        _ = lens(cam).dof.keyframe_insert("aperture_fstop", frame=f)

S.run(build)
