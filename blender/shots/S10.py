from __future__ import annotations

import math
from types import ModuleType
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, flora, flora_field, seq
from blender.shots.flora import Haze
from blender.shots.ndsl import G
from blender.shots.worlds import GOLDEN, Glimpse, Ring, arm_hue, flowers, heart_lamps, keyed
from char.lib import face, toon
from char.lib.acting import FaceTrack
from char.lib.anim import Actor
from common.bl import lens
from common.kinds import F64, Ints, Point, xyz

import bpy
from mathutils import Vector
import numpy as np

# belongs to the name of the baked performance, see seq.heroine
KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S10", 834, 923, spp=48, mblur=True, shutter=0.5)
C: Final[float] = 0.62
NMAX: Final[int] = S.count("--n", 380000)
PH: Final[float] = math.pi / 2 - GOLDEN  # she stands on flower number 1, the seed is number 0
# single flowers on the riff
BIRTH: Final[list[tuple[int, float]]] = [(0, 836), (1, 846.5), (2, 851.5), (3, 863.5), (4, 868.5), (5, 869.5)]
# then the front: number of open flowers over time
FRONT: Final[list[tuple[float, int]]] = [
    (872, 6),
    (876, 21),
    (880, 80),
    (882.5, 130),
    (885, 340),
    (890, 700),
    (893.5, 1700),
    (896.5, 2900),
    (900, 10000),
    (907, 70000),
    (910, 200000),
    (914, NMAX),
]

def births(n: Ints) -> F64:
    t = np.interp(np.log(np.maximum(n, 1)), np.log([c for _, c in FRONT]), [f for f, _ in FRONT])
    for k, f in BIRTH:
        t[n == k] = f
    return t

def hue(n: Ints) -> F64:
    h = arm_hue(n)
    return np.where(
        n < 14,
        0.05,
        h
        * np.clip((np.log(np.maximum(n, 1)) - math.log(14)) / 1.2, 0, 1)
        * np.interp(np.log(np.maximum(n, 1)), [math.log(2500), math.log(30000)], [1.0, 0.35]),
    )

HER: Final[tuple[float, float]] = (0.0, C)
# what she sees wakes her: the lids lift on beat 3, a breath; she shuts them over what she holds, and opens them to
# give it away
FACE: Final[FaceTrack] = {
    "blink": [
        (834, 0.45),
        (846, 0.50),
        (851, 0.72),
        (853.5, 0.92),
        (855, 0.88),
        (858, 0.0),
        (866, 0.0),
        (868.5, 0.93),
        (870, 0.93),
        (873, 0.0),
        *face.blinks([884]),
    ],
    "gaze_x": [(834, 0.0), (850, 0.45), (855, 0.45), (858, 0.22), (861, 0.0), (868, 0.08), (872, 0.20), (890, 0.0)],
    "gaze_y": [
        (834, -0.45),
        (850, -0.25),
        (854, 0.45),
        (857, 0.70),
        (860.5, 0.12),
        (864, 0.06),
        (868, 0.30),
        (872, 0.75),
        (880, 0.40),
        (923, 0.0),
    ],
    "brow_raise": [(846, 0.0), (857, 0.24), (863, 0.06), (868, -0.04)],
    "brow_angle": [(846, 0.16), (858, 0.06), (868, -0.26), (880, -0.20)],
    "open": [(855, 0.0), (859.5, 0.16), (866, 0.06), (868, 0.0)],
    "wide": [(855, 0.0), (860, 0.22), (866, 0.14), (868, 0.0)],
    "eye_glow": [(852, 0.0), (859, 0.22), (867, 0.20), (880, 0.10)],
}

def act(actor: Actor) -> None:
    # the seed, the look, the sowing; from f897 on the same turn goes on into the wall of S11
    aa.flowers_and_sea(actor, HER, lambda t: seq.cam10(min(t, 896.0)))

def card(name: str, _mat: bpy.types.Material) -> bpy.types.Mesh:
    return flora.petal_card(name)

def still(_g: G) -> Point:
    """the sea under the field lies still; what moves it at the end is in flora_field.py"""
    return 0.0, 0.0, 0.0

def build(shot: Shot) -> None:
    sea = seq.the_sea()
    gl = [(834, 0.28), (896, 0.34)]
    hz = Haze(
        color=(0.27, 0.080, 0.012, 1),
        depth=lambda g: keyed(g, [(834, 26.0), (866, 26.0), (886, 400.0)]),
        power=1.5,
        glow=lambda g: keyed(g, gl),
    )
    fog = flora_field.haze(hz)
    # amber night of the first frames; while the lens looks straight down it turns into the deep blue one of the field
    # of lights
    _ = flora_field.sky(
        stops=[
            (-6, (0.27, 0.080, 0.012)),
            (0, (0.27, 0.080, 0.012)),
            (3, (0.215, 0.062, 0.010)),
            (9, (0.095, 0.028, 0.006)),
            (22, (0.022, 0.008, 0.004)),
            (55, (0.005, 0.003, 0.003)),
        ],
        keys=gl,
    )
    live = [(834, 1.0), (873, 1.0), (884, 0.0)]
    m = flora.flower_mats("flower", haze=fog, live=live, matte=1.0, far_glow=0.012)
    # from 897 on the rings of the gust
    kicks = [
        (834, 0.10, 0.22, 1.2),
        (845.2, 0.13, 0.25, 1.2),
        (856.5, 0.18, 0.35, 1.3),
        (867.7, 0.28, 0.5, 1.4),
        (879, 0.62, 0.9, 1.8),
        (890.2, 1.5, 2.0, 1.8),
    ]
    near: list[Glimpse] = []
    for f in range(836, 897):
        p, d, ln = seq.crane(f)
        near.append((f, xyz(p + Vector((*HER, 0))), ln, xyz(d)))
    for f in range(897, 925):
        m_, ln = flora_field.lens(f)
        near.append((f, xyz(m_[:3, 3]), ln, xyz(-m_[:3, 2])))
    fs = flowers(
        births=births,
        nmax=NMAX,
        c=C,
        phase=PH,
        size=0.66,
        mat=m,
        pulses=kicks,
        heave=flora_field.heave,
        hue=hue,
        near=near,
        dur=(13, 6),
        seed=4,
        extra=flora_field.attrs,
        grain=(23.0, flora_field.grain_mat("grain", fog)),
        shrink=(20.0, 62.0, 0.30),
    )
    _ = heart_lamps(
        fs=fs,
        which=range(6),
        frames=range(shot.f0 - 1, 886),
        power=0.55,
        fade=lambda f: float(np.interp(f, [k[0] for k in live], [k[1] for k in live])),
    )
    _ = flora_field.rise(fs, fog, bpy.data.materials["grain"])
    _ = flora_field.body(fog)
    flora_field.spindrift(fog)  # from f911 on
    for o_ in fs.objects:
        o_.hide_render = False
        _ = o_.keyframe_insert("hide_render", frame=flora_field.RISE - 1)
        o_.hide_render = True
        _ = o_.keyframe_insert("hide_render", frame=flora_field.RISE)
    for o_ in fs.objects[2:]:
        o_.hide_render = True
        _ = o_.keyframe_insert("hide_render", frame=894)
        o_.hide_render = False
        _ = o_.keyframe_insert("hide_render", frame=895)  # the far field costs nothing before it opens
    # black mirror; from 897 on the one of flora_field.py, which carries the rings and the wave
    rg: list[Ring] = [
        (0, 0, 834, 0.060, 0.0055, 6.0, 15),
        (0, 0, 836.5, 0.052, 0.0045, 2.6, 15),
        (0, 0, 841, 0.13, 0.020, 1.3, 16),
        *[(float(fs.points[k, 0]), float(fs.points[k, 1]), f + 3.5, 0.11, 0.020, 1.2, 15) for k, f in BIRTH[1:]],
    ]
    bpy.data.objects.remove(seq.mirror(sea, 0.0, rg, hz, offset=(0, -C), her=still))
    _ = flora_field.water(fog)
    _ = seq.seed_and_streak(shot.f0)
    flora_field.clear_lens(seq.petals(sea, 0.0, card, her=still))
    flora_field.torn(fog)
    _ = seq.pollen()
    _ = seq.bokeh()
    _rig, _a = seq.heroine(shot, "S10", act, seq.wind_mix(aa.FS_WIND), shot.f0, shot.f1, track=FACE)
    for f, lv, ln, sh in (
        (834, 0.10, 0.40, "#8E4A30"),
        (841, 0.26, 0.42, "#8E4A30"),
        (846, 0.62, 0.42, "#9A6650"),
        (855, 1.0, 0.60, "#9A7468"),
        (866, 1.0, 0.66, "#9A7468"),
        (872, 1.0, 0.8, "#A27C6E"),
        (890, 1.02, 1.6, "#9A7266"),
        (899, 1.14, 1.6, "#A2727E"),
        (908, 1.34, 1.6, "#A88494"),
        (923, 1.42, 1.5, "#A68CA8"),
    ):
        _ = toon.set_key(
            direction=(0.16, 0.70, 0.30) if f < 849 else (0.22, 0.86, 0.10) if f < 868 else (0.20, 0.55, -0.40),
            key="#FFE2BC" if f < 896 else "#FFEEDA" if f < 905 else "#FFF6EC",
            shade=sh,
            rim=0.85,
            rim_col="#FFC27A",
            level=lv,
            line=ln,
            sky="#AAA3BC" if f >= 855 else "#B8957C",
            ground="#E8A25C",
            amb=1.35 if f >= 855 else 1.0,
            kick=0.22 if f >= 855 else 0.0,
            frame=f,
        )
    cam = camera((0, -1, 1), look=(0, 0, 0), lens=30)
    ds = {f: flora_field.shoot(cam, f) for f in range(shot.f0 - 1, shot.f1 + 2)}
    lens(cam).dof.use_dof = True
    flora_field.shutter()
    for f, d, st in (
        (834, 0.525, 1.6),
        (839, 0.63, 1.8),
        (844, 1.05, 2.4),
        (849, 1.65, 2.8),
        (854, 1.85, 2.8),
        (859, 1.50, 2.6),
        (868, 1.52, 3.2),
        (873.5, 3.9, 8),
        (880, 12, 16),
        (896, 22.2, 22),
        *[
            (f, ds[f], float(np.interp(f, [896, 908, 914, 918, 924], [22, 12, 4.0, 2.0, 1.6])))
            for f in range(898, 925, 2)
        ],
    ):
        lens(cam).dof.focus_distance = d
        lens(cam).dof.aperture_fstop = st
        _ = lens(cam).dof.keyframe_insert("focus_distance", frame=f)
        _ = lens(cam).dof.keyframe_insert("aperture_fstop", frame=f)

S.run(build)
