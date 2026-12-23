from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import area, camera
from blender.lib.shot import Shot
from blender.shots import window2d
from blender.shots.window import (
    HERO,
    WIN,
    Projector,
    cam_key,
    dust,
    hall,
    haze,
    light_her,
    rose_window,
    sanctuary,
    screen,
    shafts,
    sky,
    steps_ground,
    steps_height,
)
from char.lib import anim, dyn, toon
from char.lib.acting import Sway
from common.bl import lamp, mesh

import bpy
from mathutils import Vector
import numpy as np

# the digit that S21 has written: with 0 instead of 1 the whole shot stays dark
light: Final[int] = 1

S: Final[Shot] = Shot("S22", 1914, 1958, spp=48, vol_bounces=0)
AT: Final[tuple[float, float]] = (0.0, 211.25)  # the place where she stood in S20 and S21
GAIN: Final[float] = 1.95

def dawn(i: int) -> float:
    """frame on which the light reaches pane i"""
    if i >= window2d.PETALS:
        return 1914.0 + (0 if i == HERO else 0.6)
    p, r = divmod(i, window2d.RINGS)
    return 1915.4 + 1.6 * r + 0.8 * (p % 2) + 1.1 * ((p * 7) % 24) / 24

def glory(f: int) -> float:
    return light * (1.25 + 0.70 * math.exp(-max(0, f - 1921) / 7.0)) * min(1.0, (f - 1913) / 6)

def build(shot: Shot) -> None:
    rig = shot.cast()
    _ = sky("#070506", "#3E2A1A", 0.42 * light, 2.0)
    _ = hall(lances=False, banners=False)
    w = rose_window("lit" if light else "dark", gain=0.0, warmth=1.10)
    _ = sanctuary()
    _ = screen()
    for i in range(128):
        top = GAIN * light * (1.0 if i < window2d.PETALS else 0.62 if i < HERO else 4.2)
        t = dawn(i)
        for f, v in ((t - 1.2, 0), (t, 1.0), (t + 1.5, 1.9), (t + 4, 1.35), (t + 10, 1.0)):
            w.key(i, f, gain=top * v)
    lv = np.zeros((15, 128, 3))
    lv[..., 0] = 1.0
    for j in range(15):
        lv[j, :, 2] = [min(1.0, max(0.0, (1914 + j - dawn(i) + 1) / 2.0)) for i in range(128)]
    pic = window2d.slides(lv, "s22", px=1024, sat=1.05, warmth=1.10)
    c0 = Vector(WIN)
    src = c0 + Vector((0, 78, 13))
    feet = Vector((0, AT[1] + 0.15, steps_ground(*AT)))
    d = (feet - w.at(HERO)).normalized()
    # what falls on stone came through uneven glass and is gathered in threads; her drawing keeps the plain pattern
    picc = window2d.slides(lv, "s22c", px=1024, sat=1.05, warmth=1.10, caustic=0.6)
    p = Projector(w, src, pic, power=9.0 * light, gain=glory, f0=1914, f1=1959, radius=0.35, on="her")
    _ = Projector(
        window=w,
        src=src,
        picture=picc,
        power=14.8 * light,
        gain=glory,
        f0=1914,
        f1=1959,
        radius=0.35,
        on="things",
        name="HALLLIGHT",
    )
    # the flower on the steps, she in its heart
    _ = Projector(
        window=w,
        src=w.loc - d * 400,
        picture=picc,
        power=9.9 * light,
        gain=glory,
        f0=1914,
        f1=1959,
        on="things",
        name="FLOORLIGHT",
    )
    # warm air under the window
    _ = Projector(w, w.loc - d * 400, pic, power=20.0 * light, gain=glory, f0=1914, f1=1959, on="haze", name="AIR")
    # the air of the nave ends at the glass
    _ = haze(
        size=(900, WIN[1] - 0.6, 116),
        loc=(0, (WIN[1] - 0.6) / 2, 57),
        far=520,
        level=0.016 * light,
        color="#9A7048",
        scatter=0.0028,
        aniso=0.38,
        tint="#FFF1DC",
        fill=3.5,
    )
    # what the wet floor and the front of the steps throw back: a low, wide light that grazes the drums. Only the
    # stones of the house get it, the steps have the window itself
    b = area((0, 199, 0.9), (0, 213, 15), 15, 1.0, "#FFB45C")
    b.name = "BOUNCE"
    house = bpy.data.collections.new("HOUSE")
    for o in bpy.data.objects:
        if o.type == "MESH" and any(m and m.name in ("C_stone", "C_gold", "C_black") for m in mesh(o).materials):
            house.objects.link(o)
    b.light_linking.receiver_collection = house
    b.visible_camera = b.visible_glossy = b.visible_volume_scatter = False
    for f in range(shot.f0, shot.f1 + 1):
        lamp(b).energy = 420.0 * light * max(0.0, glory(f))
        _ = lamp(b).keyframe_insert("energy", frame=f)
    _ = shafts(w, d, (0, 188, 2.4), level=0.60 * light, start=1914.0, hero=1.0)
    k = (Vector((0, AT[1], 2.2)) - src).normalized()
    _ = toon.set_key(k, key="#FFE9C6", shade="#BE9480", rim=1.1 * light + 0.02, rim_col="#FFCF8A", level=1.0, line=0.6)
    light_her(p, amb=0.88 * light + 0.01, key=0.7, tint=(1.0, 0.86, 0.72))
    # The light has weight. It throws her back one step, the arms fly out behind her; she finds the ground, leans into
    # it, and then stands in it with open hands: small, upright, the only thing in the hall that does not move away
    a = anim.Actor(rig, ground=steps_ground)
    a.place(AT, yaw=180)
    _ = a.look(w.at(HERO) - Vector((0, 0, 6)), 1800, 1801)
    g0 = Vector((AT[0], AT[1], 0))
    a.step("R", 1914.5, 1921, *a.stand("R", g0, 180.0, 0.03, -0.27, 16.0), h=0.03, touch=12, flat=5)
    _ = a.arm("R", a.wristed((0.02, 0.62, -0.02), (0.62, -0.40, -0.68), roll=80, flex=10), 1800, 1801)
    _ = a.hand("R", "brush", 1800, 1801)
    # as S21 left her
    _ = a.arm("L", a.wristed((-0.13, 0.53, -0.55), (0.80, -0.35, -0.48), roll=58, flex=10, dev=-6), 1800, 1801)
    thrown = a.wristed((0.52, -0.36, -0.68), (0.40, -0.80, -0.40), roll=14, flex=-10)
    _ = a.arm("R", thrown, 1913.5, 1921, "sine")
    thrown = a.wristed((0.46, -0.42, -0.72), (0.40, -0.80, -0.40), roll=14, flex=-10)
    _ = a.arm("L", thrown, 1914.5, 1922.5, "sine")
    _ = a.hand("LR", "spread", 1914, 1920)
    _ = a.arm("L", a.wristed((0.50, 0.16, -0.74), (0.40, -0.70, -0.55), roll=-38, flex=-8), 1926, 1948, "sine")
    _ = a.arm("R", a.wristed((0.44, 0.12, -0.80), (0.40, -0.70, -0.55), roll=-32, flex=-6), 1930, 1954, "sine")
    _ = a.hand("LR", "open", 1928, 1946)
    _ = a.sway(
        [
            Sway(f=1911),
            Sway(
                f=1920, go=1913, up=-0.060, fwd=-0.115, hips=(-5, 0, -5), torso=(-10, 0, -7), face=(7, 0, 3), over=0.10
            ),
            Sway(f=1935, go=1922, up=-0.030, fwd=-0.040, hips=(4, 0, 1), torso=(5, 0, 2), face=(-9, 0, 1)),
            Sway(
                f=1955, go=1937, up=-0.006, fwd=-0.075, side=-0.012, hips=(0, 1, 3), torso=(-5, 0, 1), face=(-9, 0, 0)
            ),
        ]
    )
    _ = a.bake(shot.f0, shot.f1)
    _ = dyn.bake(
        rig=rig,
        f0=shot.f0,
        f1=shot.f1,
        wind=dyn.mix(
            (1908, dyn.calm((-0.3, -1, 0))),
            (
                1916,
                dyn.strong_side(
                    dir=(-1, -0.75, -0.10), base=7.5, gust=1.5, gust_t=2.0, wave=3.0, wave_len=2.4, turb=0.4, lift=0.2
                ),
            ),
            (
                1942,
                dyn.strong_side(
                    dir=(-1, -0.75, 0.0), base=5.8, gust=1.6, gust_t=2.4, wave=3.0, wave_len=2.4, turb=0.4, lift=0.5
                ),
            ),
        ),
        preroll=40,
        floor=steps_height,
    )
    cam = camera((0, 196, 1.3), lens=20)
    _ = dust(
        beam=p,
        box0=(-24, 140, 0.2),
        box1=(24, 229, 38),
        n=16000,
        size=(0.006, 0.030),
        gain=3.2,
        ambient=0.0,
        drift=(0.05, -0.9, 0.10),
        swirl=0.5,
        px=0.00046,
        pmax=0.0012,
    )
    for f in range(shot.f0, shot.f1 + 1):
        u = (f - shot.f0) / (shot.f1 - shot.f0)
        e = 1 - (1 - u) ** 1.7
        cam_key(cam, f, (0, 199.0 - 14.0 * e, 1.45 + 1.35 * e), (0, WIN[1], 16.6 - 2.7 * e))

if __name__ == "__main__":
    S.run(build)
