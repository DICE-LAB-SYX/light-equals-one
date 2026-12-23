from __future__ import annotations

import itertools
import json
import math
import os
from typing import Final

from blender.lib.opus_lib import camera, sun
from blender.lib.shot import R, Shot, ease, riffs
from blender.shots import window2d
from blender.shots.window import (
    HERO,
    NIGHT,
    WIN,
    Projector,
    cam_key,
    cameras,
    drawn,
    drawn_world,
    hall,
    haze,
    ink_lines,
    light_her,
    light_ink,
    moonlight,
    paper,
    puffs,
    rose_window,
    sanctuary,
    screen,
    show,
    steps_ground,
    steps_height,
    stroke,
)
from char.lib import anim, dyn, toon
from char.lib.acting import Stroke, Sway
from common.bl import lamp
from common.kinds import Point

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S20", 1734, 1823, spp=48, vol_bounces=0, mblur=True, shutter=0.45)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.6
H: Final[list[int]] = riffs(39) + riffs(40)  # 1734 1742 1751 1756 1768 1773 | 1779 1787 1796 1801 1813 1818
# the order of tests/names.txt: petal by petal, clockwise from the top, then round the heart; the pane in the middle
# (127) is not among them
ORDER: Final[list[int]] = list(range(127))
COUNT: Final[list[tuple[int, int]]] = [
    (1734, 0),
    (1742, 1),
    (1751, 2),
    (1756, 4),
    (1768, 8),
    (1773, 24),
    (1779, 64),
    (1787, 80),
    (1796, 96),
    (1801, 104),
    (1807, 112),
    (1813, 120),
    (1818, 127),
    (1823, 127),
]

def passed(f: int) -> int:
    """tests passed on frame f: the listed numbers on the hits, in between a run that accelerates into the next hit"""
    for (a, x), (b, y) in itertools.pairwise(COUNT):
        if a <= f < b:
            return x + int((y - x - 1e-9) * ((f - a) / (b - a)) ** 1.35) if y - x > 1 else x
    return COUNT[-1][1]

HERO_AT: Final[tuple[float, float]] = (0.0, 212.15)  # she stands on the steps, small, in front of it

def build(shot: Shot) -> None:
    rig = shot.cast()
    _ = hall(lances=False, banners=False)
    hall_ = [
        o
        for o in bpy.data.objects
        if o.type == "MESH" and o.parent != rig and o.name not in [x.name for x in rig.children]
    ]
    _ = sanctuary()
    _ = screen()
    set_ = hall_ + [o for o in bpy.data.objects if o.name.startswith(("STEP", "RAYS", "SCREEN"))]
    w = rose_window("red", gain=0.10, shadows=False)
    w.root["paper"] = 1.0
    es = drawn(set_)
    pa = paper(e=es)
    # the fluted columns stay light: dense lines at the edge of the frame flicker
    ink = ink_lines(
        objs=[o for o in set_ if o.data and not o.name.startswith(("SEA", "floor", "C_bed", "star", "cell", "STEPS"))]
        + [o for o in set_ if o.name == "STEPS"],
        es=es,
        near=lambda q: (
            (q[:, 0, 1] > 172)
            & (q[:, 1, 1] > 172)
            & (np.abs(q[:, 0, 0]) < 31)
            & (q[:, 0, 2] > 0.05)
            & (q[:, 0, 2] < 47)
            & ((np.abs(q[:, 0, 0]) < 10.4) | (np.random.default_rng(2).random(len(q)) < 0.28))
        ),
    )
    # ---- time of every pane: when it locks, when it turns
    t0: dict[int, int] = {}
    for f in range(shot.f0, shot.f1 + 1):
        for k in range(passed(f - 1) if f > shot.f0 else 0, passed(f)):
            t0[ORDER[k]] = f
    a, b = 21, 22
    two = (35, 36, 37, 38)
    fly = {a: 1734, b: 1742, two[2]: 1756, two[3]: 1762}
    turn = {a: 1742, b: 1749, two[0]: 1756, two[1]: 1759, two[2]: 1762, two[3]: 1766, 93: 1796, 94: 1800}
    med = list(range(40, 55))
    rng = np.random.default_rng(20)  # petals 8, 9, 10
    for i in range(128):
        t = turn.get(i, t0.get(i))
        w.key(i, 1700, red=1.0, amber=0.0, flash=0.0, gain=0.10)
        if i in med:
            t = int(1768 + (i % 5) * 1.15 + (i // 5 - 8) * 2.5 + (0.8 if i // 5 == 10 else 0))
        if t is None:
            w.key(i, 1779, gain=0.10, red=1.0)
            w.key(i, 1800, gain=0.55, red=0.55)
            w.key(i, 1823, red=0.0, gain=0.30)
            continue  # the pane in the heart never answers, it goes dark
        w.turn(i, t, dur=9 if i in turn else 6, flash=1.0)
    for p in range(13, 24):
        w.complete(p, t0[5 * p + 4] + 2, level=0.4 if p == 18 else 3.0)
    for i in range(128):  # brightness of the glass: a trace on paper, its own light in the dark
        for f, g_ in ((1778, 0.10), (1784, 0.30), (1789, 0.95), (1823, 1.0)) if i != HERO else ():
            w.key(i, f, gain=g_)
    # where each of them comes from, how it tumbles, how long it takes
    ways: dict[int, tuple[Point, Point, int]] = {
        a: ((-2.4, -6.5, -1.4), (-40, 25, 30), 9),
        b: ((2.5, -4.6, -1.0), (46, -28, -20), 8),
        two[2]: ((-2.5, -3.4, 0.6), (40, -40, 18), 6),
        two[3]: ((2.4, -3.6, -1.2), (-44, -28, 30), 6),
    }
    for i, f in fly.items():
        w.fly(i, f, *ways[i])
    last = {51: 1769, 52: 1771, 53: 1773, 54: 1775}
    for i, k in last.items():
        w.fly(
            i=i,
            f=k,
            start=(rng.uniform(1.0, 3.4), -rng.uniform(3.0, 4.8), rng.uniform(-1.6, 0.8)),
            spin=tuple(rng.uniform(-50, 50, 3)),
            dur=7,
        )
    _ = puffs(
        window=w,
        events=[(i, f, 1.0) for i, f in fly.items()] + [(i, k, 0.5) for i, k in last.items()],
        color="#E0A048",
        gain=0.80,
        n=230,
    )
    show([w.panes[i] for i in range(128) if i not in fly and i not in med and i not in two], (1779, 1823))
    show([w.panes[i] for i in two[:2]], (1751, 1823))
    show([pa], (1734, 1800))
    show([ink], (1779, 1800))
    show(set_, (1779, 1823))
    show(list(rig.children), (1779, 1795), (1801, 1823))
    for o in w.panes:
        o.visible_shadow = True
        _ = o.keyframe_insert("visible_shadow", frame=1778)
        o.visible_shadow = False
        _ = o.keyframe_insert("visible_shadow", frame=1779)
    # ---- light: day on paper, then the night of the hall
    drawn_world(es, "#070608", "#2A1C12", 0.55)
    for f, r, n in (
        (1778, 0, 0),
        (1785, 0, 0),
        (1787, 9, 0.0),
        (1790, 24, 0.10),
        (1793, 44, 0.30),
        (1796, 80, 0.70),
        (1799, 160, 1.0),
        (1801, 4000, 1.0),
    ):
        es["front"] = float(r)
        _ = es.keyframe_insert('["front"]', frame=f)
        es["night"] = float(n)
        _ = es.keyframe_insert('["night"]', frame=f)
    su = sun((math.radians(50), math.radians(-20), 0), 2.6, "#FFF4E4", angle=0.05)
    for f, e in ((1786, 2.6), (1795, 0.0)):
        lamp(su).energy = e
        _ = lamp(su).keyframe_insert("energy", frame=f)
    for f, v in ((1785, 1.0), (1790, 0.0)):
        w.root["paper"] = v
        _ = w.root.keyframe_insert('["paper"]', frame=f)
    # the slide of the projector follows the count
    lv = np.zeros((shot.f1 - 1779 + 1, 128, 3))
    for j, f in enumerate(range(1779, shot.f1 + 1)):
        n = passed(f)
        lv[j, ORDER[:n], 0] = 1.0
        lv[j, :, 1] = np.where(lv[j, :, 0] > 0, 0, 0.6)
        lv[j, HERO] = (0, 0.4, 1)
        lv[j, :, 2] = 1.0
        lv[j, HERO, 2] = 0.0 if f > 1812 else 0.5
    pic = window2d.slides(lv, "s20", px=768)
    picc = window2d.slides(lv, "s20c", px=768, caustic=0.55)
    d = Vector((0, -math.cos(math.radians(36)), -math.sin(math.radians(36))))
    ps = Projector(
        window=w,
        src=w.loc - d * 400,
        picture=pic,
        power=5.0,
        gain=lambda f: max(0.0, min(1.0, (f - 1787) / 7)),
        f0=1779,
        f1=shot.f1,
        on="her",
    )
    # her drawing takes the plain pattern, stone and air the light that came through uneven glass
    _ = Projector(
        window=w,
        src=w.loc - d * 400,
        picture=picc,
        power=8.5,
        gain=lambda f: max(0.0, min(1.0, (f - 1787) / 7)),
        f0=1779,
        f1=shot.f1,
        name="HALLLIGHT",
    )
    hz = haze(
        size=(900, 900, 116),
        loc=(0, 440, 57),
        far=420,
        level=0.050,
        color="#A8683A",
        scatter=0.0009,
        aniso=0.35,
        tint="#FFE2B8",
        fill=3.2,
    )
    mo = moonlight(NIGHT.d, key=3.0, air=115.0, leak=0.02, shafts=NIGHT.shafts, color="#C9D4E4")
    show([hz, *mo], (1801, 1823))  # the cold night of S15 is still outside: warm glass against it
    # ---- she conducts it
    # Small and seen from behind, so the silhouette has to say it: weight on the back foot, chest open, the face up to
    # the window. She is a hundred pixels tall: one arm speaks, the other one is silent. The right hand beats every hit
    # into the glass, high over her head and in loops. The left one hangs low and open; it answers once, when the run
    # of the last petals comes home (1818): it is lifted as if the whole flower lay in it. Then she waits, and the pane
    # in the heart does not come
    a_all = anim.Actor(rig, ground=steps_ground)
    a_all.place(HERO_AT, yaw=180)
    a_all.poise("L", fwd=0.12, wide=0.03, toe=22.0)
    _ = a_all.weight("R", 1700, 1701, 1.2)
    _ = a_all.beats(
        hits=[h for h in H if h >= 1770],
        at=(0.17, 0.30, 0.74),
        size=0.17,
        start=1764,
        rise=(-0.03, -0.06, 0.07),
        loop=0.85,
    )
    _ = a_all.gesture(
        sd="L",
        keys=[
            Stroke(f=1770, at=(0.24, 0.10, -0.93), el=(0.45, -0.80, -0.35), roll=12, flex=6, hand="court"),
            Stroke(
                f=1787,
                go=1774,
                at=(0.36, 0.22, -0.84),
                el=(0.45, -0.70, -0.55),
                roll=-14,
                flex=2,
                dev=0,
                hand="elegant",
                ant=0,
                over=0.02,
                snap=0.0,
            ),
            Stroke(
                f=1818,
                go=1804,
                at=(0.80, 0.46, -0.16),
                via=[(0.52, 0.44, -0.66)],
                el=(0.35, -0.35, -0.87),
                roll=-70,
                flex=-12,
                dev=0,
                hand="open",
                ant=0.03,
                over=0.05,
                snap=0.3,
                drift=(0.0, 0.0, -0.05),
            ),
        ],
        start=1762,
        body=0.35,
        seed=4,
    )
    bat = stroke("BATON", [(0, 0, -0.05), (0, 0, 0.12), (0, 0, 0.36)], 0.0045, light_ink("W_BATON", hot=4.0), taper=0.8)
    _ = anim.hold_prop(rig, bat, "hand.R", "baton")
    show([bat], (1779, 1795), (1801, 1823))
    _ = a_all.look(w.at(HERO), 1770, 1779)
    _ = a_all.pose(1700, 1701, fwd=-0.03, hips=(-1, 0, 0), torso=(-6, 0, 5), face=(-4, 0, -3))
    # deeper into every hit, all of it opens on the last one
    _ = a_all.sway(
        [
            Sway(f=1770),
            Sway(f=1787, go=1777, up=-0.012, side=0.016, torso=(4, 0, -2)),
            Sway(f=1801, go=1791, up=-0.016, side=-0.010, torso=(5, 2, -4)),
            Sway(f=1813, go=1804, up=-0.022, side=0.012, torso=(6, -1, 2)),
            Sway(f=1818, go=1814, up=0.004, side=0.034, hips=(0, -3, 5), torso=(-5, 2, 6), face=(-6, -2, 2), over=0.12),
            Sway(f=1836, go=1822, up=0.0, side=0.026, torso=(-3, 1, 4), face=(-6, 0, 0)),
        ]
    )
    _ = a_all.bake(1779, 1823)
    _ = dyn.bake(rig, 1779, 1823, wind=dyn.sea_breeze((0.4, -1, 0), k=0.7), preroll=40, floor=steps_height)
    _ = toon.set_key(d, key="#FFE9CC", shade="#C9A48C", rim=1.0, rim_col="#FFD08A", level=1.0, line=0.6)
    light_her(ps, 0.85, 0.0, frame=1785)
    light_her(ps, 0.34, 1.05, frame=1800)
    # ---- cameras
    c1 = camera((0, 0, 0), lens=38, fstop=0.12, focus=5)
    c2 = camera((0, 0, 0), lens=34, fstop=0.10, focus=5)
    c3 = camera((0, 0, 0), lens=26, fstop=0.16, focus=12)
    c4 = camera((0, 0, 0), lens=20.5)
    c5 = camera((0, 0, 0), lens=40, fstop=0.12, focus=5)
    c6 = camera((0, 0, 0), lens=16.8)

    # every lock is felt in the camera
    def knock(f: int, a: float = 0.022) -> float:
        return sum(a * math.exp(-(f - h) / 1.5) * math.cos((f - h) * 2.3) for h in fly.values() if f >= h)

    for f in range(1733, 1752):
        u = (f - 1734) / 16
        ls, t, up_ = w.view(
            i=a,
            dist=5.2 - 0.40 * u,
            side=0.95 + 0.55 * u,
            rise=-0.35 - 0.1 * u + knock(f),
            look=(0.88 + 0.06 * u, knock(f) * 1.6),
            roll=-5 + 1.5 * u + knock(f) * 14,
        )
        cam_key(c1, f, ls, t, up_, focus=5.2 - 0.40 * u)
    for f in range(1750, 1769):
        u = (f - 1751) / 17
        e = 0.5 * u + 0.5 * ease(u)
        x = 0.20 + 0.95 * e
        ls, t, up_ = w.view(
            i=36,
            dist=4.75 - 0.25 * e,
            side=x - 0.60 + 0.30 * e,
            rise=-0.55 + 0.10 * e + knock(f),
            look=(x + 0.10, -0.02 + knock(f) * 1.6),
            roll=6 - 5 * e + knock(f) * 14,
        )
        cam_key(c2, f, ls, t, up_, focus=4.8 - 0.25 * e)  # slow: the four panes turn in place, nothing races past
    for f in range(1767, 1780):
        u = (f - 1768) / 11
        e = 0.35 * u + 0.65 * u * u
        ls, t, up_ = w.view(
            i=47,
            dist=8.3 + 1.6 * e,
            side=2.3 + 0.5 * e,
            rise=-1.6 - 0.3 * e,
            look=(1.45 + 0.15 * e, 0.05 - 0.05 * e),
            roll=-6 + 4 * e,
        )
        cam_key(c3, f, ls, t, up_, focus=8.3 + 1.6 * e)
    for f in range(1778, 1797):
        u = (f - 1779) / 17
        e = 1 - (1 - u) ** 2.6
        cam_key(c4, f, (0, WIN[1] - 29 - 17.5 * e, 16.5 - 13.0 * e), (0, WIN[1], WIN[2] - 4.9 * e))
    for f in range(1795, 1802):
        u = (f - 1796) / 5
        ls, t, up_ = w.view(93, 5.2 - 0.4 * u, side=-0.45 - 0.3 * u, rise=-0.5, look=(-0.70, 0.0), roll=5 - 2 * u)
        cam_key(c5, f, ls, t, up_, focus=4.9)
    for f in range(1800, 1825):
        u = (f - 1801) / 22
        e = ease(u)
        cam_key(c6, f, (0, 198.4 - 2.2 * e, 1.75 + 0.25 * e), (0, WIN[1], 14.9 + 0.75 * e))
    cameras((1734, c1), (1751, c2), (1768, c3), (1779, c4), (1796, c5), (1801, c6))
    os.makedirs(R + "/shots/S20", exist_ok=True)
    json.dump(
        obj={
            "f0": shot.f0,
            "f1": shot.f1,
            "total": 128,
            "count": [passed(f) for f in shot.frames],
            "note": "tests passed (amber panes) on every frame of S20; the 128th passes on f1914",
        },
        fp=open(R + "/shots/S20/count.json", "w"),
    )

if __name__ == "__main__":
    S.run(build)
