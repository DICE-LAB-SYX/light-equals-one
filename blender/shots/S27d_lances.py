from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import aim, camera
from blender.lib.shot import Shot
from blender.shots import S19 as F, S25, act_kit, crowd_land, crowd_maps, crowd_people, peel
from char.lib import anim, dyn, toon
from char.lib.acting import Stroke
from common.bl import lens, scene
from common.kinds import F64, Ints, Point, xyz
from common.say import say

import bpy
from mathutils import Matrix
import numpy as np

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=80, mblur=True, shutter=0.35)
F0_: Final[int] = 2566
F1_: Final[int] = 2577
S.only = set(range(F0_, F1_ + 1))
HIT: Final[int] = 2567
COUNT: Final[int] = F.COUNT  # 10240 again
D0: Final[int] = 2563  # film frame of the first drawing of 'raise' (crowd_sim.lift)

# how high the lamp is carried
TALL: Final[dict[str, float]] = {
    "old": 1.42,
    "child": 1.40,
    "hat": 1.50,
    "shawl": 1.45,
    "scarf": 1.48,
    "mother": 1.48,
    "mantle": 1.66,
}

def hill(x: F64, y: F64) -> F64:
    """the plain rises gently behind the first rows, so that all of them are seen, and rolls a little"""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    t = np.clip(y - 3.0, 0, None)
    return (
        15.0 * (1 - np.exp(-((t / 62.0) ** 1.35)))
        + 0.9 * np.sin(x / 17 + 1.0) * np.clip(t / 30, 0, 1)
        + 0.6 * np.sin(x / 7.3 + y / 11) * np.clip(t / 30, 0, 1)
        + 3.2 * np.clip(np.abs(x) / 60, 0, 1.6) ** 2 * np.clip(t / 20, 0, 1)
    )

def cam(f: int) -> tuple[Point, Point]:
    u = S25.u_(f, F0_, F1_)
    s = 0.022 * math.exp(-max(0, f - HIT) / 2.5) * (f >= HIT)
    return (0.62 - 0.05 * u, -2.35 + 0.22 * u, 1.62 + 0.05 * u + s * math.sin(f * 2.6)), (0.30, 6, 2.62 + 0.10 * u)

def people() -> tuple[crowd_people.People, F64]:
    """where they stand, size, how late, turned towards her: spread like grass (golden angle with a push), children in
    front; then who they are"""
    r = np.random.default_rng(27)
    n = int(COUNT * 4.6)
    i = np.arange(n) + 3.0
    q = 0.86 * np.sqrt(i)
    th = i * 2.399963
    x = np.stack([q * np.sin(th), q * np.cos(th)], 1) + r.normal(size=(n, 2)) * 0.42
    ok = (
        (x[:, 1] > 2.7 + 0.020 * np.abs(x[:, 0]) ** 1.3)
        & (np.abs(x[:, 0]) < 9 + x[:, 1] * 1.02)
        & (np.hypot(x[:, 0] - 0.4, x[:, 1] - 3.0) > 1.0)
    )
    x = x[ok]
    x = x[np.argsort(np.hypot(x[:, 0], x[:, 1]))][:COUNT]
    m = len(x)
    assert m == COUNT, m
    d = np.hypot(*x.T)
    kid = r.random(m) < np.where(d < 9, 0.34, 0.08)
    size = np.where(kid, r.uniform(0.60, 0.75, m), np.clip(r.normal(0.985, 0.055, m), 0.84, 1.10))
    late = r.integers(0, 3, m) * (r.random(m) < 0.8)
    yaw = np.arctan2(x[:, 0], -x[:, 1]) + math.pi + r.normal(size=m) * 0.22
    r = np.random.default_rng(2727)
    who = F.people_kinds(x, size, r)
    flip = np.where(r.random(m) < 0.42, -1.0, 1.0)
    u = -np.c_[np.sin(yaw), -np.cos(yaw)]
    return crowd_people.People(
        at=np.c_[x, hill(x[:, 0], x[:, 1])],
        dir=np.c_[u, np.zeros(m)] * size[:, None],
        yaw=yaw,
        kind=who,
        late=late,
        tone=F.people_tones(x, r),
        size=size,
        sc=np.stack([size * flip, size, size], 1),
        amp=np.clip(r.normal(1, 0.14, m), 0.62, 1.35),
    ), d

def crowd() -> tuple[crowd_people.People, Ints, list[bpy.types.Object]]:
    a, _ = people()
    cs = np.array(cam(F0_)[0])
    q = a.at[:, :2] - cs[:2]
    d = np.hypot(*q.T)
    seen = np.abs(q[:, 0]) < q[:, 1] * math.tan(math.radians(39)) + 1.2
    lv = np.where(d < 8.4, 0, np.where(d < 22, 1, np.where(d < 62, 2, 3)))
    lv = np.where(seen, lv, np.where(d < 8, 1, 3))
    cr = crowd_people.Crowd("raise")
    out: list[bpy.types.Object] = []
    f0 = F0_ - 3
    n = F1_ + 4 - f0

    def pick(f: int, late: int) -> int:
        return int(np.clip(f - late - D0, 0, cr.n - 1))

    def drawing(m: crowd_people.Sum, attr: crowd_people.Named, fr: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        """the same for the crowd, in nodes; the drawings of all people stand one behind the other"""
        first = m("MULTIPLY", attr("kind", "INT"), float(cr.n))
        since = m("SUBTRACT", m("SUBTRACT", m("ROUND", fr), attr("late", "INT")), float(D0))
        return m("ADD", first, m("MINIMUM", m("MAXIMUM", since, 0.0), float(cr.n - 1)))

    ms0 = crowd_people.mats("OBJECT", 0)
    for i in np.nonzero(lv == 0)[0]:
        ms = (
            Matrix.Translation(xyz(a.at[i]))
            @ Matrix.Rotation(float(a.yaw[i]), 4, "Z")
            @ Matrix.Diagonal((*map(float, a.sc[i]), 1))
        )
        out.append(
            crowd_people.single(
                cr=cr,
                name=f"FRONT{i:05d}",
                k=int(a.kind[i]),
                seq=[pick(f0 + j, a.late[i]) for j in range(n)],
                f0=f0,
                ms=ms0,
                mat=ms,
                tone=a.tone[i],
                on=a.amp[i],
            )
        )
    ms2 = crowd_people.mats("INSTANCER", 2)
    for item, col, q in (
        (1, cr.collection("U1_", 1, crowd_people.mats("INSTANCER", 1)), lv == 1),
        (2, cr.collection("U2_", 2, ms2), lv == 2),
        (3, cr.collection("U3_", 3, ms2), lv == 3),
        ("L", cr.flames(), lv < 2),
    ):
        out.append(
            crowd_people.field(
                name=f"RAISE{item}" if item != "L" else "FLAMES",
                col=col,
                a=a.only(q),
                index=drawing,
            )
        )
    q = np.nonzero(lv < 2)[0]
    f = np.stack([np.sin(a.yaw[q]), -np.cos(a.yaw[q]), 0 * a.yaw[q]], 1)
    tall = np.array([TALL.get(crowd_people.NAMES[int(k)], 1.57) for k in a.kind[q]]) * a.size[q]
    side = np.stack([-f[:, 1], f[:, 0], 0 * f[:, 0]], 1) * a.sc[q][:, :1]
    out.append(
        crowd_people.breath(
            name="BREATH",
            m_all=a.at[q] + f * 0.13 * a.size[q][:, None] + np.stack([0 * tall, 0 * tall, tall], 1),
            face=f,
            f0=F0_,
            seed=8,
            cam=cs,
        )
    )
    out.append(
        crowd_people.motes(
            name="MOTES",
            lamps=a.at[q] + f * 0.27 + side * 0.16 + np.array([0, 0, 2.75]),
            n=2200,
            seed=6,
            f0=F0_ - 2,
            f1=F1_ + 2,
            drift=(0.25, 0.05, 0.10),
        )
    )
    say("LEVELS", [int((lv == k).sum()) for k in range(4)])
    return a, lv, out

def build(shot: Shot) -> None:
    rig = shot.cast()
    a = anim.Actor(rig)
    a.place((0, 0), yaw=180)
    # she gives the sign: the arm is on its way when the picture is cut in, passes the shoulder on the beat, and all
    # the lights go up after it
    p = act_kit.pose
    _ = a.gesture(
        sd="R",
        keys=[
            Stroke(f=2520, at=(0.22, 0.12, -0.93), el=(0.4, -0.9, -0.2), roll=10, flex=4, dev=-10, hand="baton"),
            Stroke(
                f=2563,
                go=2549,
                at=(0.16, 0.50, -0.56),
                el=(0.84, -0.44, -0.20),
                roll=30,
                flex=16,
                dev=-4,
                ant=0,
                over=0,
            ),
            Stroke(
                f=2570,
                go=2563,
                at=(0.24, 0.06, 0.955),
                via=[(0.52, 0.66, -0.02), (0.52, 0.44, 0.54)],
                el=(0.86, -0.46, -0.22),
                roll=28,
                flex=-4,
                dev=-28,
                ant=0,
                over=0.03,
                skew=1.0,
                drift=(-0.01, -0.02, 0.015),
            ),
        ],
        body=0.7,
    )
    _ = a.gesture(
        sd="L",
        keys=[
            Stroke(f=2520, at=(0.24, 0.0, -0.95), el=(0.4, -0.9, -0.2), roll=16, flex=4, hand="court"),
            Stroke(f=2563, go=2549, at=(0.26, 0.30, -0.80), el=(0.7, -0.6, -0.3), roll=16, flex=10, ant=0, over=0),
            Stroke(
                f=2571,
                go=2564,
                at=(0.40, 0.00, -0.87),
                el=(0.50, -0.82, -0.28),
                roll=26,
                flex=-14,
                hand="open",
                ant=0,
                over=0.03,
            ),
        ],
        body=0.3,
        seed=4,
    )
    _ = a.sway(
        [
            p((0, 0, 0), f=2520),
            p((12, 1, 8), f=2563, go=2547, side=0.018, up=-0.060, hips=(6, -2, 8), torso=(12, 2, 12)),
            p(
                head=(-18, 0, -2),
                f=2571,
                go=2562,
                side=-0.030,
                up=0.020,
                hips=(-3, 4, -8),
                torso=(-11, -4, -12),
                late=-1,
                over=0.07,
            ),
        ]
    )
    _ = a.bake(2514, 2580)
    _ = dyn.bake(rig, 2562, 2579, wind=dyn.sea_breeze((1, -0.5, 0), k=1.6), preroll=44)
    _ = peel.light_baton(rig, "R", power=5.0)
    # dusk: her back stands in grey shade, the lanterns before her draw a warm edge. trans small: with more of their
    # light through the cloth the ivory sleeve takes the colour of skin and looks like a bare arm
    _ = toon.set_key(
        direction=(-0.25, -0.90, -0.36),
        key="#FFD9A6",
        shade="#8F9B98",
        rim=1.25,
        rim_col="#FFC078",
        level=1.0,
        line=0.7,
        sky="#B4BDC6",
        ground="#C6B8A0",
        amb=1.65,
        trans=0.34,
    )
    p, lv, _out = crowd()
    c = crowd_people.ctl()
    c["fpx"] = 24 / 36 * scene().render.resolution_x
    c["rise"] = 1.0
    _ = crowd_land.heaven([crowd_land.Weather(F0_ - 4, 1.3, 0.115, 0.0165, 1.0)], up=8.6, gain=1.30)
    r = np.random.default_rng(4)
    ws = [
        crowd_maps.Track(
            x=p.at[i][0],
            y=p.at[i][1],
            dx=p.dir[i][0],
            dy=p.dir[i][1],
            size=p.size[i],
            first=-0.02,
            prints=14,
            depth=0.0125,
            step=p.size[i] * F.STEP,
            foot=1 if r.random() < 0.5 else -1,
        )
        for i in np.nonzero(lv < 2)[0]
    ]
    _ = crowd_land.ground(
        cam_xy=(0.6, -2.6),
        x0=-20.48,
        y0=-3.4,
        walkers=ws,
        lamps=p.at[lv > 1][:, :2],
        seed=11,
        hill=hill,
        fov=84.0,
        dmin=1.4,
        dmax=64.0,
    )
    for f in range(F0_ - 3, F1_ + 4):
        t = f - HIT
        c["lamp"] = 0.80 + (1.35 * math.exp(-max(0, t) / 4.2) + 0.25 if t >= 0 else 0.0)
        _ = c.keyframe_insert('["lamp"]', frame=f)  # they flare as they go up
    say("PEOPLE", COUNT)
    crowd_people.light_setup(normals=False)
    c = camera((0, -5, 1), look=(0, 0, 1), lens=24, clip=20000)
    lens(c).clip_start = 0.05
    for f in range(F0_ - 2, F1_ + 3):
        loc, look = cam(f)
        c.location = loc
        _ = aim(c, look, math.radians(-1.0))
        _ = c.keyframe_insert("location", frame=f)
        _ = c.keyframe_insert("rotation_quaternion", frame=f)

if __name__ == "__main__":
    S.run(build)
