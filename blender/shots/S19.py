from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum
import json
import math
import os
import subprocess
import sys
from typing import Final, Literal, NamedTuple

from blender.lib import gpuslot, opus_lib
from blender.lib.opus_lib import BEAT, add_node, aim, area, camera, connect, new_mat
from blender.lib.shot import R, Shot, hold_cuts
from blender.shots import crowd_land, crowd_people, empire_life, lights_flow
from blender.shots.crowd_land import Weather
from blender.shots.crowd_maps import Track
from blender.shots.crowd_people import People
from blender.shots.empire_base import G
from char.lib import anim, dyn, face, toon
from common import bl
from common.bl import area_lamp, driver, exact, fill, lens, material_cycles, mesh, picked, scene, scene_cycles, setup
from common.kinds import F32, F64, Bools, Floats, Ints, Point, Row, xyz
from common.say import say

import bpy
from mathutils import Matrix, Vector, kdtree
import numpy as np

S: Final[Shot] = Shot("S19", 1644, 1733, spp=80, mblur=True, shutter=0.35)
COUNT: Final[int] = lights_flow.N
F0S: Final[int] = 1644
CUTF: Final[int] = lights_flow.START
F1S: Final[int] = 1733
FULL: Final[int] = lights_flow.FULL
OFF: Final[int] = 1711
ON: Final[int] = 1722
CYC: Final[int] = 45  # the walk repeats after 45 frames = 4 steps
STEP: Final[float] = 0.74  # one step per beat

class View(NamedTuple):
    """Where the camera stands, what it looks at, its lens and roll (degrees)."""

    loc: Point
    look: Point
    lens: float
    roll: float

def beats(f: int) -> float:
    return (f - F0S) / BEAT

def cam_among(f: int) -> View:
    """two beats among them at the height of a child's eyes"""
    u = max(0.0, min(1.0, (f - F0S) / (CUTF - F0S)))
    q = beats(f)
    return View(
        loc=(
            0.12 + 0.04 * math.sin(q * math.pi),
            -24.6 + 3.5 * u,
            1.26 + 0.05 * u + 0.018 * abs(math.cos(q * math.pi)),
        ),
        look=(0, 0, 1.62 - 0.12 * u),
        lens=36 + 3 * u,
        roll=0.25 * math.sin(q * math.pi),
    )

# ---------------------------------------------------------------- the people of the first picture
# dye of the outer cloth, of the second, of the robe, of the scarf: see palette()
type Dyes = tuple[int | None, int | None, int, int | None]

class Near(NamedTuple):
    """Somebody placed by hand near the lens; turn: degrees off the common way."""

    x: float
    y: float
    turn: float
    kind: str
    size: float
    dyes: Dyes | None = None

NEAR: Final[list[Near]] = [
    Near(-1.42, -21.3, 9, "wayfarer", 1.0),
    Near(-0.86, -20.5, -6, "child", 0.70, (4, None, 1, None)),
    Near(1.42, -20.8, -10, "shawl", 1.03, (None, None, 3, 4)),
    Near(2.35, -22.1, 4, "broad", 0.97),
    Near(-2.65, -22.3, -10, "hat", 1.02),
    Near(1.05, -17.4, 14, "old", 0.98, (2, None, 2, 0)),
    Near(1.66, -16.6, -6, "child", 0.66, (1, None, 0, 3)),
    Near(-1.75, -17.0, 5, "mantle", 1.02, (0, 3, 1, 3)),
    Near(-2.9, -19.0, 16, "mother", 0.97),
    Near(2.95, -18.6, -14, "pack", 1.0),
    Near(-1.25, -13.8, -8, "scarf", 0.98, (1, None, 2, 3)),
    Near(1.75, -13.1, 9, "pack", 1.0, (4, None, 3, 0)),
    Near(3.6, -20.7, -3, "mantle", 1.0, (6, 1, 1, 1)),
    Near(-3.9, -21.0, 10, "wayfarer", 1.0),
]
WEIGHT: Final[dict[str, float]] = {
    "wayfarer": 0.17,
    "mantle": 0.13,
    "scarf": 0.11,
    "old": 0.08,
    "pack": 0.09,
    "mother": 0.08,
    "broad": 0.12,
    "child": 0,
    "hat": 0.08,
    "shawl": 0.14,
}

def palette(want: Dyes) -> float:
    """the number 'tone' of a person whose clothes get the wanted dyes (indices into MAIN, MAIN, ROBE, ACC of
    crowd_people)"""
    t = np.linspace(0.001, 0.999, 40000)
    q: F64 = np.zeros(len(t))
    for w, k, sl, pal in zip(
        want,
        (7.13, 17.7, 23.9, 31.3),
        (0, 1, 2, 3),
        (crowd_people.MAIN, crowd_people.MAIN, crowd_people.ROBE, crowd_people.ACC),
    ):
        if w is None:
            continue
        x = (t * k + (sl * 0.377 if sl else 0)) % 1
        e = [p for p, _ in pal] + [1.0]
        q = q + ((x > e[w] + 0.01) & (x < e[w + 1] - 0.01))
    a, b = [
        (((t * k * 11) % 1 - 0.5) * 1.1, ((t * k * 5) % 1 * 0.55 + 0.55), (t * k * 2) % 1 > 0.35) for k in (3.7, 9.1)
    ]
    # two mended places do not lie on each other
    q = q - 1.5 * (a[2] & b[2] & (np.hypot(a[0] - b[0], a[1] - b[1]) < 0.26)) - 0.6 * np.abs((t * 41.7) % 1 - 0.52)
    return float(t[int(np.argmax(q))])

def _tree(xs: F64) -> kdtree.KDTree:
    """to find neighbours on the ground"""
    kd = kdtree.KDTree(len(xs))
    for i, (a, b) in enumerate(xs[:, :2]):
        kd.insert((float(a), float(b), 0), i)
    kd.balance()
    return kd

def people_kinds(xs: F64, size: F64, r: np.random.Generator, near: int = 0) -> Ints:
    """who is who: children by size, the others drawn by weight, never the same kind as one of the four nearest
    neighbours that have been named already"""
    n = len(xs)
    w = np.array([WEIGHT[k] for k in crowd_people.NAMES])
    w = w / w.sum()
    who = r.choice(len(w), n, p=w)
    kd = _tree(xs)
    child = crowd_people.NAMES.index("child")
    done = np.zeros(n, bool)
    who[size < 0.8] = child
    for i in range(min(n, 2600)):
        if size[i] < 0.8 or i < near:
            done[i] = True
            continue
        bad = {
            int(who[q])
            for _, q, _ in kd.find_n((float(xs[i, 0]), float(xs[i, 1]), 0), 5)
            if q != i and (done[q] or q < near)
        }
        for _ in range(8):
            if who[i] not in bad:
                break
            who[i] = r.choice(len(w), p=w)
        done[i] = True
    return who

def people_tones(xs: F64, r: np.random.Generator, near: int = 0, tone: list[float] | None = None) -> F64:
    """the number that picks the dyes: nobody near the lens wears the main colour of one of the four next to them"""
    n = len(xs)
    e = [p for p, _ in crowd_people.MAIN]

    def hue(t: float) -> int:
        return int(np.searchsorted(e, (t * 7.13) % 1, "right") - 1)

    t = r.random(n)
    h = np.array([hue(q) for q in t])
    if tone is not None:
        t[:near] = tone
        h[:near] = [hue(q) for q in tone]
    kd = _tree(xs)
    for i in range(near, min(n, 1500)):
        bad = {int(h[q]) for _, q, _ in kd.find_n((float(xs[i, 0]), float(xs[i, 1]), 0), 5) if q < i}
        for _ in range(12):
            if h[i] not in bad:
                break
            t[i] = r.random()
            h[i] = hue(t[i])
    return t

def crowd() -> People:
    """a loose crowd of exactly COUNT people round her, everyone on the way to her from where they stand; a lane of
    sight stays open for the camera"""
    r = np.random.default_rng(19)
    n = int(COUNT * 1.25)
    i = np.arange(n) + 12.0
    q = 1.31 * np.sqrt(i)
    th = i * 2.399963
    xs = np.stack([q * np.sin(th), -q * np.cos(th)], 1) + r.normal(size=(n, 2)) * 0.55
    y = xs[:, 1]
    ok = ~((np.abs(xs[:, 0] - 0.1) < 1.0 + 0.030 * np.clip(y + 25, 0, None)) & (y < -1) & (y > -34))
    for q in NEAR:
        ok &= np.hypot(xs[:, 0] - q.x, xs[:, 1] - q.y) > 1.25
    ok &= ~((np.abs(xs[:, 0]) < 4.4) & (y < -12) & (y > -27))
    xs = xs[ok][: COUNT - len(NEAR)]
    m = len(xs)
    size = np.where(r.random(m) < 0.07, r.uniform(0.60, 0.74, m), np.clip(r.normal(0.985, 0.055, m), 0.84, 1.10))
    turn = np.clip(r.normal(size=m) * 0.20, -0.5, 0.5)
    xs = np.concatenate([np.array([q[:2] for q in NEAR]), xs])
    size = np.r_[[q.size for q in NEAR], size]
    turn = np.r_[np.radians([q.turn for q in NEAR]), turn]
    assert len(xs) == COUNT
    a = np.arctan2(xs[:, 0], -xs[:, 1])
    r = np.random.default_rng(56)
    near = len(NEAR)
    who = people_kinds(np.concatenate([xs[:near], xs[near:]]), size, r, near)
    who[:near] = [crowd_people.NAMES.index(q.kind) for q in NEAR]
    tone = people_tones(xs, r, near, [palette(q.dyes) if q.dyes else 0.05 + 0.063 * i for i, q in enumerate(NEAR)])
    late = np.round(r.integers(0, 4, COUNT) * BEAT + np.clip(r.normal(size=COUNT) * 1.5, -3, 3)).astype(int) % CYC
    flip = np.where(r.random(COUNT) < 0.38, -1.0, 1.0)
    # a foot falls on every beat, left or right, a hair early or late; some carry the light in the other hand
    flip[:near] = 1
    return People(
        at=np.c_[xs, np.zeros(COUNT)],
        dir=np.c_[np.sin(a + turn), -np.cos(a + turn), np.zeros(COUNT)] * size[:, None],
        yaw=a + math.pi + turn,
        kind=who,
        late=late,
        tone=tone,
        size=size,
        sc=np.stack([size * flip, size, size], 1),
        amp=np.clip(r.normal(1, 0.14, COUNT), 0.62, 1.35),
    )

def sizes(a: People, frames: range, cam: Callable[[int], View], fov: float, r0: Point = (9.2, 24.0, 64.0)) -> Ints:
    """level of detail of everyone: distance to the lens on its way, and whether the lens sees them at all. 0 single
    people, 1 crowd with real lamps, 2 and 3 with baked light"""
    d = np.full(len(a.at), 1e9)
    seen = np.zeros(len(d), bool)
    for f in frames:
        c, t = np.array(cam(f).loc), np.array(cam(f).look)
        xs = a.at[:, :2] + a.dir[:, :2] * way(f) - c[:2]
        v = (t - c)[:2] / np.linalg.norm((t - c)[:2])
        z = xs @ v
        x = xs @ np.array([v[1], -v[0]])
        q = np.hypot(x, z)
        d = np.minimum(d, q)
        seen |= (z > 0.2) & (np.abs(x) < z * math.tan(math.radians(fov / 2)) + 1.25)
    lv = np.where(d < r0[0], 0, np.where(d < r0[1], 1, np.where(d < r0[2], 2, 3)))
    return np.where(seen, lv, np.where(d < 7.5, 1, 3))

def way(f: float) -> float:
    return (CUTF - f) / BEAT * STEP

def prints(a_all: People, lv: Ints, rg: np.random.Generator) -> list[Track]:
    """footprints: where the feet of the near people have been, and older tracks"""
    ws: list[Track] = []
    for i in np.nonzero(lv < 2)[0]:
        p = a_all.at[i]
        d: F64 = a_all.dir[i]
        sc = float(np.linalg.norm(d))
        n = math.floor((1646 - F0S + a_all.late[i]) / BEAT)
        f = F0S - a_all.late[i] + BEAT * n
        ws.append(
            Track(
                x=p[0],
                y=p[1],
                dx=d[0],
                dy=d[1],
                size=sc,
                first=sc * way(f) - 0.41 * sc,
                prints=17,
                depth=0.0135,
                step=sc * STEP,
                foot=(1 if n % 2 == 0 else -1) * a_all.sc[i][0] / sc,
            )
        )
    for _k in range(46):
        a = rg.uniform(-0.62, 0.62)
        q = rg.uniform(5, 30)
        ws.append(
            Track(
                x=q * math.sin(a),
                y=-q * math.cos(a),
                dx=math.sin(a + rg.normal() * 0.25),
                dy=-math.cos(a + rg.normal() * 0.25),
                size=rg.uniform(0.7, 1.05),
                first=0,
                prints=int(rg.integers(8, 26)),
                depth=rg.uniform(0.004, 0.009),
                step=rg.uniform(0.52, 0.76),
                foot=1,
            )
        )
    return ws

def among() -> list[bpy.types.Object]:
    """the first picture: people in four sizes, the wet flat, the dusk that rises"""
    a = crowd()
    fr = range(F0S, CUTF)
    lv = sizes(a, fr, cam_among, 56)
    cr = crowd_people.Crowd("walk")
    c = crowd_people.ctl()
    out: list[bpy.types.Object] = []
    f0 = F0S - 2
    n = CUTF + 2 - f0
    for f in range(F0S - 2, CUTF + 1):
        c["fpx"] = cam_among(f).lens / 36 * scene().render.resolution_x
        _ = c.keyframe_insert('["fpx"]', frame=f)
    ms0 = crowd_people.mats("OBJECT", 0)
    for i in np.nonzero(lv == 0)[0]:
        ms = [
            Matrix.Translation(xyz(a.at[i] + a.dir[i] * way(f0 + j)))
            @ Matrix.Rotation(float(a.yaw[i]), 4, "Z")
            @ Matrix.Diagonal((*map(float, a.sc[i]), 1))
            for j in range(n)
        ]
        out.append(
            crowd_people.single(
                cr=cr,
                name=f"NEAR{i:05d}",
                k=int(a.kind[i]),
                seq=[int((f0 + j - F0S + CYC * 4 + a.late[i]) % CYC) for j in range(n)],
                f0=f0,
                ms=ms0,
                mat=ms,
                tone=a.tone[i],
                on=a.amp[i],
            )
        )
    ms2 = crowd_people.mats("INSTANCER", 2)
    for item, col, q in (
        (1, cr.collection("W1_", 1, crowd_people.mats("INSTANCER", 1)), lv == 1),
        (2, cr.collection("W2_", 2, ms2), lv == 2),
        (3, cr.collection("W3_", 3, ms2), lv == 3),
        ("L", cr.flames(), lv < 2),
    ):
        o = crowd_people.field(
            name=f"CROWD{item}" if item != "L" else "FLAMES",
            col=col,
            a=a.only(q),
            index=lambda m, attr, fr_: m(
                "ADD",
                m("MULTIPLY", attr("kind", "INT"), float(CYC)),
                m(
                    "MODULO",
                    m("ADD", m("SUBTRACT", m("ROUND", fr_), float(F0S - CYC * 4)), attr("late", "INT")),
                    float(CYC),
                ),
            ),
        )
        out.append(o)
        for f in range(F0S - 2, CUTF + 2):
            o["march"] = float(way(f))
            _ = o.keyframe_insert('["march"]', frame=f)
        crowd_people.linear(o)
    ws = prints(a, lv, np.random.default_rng(3))
    g = crowd_land.ground((0.0, -24.9), -20.48, -25.2, ws, a.at[lv > 1][:, :2] + a.dir[lv > 1][:, :2] * 0.7)
    _ = crowd_land.heaven(
        keys=[
            Weather(1643, -0.34, 0.95, 0.0016, 0.0),
            Weather(1644, -0.30, 0.92, 0.0018, 0.0),
            Weather(1646, 0.02, 0.60, 0.0040, 0.45),
            Weather(1648, 0.20, 0.38, 0.0070, 0.75),
            Weather(1650, 0.36, 0.25, 0.0095, 0.90),
            Weather(1653, 0.62, 0.17, 0.0112, 1.0),
            Weather(1657, 0.88, 0.135, 0.0120, 1.0),
            Weather(1666, 1.15, 0.120, 0.0125, 1.0),
            Weather(1667, 1.15, 0.16, 0.0, 1.0),
            Weather(1733, 1.15, 0.12, 0.0, 1.0),
        ],
        up=-2.4,
        gain=1.12,
    )
    # the lamps behind the lens: they light the backs of the people in front of it
    for x, y, w, e in ((-4.5, -33.0, 5.0, 150.0), (3.5, -32.0, 6.0, 190.0), (-1.0, -37.5, 12.0, 260.0)):
        item = area((x, y, 2.35), (x * 0.3, -18, 1.0), w, e, color=crowd_people.WARM, shape="RECTANGLE")
        area_lamp(item).size_y = 0.55
        out.append(item)

    def mid(q: Bools, z: float) -> F64:
        return a.at[q] + a.dir[q] * way(1655) + np.stack([-np.sin(a.yaw[q]) * 0, 0 * a.yaw[q], z * a.size[q]], 1)

    # where the lamps are
    hand = (
        np.stack(
            [
                np.cos(a.yaw) * -0.38 + np.sin(a.yaw) * 0.30,
                np.sin(a.yaw) * -0.38 - np.cos(a.yaw) * 0.30,
                0 * a.yaw,
            ],
            1,
        )
        * a.size[:, None]
    )
    q = lv < 2
    out.append(
        crowd_people.motes(
            name="MOTES",
            lamps=mid(q, 2.1) + hand[q] * a.sc[q][:, :1] / a.size[q][:, None],
            n=2600,
            seed=5,
            f0=F0S,
            f1=CUTF,
        )
    )
    say("LEVELS", [int((lv == k).sum()) for k in range(4)])
    for o in out + g:
        show(o, F0S, CUTF - 1)
    return out

def show(o: bpy.types.Object, a: int, b: int) -> None:
    """visible on the frames a..b only"""
    for f, v in ((a - 3, a > F0S), (a, False), (b + 1, b < F1S)):
        o.hide_render = bool(v)
        _ = o.keyframe_insert("hide_render", frame=f)

# ---------------------------------------------------------------- the second picture
# a bearer as small as seen from the sky, 45 drawings of a walk
class Stuff(IntEnum):
    """What a face of a bearer is made of, in the order of mats()."""

    CLOAK = 0
    HOOD = 1
    LANCE = 2
    HAND = 3
    LINING = 4
    HEM = 5

OPENING: Final[int] = -1  # faces that are left out: the hole of the cowl
KINDS: Final[int] = 5

class Bearer(NamedTuple):
    points: F64
    faces: list[tuple[int, ...]]
    stuff: list[int]

def bearer(ph: float, kind: int = 0) -> Bearer:
    """ph 0..1 over two steps, faces -y. People, not pieces: a coat with uneven folds over walking legs, a cape that
    slopes from the head over real shoulders, the right arm holds a small upright
    stroke of light like a lantern. 0 middle-sized, cowl up | 1 tall, long cape | 2 small woman, bare head with a knot
    of hair, scarf | 3 old, bent forward, cowl up | 4 bare head, short coat, scarf.
    The staff stands on x = y = 0: whoever carries it turns round it"""
    n = 12
    bs = (1.0, 1.07, 0.93, 0.95, 1.02)[kind]
    bare = kind in (2, 4)
    lean = (0.02, 0.03, 0.015, 0.17, 0.02)[kind]
    zc = (1.02, 0.80, 1.12, 0.95, 1.14)[kind]
    z0 = (0.20, 0.17, 0.15, 0.20, 0.44)[kind]
    vs: list[Point] = []
    fs: list[tuple[int, ...]] = []
    ms: list[int] = []
    r_ = np.random.default_rng(50 + kind)
    fo = r_.uniform(0, 6.28, 7)
    s1 = math.sin(2 * math.pi * ph)
    c2 = math.cos(4 * math.pi * ph)
    bob = 0.026 * abs(math.cos(2 * math.pi * ph)) - 0.012
    sh = 0.016 * s1
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    fr = np.clip(-sa, 0, 1)
    bk = np.clip(sa, 0, 1)

    def pleat(k: int, q: float, sharp: float = 0.75) -> F64:
        return 1 - 2 * np.abs(np.cos(k * a / 2 + q)) ** sharp

    def bend(ps: F64) -> F64:
        p = ps.copy()
        t = np.clip((p[..., 2] - 0.85) / 0.9, 0, 1.2)
        p[..., 1] -= lean * t * t * 1.3
        p[..., 2] -= lean * t * 0.42
        return p  # who carries years bows a little

    def skin(rings: list[F64], mat: Stuff, m_: int | None = None, cap: bool = False) -> None:
        m_ = m_ or len(rings[0])
        base = len(vs)
        points: F64 = np.concatenate([bend(q) for q in rings])
        vs.extend(map(xyz, points))
        q = len(rings)
        fs.extend(
            [
                (
                    base + j * m_ + i,
                    base + j * m_ + (i + 1) % m_,
                    base + (j + 1) * m_ + (i + 1) % m_,
                    base + (j + 1) * m_ + i,
                )
                for j in range(q - 1)
                for i in range(m_)
            ]
        )
        ms.extend([mat] * ((q - 1) * m_))
        if cap:
            fs.append(tuple(range(base + (q - 1) * m_, base + q * m_)))
            ms.append(mat)

    def ball(o: Point, r: Point, mat: Stuff, w: int = 10, h: int = 7) -> None:
        skin(
            rings=[
                np.stack(
                    [
                        o[0] + r[0] * math.sin(t) * np.cos(b),
                        o[1] + r[1] * math.sin(t) * np.sin(b),
                        np.full(w, o[2] + r[2] * math.cos(t)),
                    ],
                    1,
                )
                for t in np.linspace(0.10, math.pi - 0.10, h)
                for b in [2 * np.pi * np.arange(w) / w]
            ],
            mat=mat,
            m_=w,
        )

    def tube(line: Sequence[Row], rad: list[float], mat: Stuff, w: int = 5) -> None:
        way_: F64 = np.array(line, float)
        ts: F64 = np.gradient(way_, axis=0)
        r_all: list[F64] = []
        for k, rr in enumerate(rad):
            to: F64 = ts[k]
            t = to / np.linalg.norm(to)
            s_ = np.cross(t, (0, 0.2, 1.0) if abs(t[2]) < 0.95 else (1.0, 0, 0))
            s_ /= np.linalg.norm(s_) + 1e-9
            u_ = np.cross(s_, t)
            b = 2 * np.pi * np.arange(w) / w
            r_all.append(way_[k] + np.outer(np.cos(b), s_) * rr + np.outer(np.sin(b), u_) * rr * 0.88)
        skin(r_all, mat, w, True)

    # legs: planted foot goes back with the ground, the other swings through
    for sx, p_ in ((-1, ph % 1), (1, (ph + 0.5) % 1)):
        if p_ < 0.6:
            y, z = -0.36 + 0.72 * p_ / 0.6, 0.0
        else:
            q = (p_ - 0.6) / 0.4
            y, z = 0.36 - 0.72 * q * q * (3 - 2 * q), 0.11 * math.sin(math.pi * q)
        x = sx * 0.095 * bs
        tube(
            line=[(x, y * 0.35, 0.62 * bs), (x, y * 0.80 + 0.02, 0.34 * bs), (x, y + 0.035, 0.10 + z)],
            rad=[0.075, 0.062, 0.050],
            mat=Stuff.CLOAK if kind != 4 else Stuff.LINING,
        )
        tube(
            line=[(x, y + 0.075, 0.055 + z), (x, y, 0.052 + z), (x, y - 0.10, 0.040 + z), (x, y - 0.155, 0.030 + z)],
            rad=[0.046, 0.054, 0.047, 0.026],
            mat=Stuff.LINING,
        )
    # coat
    rs: list[F64] = []
    pw = (1.0, 0.98, 1.16, 1.04, 0.90)[kind]
    for u in np.linspace(0, 1, 5):
        z = z0 + (1.40 - z0) * u
        f = 1 + np.interp(u, [0, 0.5, 1], [0.17, 0.10, 0.03]) * (
            0.50 * pleat(7, fo[0] + 0.5 * u)
            + 0.38 * pleat(4, fo[1] + 0.8 * s1 * (1 - u))
            + 0.26 * pleat(11, fo[2] - 0.7 * u)
        )
        k = (1 - u) ** 1.3
        rx = np.interp(u, [0, 0.35, 0.72, 1], [0.345, 0.30, 0.245, 0.175]) * pw
        ry = np.interp(u, [0, 0.35, 0.72, 1], [0.315, 0.265, 0.205, 0.135]) * pw
        x = ca * rx * f
        y = sa * ry * f * (1 + 0.20 * k * abs(s1))
        y = y - k * fr**2 * 0.10 * np.clip(s1 * np.sign(ca + 1e-6), 0, 1) + k * 0.09 * bk * (1 + 0.5 * c2)
        rs.append(
            np.stack(
                [
                    x * bs + sh * u,
                    y * bs,
                    np.full(n, z * bs + bob * (0.4 + 0.6 * u)) + 0.022 * np.sin(a + fo[3]) * (1 - u),
                ],
                1,
            )
        )
    skin(rs, Stuff.CLOAK)
    # cape: (height, half width, half depth, shift back, depth of the folds); with the cowl up it runs in one slope
    # from the crown over the shoulders
    top = [
        (1.455, 0.148, 0.140, 0.012, 0.05),
        (1.420, 0.186, 0.150, 0.012, 0.05),
        (1.375, 0.222, 0.162, 0.008, 0.05),
        (1.310, 0.250, 0.178, 0.004, 0.06),
    ]
    low = [
        (zc + (1.31 - zc) * q, 0.250 + 0.075 * (1 - q), 0.178 + 0.075 * (1 - q), 0.0, 0.06 + 0.12 * (1 - q))
        for q in (0.5, 0)
    ] + [(zc - 0.008, 0.312, 0.242, 0.0, 0.18)]
    cowl = [
        (1.829, 0.034, 0.040, 0.044, 0),
        (1.784, 0.084, 0.098, 0.024, 0),
        (1.690, 0.124, 0.138, 0.008, 0.02),
        (1.570, 0.143, 0.148, 0.008, 0.04),
    ]
    roll = [
        (1.500, 0.090, 0.085, 0.010, 0.03),
        (1.525, 0.120, 0.112, 0.034, 0.05),
        (1.520, 0.152, 0.140, 0.052, 0.07),
        (1.488, 0.166, 0.152, 0.046, 0.07),
    ]
    cs = (roll if bare else cowl) + top[1::2] + low
    rs = []
    sw = 0.020 * math.sin(2 * math.pi * ph - 1.0)
    for z, rx, ry, ob, fd in cs:
        w = np.clip((1.36 - z) / 0.40, 0, 1)
        f = 1 + fd * (0.50 * pleat(5, fo[4] + 0.7 * w) + 0.42 * pleat(9, fo[5] + 1.3 * z) + 0.22 * pleat(3, fo[6]))
        arm = np.exp(-(((np.cos(a - 2.95) - 1) / 0.18) ** 2)) * np.exp(-(((z - 1.14) / 0.14) ** 2)) * 0.085
        x = ca * (rx + arm) * f + 0.012 * np.cos(2 * a + fo[3]) * (rx > 0.1)
        y = sa * ry * f + ob + (np.exp(-(((z - 1.50) / 0.05) ** 2)) * 0.020 * fr if not bare else 0)
        dip = -0.050 * w * np.abs(ca) ** 3 + 0.030 * w * np.sin(a * 2 + fo[5]) + 0.024 * w * np.sin(a + fo[6])
        rs.append(np.stack([x * bs + sh + sw * w, (y + 0.012 * w) * bs, (z + dip) * bs + bob], 1))
    b0 = len(fs)
    skin(rs, Stuff.HOOD)
    for q in range(len(cs) - 1):
        for i in range(n):
            if not bare and sa[i] < -0.66 and 1.50 < 0.5 * (cs[q][0] + cs[q + 1][0]) < 1.755 and cs[q][1] > 0.08:
                ms[b0 + q * n + i] = OPENING
            if kind < 2 and q >= len(cs) - 2:
                ms[b0 + q * n + i] = Stuff.HEM
    hb = 1.655 * bs + bob
    fy = -0.012 if bare else -0.040
    ball((sh, fy, hb), (0.072 * bs, 0.088 * bs, 0.110 * bs), Stuff.HAND, 6, 5)
    if bare:  # hair, neck, a scarf with loose ends
        tube([(sh, 0.012, 1.47 * bs + bob), (sh, 0.004, 1.57 * bs + bob)], [0.050, 0.047], Stuff.HAND)
        w = 7
        skin(
            rings=[
                np.stack(
                    [
                        sh + bs * 0.083 * math.sin(t) * np.cos(b),
                        (0.004 + 0.101 * math.sin(t) * np.sin(b)) * bs,
                        np.maximum(
                            hb + bs * 0.122 * math.cos(t),
                            hb + bs * (0.045 - 0.17 * np.clip(np.sin(b) * 1.6 + 0.25, 0, 1)),
                        ),
                    ],
                    1,
                )
                for t in np.linspace(0.08, 2.35, 4)
                for b in [2 * np.pi * np.arange(w) / w]
            ],
            mat=Stuff.LINING,
            m_=w,
        )
        if kind == 2:
            ball((sh, 0.105 * bs, hb + 0.045 * bs), (0.046, 0.042, 0.044), Stuff.LINING, 9, 6)
        t = np.linspace(0, 2 * math.pi, 6)
        tube(
            line=[
                (
                    sh + 0.118 * bs * math.cos(q),
                    (0.012 + 0.108 * math.sin(q)) * bs,
                    (1.500 + 0.012 * math.sin(2 * q)) * bs + bob,
                )
                for q in t
            ],
            rad=[0.036] * len(t),
            mat=Stuff.HEM,
            w=4,
        )
        tube(
            line=[
                (sh + 0.07, 0.115 * bs, 1.50 * bs + bob),
                (sh + 0.10, 0.175 * bs, 1.40 * bs + bob),
                (sh + 0.115 + 0.02 * s1, 0.205 * bs, 1.24 * bs + bob),
                (sh + 0.12 + 0.05 * s1, 0.235 * bs, 1.08 * bs + bob),
            ],
            rad=[0.030, 0.042, 0.046, 0.030],
            mat=Stuff.HEM,
            w=4,
        )
    # the right arm: elbow low, hand round the staff at shoulder height
    hx, hy, hz_ = -0.415, -0.150, 1.30 * bs + bob
    sho = np.array([-0.200 * bs + sh, 0.0, 1.335 * bs + bob])
    han = np.array([hx + 0.012, hy + 0.055, hz_ - 0.02])
    elb = np.array([-0.375 * bs, 0.045, 1.075 * bs + bob])
    tube(
        line=[
            sho,
            (sho + elb) / 2 + np.array([-0.035, 0.01, 0.0]),
            elb,
            (elb + han) / 2 + np.array([0, 0.012, -0.012]),
            elb + (han - elb) * 0.86,
        ],
        rad=[0.068, 0.072, 0.064, 0.070, 0.084],
        mat=Stuff.CLOAK,
    )
    ball((hx, hy, hz_), (0.040, 0.046, 0.050), Stuff.HAND, 6, 4)
    # a plain staff with a small upright stroke of light on its top
    lift = 0.022 * abs(math.sin(2 * math.pi * ph))
    e_ = (bs - 1) * 1.6
    z1 = 2.46 + lift + e_
    bq = bend(np.array([[hx, hy, hz_]]))[0]
    for za, zb, ee, mm in (
        (0.02 + lift, 2.11 + lift + e_, 0.0150, Stuff.HAND),
        (2.11 + lift + e_, 2.13 + lift + e_, 0.022, Stuff.HAND),
        (2.13 + lift + e_, z1, 0.0155, Stuff.LANCE),
    ):
        base = len(vs)
        vs += [(bq[0] + x * ee, bq[1] + y * ee, z) for z in (za, zb) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        fs += [
            (base, base + 1, base + 5, base + 4),
            (base + 1, base + 2, base + 6, base + 5),
            (base + 2, base + 3, base + 7, base + 6),
            (base + 3, base, base + 4, base + 7),
            (base + 4, base + 5, base + 6, base + 7),
        ]
        ms += [mm] * 5
    k_ = [q for q, m in enumerate(ms) if m >= 0]
    return Bearer(np.array(vs) - np.array([bq[0], bq[1], 0]), [fs[q] for q in k_], [ms[q] for q in k_])

def poses(ms: Sequence[bpy.types.Material]) -> bpy.types.Collection:
    """45 drawings x 5 simple figures, for the view from high above"""
    c = bpy.data.collections.new("BEARERS")
    for b in range(KINDS):
        for k in range(CYC):
            nm = f"B{b:02d}_{k:02d}"
            vs, f, m_all = bearer((k / 22.5) % 1.0, b)
            me = bpy.data.meshes.new(nm)
            me.from_pydata([xyz(v) for v in vs], [], f)
            for m in ms:
                me.materials.append(m)
            fill(me.polygons, "material_index", np.array(m_all, np.int32))
            fill(me.polygons, "use_smooth", np.array([q != Stuff.LANCE for q in m_all]))
            me.update()
            c.objects.link(bpy.data.objects.new(nm, me))
    return c

def series(
    nt: bpy.types.ShaderNodeTree, path: str, uv: bpy.types.NodeSocket, interp: str = "Cubic"
) -> bpy.types.NodeSocket:
    """a sequence of pictures of light, one per frame, read at uv"""
    t = add_node(nt, "ShaderNodeTexImage")
    im = bpy.data.images.load(path % (CUTF - 2))
    im.source = "SEQUENCE"
    _ = setup(im.colorspace_settings, name="Non-Color")
    _ = setup(t, image=im, extension="CLIP", interpolation=interp)
    iu = exact(t, bpy.types.ShaderNodeTexImage).image_user
    iu.frame_start = CUTF - 2
    iu.frame_offset = CUTF - 3
    iu.frame_duration = 1736 - CUTF + 3
    iu.use_auto_refresh = True
    connect(nt, uv, t.inputs[0])
    return t.outputs[0]

def inst(nt: bpy.types.ShaderNodeTree, name: str, out: str = "Fac") -> bpy.types.NodeSocket:
    n = setup(nt.nodes.new("ShaderNodeAttribute"), attribute_type="INSTANCER", attribute_name=name)
    return n.outputs[out]

def lamp_colour(a: G, on: bpy.types.NodeSocket, hue: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
    """amber; a few burn low and red, a few nearly white; what burns at full strength in the heart of the stroke turns
    white-gold; what is left when they go out is a red ember"""
    c = a.mix(a.ss(hue, -1.0, 0.0, kind="LINEAR"), (1.0, 0.34, 0.075), (1.0, 0.57, 0.20))
    c = a.mix(a.ss(hue, 0.0, 1.0, kind="LINEAR"), c, (1.0, 0.85, 0.57))
    c = a.mix(a.ss(on, 1.05, 2.3), c, (1.0, 0.86, 0.60))
    return a.mix(a.ss(on, 0.05, 0.45), (1.0, 0.30, 0.075), c)

def mats(d: str) -> list[bpy.types.Material]:
    """seen from the sky: dark cloaks. The lamp each one carries lights the near side, the lamps all round light hoods
    and shoulders from above; everything carries its own light, so no ray has to be thrown: nothing is left to chance
    and nothing flickers"""
    out: list[bpy.types.Material] = []
    for name, col in (
        ("cloak", (0.024, 0.022, 0.027)),
        ("hood", (0.024, 0.022, 0.027)),
        ("lance", None),
        ("hand", (0.36, 0.23, 0.155)),
        ("lining", (0.010, 0.009, 0.011)),
        ("hem", (0.300, 0.078, 0.020)),
    ):
        m, nt, o = new_mat("b_" + name)
        a = G(nt)
        on = inst(nt, "on")
        if col is None:
            e = add_node(nt, "ShaderNodeEmission")
            z = a.xyz(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"])[2]
            connect(nt, lamp_colour(a, on, inst(nt, "hue")), e.inputs[0])
            connect(
                nt=nt,
                a=a.m("ADD", 0.02, a.m("MULTIPLY", a.m("MULTIPLY", on, a.ss(z, 2.1, 2.5, 0.90, 1.15)), 4.2)),
                b=e.inputs[1],
            )
            sh = e.outputs[0]
        else:
            tn = inst(nt, "tone")
            c = a.mix(tn, col, tuple(min(1, q * 2.3) for q in col))
            t9 = a.m("FRACT", a.m("MULTIPLY", tn, 7.13))

            def pick(a_: Point, b_: Point, c_: Point, d_: Point) -> bpy.types.NodeSocket:
                return a.mix(
                    f=a.ss(t9, 0.74, 0.76), a=a.mix(a.ss(t9, 0.49, 0.51), a.mix(a.ss(t9, 0.24, 0.26), a_, b_), c_), b=d_
                )

            if name in ("cloak", "hood"):
                c = a.mix(
                    f=1.0,
                    a=pick((0.030, 0.027, 0.032), (0.075, 0.043, 0.026), (0.034, 0.046, 0.066), (0.098, 0.078, 0.054)),
                    b=a.mix(tn, (0.75, 0.75, 0.75), (1.35, 1.35, 1.35)),
                    mode="MULTIPLY",
                )
            if name == "hem":
                c = pick((0.300, 0.078, 0.020), (0.40, 0.33, 0.24), (0.085, 0.120, 0.165), (0.260, 0.150, 0.050))
            if name == "lining":
                c = pick((0.012, 0.010, 0.011), (0.030, 0.016, 0.010), (0.016, 0.013, 0.013), (0.090, 0.082, 0.076))
            tc = nt.nodes.new("ShaderNodeTexCoord").outputs
            xo, _y, z = a.xyz(tc["Object"])[:3]
            b = add_node(nt, "ShaderNodeEmission")
            near = a.m("MULTIPLY", a.ss(xo, 0.535, 0.015), a.ss(z, 0.05, 1.30, 0.25, 1.0))
            nn = a.xyz(tc["Normal"])
            fa = a.ss(a.m("SUBTRACT", a.m("MULTIPLY", nn[0], -0.85), a.m("MULTIPLY", nn[1], 0.45)), -0.15, 0.9)
            own = a.m("MULTIPLY", a.m("MULTIPLY", near, fa), a.m("MULTIPLY", on, 1.6)) if name != "lining" else 0.0
            p = a.geo()
            x = a.xyz(p["Position"])
            up = a.xyz(p["Normal"])[2]
            crowd_ = a.xyz(
                series(
                    nt=nt,
                    path=d + "/h%04d.exr",
                    uv=a.comb(
                        x=a.m("ADD", a.m("DIVIDE", x[0], lights_flow.GW), 0.5),
                        y=a.m("ADD", a.m("DIVIDE", x[1], lights_flow.GH), 0.5),
                        z=0,
                    ),
                    interp="Linear",
                )
            )[0]
            crowd_ = a.m("MULTIPLY", crowd_, a.m("MULTIPLY", 0.95, a.ss(up, -0.35, 0.95, 0.10, 1.0)))
            connect(nt, a.mix(1.0, c, (1.0, 0.58, 0.24), "MULTIPLY"), b.inputs[0])
            connect(nt, a.m("ADD", own, crowd_), b.inputs[1])
            ni = add_node(nt, "ShaderNodeEmission")
            connect(nt, a.mix(1.0, c, (0.90, 0.93, 1.08), "MULTIPLY"), ni.inputs[0])
            connect(nt, dusk(nt), ni.inputs[1])
            ad = add_node(nt, "ShaderNodeAddShader")
            connect(nt, b.outputs[0], ad.inputs[0])
            connect(nt, ni.outputs[0], ad.inputs[1])
            sh = ad.outputs[0]
        connect(nt, sh, o.inputs["Surface"])
        material_cycles(m).emission_sampling = "NONE"
        out.append(m)
    return out

def swarm(
    name: str,
    col: bpy.types.Collection | bpy.types.Object,
    cache: tuple[str, int],
    arr: Sequence[tuple[str, Literal["FLOAT", "INT", "FLOAT_VECTOR"], Floats | Ints]],
    n: int,
    lamp: bool = False,
) -> bpy.types.Object:
    """10240 points; where each one is, how bright its lamp burns, where the bearer looks and which drawing it is come
    from one point cache: point i = (x, y, light), point n+i = (cos, sin of the turn, number of the drawing).
    lamp: the lights, else the people"""
    me = bpy.data.meshes.new(name)
    me.vertices.add(2 * n)
    for nm, t, v in arr:
        both: Floats | Ints = np.r_[v, np.zeros_like(v)]
        crowd_people.tell(me, nm, both, t)
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    crowd_people.play(o, *cache)
    g = bl.geometry_group(name)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    nd = g.nodes.new
    lk = g.links.new
    gi = nd("NodeGroupInput")
    go = nd("NodeGroupOutput")

    def put(x: float | bpy.types.NodeSocket, s: bpy.types.NodeSocket) -> None:
        if isinstance(x, bpy.types.NodeSocket):
            _ = lk(x, s)
        else:
            bl.put(s, x)

    def attr(nm: str, t: str = "FLOAT") -> bpy.types.NodeSocket:
        q = setup(nd("GeometryNodeInputNamedAttribute"), data_type=t)
        bl.put(q.inputs["Name"], nm)
        return q.outputs["Attribute"]

    def m(op: str, *v: float | bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        q = setup(nd("ShaderNodeMath"), operation=op)
        for i, x in enumerate(v):
            put(x, q.inputs[i])
        return q.outputs[0]

    def split(v: bpy.types.NodeSocket) -> bpy.types.NodeOutputs:
        q = nd("ShaderNodeSeparateXYZ")
        _ = lk(v, q.inputs[0])
        return q.outputs

    def comb(*v: float | bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        q = nd("ShaderNodeCombineXYZ")
        for i, x in enumerate(v):
            put(x, q.inputs[i])
        return q.outputs[0]

    def store(geo: bpy.types.NodeSocket, nm: str, v: bpy.types.NodeSocket, t: str) -> bpy.types.NodeSocket:
        q = setup(nd("GeometryNodeStoreNamedAttribute"), data_type=t, domain="POINT")
        bl.put(q.inputs["Name"], nm)
        _ = lk(geo, q.inputs["Geometry"])
        _ = lk(v, q.inputs["Value"])
        return q.outputs[0]

    ps = nd("GeometryNodeInputPosition").outputs[0]
    i_all = nd("GeometryNodeInputIndex").outputs[0]
    sm = setup(nd("GeometryNodeSampleIndex"), data_type="FLOAT_VECTOR", domain="POINT")
    _ = lk(gi.outputs[0], sm.inputs["Geometry"])
    _ = lk(ps, sm.inputs["Value"])
    _ = lk(m("ADD", i_all, float(n)), sm.inputs["Index"])
    q = store(store(gi.outputs[0], "more", sm.outputs[0], "FLOAT_VECTOR"), "on", split(ps)[2], "FLOAT")
    de = setup(nd("GeometryNodeDeleteGeometry"), domain="POINT")
    _ = lk(q, de.inputs["Geometry"])
    _ = lk(m("GREATER_THAN", i_all, n - 0.5), de.inputs["Selection"])
    sp = nd("GeometryNodeSetPosition")
    _ = lk(de.outputs[0], sp.inputs["Geometry"])
    p = split(ps)
    _ = lk(comb(p[0], p[1], 0.0 if not lamp else attr("high")), sp.inputs["Position"])
    ip = nd("GeometryNodeInstanceOnPoints")
    _ = lk(sp.outputs[0], ip.inputs["Points"])
    if not lamp:
        ci = nd("GeometryNodeCollectionInfo")
        bl.put(ci.inputs["Collection"], col)
        bl.put(ci.inputs["Separate Children"], True)
        bl.put(ci.inputs["Reset Children"], True)
        w = split(attr("more", "FLOAT_VECTOR"))
        _ = lk(ci.outputs[0], ip.inputs["Instance"])
        bl.put(ip.inputs["Pick Instance"], True)
        _ = lk(
            m("ADD", m("MULTIPLY", attr("kind", "INT"), float(CYC)), m("MODULO", m("ROUND", w[2]), float(CYC))),
            ip.inputs["Instance Index"],
        )
        e2r = nd("FunctionNodeEulerToRotation")
        _ = lk(comb(0.0, 0.0, m("ARCTAN2", w[1], w[0])), e2r.inputs[0])
        _ = lk(e2r.outputs[0], ip.inputs["Rotation"])
        _ = lk(attr("sc", "FLOAT_VECTOR"), ip.inputs["Scale"])
    else:
        oi = nd("GeometryNodeObjectInfo")
        bl.put(oi.inputs["Object"], col)
        bl.put(oi.inputs["As Instance"], True)
        _ = lk(oi.outputs["Geometry"], ip.inputs["Instance"])
        _ = lk(comb(*[attr("fat")] * 3), ip.inputs["Scale"])
    _ = lk(ip.outputs[0], go.inputs[0])
    _ = bl.nodes_modifier(o, g, "walk")
    for f, v in ((CUTF - 3, True), (CUTF, False), (F1S + 1, False)):
        o.hide_render = bool(v)
        _ = o.keyframe_insert("hide_render", frame=f)
    return o

def flow_dir() -> str:
    """the computed streams (made by the project's own Python, cached by the hash of lights_flow.py)"""
    d = lights_flow.folder()
    # one place on the card for both: this process takes it and lends it to the helper
    if not os.path.exists(d + "/ok"):
        gpuslot.take()
        _ = subprocess.run(
            [R + "/.venv/Scripts/python.exe", "-m", "blender.shots.lights_flow", "--build"],
            check=True,
            env={**os.environ, "GPU_FREE": "1"},
        )
    return d

def gather() -> tuple[str, bpy.types.Object, bpy.types.Object]:
    """the second picture: the same number of people, everything from lights_flow. People and lamps are two swarms on
    the same points"""
    d = flow_dir()
    z = np.load(d + "/flow.npz")
    x: F32 = z["X"]
    f0 = int(z["f0"])
    n = x.shape[1] // 2
    assert n == COUNT
    path = empire_life.points_file("s19_gather", x, f0, 1.0)
    size = z["size"]
    tall = np.array((1.0, 1.07, 0.93, 0.95, 1.02))[z["kind"]]
    r = np.random.default_rng(78)

    a_all: list[tuple[str, Literal["FLOAT", "INT", "FLOAT_VECTOR"], Floats | Ints]] = [
        ("kind", "INT", z["kind"]),
        ("tone", "FLOAT", z["tone"]),
        ("hue", "FLOAT", z["hue"]),
        ("sc", "FLOAT_VECTOR", np.stack([size * z["flip"], size, size], 1)),
        ("high", "FLOAT", (2.46 + (tall - 1) * 1.6) * size),
        ("fat", "FLOAT", LAMP * np.clip(r.normal(1, 0.09, n), 0.8, 1.25)),
    ]
    m, nt, o = new_mat("b_flame")
    a = G(nt)
    e = add_node(nt, "ShaderNodeEmission")
    on = inst(nt, "on")
    connect(nt, lamp_colour(a, on, inst(nt, "hue")), e.inputs[0])
    connect(nt, a.m("MULTIPLY", on, 4.2), e.inputs[1])
    connect(nt, e.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    _ = bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0)
    ball = picked()
    ball.name = "FLAME"
    _ = mesh(ball).materials.append(m)
    for c in list(ball.users_collection):
        c.objects.unlink(ball)
    return (
        d,
        swarm("GATHER", poses(mats(d)), (path, f0), a_all, n),
        swarm("LIGHTS", ball, (path, f0), a_all, n, lamp=True),
    )

LAMP: Final[float] = 0.172  # radius of a lamp, metres: a drop of light, 1.3 pixels wide on the downbeat

def night(d: str) -> bpy.types.Object:
    """seen from high above: the same flat, sheets of black water between bars of sand, lit only by the lights that
    move over it. Two pictures of light per frame: a soft one for the whole land, and a fine one for the ground of the
    stroke,
    where people stand in the light of their neighbours. Sand takes the light and turns amber; the water keeps a cold
    sheen of the last sky for as long as the lens looks at it from the side"""
    h = 2500
    me = bpy.data.meshes.new("LAND")
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("LAND", me)
    scene().collection.objects.link(o)
    m, nt, out = new_mat("land")
    material_cycles(m).emission_sampling = "NONE"
    me.materials.append(m)
    a = G(nt)
    wx, wy, _ = a.xyz(a.geo()["Position"])
    x, y = [a.m("DIVIDE", q, lights_flow.K) for q in (wx, wy)]
    big = a.noise(a.comb(a.m("MULTIPLY", x, 0.60), y, 11.0), 0.030, 6, 0.60)
    fine = a.noise(a.comb(x, y, 3.0), 0.16, 6, 0.65)
    fib = a.noise(a.comb(a.m("MULTIPLY", x, 0.35), y, 7.0), 2.6, 4, 0.7)
    w = a.ss(a.m("ADD", big, a.m("MULTIPLY", a.m("SUBTRACT", fine, 0.5), 0.26)), 0.430, 0.560)
    land = a.mix(a.ss(fine, 0.30, 0.72), (0.026, 0.025, 0.026), (0.074, 0.069, 0.064))
    land = a.mix(a.m("MULTIPLY", fib, 0.30), land, (0.090, 0.084, 0.076))
    land = a.mix(w, land, (0.007, 0.009, 0.015))
    ge = nt.nodes.new("ShaderNodeNewGeometry").outputs
    side = a.m(
        "POWER", a.m("SUBTRACT", 1.0, a.m("ABSOLUTE", a.v("DOT_PRODUCT", ge["Normal"], ge["Incoming"], out=1))), 2.0
    )
    sheen = add_node(nt, "ShaderNodeEmission")
    connect(nt, a.mix(a.ss(fine, 0.35, 0.65), (0.040, 0.050, 0.078), (0.070, 0.074, 0.096)), sheen.inputs[0])
    connect(nt, a.m("MULTIPLY", a.m("MULTIPLY", w, side), 0.85), sheen.inputs[1])

    # the whole land: R the glow round every light, G the light that reaches further
    def uv(w_: float, h_: float) -> bpy.types.NodeSocket:
        return a.comb(a.m("ADD", a.m("DIVIDE", wx, w_), 0.5), a.m("ADD", a.m("DIVIDE", wy, h_), 0.5), 0)

    ch = a.xyz(series(nt, d + "/%04d.exr", uv(lights_flow.MW, lights_flow.MH)))
    gl, wide = ch[0], ch[1]
    k = a.m("MULTIPLY", gl, a.m("ADD", 0.60, a.m("MULTIPLY", fine, 0.8)))
    u = nt.nodes.new("ShaderNodeValue")
    dr = driver(u.outputs[0], "default_value")
    dr.expression = f"min(1,max(0,(frame-{FULL - 10})/9))"
    u = u.outputs[0]
    dense = a.m("MULTIPLY", a.ss(gl, 0.10, 0.42), u)
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, a.mix(a.ss(k, 0.0, 1.1), (1.0, 0.36, 0.085), (1.0, 0.60, 0.24)), em.inputs[0])
    connect(
        nt=nt,
        a=a.m(
            "MULTIPLY",
            a.m("MULTIPLY", k, a.m("SUBTRACT", 0.74, a.m("MULTIPLY", w, 0.44))),
            a.m("SUBTRACT", 1.0, a.m("MULTIPLY", dense, 0.86)),
        ),
        b=em.inputs[1],
    )
    # the ground of the stroke: sand or a film of water, light with the shadows of the people in it
    g = series(nt, d + "/g%04d.exr", uv(lights_flow.GW, lights_flow.GH))
    edge = a.m(
        "MULTIPLY",
        a.ss(a.m("ABSOLUTE", wx), lights_flow.GW * 0.5, lights_flow.GW * 0.40),
        a.ss(a.m("ABSOLUTE", wy), lights_flow.GH * 0.5, lights_flow.GH * 0.47),
    )
    g = a.v("ADD", a.v("SCALE", g, edge), a.comb(wide, wide, wide))
    al = a.m(
        "MULTIPLY",
        a.mix(
            f=a.m(
                "MULTIPLY", a.ss(a.m("ADD", big, a.m("MULTIPLY", a.m("SUBTRACT", fine, 0.5), 0.30)), 0.42, 0.56), 0.50
            ),
            a=(0.34, 0.34, 0.34),
            b=(0.13, 0.13, 0.13),
        ),
        a.m("ADD", 0.56, a.m("MULTIPLY", fine, 0.88)),
    )
    e2 = add_node(nt, "ShaderNodeEmission")
    connect(
        nt=nt,
        a=a.mix(1.0, g, a.mix(a.ss(a.xyz(g)[1], 0.0, 0.55), (1.0, 0.385, 0.095), (1.0, 0.55, 0.195)), "MULTIPLY"),
        b=e2.inputs[0],
    )
    connect(nt, a.m("MULTIPLY", a.m("MULTIPLY", al, GROUND), u), e2.inputs[1])
    # the last of the dusk lies on the sand all the time; when the lamps are out the eye makes out a little more of
    # it, and the crowd stands there as a dark stroke
    ni = add_node(nt, "ShaderNodeEmission")
    connect(nt, a.mix(1.0, land, (0.90, 0.93, 1.08), "MULTIPLY"), ni.inputs[0])
    connect(nt, dusk(nt), ni.inputs[1])
    s = em.outputs[0]
    for q in (e2.outputs[0], ni.outputs[0], sheen.outputs[0]):
        ad = add_node(nt, "ShaderNodeAddShader")
        connect(nt, s, ad.inputs[0])
        connect(nt, q, ad.inputs[1])
        s = ad.outputs[0]
    connect(nt, s, out.inputs["Surface"])
    return o

GROUND: Final[float] = 1.9

def vapour(d: str) -> bpy.types.Object:
    """the damp air over the crowd, lit by ten thousand lamps (lights_flow.mist): it only gives light, it hides
    nobody"""
    x, y = lights_flow.MW / 2, lights_flow.MH / 2
    me = bpy.data.meshes.new("VAPOUR")
    me.from_pydata([(-x, -y, 3.6), (x, -y, 3.6), (x, y, 3.6), (-x, y, 3.6)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("VAPOUR", me)
    scene().collection.objects.link(o)
    m, nt, out = new_mat("vapour")
    material_cycles(m).emission_sampling = "NONE"
    me.materials.append(m)
    a = G(nt)
    wx, wy, _ = a.xyz(a.geo()["Position"])
    ch = a.xyz(
        series(
            nt=nt,
            path=d + "/m%04d.exr",
            uv=a.comb(
                a.m("ADD", a.m("DIVIDE", wx, lights_flow.MW), 0.5),
                a.m("ADD", a.m("DIVIDE", wy, lights_flow.MH), 0.5),
                0,
            ),
        )
    )
    c = None
    for q, s in zip(lights_flow.MIST, ch):
        red, green, blue = [t * q.strength for t in q.tint]
        v = a.v("SCALE", a.comb(red, green, blue), a.m("MAXIMUM", s, 0.0))
        c = v if c is None else a.v("ADD", c, v)
    em = add_node(nt, "ShaderNodeEmission")
    if c is not None:
        connect(nt, c, em.inputs[0])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    ad = add_node(nt, "ShaderNodeAddShader")
    connect(nt, tr.outputs[0], ad.inputs[0])
    connect(nt, em.outputs[0], ad.inputs[1])
    connect(nt, ad.outputs[0], out.inputs["Surface"])
    o.visible_shadow = False
    o.visible_diffuse = False
    o.visible_glossy = False
    return o

def dusk(nt: bpy.types.ShaderNodeTree) -> bpy.types.NodeSocket:
    """how much of the dusk reaches the lens: a little while the lamps burn, a third more when they are out and the
    eye opens"""
    v = nt.nodes.new("ShaderNodeValue")
    dr = driver(v.outputs[0], "default_value")
    opened = f"min(1,max(0,(frame-{OFF - 1})/5))*min(1,max(0,({ON + 2}-frame)/3))"
    dr.expression = f"{SKY}*(1.15-.0045*(frame-{CUTF}))*(1+{EYE}*{opened})"
    return v.outputs[0]

SKY: Final[float] = 0.070
EYE: Final[float] = 0.35  # with 1.1 the wet sand stands there like a piece of camouflage

def cams() -> list[bpy.types.Object]:
    sc = scene()

    def above(f: int) -> View:
        """from a slant over the villages up to the zenith (lights_flow.above); the stroke stands upright in the
        picture when it is complete"""
        d, t, az, y, le = lights_flow.above(f)
        eye = (math.sin(az) * math.sin(t) * d, -math.cos(az) * math.sin(t) * d, math.cos(t) * d)
        return View(eye, (0, y, 0), le, 0)

    out: list[bpy.types.Object] = []
    for n, a_, b_, fn in (("IN", F0S, CUTF - 1, cam_among), ("UP", CUTF, F1S, above)):
        c = camera((0, -5, 2), look=(0, 0, 1), lens=30, clip=20000)
        c.name = "CAM_" + n
        lens(c).clip_start = 0.05
        prev = None
        for f in range(a_ - 2, b_ + 3):
            loc, look, le, rl = fn(f)
            c.location = loc
            d = (Vector(look) - Vector(loc)).normalized()
            c.rotation_mode = "QUATERNION"
            if n == "IN":
                q = aim(c, look, math.radians(rl))
            else:  # north stays up in the picture, also straight above
                az = math.radians(-24 * (1 - np.clip((f - CUTF) / (FULL - 1 - CUTF), 0, 1)) ** 2.4)
                up = Vector((-math.sin(az), math.cos(az), 0))
                z = -d
                x = bl.cross(up, z).normalized()
                y = bl.cross(z, x)
                q = Matrix((x[:], y[:], z[:])).transposed().to_quaternion()
            if prev and prev.dot(q) < 0:
                q.negate()
            c.rotation_quaternion = q
            prev = q.copy()
            _ = c.keyframe_insert("location", frame=f)
            _ = c.keyframe_insert("rotation_quaternion", frame=f)
            lens(c).lens = le
            _ = lens(c).keyframe_insert("lens", frame=f)
        mk = sc.timeline_markers.new(n, frame=a_)
        mk.camera = c
        out.append(c)
    d = lens(out[0]).dof
    d.use_dof = True
    # the cloth near the lens has to show what it is made of: a small stop, still a breath of softness
    d.aperture_fstop = 7.1
    for f in range(F0S - 2, CUTF + 1):
        d.focus_distance = (Vector(cam_among(f).loc) - Vector((0, 0, 1.4))).length
        _ = d.keyframe_insert("focus_distance", frame=f)
    return out

def heroine(shot: Shot) -> bpy.types.Object:
    rig = shot.cast()
    # they have come: her folded hands open to them, the left one first
    a = anim.Actor(rig)
    a.place((0, 0), yaw=0)
    _ = a.idle(1560, 1800, "regal")
    _ = a.look(lambda t: Vector((0, -30, 1.55)), 1600, 1640)
    _ = a.look(lambda t: Vector((-14, -26, 2.2)), 1649, 1660, until=1682, out=14)
    _ = a.arm("L", a.wristed((0.44, 0.44, -0.60), (0.45, -0.55, -0.70), roll=-52, flex=-8), 1648, 1662, "sine")
    _ = a.arm("R", a.wristed((0.38, 0.40, -0.68), (0.45, -0.55, -0.70), roll=-46, flex=-6), 1650, 1665, "sine")
    _ = a.hand("LR", "open", 1649, 1660)
    _ = a.pose(1690, 1722, torso=(-4, 0, 0), face=(-9, 0, 0), up=0.004, e="io")
    _ = a.bake(1600, 1735)
    _ = dyn.bake(rig, 1640, 1735, wind=dyn.calm((0.5, 0.6, 0), k=1.4), preroll=40)
    _ = toon.set_key(
        direction=(0.25, 0.95, -0.42),
        key="#FFE3C0",
        shade="#A99AA0",
        rim=0.55,
        rim_col="#FFC98C",
        level=0.92,
        line=1.0,
        frame=CUTF - 1,
    )
    fl = lights_flow.Flow()
    # from above she stands in the light of the two dozen lamps round her, and in the dark when they go out
    mid = np.argsort(np.hypot(*fl.goal.T))[:24]
    for f in range(CUTF, F1S + 3):
        _ = toon.set_key(
            direction=(0.15, 0.30, -0.94),
            key="#FFC27A",
            shade="#8A6A58",
            rim=0.2,
            rim_col="#FFB060",
            level=0.05 + 1.7 * min(1.6, float(fl.light(f)[mid].mean())),
            line=0.0,
            frame=f,
        )
    _ = hold_cuts([CUTF - 1], [toon.key_light()])
    h = next(
        (o for o in bpy.data.objects if o.type == "MESH" and any(m and m.name == "face" for m in mesh(o).materials)),
        None,
    )
    if h:
        d = f"{R}/blender/shots/_cache/face_s19_{str(face.version())[:8]}"
        if not os.path.exists(d + "/face.json"):
            _ = face.bake_face(
                track={
                    "blink": face.blinks([1660]),
                    "gaze_x": [(1640, 0), (1652, 0), (1658, 0.5), (1680, 0.4), (1688, 0)],
                    "eye_glow": [(1640, 0.0), (1688, 0.35)],
                },
                f0=1640,
                f1=1735,
                outdir=d,
                px=1024,
            )
        _ = face.apply_face(h, d)
        _ = face.see_through()
    return rig

def count(first: Sequence[bpy.types.Object], people: bpy.types.Object, lights: bpy.types.Object) -> None:
    """count what the renderer will really see, in both pictures: every person carries one light"""
    dg = bpy.context.evaluated_depsgraph_get()
    n = [0, 0, 0]
    f_ = {o.name for o in first if o.name.startswith("CROWD")}
    for i in dg.object_instances:
        if i.is_instance and i.parent and (q := i.parent.original):
            n[0] += q.name in f_
            n[1] += q == people
            n[2] += q == lights
    n[0] += sum(o.name.startswith("NEAR") for o in first)
    assert all(q == COUNT for q in n[0 if first else 1 :]), n
    say("BEARERS", n)
    if first:
        os.makedirs(R + "/shots/S19", exist_ok=True)
        json.dump({"count": n[0]}, open(R + "/shots/S19/count.json", "w"))

def denoise(f: int) -> None:
    scene_cycles(scene()).use_denoising = f < CUTF

def build(shot: Shot) -> None:
    _ = heroine(shot)
    first = [] if ABOVE else among()
    d, people, lights = gather()
    show(night(d), CUTF, F1S)
    show(vapour(d), CUTF, F1S)
    _ = cams()
    scene().frame_set(shot.f0 if first else CUTF)
    count(first, people, lights)
    crowd_people.light_setup()
    # from above nothing is left to chance (lamps, people and ground carry their own light): no grain, so no denoiser
    # that would melt the lamps together
    opus_lib.PRE.append(denoise)

ABOVE: Final[bool] = "--above" in sys.argv  # try out the second picture alone: saves building the first one
if __name__ == "__main__":
    S.run(build)
