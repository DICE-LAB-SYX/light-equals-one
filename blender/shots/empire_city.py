from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
from itertools import pairwise
import math
import os
import pickle
import sys
import time
from typing import TYPE_CHECKING, Final, NamedTuple, final

from blender.shots.empire_kit import (
    BL,
    CI,
    CO,
    CORNICE,
    CU,
    DK,
    GL,
    GO,
    GR,
    MB,
    MR,
    PV,
    QY,
    SL,
    SQ,
    ST,
    TR,
    WD,
    At,
    Op,
    Outline,
    Place,
    Tpl,
    W,
    arch_pts,
    arch_slab,
    arch_wall,
    balustrade,
    band,
    banner,
    bar,
    barrel,
    basilica,
    belfry_tower,
    bell_mesh,
    boat,
    bollard,
    box,
    buttress,
    cafe,
    column,
    cornice,
    crate,
    crect,
    cypress,
    facade,
    gable_roof,
    house,
    lamp,
    lantern,
    lathe,
    mast,
    moulding,
    needle,
    ngon,
    offset,
    palazzo,
    person,
    pier,
    pigeons,
    pine,
    planter,
    pole,
    prism,
    rect,
    rose,
    rotunda,
    spire,
    stairs,
    stall,
    stroke,
    tree,
    turret_house,
    well,
    window,
)
from common.kinds import F32, F64, Bools, Floats, Ints, Point, Row
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from scipy.spatial import cKDTree

# a finished piece as it lies in the cache: the fields of Tpl in their order
type _Frozen = tuple[Floats, Ints, Ints, Ints, Bools, Floats, Floats, F32 | None]
# puts a model somewhere: name, places, turn
type Stand = Callable[[str, Outline, float], None]

NP: Final[int] = 24
PH: Final[float] = math.pi / NP
R1: Final[float] = 1000.0
R0: Final[float] = 262.0
RC: Final[float] = 212.0

class Shape(NamedTuple):
    """outline of a petal: radius of the tip, radius of the greatest width, swelling"""

    tip: float
    widest: float
    swell: float

# long and short petals take turns
SHAPES: Final[dict[str, Shape]] = {"L": Shape(1000.0, 742.0, 1.05), "S": Shape(822.0, 620.0, 1.02)}
# variant of district k, centred on (k+.5)*15 degrees from south, counter-clockwise seen from above; 0 = right of the
# grand canal, 23 = left of it
KIND: Final[list[int]] = [4, *[0, 2, 1, 5] * 5, 0, 2, 3]

def shape_of(v: int) -> str:
    return "L" if v in (0, 1, 3) else "S"

STEPS: Final[list[tuple[float, float]]] = [
    (0, 4.5),
    (20.5, 9.4),
    (37, 14.6),
    (53.5, 19.4),
]  # terraces: offset from the shore, height
# ---------------------------------------------------------------- outline of a petal
_cur: str = "L"
_tab: dict[str, tuple[F64, F64]] = {}
_trees: dict[str, cKDTree] = {}
_ins: dict[tuple[str, float], tuple[F64, F64]] = {}

def use(k: str) -> None:
    """choose the outline (L long, S short) for shore, inset, height and walk"""
    global _cur
    _cur = k

def _table(k: str) -> tuple[F64, F64]:
    if k in _tab:
        return _tab[k]
    r1, rm, sw = SHAPES[k]
    r = np.linspace(R0, r1, 1500)

    def gap_at(q: float | F64) -> F64 | np.float64:
        return np.interp(q, [R0, 420, 690, 820, 1000], [15, 23, 35, 33, 33])

    w = (r * math.sin(PH) - gap_at(r)) / math.cos(PH)
    wm = (rm * math.sin(PH) - gap_at(rm)) / math.cos(PH)
    t = np.clip((r - rm + 60) / (r1 - rm + 60), 0, 1)
    cap = wm * sw * (1 - t**1.9)
    q = 18.0
    h = np.clip(q - np.abs(w - cap), 0, None) / q
    w = np.maximum(np.minimum(w, cap) - h * h * q * 0.25, 0)
    d = r[1] - r[0]
    m = int(60 / d)
    x = np.arange(-m, m + 1) * d
    g = np.exp(-0.5 * (x / 17.0) ** 2)
    g /= g.sum()
    w = np.convolve(np.pad(w, m, "reflect", reflect_type="odd"), g, "valid")
    w[-1] = 0
    _tab[k] = (r, np.maximum(w, 0))
    return _tab[k]

def half_width(r: float | F64, k: str | None = None) -> F64:
    a, b = _table(k or _cur)
    return np.interp(np.asarray(r, float), a, b)

def land(xs: F64, ys: F64, margin: float = 2.0) -> Bools:
    """True where there is ground, plan coordinates relative to the city centre (for the shallow water, tests and
    maps)"""
    r = np.hypot(xs, ys)
    a = np.arctan2(xs, -ys) % (2 * math.pi)
    k = np.minimum(np.floor(a / (2 * PH)).astype(int), NP - 1)
    da = a - (k + 0.5) * 2 * PH
    s = r * np.sin(da)
    q = r * np.cos(da)
    out = r < RC + margin
    long_ = np.array([shape_of(v) == "L" for v in KIND])[k]
    for sh in "LS":
        out |= (long_ == (sh == "L")) & (np.abs(s) < half_width(q, sh)) & (q > R0) & (q < SHAPES[sh].tip)
    return out | ((xs > MOLE[0]) & (xs < MOLE[1]) & (-ys > MOLE[2]) & (-ys < MOLE[3]))

# the quay that carries the right foot of the first gate, in front of the short petal: x0, x1, r0, r1
MOLE: Final[tuple[float, float, float, float]] = (33.0, 45.0, 628.0, 707.0)

def shore(s: F64, r: F64) -> F64:
    """distance to the shore, positive on land"""
    if _cur not in _trees:
        from scipy.spatial import cKDTree

        a, b = _table(_cur)
        _trees[_cur] = cKDTree(np.r_[np.c_[b, a], np.c_[-b, a], np.c_[np.linspace(-b[0], b[0], 120), np.full(120, R0)]])
    r1 = SHAPES[_cur].tip
    away: F64 = _trees[_cur].query(np.stack([s.ravel(), r.ravel()], 1))[0]
    d = away.reshape(s.shape)
    ins = (np.abs(s) < half_width(np.clip(r, R0, r1))) & (r > R0) & (r < r1)
    return np.where(ins, d, -d)

def inset(o: float, n: int = 420) -> tuple[F64, F64]:
    """(r, w) of the outline moved inwards by o; empty arrays where nothing is left"""
    if (_cur, o) in _ins:
        return _ins[_cur, o]
    r1 = SHAPES[_cur].tip
    if o <= 0:
        r = np.linspace(R0, r1, n)
        return r, half_width(r)
    r = np.linspace(R0 + o, r1, n)
    u = np.linspace(0, 1, 260)
    ws = half_width(r)
    s = u[None] * ws[:, None]
    d = shore(s, np.repeat(r[:, None], 260, 1))
    ok = d >= o - 0.05
    w = np.where(ok.any(1), (s * ok).max(1), 0)
    m = w > 1.0
    if m.sum() < 12:
        _ins[_cur, o] = (np.zeros(0), np.zeros(0))
        return _ins[_cur, o]
    r, w = r[m], w[m]
    r2 = np.linspace(float(r[0]), float(r[-1]), n)
    w2 = np.interp(r2, r, w)
    k = np.ones(9) / 9
    w3 = np.convolve(np.pad(w2, 4, "edge"), k, "valid")
    _ins[_cur, o] = (r2, w3)
    return _ins[_cur, o]

def height(s: F64, r: F64) -> F64:
    """ground height of the terraces"""
    d = shore(s, r)
    z = np.zeros_like(d)
    for o, h in STEPS:
        z = np.where(d >= o, h, z)
    return z

def walk(o: float, side: int) -> tuple[F64, F64, F64]:
    """polyline at offset o along one side, from the base to the tip; returns points (s,r), arc length, outward
    normals"""
    r, w = inset(o)
    ps = np.stack([w * side, r], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
    ts = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    nn = np.stack([ts[:, 1], -ts[:, 0]], 1) * side
    nn *= np.sign((nn[:, 0] * side).mean())
    return ps, d, nn

def at_len(ps: F64, d: F64, nn: F64, x: float) -> tuple[F64, F64]:
    return np.array([np.interp(x, d, ps[:, 0]), np.interp(x, d, ps[:, 1])]), np.array(
        [np.interp(x, d, nn[:, 0]), np.interp(x, d, nn[:, 1])]
    )

def face(n: F64) -> float:
    """rotation that turns a front (-y) to look along the outward normal n given in (s,r)"""
    return math.atan2(-n[1], n[0]) + math.pi / 2

# ---------------------------------------------------------------- templates (stamped by the hundred)
_tp: dict[str, Tpl] = {}
# kinds that are instanced: number of models
INST: Final[dict[str, int]] = {
    "cyp": 6,
    "tre": 6,
    "pin": 3,
    "boa": 6,
    "stl": 7,
    "caf": 4,
    "pla": 4,
    "lam": 1,
    "wel": 1,
    "col": 2,
    "cra": 5,
    "pig": 4,
}
# plot widths in metres: they fix the plan of the city, with other numbers the houses along every row move
WIDTH: Final[dict[str, float]] = dict(
    zip(
        [f"{k}:{i}" for k, n in (("low", 12), ("mid", 12), ("tur", 4)) for i in range(n)],
        (
            10.814,
            10.828,
            10.97,
            8.932,
            8.676,
            10.825,
            8.586,
            9.866,
            10.293,
            11.642,
            11.575,
            9.948,
            11.29,
            10.747,
            11.47,
            8.866,
            8.532,
            11.043,
            8.727,
            9.641,
            10.691,
            11.983,
            11.866,
            10.034,
            13.538,
            13.427,
            13.608,
            12.691,
        ),
    )
)

def tp(name: str) -> Tpl:
    if name in _tp:
        return _tp[name]
    k, i = name.split(":")
    i = int(i)
    rg = np.random.default_rng(1000 + i * 17 + len(k) * 91)
    b = MB(i * 7 + len(name))
    if k == "low":
        t = house(
            seed=100 + i,
            w=rg.uniform(7.2, 11.2),
            d=10,
            h=rg.choice([8.2, 9.4, 10.8, 11.8]),
            style=["eaves", "gable", "eaves"][i % 3],
            ground=["arcade", "shop", "arcade", "door"][i % 4],
        )
    elif k == "mid":
        t = house(
            seed=200 + i,
            w=rg.uniform(7.0, 11.6),
            d=10,
            h=rg.choice([11.0, 12.6, 14.2, 15.6]),
            style=["gable", "eaves"][i % 2],
            ground=["door", "arcade", "shop"][i % 3],
        )
    elif k == "tur":
        t = turret_house(300 + i, rg.uniform(9.6, 11.4), 10, rg.choice([11.5, 13.5, 15]))
    elif k == "pal":
        t = palazzo(400 + i, [27, 31, 23.5, 27][i % 4], 19.0, [19, 21.5, 17.5, 24][i % 4])
    elif k == "bel":
        t = belfry_tower(500 + i, [8.6, 9.6, 7.8][i % 3], [56, 68, 48][i % 3], True, [25, 30, 21][i % 3])
    elif k == "ned":
        t = needle(600 + i, [8.4, 7.6, 9.2, 7.0][i % 4], [4.6, 4.4, 5.0, 4.2][i % 4], [150, 122, 176, 98][i % 4])
    elif k == "rot":
        t = rotunda(700 + i, [14, 11, 17][i % 3], [17, 14, 20][i % 3], i % 2 == 0)
    elif k == "bas":
        t = basilica(800 + i, [58, 64, 52][i % 3], [13, 14, 12][i % 3], [30, 33, 28][i % 3], [62, 70, 56][i % 3])
    elif k == "cyp":
        cypress(b, 0, 0, 0, [7, 9.5, 12, 8, 10.5, 8.8][i % 6], fine=True)
        t = b.freeze()
    elif k == "tre":
        tree(b, 0, 0, 0, [5.5, 7, 6.2, 7.6, 5.0, 6.6][i % 6], fine=True)
        t = b.freeze()
    elif k == "pin":
        pine(b, 0, 0, 0, [11, 13, 9.5][i % 3], fine=True)
        t = b.freeze()
    elif k == "lam":
        lamp(b, 0, 0, 0)
        t = b.freeze()
    elif k == "per":
        person(b, 0, 0, 0, 1.60 + 0.22 * b.rng.random())
        t = b.freeze()
    elif k == "boa":
        t = boat(i, [10, 13, 8.5, 11.5, 9.2, 14][i % 6])
    elif k == "stl":
        t = stall(i)
    elif k == "caf":
        t = cafe(i)
    elif k == "pig":
        t = pigeons(i)
    elif k == "pla":
        t = planter(i, [1.5, 2.2, 1.2, 1.8][i % 4])
    elif k == "wel":
        t = well(i)
    elif k == "col":
        t = column(i, [11.0, 8.5][i % 2])
    elif k == "cra":
        q = b.rng
        for _ in range(4):
            crate(
                b=b,
                x=q.uniform(-0.9, 0.9),
                y=q.uniform(-0.6, 0.6),
                z=0,
                s=q.uniform(0.55, 0.85),
                rz=q.random() * 3,
                fill=[GR, BL, None][int(q.integers(3))],
            )
        crate(b, 0.1, 0, 0.40, 0.6, q.random() * 3)
        for _ in range(i % 3 + 1):
            barrel(b, q.uniform(-1.3, 1.3), q.choice([-1, 1]) * q.uniform(0.7, 1.0), 0, q.uniform(0.85, 1.1))
        t = b.freeze()
    elif k == "mas":
        mast(b, 0, 0, 0, [9, 12][i % 2], 4.6, 2.4, i * 1.3, [CO, CI, CO][i % 3], -0.35)
        t = b.freeze()
    elif k == "sta":
        t = water_stairs(i)
    elif k == "bri":
        t = bridge(i, [52, 66, 46, 74][i % 4])
    else:
        raise ValueError(f"no model {name}")
    _tp[name] = t
    return t

def place(
    bs: MB, name: str, loc: Outline, rz: float | F64 = 0.0, sc: float | Row = 1.0, tint: float | None = None
) -> None:
    """stamp a template, or note the place where an instance of it will stand (positions in the frame of the finished
    piece)"""
    k, i = name.split(":")
    if k not in INST:
        bs.stamp(tp(name), loc, rz, sc, tint)
        return
    a_all = bs.st[-1]
    spots = np.asarray(loc, float).reshape(-1, 3) @ a_all[:3, :3].T + a_all[:3, 3]
    g = math.atan2(a_all[1, 0], a_all[0, 0])
    turn = np.broadcast_to(np.asarray(rz, float), (len(spots),)) + g
    size = np.broadcast_to(np.asarray(sc, float), (len(spots),)) * np.linalg.norm(a_all[:3, 0])
    model = f"{k}:{int(i) % INST[k]}"
    bs.places.extend(
        Place(model, x, y, z, a, b) for (x, y, z), a, b in zip(spots.tolist(), turn.tolist(), size.tolist())
    )

def water_stairs(i: int) -> Tpl:
    """9. landing: a flight of steps from the quay into the water between two strokes with lanterns. Origin on the
    quay edge, water towards -y"""
    b = MB(i)
    box(b, 0, 1.0, -8, 11.4, 2.0, 12.55, QY, top=PV)
    with b.at((0, 0, 4.5)):
        stairs(b, 8.0, 30, 0.19, 0.36, QY)
    for sx in (-1, 1):
        pier(b, sx * 5.2, 0.5, 4.5, 1.0, 1.0, 2.9, TR)
        box(b, sx * 5.2, 0.5, 7.4, 1.2, 1.2, 0.22, TR)
        lantern(b, sx * 5.2, 0.5, 7.62, 2.3, 0.66)
    return b.freeze()

def bridge(i: int, length: float, w: float = 8.0, h: float = 15.0) -> Tpl:
    """8. canal bridge: one great pointed arch and two small ones, parapets, four strokes with lamps. Spans along x,
    deck rises to the middle"""
    b = MB(40 + i)
    n = 26
    x_all = np.linspace(-length / 2 - 6, length / 2 + 6, n + 1)

    def dk(x: float) -> float:
        return 4.5 + (h - 4.5) * (1 - (abs(x) / (length / 2 + 6)) ** 2.0)

    main = length * 0.52
    sm = length * 0.15

    def low(x: float) -> float:
        a = abs(x)
        if a < main / 2:
            q = arch_pts(main, h - 1.6, 10, main * 0.46)
            return np.interp(x, [p[0] for p in q[1:-1]], [p[1] for p in q[1:-1]])
        c = main / 2 + 2.4 + sm / 2
        if abs(a - c) < sm / 2:
            q = arch_pts(sm, 8.4, 6)
            return np.interp(a - c, [p[0] for p in q[1:-1]], [p[1] for p in q[1:-1]])
        return -6.0

    xs = np.unique(
        np.r_[
            x_all,
            np.linspace(-main / 2, main / 2, 33),
            *[s * (main / 2 + 2.4 + sm / 2) + np.linspace(-sm / 2, sm / 2, 13) for s in (-1, 1)],
            *[s * (main / 2 + e) for s in (-1, 1) for e in (0.01, 2.39)],
            *[s * (main / 2 + 2.4 + sm + 0.01) for s in (-1, 1)],
        ]
    )
    lo = np.array([low(x) for x in xs])
    hi = np.array([dk(x) for x in xs])
    m = len(xs)
    for y, sg in ((-w / 2, 1), (w / 2, -1)):
        v = np.r_[np.c_[xs, np.full(m, y), lo], np.c_[xs, np.full(m, y), hi]]
        fs = [(k, k + 1, m + k + 1, m + k) for k in range(m - 1)]
        b.add(
            vs=v,
            fs=fs if sg > 0 else [f[::-1] for f in fs],
            mat=W,
            q=np.c_[np.r_[xs, xs] + length / 2 + 6, v[:, 2], np.full(2 * m, length + 12), np.r_[hi, hi] - 0.5],
        )
        v = np.r_[
            np.c_[xs, np.full(m, y - sg * 0.35), hi - 0.5],
            np.c_[xs, np.full(m, y - sg * 0.35), hi + 1.1],
            np.c_[xs, np.full(m, y + sg * 0.1), hi + 1.1],
            np.c_[xs, np.full(m, y + sg * 0.1), hi],
        ]
        fs = [(j * m + k, j * m + k + 1, (j + 1) * m + k + 1, (j + 1) * m + k) for j in range(3) for k in range(m - 1)]
        b.add(v, fs if sg > 0 else [f[::-1] for f in fs], TR)
    v = np.r_[np.c_[xs, np.full(m, -w / 2), hi], np.c_[xs, np.full(m, w / 2), hi]]
    b.add(v, [(k, k + 1, m + k + 1, m + k) for k in range(m - 1)], PV)
    v = np.r_[np.c_[xs, np.full(m, -w / 2), lo], np.c_[xs, np.full(m, w / 2), lo]]
    b.add(v, [(m + k, m + k + 1, k + 1, k) for k in range(m - 1)], TR)
    for sx in (-1, 1):
        x = sx * (main / 2 + 1.2)
        for sy in (-1, 1):
            y = sy * (w / 2 + 0.7)
            prism(b, rect(x, y, 2.6, 2.2), -7, 2.0, QY, top=QY)
            box(b, x, y, 2.0, 2.0, 1.6, dk(x) - 0.2, W)
            pier(b, x, y, dk(x) + 1.8, 1.2, 1.1, 5.2, TR)
            band(b, rect(x, y, 1.2, 1.1), dk(x) + 6.2, 0.5, 0.2, GO)
            lantern(b, x, y, dk(x) + 7.0, 2.6, 0.62)
            with b.at((0, 0, 0)):
                banner(b, x, dk(x) + 0.6, 1.3, 6.0, y - 0.85 if sy < 0 else y + 1.2, CO)
    for _ in range(10):
        x = b.rng.uniform(-length * 0.42, length * 0.42)
        person(b, x, b.rng.uniform(-w * 0.36, w * 0.36), dk(x), 1.7)
    return b.freeze()

# ---------------------------------------------------------------- one petal
# the towers beside the axis of a petal, by its variant: side, radius, model, distance from the shore
TOWERS: Final[dict[int, tuple[tuple[int, int, str, int], ...]]] = {
    0: (
        (-1, 705, "ned:0", 15),
        (1, 800, "bel:1", 14),
        (-1, 590, "bel:2", 14),
        (1, 486, "bel:0", 14),
        (1, 640, "ned:1", 15),
        (-1, 352, "ned:3", 13),
    ),
    1: (
        (1, 712, "ned:1", 15),
        (-1, 800, "bel:2", 14),
        (1, 560, "bel:0", 14),
        (-1, 486, "bel:1", 14),
        (-1, 628, "ned:0", 15),
        (1, 352, "ned:3", 13),
    ),
    2: ((-1, 640, "bel:0", 14), (1, 500, "bel:2", 14), (-1, 420, "ned:3", 13)),
    3: (
        (1, 705, "ned:0", 15),
        (-1, 800, "bel:1", 14),
        (1, 486, "bel:0", 14),
        (-1, 590, "bel:2", 14),
        (1, 352, "ned:3", 13),
        (1, 618, "ned:3", 14),
    ),
    4: (
        (-1, 640, "ned:3", 14),
        (-1, 486, "bel:0", 14),
        (1, 540, "bel:2", 14),
        (-1, 352, "ned:3", 13),
        (1, 420, "ned:1", 13),
    ),
    5: ((1, 652, "ned:3", 14), (-1, 520, "bel:2", 14), (1, 430, "bel:0", 14)),
}

def petal(v: int, seed: int) -> tuple[Tpl, list[Place]]:
    """variant v. Long petals: 0 basilica quarter, 1 domes, 3 (hero, left of the grand canal); short ones: 2 strokes,
    4 (hero, right of the canal, small domes), 5 palace and campanile"""
    use(shape_of(v))
    r1 = SHAPES[_cur].tip

    bs = MB(seed)
    r = bs.rng
    t0 = time.time()
    block: list[tuple[float, float, float]] = []  # (s, r, radius) kept free of houses

    def free(s: float, q: float, m: float = 0.0) -> bool:
        return all((s - a) ** 2 + (q - b) ** 2 > (c + m) ** 2 for a, b, c in block)

    def height_at(s: float, q: float) -> float:
        return float(height(np.array([s]), np.array([q]))[0])

    # ground: terraces with kerbs, lanes and squares that follow the shore, a cornice line and strokes on the walls
    r2 = np.random.default_rng(9000 + seed)

    def put_piece(
        name: str, loc: Outline, rz: float | F64 = 0.0, sc: float | Row = 1.0, tint: float | None = None
    ) -> None:
        place(bs, name, loc, rz, sc, tint)

    def loop(o: float) -> F64 | None:
        q, w = inset(o, 160)
        return None if len(q) < 8 else np.r_[np.c_[w, -q], np.c_[-w[::-1], -q[::-1]]]

    for k, (o, z) in enumerate(STEPS):
        if (o_all := loop(o)) is None:
            continue
        apart = [
            p
            for i, p in enumerate(o_all)
            if i == 0 or math.hypot(p[0] - o_all[i - 1][0], p[1] - o_all[i - 1][1]) > 0.05
        ]
        ps = np.array(apart)
        ar = 0.5 * np.sum(ps[:, 0] * np.roll(ps[:, 1], -1) - np.roll(ps[:, 0], -1) * ps[:, 1])
        ps = ps if ar > 0 else ps[::-1]
        z0 = -9.0 if k == 0 else STEPS[k - 1][1] - 1
        prism(bs, ps, z0, z, QY if k == 0 else W, top=False, zq=-(STEPS[k - 1][1] if k else 0))
        band(bs, ps, z - 0.62, 0.62, 0.28)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o_all, axis=0), axis=1))]
        last = o_all
        for a, b, kind, mt in (
            ((0, 0.95, 2, ST), (0.95, 9.35, 1, ST))
            if k == 0
            else (((0, 0.60, 2, ST), (0.60, 5.45, 1, ST)) if k < 3 else ((0, 0.95, 2, ST),))
        ):
            if (cs := loop(o + b)) is None:
                break

            def laid(y: float) -> F64:
                return np.c_[run, np.full(len(run), y), np.full(len(run), kind), np.zeros(len(run))]

            n = len(o_all)
            j = np.roll(np.arange(n), -1)
            a_, b_ = np.c_[last, np.full(n, z)], np.c_[cs, np.full(n, z)]
            qa, qb = laid(a if kind == 1 else 0), laid(b if kind == 1 else b - a)
            bs.quads(
                p=np.stack([a_, a_[j], b_[j], b_], 1) if ar > 0 else np.stack([a_[j], a_, b_, b_[j]], 1),
                mat=mt,
                q=np.stack([qa, qa[j], qb[j], qb], 1) if ar > 0 else np.stack([qa[j], qa, qb, qb[j]], 1),
                rnd=0.5,
            )
            last = cs
        cap = last if ar > 0 else last[::-1]
        bs.add(np.c_[cap, np.full(len(cap), z)], [tuple(range(len(cap)))], SQ)
        if k == 0:
            moulding(bs, ps, [(0.9, -9), (0.9, 0.9), (0.0, 1.9)], QY)
        else:  # parapet along the terrace, with gaps in front of the stairs of light
            cs = loop(o + 0.42)
            i_all = np.c_[(o_all if ar > 0 else o_all[::-1]), np.full(len(o_all), z)]
            js = np.c_[(cs if ar > 0 else cs[::-1]), np.full(len(o_all), z)] if cs is not None else None
            ns = len(o_all)
            nx = np.roll(np.arange(ns), -1)
            keep = np.array([(i // 9) % 7 != 3 for i in range(ns)])
            up = np.array((0, 0, 0.88))
            if js is not None:
                for x_all in (
                    np.stack([i_all, i_all[nx], i_all[nx] + up, i_all + up], 1),
                    np.stack([i_all + up, i_all[nx] + up, js[nx] + up, js + up], 1),
                    np.stack([js[nx], js, js + up, js[nx] + up], 1),
                ):
                    bs.quads(x_all[keep], TR, rnd=0.4)
        for side in (-1, 1):
            a_all, d, nn = walk(o, side)
            n = int(d[-1] / (7.6 if k == 0 else 6.2))
            for i in range(n):
                p, m = at_len(a_all, d, nn, (i + 0.5) * d[-1] / n)
                with bs.at((p[0], -p[1], 0), face(m)):
                    pier(
                        b=bs,
                        cx=0,
                        cy=-0.25,
                        z0=z0 if k else -9,
                        w=0.9,
                        d=0.7,
                        h=z - z0 - 0.3 if k else 9 + z - 0.3,
                        mat=TR if k else QY,
                        c=0.09,
                    )

    # landmarks -------------------------------------------------------------------
    def lm(
        name: str, s: float, q: float, rz: float = 0.0, rad: float = 12.0, z: float | None = None, sc: float | Row = 1.0
    ) -> None:
        block.append((s, q, rad))
        put_piece(name, [(s, -q, height_at(s, q) if z is None else z)], rz, sc, r.uniform(0.2, 0.6))

    def wq(q: float, o: float) -> float:
        return float(np.interp(q, *inset(o)))

    lm("ned:2", 0, r1 - 52, 0, 13, z=4.5)  # lighthouse stroke on the tip
    bs.stamp(tp("rot:1"), [(0, -(r1 - 95), 4.5)], 0, 0.86, 0.5)
    block.append((0, r1 - 95, 15))
    if v in (0, 3):
        lm(f"bas:{v % 3}", 0, 712, 0, 20)
        block += [(0, 690, 22), (0, 665, 22), (0, 640, 18)]
    elif v == 1:
        lm("rot:2", 0, 700, 0, 26, sc=1.18)
        for s, q in ((-23, -22), (23, -22), (-23, 22), (23, 22)):
            lm("rot:1", s, 700 + q, 0, 9, sc=0.84)
    elif v == 4:
        lm("rot:0", 0, 586, 0, 20, sc=1.12)
        lm("bel:1", 0, 622, 0, 9)
    elif v == 5:
        lm("pal:3", 0, 574, 0, 17)
        lm("bel:1", 0, 604, 0, 9)
    else:
        for i, (x, q, k) in enumerate(((0, 602, 1.10), (-12, 580, 0.95), (12, 580, 0.88), (0, 560, 0.82))):
            lm(f"ned:{i % 4}", x, q, 0, 8, sc=(1, 1, k))
        block.append((0, 578, 22))
    for side, q, nm, o in TOWERS[v]:
        s = side * wq(q, o)
        a_all, d, nn = walk(o, side)
        i = np.argmin(abs(a_all[:, 1] - q))
        lm(nm, s, q, face(nn[i]), 8.5)
    lm(f"rot:{v % 2}", 0, 312, 0, 15, sc=0.80 if v % 2 == 0 else 0.95)
    bs.stamp(tp("pal:1"), [(0, -372, height_at(0, 372))], 0, 1, 0.4)
    block += [(0, 362, 18)]
    if shape_of(v) == "L":
        bs.stamp(tp(f"pal:{v % 4}"), [(0, -486, height_at(0, 486))], 0, 1, 0.7)
        block += [(0, 478, 17)]

    def crowd(i: int, xs: F64, a: F64) -> None:
        for k in range(7):
            put_piece(f"per:{i + 4 * (k % 7)}", xs[k::7], a[k::7])

    # rows of houses along the contours -----------------------------------------------
    for k, (o, z) in enumerate(STEPS[:-1]):
        f = o + (9.0 if k == 0 else 5.2)
        if len(inset(f)[0]) < 8:
            continue
        for side in (-1, 1):
            a_all, d, nn = walk(f, side)
            x = 3.0 + r.uniform(0, 3)
            cnt = 0
            while x < d[-1] - 5:
                u = r.random()
                nm = (
                    f"tur:{r.integers(4)}"
                    if u < 0.08
                    else (
                        f"low:{r.integers(12)}"
                        if (k == 0 and u < 0.72) or (k == 1 and u < 0.25)
                        else f"mid:{r.integers(12)}"
                    )
                )
                t = tp(nm)
                w = min(WIDTH[nm] - 0.35, 12.6)
                p, m = at_len(a_all, d, nn, x + w / 2)
                s, q = p
                c = np.array([s, q]) - m * 5.0
                if abs(c[0]) < 7.5 or shore(np.array([c[0]]), np.array([c[1]]))[0] < o + 9:
                    x += w
                    continue
                if not free(c[0], c[1], 6.2):
                    x += 3.0
                    continue
                sc = r.uniform(0.93, 1.09) * (1.0 - 0.10 * max(0, (q - r1 + 180) / 180))
                bs.stamp(t, [(s, -q, z)], face(m), (1, 1, sc), r.random())
                x += w
                cnt += 1
                if cnt % 7 == 6 or r.random() < 0.05:  # alley, trees
                    g = r.uniform(2.6, 4.6)
                    p, m = at_len(a_all, d, nn, x + g / 2)
                    put_piece(
                        name=f"cyp:{r.integers(4)}",
                        loc=[(p[0] - m[0] * 3, -(p[1] - m[1] * 3), z)],
                        rz=r.random() * 6,
                        sc=r.uniform(0.8, 1.15),
                        tint=r.random(),
                    )
                    x += g
    for k, (o, z) in enumerate(STEPS[1:], 1):
        for side in (-1, 1):
            if len(inset(o + 1.7)[0]) < 8:
                continue
            a_all, d, nn = walk(o + 1.7, side)
            x = 4.0
            while x < d[-1] - 4:
                p, m = at_len(a_all, d, nn, x)
                if abs(p[0]) > 5 and free(p[0], p[1], 1.5) and r.random() < 0.74:
                    nm = f"cyp:{r.integers(4)}" if r.random() < 0.55 else f"tre:{r.integers(3)}"
                    put_piece(nm, [(p[0], -p[1], z)], r.random() * 6, r.uniform(0.62, 0.95), r.random())
                x += r.uniform(3.4, 7.5)
    for s_, q_, c_ in list(block):
        for j in range(int(c_ * 0.9)):
            a = r.uniform(0, 6.28)
            e = c_ * r.uniform(0.72, 1.15)
            s2, q2 = s_ + math.cos(a) * e, q_ + math.sin(a) * e
            if (
                shore(np.array([s2]), np.array([q2]))[0] > 38
                and abs(s2) > 4.5
                and sum((s2 - a2) ** 2 + (q2 - b2) ** 2 < (c2 * 0.66) ** 2 for a2, b2, c2 in block) == 0
            ):
                put_piece(
                    name=(f"tre:{r.integers(3)}") if r.random() < 0.6 else f"cyp:{r.integers(4)}",
                    loc=[(s2, -q2, height_at(s2, q2))],
                    rz=r.random() * 6,
                    sc=r.uniform(0.8, 1.2),
                    tint=r.random(),
                )
    # quay life: trees, lamps, people, masts, steps, boats ----------------------------------
    for side in (-1, 1):
        a_all, d, nn = walk(2.4, side)
        n = int(d[-1] / 7.5)
        for i in range(n):
            p, m = at_len(a_all, d, nn, (i + 0.5) * d[-1] / n)
            e = (p[0], -p[1], 4.5)
            u = r.random()
            if i % 4 == 0:
                put_piece("lam:0", [e], face(m))
            elif u < 0.42:
                put_piece(f"cyp:{r.integers(4)}", [e], r.random() * 6, r.uniform(0.75, 1.1), r.random())
            elif u < 0.62:
                put_piece(f"tre:{r.integers(3)}", [e], r.random() * 6, r.uniform(0.8, 1.1), r.random())
            elif u < 0.72:
                put_piece(f"mas:{r.integers(4)}", [e], face(m) + r.uniform(-0.3, 0.3))
        a_all, d, nn = walk(5.6, side)
        n = 90
        xs = r.uniform(0, d[-1], n)
        spots: list[Point] = []
        for x in xs:
            p, m = at_len(a_all, d, nn, x)
            j = r.uniform(-2.4, 2.6)
            spots.append((p[0] + m[0] * j, -(p[1] + m[1] * j), 4.5))
        pts = np.array(spots)
        ids = r.integers(0, 4, n)
        for i in range(4):
            crowd(i, pts[ids == i], r.uniform(0, 6, int((ids == i).sum())))
        a_all, d, nn = walk(0, side)
        for x in np.arange(46, float(d[-1]) - 20, 74):
            p, m = at_len(a_all, d, nn, x + r.uniform(-12, 12))
            put_piece("sta:0", [(p[0], -p[1], 0)], face(m))
        for x in np.arange(16, float(d[-1]) - 10, 21):
            if r.random() < 0.62:
                p, m = at_len(a_all, d, nn, x + r.uniform(-6, 6))
                j = r.uniform(3.4, 5.2)
                put_piece(
                    name=f"boa:{r.integers(3)}",
                    loc=[(p[0] + m[0] * j, -(p[1] + m[1] * j), -0.15)],
                    rz=face(m) + r.choice([0, math.pi]) + r.normal() * 0.08,
                    sc=r.uniform(0.8, 1.1),
                )
        # cypress avenue

    # the spine is an avenue only where no row of houses closes it
    def lane(q: float) -> bool:
        e = float(shore(np.array([0.0]), np.array([q]))[0])
        return 27 < e < 33.6 or 43.6 < e < 50.4 or e > 60

    avenue = [
        (sx * 6.6, -q) for q in np.arange(420, r1 - 120, 9.5) for sx in (-1, 1) if free(sx * 6.6, q, 3) and lane(q)
    ]
    if avenue:
        tr = np.array([(a, b, height_at(a, -b)) for a, b in avenue])
        ids = r.integers(0, 4, len(tr))
        for i in range(4):
            put_piece(f"cyp:{i}", tr[ids == i], r.uniform(0, 6, int((ids == i).sum())), 0.9, r.random())
    walkers = [
        (r.uniform(-4, 4), -q, height_at(0, q)) for q in r.uniform(400, r1 - 120, 90) if free(0, q, 0) and lane(q)
    ]
    if walkers:
        pts = np.array(walkers)
        ids = np.arange(len(pts)) % 4
        for i in range(4):
            crowd(i, pts[ids == i], r.uniform(0, 6, int((ids == i).sum())))
    street_life(bs, put_piece, r2, free, height_at, lane)
    t = bs.freeze()
    say(f"petal {v}: {t.faces / 1e3:.0f}k faces, {len(bs.places)} instances, {time.time() - t0:.1f}s")
    return t, bs.places

def street_life(
    bs: MB,
    stand: Stand,
    r: np.random.Generator,
    free: Callable[[float, float, float], bool],
    h: Callable[[float, float], float],
    lane: Callable[[float], bool],
) -> None:
    """what people leave in the open: bollards, mooring poles, crates and stalls on the quay; a market, parasols, a
    well, a column, planters, pines and pigeons on the squares; washing between the houses"""
    r1 = SHAPES[_cur].tip
    for side in (-1, 1):
        a_all, d, nn = walk(0, side)
        l_ = d[-1]
        for x in np.arange(6, l_ - 4, 8.2):
            p, m = at_len(a_all, d, nn, x + r.uniform(-0.6, 0.6))
            bollard(bs, p[0] - m[0] * 0.55, -(p[1] - m[1] * 0.55), 4.5)
        for x in np.arange(12, l_ - 10, 17.0):
            if r.random() < 0.72:
                p, m = at_len(a_all, d, nn, x + r.uniform(-5, 5))
                for e in (2.6, 3.4) if r.random() < 0.5 else (2.8,):
                    pole(
                        b=bs,
                        x=p[0] + m[0] * e + r.normal() * 0.5,
                        y=-(p[1] + m[1] * e) + r.normal() * 0.5,
                        z=-1.5,
                        h=r.uniform(5.0, 6.6),
                    )
        a_all, d, nn = walk(3.6, side)
        x = 9.0
        while x < d[-1] - 6:
            p, m = at_len(a_all, d, nn, x)
            u = r.random()
            e = (p[0], -p[1], 4.5)
            a = face(m)
            if u < 0.34:
                stand(f"stl:{r.integers(7)}", [e], a + r.normal() * 0.08)
                x += r.uniform(4.5, 7)
            elif u < 0.52:
                stand(f"cra:{r.integers(5)}", [e], r.random() * 6)
                x += r.uniform(4, 9)
            elif u < 0.66:
                stand(f"caf:{r.integers(4)}", [(p[0] - m[0] * 2.6, -(p[1] - m[1] * 2.6), 4.5)], r.random() * 6)
                x += r.uniform(3.4, 5)
            elif u < 0.74:
                stand(f"pig:{r.integers(4)}", [e], r.random() * 6)
                x += r.uniform(4, 8)
            else:
                x += r.uniform(5, 12)
        for o, z in STEPS[1:3]:  # lanes of the upper terraces: people, planters, crates, washing across the lane
            if len(inset(o + 2.8)[0]) < 8:
                continue
            a_all, d, nn = walk(o + 2.8, side)
            m_ = int(d[-1] / 7)
            xs = r.uniform(4, d[-1] - 4, m_)
            for x in xs:
                p, m = at_len(a_all, d, nn, x)
                j = r.uniform(-1.6, 1.7)
                stand(f"per:{r.integers(28)}", [(p[0] + m[0] * j, -(p[1] + m[1] * j), z)], r.uniform(0, 6))
            for x in np.arange(8, float(d[-1]) - 8, 13):
                p, m = at_len(a_all, d, nn, x + r.uniform(-4, 4))
                u = r.random()
                a = face(m)
                if u < 0.30:
                    stand(f"pla:{r.integers(4)}", [(p[0] - m[0] * 1.7, -(p[1] - m[1] * 1.7), z)], a)
                elif u < 0.44:
                    stand(f"cra:{r.integers(5)}", [(p[0] - m[0] * 1.5, -(p[1] - m[1] * 1.5), z)], r.random() * 6)
                elif u < 0.52:
                    stand(f"caf:{r.integers(4)}", [(p[0] - m[0] * 0.8, -(p[1] - m[1] * 0.8), z)], r.random() * 6)

    # the squares on the spine
    def half(q: float) -> float:
        """half width of the open floor on the spine at radius q, 0 where rows of houses close it"""
        e = float(shore(np.array([0.0]), np.array([q]))[0])
        return 0.0 if not lane(q) else e - 55.0 if e > 58 else e - 38.5 if e > 40 else e - 22.5

    spots: list[tuple[float, float, float]] = []

    def ok(s: float, q: float, e: float) -> bool:
        return (
            abs(s) < half(q) - e * 0.4
            and free(s, q, e * 0.55)
            and all((s - a) ** 2 + (q - b) ** 2 > (e + c) ** 2 for a, b, c in spots)
        )

    qf = np.array([q for q in np.arange(330, r1 - 62, 2.0) if half(q) > 3.0])
    wf = np.array([half(q) for q in qf])

    def put(
        name: str | Callable[[], str],
        n: int,
        e: float,
        rz: float | None = None,
        near: tuple[float, float, float] | None = None,
    ) -> None:
        if not len(qf):
            return
        for _ in range(n):
            for _ in range(40):
                q = (
                    float(r.choice(qf, p=wf / wf.sum())) + r.uniform(-1, 1)
                    if near is None
                    else near[1] + r.normal() * near[2]
                )
                w_ = half(q)
                s = r.uniform(-w_, w_) if near is None else near[0] + r.normal() * near[2]
                if ok(s, q, e):
                    spots.append((s, q, e))
                    stand(
                        name() if callable(name) else name,
                        [(s, -q, h(s, q))],
                        r.random() * 6 if rz is None else rz + r.normal() * 0.05,
                    )
                    break

    put("wel:0", 1, 3.0, 0.0)
    put("col:0", 1, 3.2, 0.0)
    put("col:1", 1, 3.0, 0.0)
    if len(qf):
        far = qf[qf > r1 - 240]
        far = far if len(far) else qf
        # two markets, one of them near the tip where the flight looks down
        for qm in (float(r.choice(far)), float(r.choice(qf))):
            for _ in range(13):
                put(lambda: f"stl:{r.integers(7)}", 1, 2.0, r.choice([0, math.pi / 2]), near=(0.0, qm, 8.0))
            for _ in range(40):
                put(lambda: f"per:{r.integers(28)}", 1, 0.45, near=(0.0, qm, 11.0))
        for _ in range(4):
            c = (r.uniform(-6, 6), float(r.choice(qf)), 4.0)
            for _ in range(6):
                put(lambda: f"caf:{r.integers(4)}", 1, 1.5, near=c)
    put(lambda: f"pin:{r.integers(3)}", 8, 2.4)
    put(lambda: f"pla:{r.integers(4)}", 18, 1.3, 0.0)
    put(lambda: f"pig:{r.integers(4)}", 7, 2.6)
    put(lambda: f"cra:{r.integers(5)}", 8, 1.4)
    put(lambda: f"per:{r.integers(28)}", 260, 0.42)

# ---------------------------------------------------------------- citadel: one sector of 15 degrees, twenty-four times
def arc(r: float, a0: float, a1: float, n: int) -> F64:
    a = np.linspace(a0, a1, n)
    return np.stack([r * np.sin(a), -r * np.cos(a)], 1)  # angle 0 = south

def ring_wall(b: MB, r0: float, r1: float, z0: float, z1: float, mat: int = W, n: int = 8) -> None:
    """wall of radius r0 (at z0) .. r1 (at z1) over one sector plus the floor on top of it"""
    a = arc(r0, -PH, PH, n)
    c = arc(r1, -PH, PH, n)
    u = np.linspace(0, 2 * PH * r0, n)
    v = np.r_[np.c_[a, np.full(n, z0)], np.c_[c, np.full(n, z1)]]
    j = np.arange(n - 1)

    def q(i: Ints, z: float) -> F64:
        return np.c_[u[i], np.full(n - 1, z - z0), np.full(n - 1, 2 * PH * r0), np.full(n - 1, z1 - z0 - 1.4)]

    b.quads(
        p=np.stack([v[j], v[j + 1], v[n + j + 1], v[n + j]], 1),
        mat=mat,
        q=np.stack([q(j, z0), q(j + 1, z0), q(j + 1, z1), q(j, z1)], 1),
        rnd=0.5,
    )

def ring_floor(b: MB, r0: float, r1: float, z: float, mat: int = PV, n: int = 8) -> None:
    a = arc(r1, -PH, PH, n)
    c = arc(r0, -PH, PH, n)
    v = np.r_[np.c_[a, np.full(n, z)], np.c_[c, np.full(n, z)]]
    b.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], mat)

def ring_mould(b: MB, r: float, prof: Sequence[tuple[float, float]], mat: int = TR, n: int = 8) -> None:
    vs = np.concatenate([np.c_[arc(r + o, -PH, PH, n), np.full(n, z)] for o, z in prof])
    m = len(prof)
    b.add(
        vs=vs,
        fs=[
            (j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m - 1) for i in range(n - 1)
        ],
        mat=mat,
    )

def ring_cornice(b: MB, r: float, z: float, h: float, o: float) -> None:
    ring_mould(b, r, [(a * o / 0.52, z + t * h) for a, t in CORNICE])

def ring_rail(b: MB, r: float, z: float, n: int = 7, gap: float = 0.0) -> None:
    """balustrade over one sector; gap: half width of the opening for the grand stairs"""
    if not gap:
        a = arc(r, -PH, PH, n + 1)
        balustrade(b, [(x, y, z) for x, y in a], 1.15, 1.25)
        return
    g = math.asin(gap / r)
    for a0, a1 in ((-PH, -g), (g, PH)):
        if a1 > a0:
            balustrade(b, [(x, y, z) for x, y in arc(r, a0, a1, 4)], 1.15, 1.25)

def polar(b: MB, a: float, r: float, z: float = 0.0) -> At:
    return b.at((r * math.sin(a), -r * math.cos(a), z), a)  # local -y looks outwards

def citadel_sector(seed: int, south: bool = False) -> tuple[Tpl, list[Place]]:
    """tiers r=212/22, 166/50, 124/92, 86/150; needles and flying buttresses between them. a=0 is the axis of a canal,
    a=+-PH the axis of a petal"""
    b = MB(seed)
    r = b.rng
    # tier 1: sea wall with a deep arcade
    ring_wall(b, RC + 1.5, RC + 0.6, -9, 3.2, QY)
    ring_mould(b, RC, [(0.6, 3.2), (0, 4.2)], TR)
    ring_wall(b, RC, RC, 4, 22)
    ring_cornice(b, RC, 20.6, 1.4, 1.0)
    ring_floor(b, 150, RC, 22)
    ring_rail(b, RC + 0.2, 22, gap=11.2 if south else 0)
    n = 6
    for k in range(n):
        a = -PH + 2 * PH * (k + 0.5) / n
        with polar(b, a, RC * math.cos(PH / n) - 0.02):
            window(b, 0, 5.6, 5.6, 11.5, f=0.5, t=0.8, n=4, pane=DK if k % 2 else GL, sill=False)
        if south and abs(-PH + 2 * PH * k / n) * RC < 12:
            continue  # the grand stairs arrive here
        with polar(b, -PH + 2 * PH * k / n, RC):
            buttress(b, 0, -2.0, 18.5, 1.7, 2.6, 2, TR, False)
            box(b, 0, -1.0, 18.5, 0.8, 0.8, 6.2, TR)
            box(b, 0, -1.0, 24.7, 0.34, 0.34, 1.6, GO)
    if not south:
        with polar(b, 0, 190):
            place(b, f"pal:{r.integers(4)}", [(0, -9, 22)], 0, 1, r.uniform(0.2, 0.9))
        for sg in (-1, 1):
            with polar(b, sg * PH * 0.80, 190):
                place(b, f"tur:{1 + sg}", [(0, -8, 22)], 0, 1, 0.5 + 0.3 * sg)
    for a in np.linspace(-PH, PH, 9)[:-1] + PH / 8:
        if south and abs(a) * 206 < 12:
            continue
        with polar(b, a, 206.5):
            place(b, f"cyp:{r.integers(4)}", [(0, 0, 22)], 0, 1, r.random())
    # tier 2
    ring_wall(b, 167, 166, 21, 50)
    ring_cornice(b, 166, 48.2, 1.8, 1.3)
    ring_floor(b, 112, 166, 50)
    ring_rail(b, 166.2, 50, gap=10.4 if south else 0)
    ring_mould(b, 166.3, [(0, 33.4), (0.6, 33.6), (0.6, 34.3), (0, 34.5)], GO)
    n = 5
    for k in range(n):
        a = -PH + 2 * PH * (k + 0.5) / n
        with polar(b, a, 166.3 * math.cos(PH / n)):
            window(b, 0, 35.6, 3.4, 10.6, f=0.35, t=0.6, n=4)
            window(b, 0, 24.5, 2.6, 7.6, f=0.3, t=0.5, n=3)
        with polar(b, -PH + 2 * PH * k / n, 166.3):
            if k % 2 == 0:
                buttress(b, 0, -2.6, 45, 1.6, 3.2, 3, W, True)
            else:
                stroke(b, 0, -0.3, 22, 50, 1.0, 1.0, up=3.0)
    if not south:
        with polar(b, 0, 144):
            place(b, "rot:0", [(0, 0, 50)], 0, 0.92, 0.5)
    for sg in (-1, 1) if not south else ():
        with polar(b, sg * PH * 0.80, 158):
            place(b, "cyp:2", [(0, 0, 50)], 0, 1.1, 0.4)
    # tier 3: great windows and needles on the petal axes
    ring_wall(b, 125, 124, 49, 92)
    ring_cornice(b, 124, 89.8, 2.2, 1.6)
    ring_floor(b, 80, 124, 92)
    ring_rail(b, 124.4, 92, gap=9.6 if south else 0)
    n = 3
    for k in range(n):
        a = -PH + 2 * PH * (k + 0.5) / n
        with polar(b, a, 124.3 * math.cos(PH / n)):
            window(b, 0, 55, 4.6, 27, f=0.45, t=0.9, n=5)
            window(b, 0, 84.2, 1.6, 4.2, f=0.25, t=0.4)
        with polar(b, -PH + 2 * PH * k / n, 124.3):
            if k:
                buttress(b, 0, -3.0, 80, 1.9, 4.0, 4, W, True)
    if not south:
        with polar(b, 0, 104):
            place(b, "bas:2", [(0, -14, 92)], 0, (0.62, 0.42, 0.62), 0.4)
    # tier 4
    ring_wall(b, 87, 85, 91, 150)
    ring_cornice(b, 85, 147, 3.0, 2.0)
    ring_floor(b, 40, 85, 150)
    ring_rail(b, 85.6, 150)
    n = 2
    for k in range(n):
        a = -PH + 2 * PH * (k + 0.5) / n
        with polar(b, a, 86.2 * math.cos(PH / n)):
            window(b, 0, 98, 5.4, 42, f=0.5, t=1.0, n=5)
        with polar(b, -PH + 2 * PH * k / n, 86):
            stroke(b, 0, -0.8, 92, 150, 1.5, 1.8, up=6.0)
    if not south:  # planters, guests and pines on the garden terraces
        r3 = np.random.default_rng(seed + 5)
        for rr, z, n_ in ((198, 22, 5), (156, 50, 4)):
            for k in range(n_):
                a = r3.uniform(-PH, PH) * 0.95
                with polar(b, a, rr + r3.uniform(-3, 3)):
                    place(
                        bs=b,
                        name=[f"pla:{r3.integers(4)}", f"per:{r3.integers(28)}", f"caf:{r3.integers(4)}"][
                            int(r3.integers(3))
                        ],
                        loc=[(0, 0, z)],
                        rz=r3.random() * 6,
                    )
        for k in range(14):
            a = r3.uniform(-PH, PH)
            rr = float(r3.choice([203.5, 201, 159]))
            with polar(b, a, rr):
                place(b, f"per:{r3.integers(28)}", [(0, 0, 22 if rr > 180 else 50)], r3.random() * 6)
    return b.freeze(), b.places

def spoke(seed: int = 72) -> Tpl:
    """on the axis of every petal: the needle of the citadel and its flying buttresses to tier 4 and to the tower.
    Unrotated it points south; the two beside the grand stairs are left out"""
    bs = MB(seed)
    bs.stamp(tp("ned:2"), [(0, -131, 50)], 0, (1.0, 1.0, 1.02), 0.5)

    def arch_point(t: float, r0: float, r1: float, z0: float, z1: float, b: float) -> tuple[float, float]:
        return (r0 + (r1 - r0) * t, z0 + (z1 - z0) * t + b * math.sin(math.pi * t))

    for r0, r1, z0, z1, b in ((128, 85.5, 112, 138, 7), (84, 56, 152, 196, 9)):
        qs = [arch_point(t, r0, r1, z0, z1, b) for t in np.linspace(0, 1, 9)]
        for p, q in pairwise(qs):
            bar(bs, (0, -p[0], p[1]), (0, -q[0], q[1]), 1.3, TR, 2.2)
        for p in qs[1:-1:2]:
            box(bs, 0, -p[0], p[1] + 1.0, 0.5, 0.5, 5.0, TR)
            box(bs, 0, -p[0], p[1] + 6.0, 0.26, 0.26, 1.2, GO)
    return bs.freeze()

def mole(seed: int = 91) -> tuple[Tpl, list[Place]]:
    """the quay in front of the short petal that carries the right foot of the first gate: steps, lamps, trees, boats
    in its lee"""
    bs = MB(seed)
    r = bs.rng
    x0, x1, a, b = MOLE
    p = rect((x0 + x1) / 2, -(a + b) / 2, x1 - x0, b - a)
    prism(bs, p, -9, 4.5, QY, top=PV)
    band(bs, p, 3.88, 0.62, 0.28)
    moulding(bs, p, [(0.9, -9), (0.9, 0.9), (0.0, 1.9)], QY)
    for q in np.arange(a + 6, b - 12, 9.0):
        place(bs, "lam:0", [(x1 - 1.6, -q, 4.5)], math.pi / 2)
        place(bs, f"cyp:{r.integers(4)}", [(x1 - 3.4, -q - 4.5, 4.5)], r.random() * 6, r.uniform(0.75, 1.0), r.random())
    for q in np.arange(a + 10, b - 14, 17.0):
        place(
            bs=bs,
            name=f"boa:{r.integers(3)}",
            loc=[(x1 + 4.4, -q, -0.15)],
            rz=math.pi / 2 * r.choice([-1, 1]) * 0 + r.choice([0, math.pi]) + math.pi / 2,
            sc=r.uniform(0.8, 1.0),
        )
    for k in range(16):
        place(
            bs=bs,
            name=f"per:{k % 4}",
            loc=[(r.uniform(x0 + 1.5, x1 - 3), -r.uniform(a + 4, b - 14), 4.5)],
            rz=r.uniform(0, 6),
            sc=1.0,
        )
    for q in np.arange(a + 4, b - 3, 8.0):
        bollard(bs, x1 - 0.5, -q, 4.5)
    return bs.freeze(), bs.places

def flight(bs: MB, r0: float, z0: float, r1: float, z1: float, w: float, rise: float = 0.42) -> None:
    """monumental stairs from radius r0 up to radius r1 on the south axis, solid cheeks with a stroke on every
    landing"""
    n = int((z1 - z0) / rise)
    dr = (r0 - r1) / n
    dz = (z1 - z0) / n
    vs: list[Point] = []
    fs: list[tuple[int, int, int, int]] = []
    for k in range(n):
        y0 = -(r0 - k * dr)
        y1 = -(r0 - (k + 1) * dr)
        z = z0 + k * dz
        i = len(vs)
        vs += [
            (-w / 2, y0, z),
            (w / 2, y0, z),
            (w / 2, y0, z + dz),
            (-w / 2, y0, z + dz),
            (w / 2, y1, z + dz),
            (-w / 2, y1, z + dz),
        ]
        fs += [(i, i + 1, i + 2, i + 3), (i + 3, i + 2, i + 4, i + 5)]
    bs.add(vs, fs, PV)
    for sx in (-1, 1):
        a, b = sx * w / 2, sx * (w / 2 + 1.5)
        ps = [(-r0, z0 + 1.0), (-r1, z1 + 1.0), (-r1, z0 - 14), (-r0, z0 - 14)]
        vs = [(a, y, z) for y, z in ps] + [(b, y, z) for y, z in ps]
        f = [(0, 1, 5, 4), (3, 2, 1, 0), (4, 5, 6, 7), (0, 4, 7, 3), (1, 2, 6, 5)]
        bs.add(vs, f if sx > 0 else [q[::-1] for q in f], W)
        vs = (
            [(a - sx * 0.25, y, z + 0.02) for y, z in ps[:2]]
            + [(b + sx * 0.25, y, z + 0.02) for y, z in ps[:2]]
            + [(a - sx * 0.25, y, z + 0.4) for y, z in ps[:2]]
            + [(b + sx * 0.25, y, z + 0.4) for y, z in ps[:2]]
        )
        f = [(4, 5, 7, 6), (2, 3, 1, 0), (6, 7, 3, 2), (0, 1, 5, 4), (0, 4, 6, 2)]
        bs.add(vs, f if sx > 0 else [q[::-1] for q in f], TR)
        for t in np.linspace(0, 1, 5):
            y = -(r0 + (r1 - r0) * t)
            z = z0 + (z1 - z0) * t
            x = sx * (w / 2 + 0.75)
            pier(bs, x, y, z - 4, 1.9, 1.9, 6.6, TR)
            pier(bs, x, y, z + 2.6, 0.9, 0.9, 4.4, TR)
            box(bs, x, y, z + 7.0, 1.2, 1.2, 0.25, TR)
            lantern(bs, x, y, z + 7.25, 2.6, 0.66)

# carillon: radius, +-x, foot, pivot height of the bell, bell radius
BELLS: Final[list[tuple[int, float, float, float, float]]] = [
    (199, 17.0, 22.0, 31.5, 3.9),
    (158, 16.0, 50.0, 76.0, 3.6),
    (118, 15.0, 92.0, 139.0, 3.2),
]

def carillon(seed: int, s: float, h: float, r: float) -> Tpl:
    """slim bell tower for the great stairs: legs, four wide open arches, one huge bell (separate object), a bar of
    light on top. h = pivot height above the foot"""
    b = MB(seed)
    p = rect(0, 0, s, s)
    hb = h - r * 2.3
    ha = r * 3.9
    if hb > 1:
        prism(b, p, -4, hb, W, top=TR)
        band(b, p, hb * 0.5, 0.6, 0.35)
        cornice(b, p, hb - 1.1, 1.1, 0.8)
        for q in range(4):
            with b.at((0, 0, 0), q * math.pi / 2):
                with b.at((0, -s / 2, 0)):
                    for z in np.arange(2.5, hb - min(9.0, hb * 0.42) - 2, 11.5):
                        window(b, 0, z, s * 0.26, min(9.0, hb * 0.42), t=0.4, f=0.3, n=3)
                    for x in (-s / 2 + 0.45, s / 2 - 0.45):
                        stroke(b, x, -0.3, -2, hb - 1.1, 0.9, 0.8, cap=False, up=0)
                    if hb > 30:
                        banner(b, 0, hb - 1.6, 2.6, 16, -0.5, CO)
    with b.at((0, 0, hb)):
        for q in range(4):
            with b.at((0, 0, 0), q * math.pi / 2):
                arch_wall(b, s, ha + 1.6, s * 0.80, ha, W, 1.1, None, 8, s * 0.62, y=-s / 2, trim=0.35)
        balustrade(b, [(x * 0.86, y * 0.86, 0) for x, y in p], 1.0, 1.0, closed=True)
    z = hb + ha + 1.6
    box(b, 0, 0, z - 0.3, s, s, 0.4, TR, bot=True)
    cornice(b, p, z - 0.6, 1.4, 1.0)
    bar(b, (-s * 0.42, 0, h + r * 1.2), (s * 0.42, 0, h + r * 1.2), 0.7, WD)
    for x, y in p:
        box(b, x * 0.9, y * 0.9, z + 0.8, 0.9, 0.9, 5.5, TR)
        box(b, x * 0.9, y * 0.9, z + 6.3, 0.36, 0.36, 1.8, GO)
    spire(b, ngon(8, s * 0.50, math.pi / 8), z + 0.8, s * 1.9, ov=0.25, fh=s * 0.55)
    return b.freeze()

def grand_stairs(seed: int = 33) -> Tpl:
    """south axis of the citadel: stairs out of the water, three flights, the great portal, people, the towers of the
    carillon"""
    bs = MB(seed)
    r = bs.rng
    w = 19.0
    flight(bs, 243, -1.5, 212, 22, w)
    flight(bs, 198, 22, 166, 50, w * 0.92)
    flight(bs, 153, 50, 124, 92, w * 0.84)
    for rr, sx, z0, zp, br in BELLS:
        t = carillon(int(rr), br * 3.05, zp - z0, br)
        for s in (-1, 1):
            bs.stamp(t, [(s * sx, -rr, z0)], 0, 1, 0.55)
    with bs.at((0, -87.5, 92)):
        arch_wall(bs, 22, 52, 11, 34, W, 3.2, DK, 12, trim=0.9)
        rose(bs, 0, 43.5, 6.0, -0.1, t=0.8)
        for s in (-1, 1):
            banner(bs, s * 8.4, 40, 3.2, 26, -0.6, CO)
        for s in (-1, 1):
            stroke(bs, s * 10.9, -0.9, 0, 52, 1.8, 2.2, up=9)
    fl = [(243, -1.5, 212, 22, w), (198, 22, 166, 50, w * 0.92), (153, 50, 124, 92, w * 0.84)]
    for _ in range(150):
        a, za, b, zb, ww = fl[int(r.integers(3))]
        t = r.random()
        t = round(t * 56) / 56
        x = r.uniform(-0.46, 0.46) * ww
        person(
            bs=bs,
            x=x,
            y=-(a + (b - a) * t) - 0.15,
            z=za + (zb - za) * t + 0.05,
            h=1.72,
            rz=r.uniform(0, 6),
        )
    for _ in range(70):
        rr = r.choice([205, 160, 119])
        z = {205: 22, 160: 50, 119: 92}[int(rr)]
        person(bs, r.uniform(-9, 9), -rr + r.uniform(-4, 4), z, 1.72, r.uniform(0, 6))
    return bs.freeze()

def slab(bs: MB, w: float, d: float, z0: float, z1: float, lines: float = 27.0, crown: float = 6.0) -> None:
    """an upright stroke of the tower: strong ribs, stacked lancets, thin floors, gold cap; front to -y"""
    prism(bs, rect(0, 0, w, d), z1 - 0.02, z1, W, top=TR)
    n = max(2, int(w / 3.1))
    g = w / n
    lines = (z1 - z0 - 4) / max(1, round((z1 - z0 - 4) / lines))
    zs = np.arange(z0 + 2.5, z1 - lines, lines)
    cuts = [z0, *[z + lines - 1.9 for z in zs], z1]
    with bs.at((0, -d / 2, 0)):
        o_all = [
            Op(-w / 2 + g * (k + 0.5), z, g * 0.46, lines - 5.0, n=4, depth=0.55, f=0.20, t=0.18, sill=False)
            for k in range(n)
            for z in zs
        ]
        for a, b in pairwise(cuts):
            facade(bs, w, a, b, [o for o in o_all if a <= o.z < b], W, zq=-z0)
        for k in range(n + 1):
            pier(
                b=bs,
                cx=-w / 2 + g * k,
                cy=-0.45,
                z0=z0,
                w=0.85 if k in (0, n) else 0.55,
                d=1.2,
                h=z1 - z0 + (crown if k in (0, n) else crown * 0.45),
                mat=TR,
                c=0.09,
            )
            box(bs, -w / 2 + g * k, -0.45, z1 + (crown if k in (0, n) else crown * 0.45), 0.34, 0.5, 1.6, GO)
        for j, z in enumerate(np.arange(z0 + lines, z1 - 3, lines)):
            box(bs, 0, -0.30, z + 0.6, w, 0.7, 0.7, GO if j % 2 else TR, bot=True)
        box(bs, 0, -0.70, z1 - 3.0, w + 0.8, 0.9, 0.9, GO)
    with bs.at((0, d / 2, 0), math.pi):
        facade(bs, w, z0, z1, [], W, zq=-z0)
    for sx in (-1, 1):
        for z in np.arange(z0 + lines, z1 - 3, lines):
            box(bs, sx * w / 2, 0, z + 0.6, 0.7, d * 0.8, 0.7, TR, bot=True)
        with bs.at((sx * w / 2, 0, 0), sx * math.pi / 2):
            o_all = [Op(0, z, d * 0.20, lines - 5.0, n=3, depth=0.55, f=0.2, t=0.16, sill=False) for z in zs]
            for a, b in pairwise(cuts):
                facade(bs, d, a, b, [o for o in o_all if a <= o.z < b], W, zq=-z0)

# angles of the upright strokes on her balustrade; the two behind her are the gilded frame of the stroke of light
POSTS: Final[list[float]] = [2 * math.pi * (k + 0.5) / NP for k in range(NP) if k not in (NP // 2 - 1, NP // 2)]
TER_Z: Final[float] = 400.0
TER_R: Final[float] = 0.0
POD: Final[float] = 1.02
TER_W: Final[float] = (
    16.6  # her terrace: the highest floor of the city, on the axis of the tower; radius of the balustrade
)

def tower(seed: int) -> Tpl:
    """the great tower: a bundle of upright strokes that thins out to one stem, opens like a flower and carries her
    terrace; behind her stands the single stroke of light"""
    b = MB(seed)
    r = b.rng
    prism(b, ngon(32, 49), 149, 176, W, top=TR)
    cornice(b, ngon(32, 49), 174, 2.2, 1.5)
    for k in range(NP):
        a = 2 * PH * (k + 0.5)
        with polar(b, a, 52):
            slab(b, 7.6, 8, 150, 234 + (12 if k % 2 else -10) + r.uniform(-3, 3))
            window(b, 0, 152, 4.0, 20, y=-4.05, f=0.4, t=0.9, n=4, pane=DK if k % 4 == 3 else GL)
        a = 2 * PH * k
        with polar(b, a, 39.5):
            slab(b, 6.6, 8, 176, 296 + (10 if k % 2 else -6) + r.uniform(-3, 3))
    prism(b, ngon(NP, 31, PH), 176, 318, W, top=TR)
    prism(b, ngon(NP, 20, PH), 318, 372, W, top=TR)
    prism(b, ngon(NP, 10.5, PH), 360, 396, W, top=TR)
    # the core between the strokes: lancets and ribs, it is seen from close by when the camera climbs
    for k in range(NP):
        with polar(b, 2 * PH * k, 31 * math.cos(PH)):
            window(b, 0, 287.5, 3.3, 24, f=0.30, t=0.5, n=4)
        with polar(b, 2 * PH * k, 20 * math.cos(PH)):
            window(b, 0, 332, 2.1, 30, f=0.24, t=0.4, n=4)
        with polar(b, 2 * PH * (k + 0.5), 31):
            box(b, 0, -0.2, 284, 0.9, 0.9, 37 if k % 2 else 40, TR)
            box(b, 0, -0.2, 321 if k % 2 else 324, 0.4, 0.4, 1.6, GO)
        with polar(b, 2 * PH * (k + 0.5), 20):
            box(b, 0, -0.1, 318, 0.6, 0.7, 56 if k % 2 else 59, TR)
    # gallery of the bells of wind: a ring on corbels
    g_ = ngon(32, 45.5)
    prism(b, g_, 282, 283.4, TR, top=PV, bot=True)
    cornice(b, g_, 282.2, 1.2, 0.6, GO)
    balustrade(b, [(x, y, 283.4) for x, y in ngon(32, 45)], 1.2, 1.5, closed=True)
    for k in range(32):
        a = 2 * math.pi * k / 32
        c, s = math.cos(a), math.sin(a)
        n = np.array([-s, c, 0]) * 0.35
        qs = [np.array((c * q, s * q, z)) for q, z in ((36, 268), (45, 281), (45, 282), (36, 282))]
        b.add([q - n for q in qs] + [q + n for q in qs], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1)], TR)
    for k in range(8):
        a = math.pi / 4 * (k + 0.5)
        with polar(b, a, 25.5):
            slab(b, 8.6, 7, 290, 345 + (8 if k % 2 else -6))
        a = math.pi / 4 * k
        with polar(b, a, 16):
            slab(b, 7.4, 6, 318, 374 + (7 if k % 2 else -5))
    # the flower that carries the terrace: twenty-four ribs curving outwards
    prof = [(10.6, 362), (9.6, 372), (9.4, 379), (10.4, 386), (12.8, 392), (15.8, 396.2), (17.9, 398.2)]
    lathe(b, prof, 32, W, PH / 2, True)
    for k in range(NP):
        a = 2 * math.pi * (k + 0.5) / NP
        c, s = math.cos(a), math.sin(a)
        n = np.array([-s, c, 0])
        ps = [np.array((c * q, s * q, z)) for q, z in prof]
        o_all = [
            np.array((c * (q + o), s * (q + o), z - o * 0.55))
            for (q, z), o in zip(prof, (1.6, 1.7, 1.7, 1.7, 1.5, 1.2, 0.7))
        ]
        m = len(ps)
        w = 0.34
        v = [p - n * w for p in o_all] + [p + n * w for p in o_all] + [p + n * w for p in ps] + [p - n * w for p in ps]
        b.add(
            vs=v,
            fs=[
                (j * m + i, ((j + 1) % 4) * m + i, ((j + 1) % 4) * m + i + 1, j * m + i + 1)
                for j in range(4)
                for i in range(m - 1)
            ],
            mat=TR,
        )
        v = [p - n * 0.13 + np.array((c * 0.06, s * 0.06, 0)) for p in o_all] + [
            p + n * 0.13 + np.array((c * 0.06, s * 0.06, 0)) for p in o_all
        ]
        b.add(v, [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], GO)
    return b.freeze()

def pedestal(b: MB) -> None:
    """what a lamp stands on, 1.30 high: plinth, die with sunk panels, gilded fillet under the cap"""
    p = crect(0, 0, 0.62, 0.62, 0.035)
    moulding(b, p, [(0.07, 0), (0.07, 0.17), (0.045, 0.20), (0.03, 0.215), (0.03, 0.235), (0, 0.26)], TR)
    prism(b, p, 0.0, 1.10, TR, top=False)
    moulding(b, p, [(0, 1.08), (0.018, 1.09), (0.018, 1.105), (0.006, 1.112)], TR)
    moulding(b, p, [(0.004, 1.112), (0.032, 1.118), (0.040, 1.142), (0.032, 1.166), (0.004, 1.172)], GO)
    moulding(b, p, [(0.006, 1.172), (0.040, 1.180), (0.062, 1.205), (0.066, 1.225), (0.066, 1.270), (0.050, 1.300)], TR)
    b.add([(x, y, 1.30) for x, y in crect(0, 0, 0.72, 0.72, 0.05)], [tuple(range(8))], TR)
    for k in range(4):
        with b.at(rz=k * math.pi / 2):
            for x, z, w, h in (
                (-0.205, 0.32, 0.030, 0.70),
                (0.205, 0.32, 0.030, 0.70),
                (0, 0.32, 0.44, 0.030),
                (0, 0.99, 0.44, 0.030),
            ):
                box(b, x, -0.318, z, w, 0.022, h, TR)

def terrace(seed: int = 5) -> Tpl:
    """her terrace as its own object (origin = centre of the floor; the podium in the middle is POD high and its top
    is the spot where she stands, she looks to -y): round floor of dark polished stone (flora_inlay.py lays the
    sunflower of amber into it), balustrade with twenty-two lamps (the two uprights behind her are the frame of the
    stroke of light), and behind her the stroke of light"""
    bs = MB(seed)
    rt = TER_W + 0.9
    p = ngon(64, rt, PH / 4)
    prism(bs, p, -1.6, 0, TR, top=MR, bot=True)
    cornice(bs, p, -1.7, 1.55, 0.8)
    band(bs, offset(p, 0.1), -1.0, 0.22, 0.62, GO)
    bs.add([(x, y, 0.004) for x, y in ngon(96, 9.9)], [tuple(range(96))], SL)
    for r0, r1, m in ((9.9, 10.15, GO), (10.35, 10.45, GO), (1.45, 1.7, GO), (14.9, 15.0, GO)):
        a_all = np.array(ngon(96, r0))
        cs = np.array(ngon(96, r1))
        bs.add(
            vs=np.r_[np.c_[a_all, np.full(96, 0.009)], np.c_[cs, np.full(96, 0.009)]],
            fs=[(i, 96 + i, 96 + (i + 1) % 96, (i + 1) % 96) for i in range(96)],
            mat=m,
        )
    # the podium: heart of the flower, three round steps; she stands on it, clear of the balustrade from every side
    for k, (r_, z0, z1) in enumerate(((2.62, 0, 0.34), (2.14, 0.34, 0.68), (1.66, 0.68, POD))):
        q = ngon(64, r_)
        prism(bs, q, z0, z1, MR, top=MR)
        band(bs, q, z1 - 0.09, 0.09, 0.035, GO)
    for r0, r1, m in ((1.36, 1.44, GO), (0.98, 1.02, GO)):
        a_all = np.array(ngon(64, r0))
        cs = np.array(ngon(64, r1))
        bs.add(
            vs=np.r_[np.c_[a_all, np.full(64, POD + 0.004)], np.c_[cs, np.full(64, POD + 0.004)]],
            fs=[(i, 64 + i, 64 + (i + 1) % 64, (i + 1) % 64) for i in range(64)],
            mat=m,
        )
    # the marks of the twenty-four solar terms: short thin strokes of paler stone, long and short in turn
    for k in range(NP):
        a = 2 * math.pi * (k + 0.5) / NP
        c, s = math.cos(a), math.sin(a)
        e = 13.9 if k % 2 else 12.4
        bs.add(
            vs=[
                (c * 11.2 - s * 0.045, s * 11.2 + c * 0.045, 0.006),
                (c * 11.2 + s * 0.045, s * 11.2 - c * 0.045, 0.006),
                (c * e + s * 0.045, s * e - c * 0.045, 0.006),
                (c * e - s * 0.045, s * e + c * 0.045, 0.006),
            ],
            fs=[(0, 1, 2, 3)],
            mat=TR,
        )
    # balustrade
    n = 64
    qs = ngon(n, TER_W, PH / 4)
    qs = [*qs, qs[0]]
    for a, b in pairwise(qs):
        bar(bs, (*a, 0.12), (*b, 0.12), 0.46, TR, 0.24)
        bar(bs, (*a, 1.04), (*b, 1.04), 0.44, TR, 0.16)
        bar(bs, (*a, 1.145), (*b, 1.145), 0.30, GO, 0.05)
    m = 240
    for i in range(m):
        a = 2 * math.pi * (i + 0.5) / m
        x, y = math.cos(a) * TER_W, math.sin(a) * TER_W
        lathe(
            bs=bs,
            prof=[(0.10, 0.2), (0.11, 0.3), (0.055, 0.36), (0.080, 0.60), (0.055, 0.86), (0.10, 0.92), (0.10, 0.98)],
            n=6,
            mat=TR,
            cx=x,
            cy=y,
        )
    for a in POSTS:
        x, y = math.sin(a) * TER_W, -math.cos(a) * TER_W
        with bs.at((x, y, 0), a):
            pedestal(bs)  # the lamps on them and their silk: empire_terrace.py
    # the stroke of light: 7.6 m wide, 1.5 deep, 122 m tall, on three steps, held by two gilded strokes
    with bs.at((0, TER_W - 1.4, 0)):
        for k in range(3):
            box(bs, 0, 0, 0.0, 9.4 - 1.2 * k, 4.4 - 0.8 * k, 0.30 * (k + 1), TR, top=PV)
        box(bs, 0, 0, 0.96, 4.6, 1.2, 122, CU)
        for sx in (-1, 1):
            box(bs, sx * 2.75, 0, 0.9, 0.55, 1.8, 40, TR)
            box(bs, sx * 2.75, 0, 40.9, 0.30, 1.0, 3.0, GO)
            box(bs, sx * 2.75, -0.93, 1.0, 0.13, 0.08, 39.6, GO)
            for z in (1.6, 11, 21, 31, 40.2):
                box(bs, sx * 2.75, 0, z, 0.72, 2.0, 0.45, GO)
    return bs.freeze()

# ---------------------------------------------------------------- grand canal: gates and bell gable
def gate(seed: int, ow: float = 40.0, oh: float = 52.0, hs: float = 92.0, th: float = 9.0, small: bool = False) -> Tpl:
    """8b. canal gate: two strokes and a great pointed arch with a gallery, banners in the opening line"""
    bs = MB(seed)
    pw = 9.5
    _ = ow + 2 * pw
    with bs.at((0, 0, -8)):
        arch_slab(bs, ow + 2, oh + 20, ow, oh + 8, th, W, 12, ow * 0.62, trim=0.9)
    for sy in (-1, 1):
        with bs.at((0, 0, 0), 0 if sy < 0 else math.pi):
            with bs.at((0, -th / 2, 0)):
                z = oh + 1.5
                for k in range(15):
                    window(
                        bs=bs,
                        x=-ow / 2 + ow * (k + 0.5) / 15,
                        z=z,
                        w=1.6,
                        h=6.4,
                        f=0.2,
                        t=0.35,
                        mull=False,
                        pane=GL if k % 2 else DK,
                    )
                box(bs, 0, -0.4, z - 0.9, ow + 2, 1.0, 0.7, TR)
                box(bs, 0, -0.35, oh + 10.6, ow + 2, 0.9, 0.9, GO)
                o_all = arch_pts(ow + 3.4, oh + 1.4, 12, ow * 0.62 + 1.4)
                i_all = arch_pts(ow + 2.2, oh + 0.7, 12, ow * 0.62 + 0.8)
                m = len(o_all)
                bs.add(
                    vs=[(a, -0.55, b) for a, b in i_all] + [(a, -0.55, b) for a, b in o_all],
                    fs=[(i + 1, i, m + i, m + i + 1) for i in range(m - 1)],
                    mat=GO,
                )
                for sx in (-1, 1):
                    banner(
                        b=bs,
                        x=sx * ow * 0.36,
                        z=oh * 1.02 + (-3 if small else 0),
                        w=3.4,
                        h=oh * 0.40,
                        y=-0.7,
                        mat=CO if sx * sy < 0 else CI,
                    )
    balustrade(bs, [(-ow / 2, -th / 2 + 0.3, oh + 12), (ow / 2, -th / 2 + 0.3, oh + 12)], 1.2, 1.2)
    balustrade(bs, [(-ow / 2, th / 2 - 0.3, oh + 12), (ow / 2, th / 2 - 0.3, oh + 12)], 1.2, 1.2)
    for k in range(7):
        x = -ow / 2 + ow * (k + 0.5) / 7
        mast(bs, x, 0, oh + 12, 8 if k % 2 else 11, 3.6, 2.0, k * 1.1, CO if k % 2 else CI, -0.3)
    for sx in (-1, 1):
        x = sx * (ow / 2 + pw / 2)
        with bs.at((x, 0, 0)):
            prism(bs, rect(0, 0, pw + 4, th + 6), -9, 3.4, QY, top=PV)
            prism(bs, rect(0, 0, pw, th + 2), hs * 0.70 - 0.02, hs * 0.70, W, top=TR)
            zs = [3.4, oh * 0.5, oh + 11, hs * 0.70] if oh + 11 < hs * 0.70 - 2 else [3.4, oh * 0.5, hs * 0.70]
            band(bs, rect(0, 0, pw, th + 2), oh * 0.5, 0.9, 0.4)
            band(bs, rect(0, 0, pw, th + 2), oh + 11, 0.9, 0.5, GO)
            cornice(bs, rect(0, 0, pw, th + 2), hs * 0.70 - 1.6, 1.6, 1.1)
            for q in range(4):
                w_, d_ = (pw, th + 2) if q % 2 == 0 else (th + 2, pw)
                with bs.at((0, 0, 0), q * math.pi / 2):
                    with bs.at((0, -d_ / 2, 0)):
                        o_all = [
                            Op(0, z, 2.4, h, f=0.3, t=0.30, n=3, depth=0.75)
                            for a, b in pairwise(zs)
                            for z, h in (
                                ((6, min(9, b - 7.5)),)
                                if a < 4
                                else (
                                    (a + 2.6, min(11, (b - a) * 0.62 - 2)),
                                    (a + 2.6 + (b - a) * 0.60, (b - a) * 0.28 - 1.2),
                                )
                                if b - a > 26
                                else ((a + 2.6, min(12, b - a - 5.5)),)
                            )
                            if h > 3
                        ]
                        for a_, b_ in pairwise(zs):
                            facade(bs, w_, a_, b_, [o for o in o_all if a_ <= o.z and o.z + o.h <= b_], W)
                        for a in (-1, 1):
                            stroke(bs, a * (w_ / 2 - 0.4), -0.25, 3.4, hs * 0.70, 0.9, 0.9, up=4)
            with bs.at((0, 0, hs * 0.70)):
                bs.stamp(needle(seed + 3, 6.2, 4.4, hs * 0.46, False), [(0, 0, -0.5)])
    return bs.freeze()

def bell_wall(seed: int, n: int = 7, pitch: float = 15.0) -> tuple[Tpl, list[Point]]:
    """espadana: a wall of open pointed arches, one swinging bell in each (bells are separate objects). Along x, front
    to -y; returns Tpl and the bell pivots"""
    b = MB(seed)
    ls = n * pitch
    h = 17.0
    piv: list[Point] = []
    prism(b, rect(0, 0, ls + 6, 7), -9, 30, W, top=TR)
    cornice(b, rect(0, 0, ls + 6, 7), 28.4, 1.6, 1.0)
    band(b, rect(0, 0, ls + 6, 7), 12, 0.9, 0.5)
    for k in range(n):
        x = -ls / 2 + pitch * (k + 0.5)
        up = 6.0 * (1 - abs((k + 0.5) / n - 0.5) * 2)
        with b.at((x, 0, 30)):
            arch_slab(b, pitch, h + up + 5, pitch * 0.68, h + up, 4.2, W, 8, 9.0, trim=0.5)
        for sy in (0, 1):
            with b.at((x, 0, 0), math.pi * sy):
                with b.at((0, -3.5, 0)):
                    window(b, 0, 3.2, 3.4, 7.6, f=0.4, t=0.6, n=4, pane=DK)
                    window(b, 0, 14.5, 4.0, 12, f=0.4, t=0.6, n=4)
        with b.at((x, 0, 30 + h + up + 5)):
            with b.at((0, 0, 0), 0):
                gable_roof(b, pitch - 1.0, 5.4, 5.0, ov=0.5, og=0.0, flare=True, ridge=True)
        with b.at((-ls / 2 + pitch * k, 0, 30)):
            box(b, 0, 0, 0, 1.3, 5.6, h + 8, TR)
            box(b, 0, 0, h + 8, 0.6, 2.2, 6, TR)
            box(b, 0, 0, h + 14, 0.35, 0.35, 3, GO)
        piv.append((x, 0, 30 + h + up - 3.4))
        bar(b, (x - pitch * 0.36, 0, 30 + h + up - 3.3), (x + pitch * 0.36, 0, 30 + h + up - 3.3), 0.7, WD)
    return b.freeze(), piv

# radius of the gates on the south canal
GATE_R: Final[tuple[int, int, int, int]] = (690, 561, 432, 303)

class Gate(NamedTuple):
    """clear width and height of the opening, height of the two strokes, depth"""

    wide: float
    high: float
    top: float
    deep: float
    small: bool = False

GATES: Final[tuple[Gate, ...]] = (
    Gate(46, 58, 136, 10),
    Gate(38, 46, 104, 8, True),
    Gate(29, 38, 84, 7, True),
    Gate(20.5, 32, 70, 6, True),
)

# ---------------------------------------------------------------- the rose window (south front). Plane y=0, seen from both sides, radius 150
def petal_curve(long: bool, n: int = 30) -> list[tuple[float, float]]:
    """outline of a petal of the window lying along +x as (x, half width): slender, pointed, never wider than its
    share of the ring"""
    r1, rm, wm = (143.0, 92.0, 11.2) if long else (121.0, 76.0, 9.0)
    x = np.linspace(32.5, r1, n)
    cap = wm * (1 - np.clip((x - rm) / (r1 - rm), 0, 1) ** 1.8)
    w = 0.118 * x - 0.4
    h = np.clip(3 - np.abs(w - cap), 0, None) / 3
    w = np.minimum(w, cap) - h * h * 0.75
    w[-1] = 0
    return [(a, max(b, 0.0)) for a, b in zip(x, w)]

def rose_window(seed: int = 9) -> tuple[Tpl, Tpl]:
    """returns (stone, glass): twenty-four petals of five panes, long and short in turn, and eight panes in the heart
    = 128"""
    bs = MB(seed)
    gs = MB(seed + 1)
    th = 5.0
    pane = 0

    def tube_ring(r: float, w: float, d: float, m: int, n: int = 96) -> None:
        a = [2 * math.pi * k / n for k in range(n)]

        def f(q: float, y: float) -> list[Point]:
            return [(q * math.cos(t), y, q * math.sin(t)) for t in a]

        v = (
            f(r - w / 2, -d * 0.32)
            + f(r - w * 0.2, -d / 2)
            + f(r + w * 0.2, -d / 2)
            + f(r + w / 2, -d * 0.32)
            + f(r + w / 2, d * 0.32)
            + f(r + w * 0.2, d / 2)
            + f(r - w * 0.2, d / 2)
            + f(r - w / 2, d * 0.32)
        )
        bs.add(
            vs=v,
            fs=[
                (j * n + (i + 1) % n, j * n + i, ((j + 1) % 8) * n + i, ((j + 1) % 8) * n + (i + 1) % n)
                for j in range(8)
                for i in range(n)
            ],
            mat=m,
            smooth=True,
        )

    tube_ring(152, 9, 9, W)
    tube_ring(158.5, 3, 11, GO)
    tube_ring(146.4, 1.6, 7, GO)
    tube_ring(28.6, 3.6, 7.5, W, 64)
    tube_ring(26.4, 1.2, 8.5, GO, 64)
    tube_ring(31.4, 0.9, 6, GO, 64)
    tube_ring(4.6, 1.6, 7.0, GO, 32)

    def strip(p_all: Outline, w: float, d: float, m: int) -> None:
        """ribbon tracery along a 2D polyline in the plane"""
        ps = np.array(p_all, float)
        ts = np.gradient(ps, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-9
        qs = np.stack([-ts[:, 1], ts[:, 0]], 1)
        n = len(ps)
        ss = [
            (-w / 2, -d * 0.3),
            (-w * 0.18, -d / 2),
            (w * 0.18, -d / 2),
            (w / 2, -d * 0.3),
            (w / 2, d * 0.3),
            (w * 0.18, d / 2),
            (-w * 0.18, d / 2),
            (-w / 2, d * 0.3),
        ]
        vs = [(p[0] + q[0] * a, b, p[1] + q[1] * a) for a, b in ss for p, q in zip(ps, qs)]
        bs.add(
            vs=vs,
            fs=[
                (j * n + i, j * n + i + 1, ((j + 1) % 8) * n + i + 1, ((j + 1) % 8) * n + i)
                for j in range(8)
                for i in range(n - 1)
            ],
            mat=m,
            smooth=True,
        )

    def glass(vs: Sequence[tuple[float, float]]) -> None:
        nonlocal pane
        ps = [p for i, p in enumerate(vs) if i == 0 or math.hypot(p[0] - vs[i - 1][0], p[1] - vs[i - 1][1]) > 1e-3]
        gs.tint = pane / 128
        pane += 1
        gs.add([(p[0], 0, p[1]) for p in ps], [tuple(range(len(ps)))], GL, rnd=gs.rng.random())

    for k in range(NP):
        long = k % 2 == 0
        cs = petal_curve(long)
        cx = np.array(cs)
        a = 2 * math.pi * k / NP + math.pi / 2
        c, s = math.cos(a), math.sin(a)

        def q(x: float, y: float, c: float = c, s: float = s) -> tuple[float, float]:
            return (c * x - s * y, s * x + c * y)

        tip = cs[-1][0]
        cuts = (58.0, 98.0) if long else (52.0, 84.0)

        def wd(x: float) -> float:
            return float(np.interp(x, cx[:, 0], cx[:, 1]))

        up = [q(x, w) for x, w in cs]
        dn = [q(x, -w) for x, w in cs]
        strip(up + dn[::-1][1:], 1.7, th, W)
        strip([q(x, w - 1.25) for x, w in cs[1:-4]], 0.40, th * 0.8, GO)
        strip([q(x, -w + 1.25) for x, w in cs[1:-4]], 0.40, th * 0.8, GO)
        strip([q(x, 0) for x in np.linspace(cuts[0], tip, 5)], 0.9, th * 0.8, W)
        for x in cuts:
            strip([q(x, -wd(x)), q(x, 0), q(x, wd(x))], 0.8, th * 0.75, TR)
        xs = np.linspace(32.5, cuts[0], 6)
        glass([q(x, wd(x)) for x in xs] + [q(x, -wd(x)) for x in xs[::-1]])
        for x0, x1 in ((cuts[0], cuts[1]), (cuts[1], tip)):
            xs = np.linspace(x0, x1, 8)
            for sg in (-1, 1):
                glass([q(x, 0) for x in (x0, x1)] + [q(x, sg * wd(x)) for x in xs[::-1]])
        # small round lights near the rim, one in every gap
        a2 = 2 * math.pi * (k + 0.5) / NP + math.pi / 2
        c2, s2 = math.cos(a2) * 138.5, math.sin(a2) * 138.5
        for rr, wdt, m in ((4.7, 1.1, W), (3.9, 0.3, GO)):
            strip(
                p_all=[(c2 + rr * math.cos(t), s2 + rr * math.sin(t)) for t in np.linspace(0, 2 * math.pi + 0.01, 20)],
                w=wdt,
                d=th * 0.8,
                m=m,
            )
        gs.tint = 0.5
        gs.add(
            vs=[
                (c2 + 4.2 * math.cos(t), 0, s2 + 4.2 * math.sin(t))
                for t in np.linspace(0, 2 * math.pi, 18, endpoint=False)
            ],
            fs=[tuple(range(18))],
            mat=GL,
        )
    for j in range(8):  # the heart
        a0 = 2 * math.pi * (j + 0.5) / 8
        t = np.linspace(a0, a0 + math.pi / 4, 8)
        glass(
            [(25.8 * math.cos(x), 25.8 * math.sin(x)) for x in t]
            + [(4.6 * math.cos(x), 4.6 * math.sin(x)) for x in t[::-1]]
        )
        strip(
            p_all=[
                (5 * math.cos(a0), 5 * math.sin(a0)),
                (15 * math.cos(a0), 15 * math.sin(a0)),
                (26 * math.cos(a0), 26 * math.sin(a0)),
            ],
            w=0.8,
            d=th * 0.7,
            m=W,
        )
    for y in (-2.0, 2.0):
        bs.add(
            vs=[
                (4.2 * math.cos(t), y, 4.2 * math.sin(t))
                for t in (
                    np.linspace(0, 2 * math.pi, 24, endpoint=False)
                    if y > 0
                    else np.linspace(0, 2 * math.pi, 24, endpoint=False)[::-1]
                )
            ],
            fs=[tuple(range(24))],
            mat=GO,
        )
    assert pane == 128, pane
    return bs.freeze(), gs.freeze()

def eye(r: float = 37.4, seed: int = 3) -> Tpl:
    """the open heart of the rose window: moulded stone and gold ring round the way out, twenty-four gold studs"""
    b = MB(seed)
    n = 96
    a = [2 * math.pi * k / n for k in range(n)]

    def ring(ps: Sequence[tuple[float, float]], m: int) -> None:
        k = len(ps)
        v_all = [(q * math.cos(t), y, q * math.sin(t)) for q, y in ps for t in a]
        b.add(
            vs=v_all,
            fs=[
                (j * n + (i + 1) % n, j * n + i, ((j + 1) % k) * n + i, ((j + 1) % k) * n + (i + 1) % n)
                for j in range(k)
                for i in range(n)
            ],
            mat=m,
        )

    ring(
        ps=[
            (r - 2.2, -1.6),
            (r - 1.7, -2.6),
            (r - 0.9, -3.0),
            (r - 0.2, -2.7),
            (r + 0.1, -3.6),
            (r + 1.5, -3.9),
            (r + 2.0, -3.2),
            (r + 2.6, -2.4),
            (r + 2.6, 2.2),
            (r + 1.6, 3.4),
            (r - 0.6, 3.4),
            (r - 1.8, 2.4),
            (r - 2.2, 1.2),
        ],
        m=W,
    )
    ring([(r - 2.65, -0.5), (r - 2.45, -1.3), (r - 2.15, -1.3), (r - 2.0, -0.5), (r - 2.15, 0.6), (r - 2.45, 0.6)], GO)
    ring([(r - 0.62, -2.9), (r - 0.45, -3.35), (r - 0.10, -3.35), (r + 0.05, -2.9)], GO)
    ring([(r + 2.0, -3.0), (r + 2.15, -3.5), (r + 2.55, -3.5), (r + 2.7, -3.0)], GO)
    for k in range(NP):
        t = 2 * math.pi * (k + 0.5) / NP
        c, s = math.cos(t), math.sin(t)
        q = r + 0.75
        vs = [
            (c * (q + dx) - s * dz, -4.5 if i == 4 else -3.85, s * (q + dx) + c * dz)
            for i, (dx, dz) in enumerate(((-0.42, 0), (0, -0.42), (0.42, 0), (0, 0.42), (0, 0)))
        ]
        b.add(vs, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], GO)
    return b.freeze()

def south_front(seed: int = 11) -> Tpl:
    """the front that carries the rose window, seen from the city (+y side): wall with the round hole, four great
    strokes, gables, buttresses. Origin = foot of the axis, plane y=0"""
    b = MB(seed)
    rz = 150.0
    rh = 160.0
    n = 64
    wd = 196.0
    hs = 330.0
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    i_all = np.stack([rh * np.cos(a), rz + rh * np.sin(a)], 1)
    k = np.minimum(
        wd / np.maximum(np.abs(np.cos(a)), 1e-6),
        np.where(
            np.sin(a) > 0,
            (hs - rz) / np.maximum(np.abs(np.sin(a)), 1e-6),
            (rz + 10) / np.maximum(np.abs(np.sin(a)), 1e-6),
        ),
    )
    o_all = np.stack([k * np.cos(a), rz + k * np.sin(a)], 1)
    for y, sg in ((3.0, 1), (-3.0, -1)):
        v = [(p[0], y, p[1]) for p in i_all] + [(p[0], y, p[1]) for p in o_all]
        fs = [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
        b.add(v, [f[::-1] for f in fs] if sg > 0 else fs, W)
    with b.at((0, 3, 0), math.pi):
        for sx in (-1, 1):
            for x in (166, 186):
                for z, h in ((20, 34), (70, 34), (236, 40), (286, 34)):
                    window(b, sx * x, z, 8, h, f=0.9, t=1.4, n=6)
        for k in range(25):
            window(b, -150 + 12.5 * k, 312, 5.0, 14, f=0.5, t=0.8, n=4)
        box(b, 0, -1, 306, 2 * wd, 2.4, 2.4, TR)
        box(b, 0, -1.2, 328, 2 * wd, 2.8, 3, GO)
    with b.at((0, 0, hs)):
        gable_roof(b, 2 * wd, 14, 9, ov=0.5, og=0.0)
    for sx in (-1, 1):
        for x, h in ((203, 395), (172, 352)):
            with b.at((sx * x, 0, 0), math.pi):
                b.stamp(
                    t=needle(seed + int(x), 17 if x > 180 else 11, 11 if x > 180 else 9, h),
                    loc=[(0, 0, 0)],
                    rz=0,
                    sc=(1, 1, 1),
                )
    with b.at((0, 0, 0)):
        prism(b, rect(0, 8, 2 * wd + 60, 44), -9, 5, TR, top=PV)
    return b.freeze()

# ---------------------------------------------------------------- cache
@final
@dataclass(slots=True)
class Plan:
    """The whole city: its pieces by name, and for each piece where the small models stand that are instanced in it."""

    pieces: dict[str, Tpl] = field(default_factory=dict)
    places: dict[str, list[Place]] = field(default_factory=dict)

def _stored(path: str) -> Plan | None:
    """Read a plan that was finished before, None if the file holds something else."""
    plan = Plan()
    with open(path, "rb") as file:
        kept: dict[str, _Frozen | list[tuple[str, float, float, float, float, float]]] = pickle.load(file)
    for k, v in kept.items():
        if isinstance(v, tuple):
            plan.pieces[k] = Tpl(*v)
        else:
            plan.places[k.removesuffix("#")] = [Place(*p) for p in v]
    return plan if "petal0" in plan.places else None

def _store(plan: Plan, path: str) -> None:
    kept: dict[str, _Frozen | list[tuple[str, float, float, float, float, float]]] = {}
    for k, v in plan.pieces.items():
        kept[k] = (v.verts, v.loops, v.counts, v.mats, v.smooth, v.tint, v.rnd, v.panel)
        if k in plan.places:
            kept[k + "#"] = [(p.model, p.x, p.y, p.z, p.turn, p.size) for p in plan.places[k]]
    tmp = path + f".{os.getpid()}"
    with open(tmp, "wb") as file:
        pickle.dump(kept, file, protocol=4)
    os.replace(tmp, path)

def build(force: bool = False) -> Plan:
    here = os.path.dirname(os.path.abspath(__file__))
    sources = hashlib.md5()
    for name in ("empire_kit.py", "empire_city.py"):
        with open(f"{here}/{name}", "rb") as file:
            sources.update(file.read())
    h = sources.hexdigest()[:10]
    f = f"{ROOT}/blender/shots/_cache/city_{h}.pkl"
    if os.path.exists(f) and not force:
        try:
            if plan := _stored(f):
                return plan
        except Exception as e:
            say("cache", e)
    t = time.time()
    plan = Plan()
    ds = plan.pieces
    for v in range(6):
        ds[f"petal{v}"], plan.places[f"petal{v}"] = petal(v, 60 + v)
    ds["spoke"] = spoke()
    ds["mole"], plan.places["mole"] = mole()
    ds["sector"], plan.places["sector"] = citadel_sector(70)
    ds["tower"] = tower(71)
    ds["terrace"] = terrace()
    ds["sector0"], plan.places["sector0"] = citadel_sector(70, True)
    ds["stairs"] = grand_stairs()
    for i, a in enumerate(GATES):
        ds[f"gate{i}"] = gate(80 + i, *a)
    b = MB(1)
    bell_mesh(b, 3.5, hang=True)
    ds["bell"] = b.freeze()
    ds["rose"], ds["roseglass"] = rose_window()
    ds["front"] = south_front()
    ds["eye"] = eye(37.4)
    ds["bridge"] = bridge(1, 66)
    for i in range(3):
        ds[f"boat{i}"] = tp(f"boa:{i}")
    for k, n in INST.items():
        for i in range(n):
            ds[f"inst_{k}:{i}"] = tp(f"{k}:{i}")
    _store(plan, f)
    folder = os.path.dirname(f)
    for q in os.listdir(folder):
        if q.startswith("city_") and q.endswith(".pkl") and h not in q:
            if time.time() - os.path.getmtime(f"{folder}/{q}") > 7200:
                os.remove(f"{folder}/{q}")
    say("city built", round(time.time() - t, 1), "s", {k: v.faces for k, v in ds.items() if "_" not in k})
    return plan

if __name__ == "__main__":
    _ = build("--force" in sys.argv)
