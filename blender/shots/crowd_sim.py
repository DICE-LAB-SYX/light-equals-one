from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import hashlib
import inspect
import math
import os
import sys
import time
from typing import Final, Literal, NamedTuple, final

from blender.lib import gpuslot
from blender.shots import crowd_body, crowd_cloth, crowd_parts, crowd_wardrobe as wardrobe
from blender.shots.crowd_body import Body, Frame, Pose, Stuff
from blender.shots.crowd_cloth import DEVICE, Press, Sewn, Suit
from blender.shots.crowd_parts import Field, Shape, Skin, Solid
from common.gpu import wp
from common.kinds import F32, F64, Floats, Ints, Point, Row
from common.paths import ROOT
from common.say import say

import numpy as np
from scipy.spatial import cKDTree

type Act = Literal["walk", "raise"]
type Wear = Callable[[Suit, Pose, float], None]

HERE: Final[str] = ROOT + "/blender/shots"
PI: Final[float] = math.pi
CYC: Final[int] = 45
NUP: Final[int] = 17
H0: Final[float] = 0.0165
LODH: Final[tuple[float, ...]] = (1.0, 2.7, 4.8, 9.0)
PACKY: Final[float] = 0.150
LAMP: Final[tuple[float, float]] = (1.89, 2.46)  # the light on its staff, metres above the foot of the staff

def lift(f: float, late: float = 0.0, hit: int = 2567) -> float:
    """S27d: down a little, then up in four frames, a hard stop with a small overshoot"""
    t = f - (hit - 2) - late
    return -0.05 * math.exp(-(((t + 1.0) / 1.0) ** 2)) + (0 if t <= 0 else 1 - math.exp(-t * 1.25) * math.cos(t * 1.0))

# ================================================================= who
def wear_wayfarer(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, h=0.0185 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", cuff=0.46, h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=1.31, ang=PI * 1.32, h=0.0165 * h, bend=0.8)
    _ = wardrobe.hood(s, o, h=0.0135 * h)

def wear_mantle(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.86, h=0.0185 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=1.03)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=1.37, ang=PI * 1.22, h=0.0165 * h, bend=0.8)
    _ = wardrobe.mantle(s, o, length=0.43, ang=PI * 1.74, h=0.0155 * h, bend=0.8)
    _ = wardrobe.hood(s, o, big=1.03, h=0.0135 * h)

def wear_scarf(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.90, hem=2.7, h=0.0185 * h, bend=0.6)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=0.92, b=0.9)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=0.90, ang=PI * 1.15, h=0.0165 * h, bend=0.8)
    _ = wardrobe.scarf(s, o, h=0.0150 * h)

def wear_old(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.84, h=0.0185 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", cuff=0.46, h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=1.20, ang=PI * 1.36, h=0.0165 * h, bend=0.8, turn=-0.02)
    _ = wardrobe.hood(s, o, big=1.02, h=0.0135 * h)

def wear_pack(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.52, hem=1.75, h=0.0175 * h, bend=0.7)
    _ = wardrobe.bodice(s, o, h=0.018 * h)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", cuff=0.40, h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", cuff=0.40, h=0.015 * h)
    _ = wardrobe.mantle(s, o, length=0.50, ang=2 * PI * 0.93, open_=False, name="poncho", h=0.0155 * h, bend=0.8)
    _ = wardrobe.scarf(s, o, length=1.75, turns=1.6, w=0.30, h=0.0150 * h)

def wear_mother(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.90, hem=2.6, h=0.0185 * h, bend=0.6)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=0.92, b=0.9)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", h=0.015 * h)
    _ = wardrobe.mantle(s, o, length=0.66, ang=PI * 1.55, h=0.0155 * h, bend=0.8)
    _ = wardrobe.veil(s, o, h=0.0145 * h)

def wear_broad(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.80, hem=2.4, rx=0.172, ry=0.144, h=0.0185 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=1.06, b=1.1)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", top=0.43, h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", top=0.43, h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=1.22, ang=PI * 1.22, h=0.0165 * h, bend=0.8, turn=-0.16)
    _ = wardrobe.hood(s, o, down=1.0, big=1.06, h=0.0135 * h)

def wear_child(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.62, hem=2.1, h=0.0185 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=0.98)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", length=0.50, h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", length=0.50, h=0.015 * h)
    _ = wardrobe.cloak(s, o, length=0.92, ang=PI * 1.20, h=0.0165 * h, bend=0.9)
    _ = wardrobe.hood(s, o, big=1.30, h=0.0140 * h)

def wear_hat(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.70, hem=2.2, h=0.0180 * h)
    _ = wardrobe.bodice(s, o, h=0.018 * h)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", cuff=0.48, h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", cuff=0.48, h=0.015 * h)
    _ = wardrobe.mantle(s, o, length=0.74, ang=PI * 1.42, h=0.0160 * h, bend=0.8)
    _ = wardrobe.scarf(s, o, length=1.5, turns=1.5, w=0.26, h=0.0150 * h, start=1.2)

def wear_shawl(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.88, hem=2.5, h=0.0185 * h, bend=0.6)
    _ = wardrobe.bodice(s, o, h=0.018 * h, ws=0.94)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", h=0.015 * h)
    _ = wardrobe.sleeve(s, o, "L", h=0.015 * h)
    _ = wardrobe.shawl(s, o, w=0.60, length=1.85, h=0.0160 * h)
    _ = wardrobe.veil(s, o, w=0.52, length=1.25, h=0.0145 * h, off=-0.05)

def wear_small(s: Suit, o: Pose, h: float) -> None:
    _ = wardrobe.skirt(s, o, length=0.60, hem=2.0, h=0.0195 * h)
    _ = wardrobe.bodice(s, o, h=0.019 * h, ws=0.98)
    _ = wardrobe.yoke(s, o, h=0.017 * h)
    _ = wardrobe.sleeve(s, o, "R", length=0.48, cuff=0.40, h=0.016 * h)
    _ = wardrobe.sleeve(s, o, "L", length=0.48, cuff=0.40, h=0.016 * h)
    _ = wardrobe.mantle(s, o, length=0.52, ang=PI * 1.5, h=0.0165 * h)
    _ = wardrobe.hood(s, o, big=1.28, down=1.0, h=0.0145 * h)

@dataclass(frozen=True, slots=True)
class Person:
    name: str
    body: Body
    wear: Wear
    face: crowd_parts.Kind
    hair: crowd_parts.Hair
    beard: crowd_parts.Beard | None = None
    basket: bool = False
    cane: bool = False
    pack: bool = False
    shins: bool = False
    leads: bool = False  # SMALL by the hand
    hat: bool = False
    led: bool = False  # the right hand lies in the hand of a grown-up

WHO: Final[list[Person]] = [
    Person(
        name="wayfarer",
        body=Body(left="clasp", gaze=(-0.14, 0.02), tilt=(0.012, -0.01), seed=1),
        wear=wear_wayfarer,
        face="man",
        hair="short",
        beard="stub",
    ),
    Person(
        name="mantle",
        body=Body(
            height=1.05,
            width=1.04,
            left="hang",
            gaze=(0.12, 0.03),
            tilt=(-0.01, 0.012),
            carry=(-0.37, -0.32),
            seed=2,
        ),
        wear=wear_mantle,
        face="man",
        hair="short",
    ),
    Person(
        name="scarf",
        body=Body(
            height=0.94,
            width=0.9,
            bulk=0.92,
            left="basket",
            gaze=(-0.58, 0.02),
            tilt=(0.018, 0.006),
            carry=(-0.36, -0.34),
            seed=3,
            sway=1.2,
        ),
        wear=wear_scarf,
        face="woman",
        hair="bun",
        basket=True,
    ),
    Person(
        name="old",
        body=Body(
            height=0.98,
            lean=0.4,
            left="cane",
            gaze=(0.0, 0.16),
            tilt=(0.0, -0.014),
            carry=(-0.385, -0.27),
            seed=4,
            sway=1.3,
        ),
        wear=wear_old,
        face="old",
        hair="wisps",
        beard="long",
        cane=True,
    ),
    Person(
        name="pack",
        body=Body(
            height=1.02,
            width=1.02,
            lean=0.11,
            left="strap",
            gaze=(0.34, 0.05),
            tilt=(0.01, 0.014),
            carry=(-0.4, -0.26),
            seed=5,
        ),
        wear=wear_pack,
        face="man",
        hair="short",
        pack=True,
        shins=True,
    ),
    Person(
        name="mother",
        body=Body(
            height=0.95,
            width=0.9,
            bulk=0.94,
            left="child",
            gaze=(0.42, -0.12),
            tilt=(-0.012, 0.0),
            carry=(-0.375, -0.31),
            seed=6,
            sway=1.15,
        ),
        wear=wear_mother,
        face="woman",
        hair="bun",
        leads=True,
    ),
    Person(
        name="broad",
        body=Body(
            height=1.03,
            width=1.08,
            bulk=1.12,
            left="hang",
            gaze=(-0.42, 0.04),
            tilt=(0.006, -0.016),
            carry=(-0.4, -0.31),
            seed=7,
            sway=1.2,
        ),
        wear=wear_broad,
        face="man",
        hair="short",
        beard="full",
    ),
    Person(
        name="child",
        body=Body(
            height=1.0,
            width=0.94,
            head=1.3,
            legs=0.9,
            left="staff",
            gaze=(-0.28, 0.2),
            tilt=(0.016, 0.01),
            carry=(-0.205, -0.345),
            seed=8,
            sway=1.3,
        ),
        wear=wear_child,
        face="child",
        hair="cap",
    ),
    Person(
        name="hat",
        body=Body(
            height=0.97,
            lean=0.12,
            left="hang",
            gaze=(0.24, 0.02),
            tilt=(-0.016, 0.008),
            carry=(-0.39, -0.28),
            seed=9,
        ),
        wear=wear_hat,
        face="man",
        hair="cap",
        beard="stub",
        hat=True,
        shins=True,
    ),
    Person(
        name="shawl",
        body=Body(
            height=0.93,
            width=0.92,
            bulk=1.02,
            lean=0.1,
            left="clasp",
            gaze=(-0.26, 0.0),
            tilt=(0.008, 0.012),
            carry=(-0.36, -0.33),
            seed=10,
            sway=1.2,
        ),
        wear=wear_shawl,
        face="woman",
        hair="bun",
    ),
]
# the one who is led by the hand
SMALL: Final[Person] = Person(
    name="small",
    body=Body(height=1.0, width=0.94, head=1.28, legs=0.9, left="hang", gaze=(-0.25, 0.1), seed=11, sway=1.4),
    wear=wear_small,
    face="child",
    hair="cap",
    led=True,
)
NAMES: Final[list[str]] = [w.name for w in WHO]
CHILD: Final[float] = 0.667
CHILD_AT: Final[F64] = np.array([0.455, 0.02, 0.0])
# dye slot of every piece: 0 cloak 1 second 2 robe 3 accent
DYE: Final[dict[str, int]] = {
    "yoke": 2,
    "cloak": 0,
    "hood": 0,
    "poncho": 0,
    "mantle": 1,
    "robe": 2,
    "bodice": 2,
    "sleeveR": 2,
    "sleeveL": 2,
    "scarf": 3,
    "shawl": 3,
    "veil": 3,
}
# which colour carries the figure
SOLO: Final[dict[str, dict[str, int]]] = {
    "mantle": {"mantle": 0, "cloak": 1},
    "mother": {"mantle": 0},
    "hat": {"mantle": 0},
    "small": {"mantle": 0, "hood": 0},
}

def version() -> str:
    h = hashlib.md5()
    for n in ("crowd_sim", "crowd_body", "crowd_cloth", "crowd_wardrobe", "crowd_parts"):
        h.update(open(f"{HERE}/{n}.py", "rb").read())
    return h.hexdigest()[:10]

def folder() -> str:
    return f"{HERE}/_cache/crowd_{version()}"

# ================================================================= meshes of a drawing
@dataclass(frozen=True, slots=True)
class Cloth:
    """The clothes of one level, bound to the simulated ones."""

    index: Ints  # three particles of every vertex
    weight: F32
    uv: F64
    piece: Ints
    dye: Ints
    faces: Ints
    weld: Ints  # vertex -> welded vertex
    nweld: int
    rim: Ints  # open edges
    edge: F64  # distance to the next open edge on the cloth, metres

def cloth_lod(w: Person, lod: int, fine: Sewn) -> Cloth:
    """clothes of a level bound to the simulated ones: static data and weights"""
    if lod == 0:
        s = fine
    else:
        suit = Suit()
        w.wear(suit, w.body.pose(0, walk=0, arm=0, fat=0), LODH[lod])
        s = suit.done()
    index: list[Ints] = []
    wts: list[F64] = []
    uvs: list[F64] = []
    pcs: list[Ints] = []
    faces: list[Ints] = []
    dye: list[Ints] = []
    n0 = 0
    for rc, rf in zip(s.info, fine.info):
        p = rc.panel.p
        q = rf.panel.p
        t = rf.panel.tri
        n = len(p)
        if lod == 0:
            idx: Ints = np.stack([np.arange(n)] * 3, 1)
            wt: F64 = np.tile([1.0, 0, 0], (n, 1))
        else:
            c = q[t]
            _, cand = cKDTree(c.mean(1)).query(p, k=min(24, len(t)))
            a = c[cand]
            e1 = a[:, :, 1] - a[:, :, 0]
            e2 = a[:, :, 2] - a[:, :, 0]
            d = p[:, None] - a[:, :, 0]
            det = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
            u = (d[..., 0] * e2[..., 1] - d[..., 1] * e2[..., 0]) / det
            v = (e1[..., 0] * d[..., 1] - e1[..., 1] * d[..., 0]) / det
            m = np.minimum(np.minimum(u, v), 1 - u - v)
            k = m.argmax(1)
            r = np.arange(n)
            u, v = u[r, k], v[r, k]
            wt = np.clip(np.stack([1 - u - v, u, v], 1), 0, 1)
            wt /= wt.sum(1, keepdims=True)
            idx = t[cand[r, k]]
        index.append(rf.map[idx])
        wts.append(wt)
        uvs.append(p)
        pcs.append(np.full(n, rc.id))
        # outside is outside
        faces.append((rc.panel.tri if rc.name in ("hood", "veil", "shawl") else rc.panel.tri[:, ::-1]) + n0)
        dye.append(np.full(n, {**DYE, **SOLO.get(w.name, {})}[rc.name]))
        n0 += n
    fs = np.concatenate(faces)
    g = s.weld.copy()
    e = np.concatenate([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]])
    ge = np.sort(g[e], 1)
    key = ge[:, 0].astype(np.int64) * (g.max() + 1) + ge[:, 1]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    rim = e[cnt[inv] == 1]  # open edges (seams are closed)
    uv = np.concatenate(uvs)
    pc = np.concatenate(pcs)
    dist = np.full(len(uv), 9.0)
    pins = np.unique(np.concatenate([q.particles for q in s.pins])) if s.pins else np.zeros(0, int)
    free = rim[~np.isin(g[rim], pins).all(1)]
    for k in np.unique(pc):
        m = np.nonzero(pc == k)[0]
        r = free[pc[free[:, 0]] == k]
        if len(r):
            ds = np.concatenate([uv[r[:, 0]] * (1 - t) + uv[r[:, 1]] * t for t in (0, 0.33, 0.67)])
            dist[m] = cKDTree(ds).query(uv[m])[0]
    return Cloth(
        index=np.concatenate(index),
        weight=np.concatenate(wts).astype(np.float32),
        uv=uv,
        piece=pc,
        dye=np.concatenate(dye),
        faces=fs,
        weld=g,
        nweld=int(g.max()) + 1,
        rim=free,
        edge=dist,
    )

def normals(vs: Floats, fs: Ints, weld: Ints | None = None, n: int | None = None) -> F64:
    a = np.cross(vs[fs[:, 1]] - vs[fs[:, 0]], vs[fs[:, 2]] - vs[fs[:, 0]])
    g = fs if weld is None else weld[fs]
    n = n or len(vs)
    ns = np.zeros((n, 3))
    for k in range(3):
        for c in range(3):
            ns[:, c] += np.bincount(g[:, k], a[:, c], minlength=n)
    ns /= np.linalg.norm(ns, axis=1, keepdims=True) + 1e-12
    return ns if weld is None else ns[weld]

def draped(c: Cloth, xs: Floats) -> Floats:
    """where the vertices of a level lie when the particles are at xs"""
    return (xs[c.index] * c.weight[..., None]).sum(1)

def shell(c: Cloth, xs: Floats, thick: float) -> F64:
    """cloth with two sides, a rounded edge and a turned-up hem that is thicker"""
    v = draped(c, xs)
    ns = normals(v, c.faces, c.weld, c.nweld)
    t = (thick * (1 + 0.75 * (1 - crowd_body.ss(c.edge, 0.020, 0.031))))[:, None] * 0.5
    r = c.rim
    o = v + ns * t
    i_ = v - ns * t
    d = v[r[:, 1]] - v[r[:, 0]]
    out = np.cross(d, ns[r[:, 0]] + ns[r[:, 1]])
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    n = len(v)
    ts = np.zeros((n, 3))
    for k in (0, 1):
        for a in range(3):
            ts[:, a] += np.bincount(r[:, k], out[:, a], minlength=n)
    ids = np.unique(r)
    ts = ts[ids]
    ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-9
    m = v[ids] + ts * t[ids] * 0.95
    return np.concatenate([o, i_, m])

class Topology(NamedTuple):
    """Triangles, what each is made of, and the vertex of the cloth that every vertex comes from."""

    faces: Ints
    stuff: Ints
    source: Ints

def shell_topo(c: Cloth) -> Topology:
    n = len(c.uv)
    r = c.rim
    ids = np.unique(r)
    j = np.searchsorted(ids, r) + 2 * n
    a, b = r[:, 0], r[:, 1]
    ja, jb = j[:, 0], j[:, 1]
    fs = np.concatenate(
        [
            c.faces,
            c.faces[:, ::-1] + n,
            np.stack([a, ja, jb], 1),
            np.stack([a, jb, b], 1),
            np.stack([ja, a + n, b + n], 1),
            np.stack([ja, b + n, jb], 1),
        ]
    )
    m: Ints = np.r_[
        np.full(len(c.faces), Stuff.CLOTH), np.full(len(c.faces), Stuff.LINING), np.full(4 * len(r), Stuff.CLOTH)
    ]
    s: Ints = np.r_[np.arange(n), np.arange(n), ids]
    return Topology(fs, m, s)

RES: Final[tuple[float, ...]] = (0.0060, 0.0160, 0.030, 0.055)

class Part(NamedTuple):
    """A rigid thing in the frame of the part of the body it sits on (a name of frames())."""

    points: F64
    faces: Ints
    stuff: Stuff
    paint: F64
    where: str

def parts_of(w: Person, lod: int, small: bool = False, act: Act = "walk") -> list[Part]:
    """rigid things of one person at a level"""
    r = RES[lod]
    o: list[Part] = []

    def put(shape: Shape, k: float, where: str, paint: Field | None = None, shift: Point = (0, 0, 0)) -> None:
        v, f = crowd_parts.mesh(shape.field, shape.lo, shape.hi, r * k, fix=2 if lod < 2 else 1)
        o.append(Part(v + np.array(shift), f, shape.stuff, paint(v) if paint else np.zeros(len(v)), where))

    skin, painted = crowd_parts.head_field(w.face)
    put(
        shape=Shape(skin, (-0.10, -0.13, -0.150), (0.10, 0.13, 0.13), Stuff.SKIN),
        k=(0.85, 0.62, 0.80, 1.0)[lod],
        where="head",
        paint=painted,
    )
    if lod < 3 or w.name in ("scarf", "pack", "broad", "hat"):
        put(
            shape=Shape(crowd_parts.hair_field(w.hair), (-0.11, -0.14, -0.22), (0.11, 0.17, 0.14), Stuff.HAIR),
            k=0.9,
            where="head",
        )
    if w.beard:
        put(
            shape=Shape(crowd_parts.beard_field(w.beard), (-0.10, -0.14, -0.25), (0.10, 0.06, 0.03), Stuff.HAIR),
            k=(0.8, 0.55, 0.8, 1.0)[lod],
            where="head",
        )
    if lod < 2:
        ey = crowd_parts.FEATURES[w.face].eyes

        def eyes(xs: F64) -> F64:
            return np.minimum(
                crowd_parts.ball(xs, (0.0305, -0.0715, 0.0055 + ey), 0.0127),
                crowd_parts.ball(xs, (-0.0305, -0.0715, 0.0055 + ey), 0.0127),
            )

        def pupils(vs: F64) -> F64:
            return (np.hypot(np.abs(vs[:, 0]) - 0.0295, vs[:, 2] - 0.0045 - ey) < 0.0062).astype(float)

        put(
            shape=Shape(eyes, (-0.05, -0.09, -0.012 + ey), (0.05, -0.05, 0.022 + ey), Stuff.EYE),
            k=0.42 if lod == 0 else 0.5,
            where="head",
            paint=pupils,
        )
    if w.hat:
        v_, f_, m_ = crowd_parts.hat_mesh(lod)
        o.append(Part(v_, f_, m_, np.hypot(v_[:, 0], v_[:, 1]) / 0.25, "hat"))
    if lod < 3:

        def rest(side: int) -> Shape:
            return Shape(crowd_parts.rest_field(side), (-0.06, -0.08, -0.18), (0.05, 0.06, 0.06), Stuff.SKIN)

        closed = 0.55 if lod == 0 else 0.62
        if not small:
            grip = Shape(crowd_parts.grip_field(-1), (-0.07, -0.06, -0.07), (0.06, 0.13, 0.07), Stuff.SKIN)
            put(grip, closed, "gripR")
        else:
            put(rest(-1), 0.6, "restR")
        if w.body.left == "child" or (w.body.left == "hang" and act == "walk"):
            put(rest(1), 0.6, "restL")
        else:
            grip = Shape(crowd_parts.grip_field(1), (-0.06, -0.06, -0.07), (0.07, 0.13, 0.07), Stuff.SKIN)
            put(grip, closed, "gripL")
    for s in "RL":
        put(
            shape=Shape(crowd_parts.boot_field(), (-0.07, -0.20, -0.09), (0.07, 0.09, 0.16), Stuff.BOOT),
            k=0.85 if lod < 2 else 1.0,
            where="boot" + s,
        )
    if w.shins and lod < 3:
        for s in "RL":
            put(
                shape=Shape(crowd_parts.shin_field(0.40), (-0.08, -0.08, -0.41), (0.08, 0.08, 0.01), Stuff.SACK),
                k=1.0,
                where="shin" + s,
            )
    if w.pack:
        for shape in crowd_parts.pack_parts()[: 3 if lod < 2 else 2]:
            put(shape, 1.1 if lod < 2 else 1.0, "chest", shift=(0, 0.128, 0))
    if w.basket and lod < 3:
        for shape in crowd_parts.basket_parts()[: 3 if lod < 2 else 1]:
            put(shape, 0.75 if lod == 0 else 0.8, "basket")
    if w.cane and lod < 3:
        for shape in crowd_parts.cane_parts(0.98):
            put(shape, 0.9 if lod < 2 else 0.8, "cane")
    return o

def frames(b: Body, o: Pose, lod: int = 0) -> dict[str, Frame]:
    """where the rigid parts sit in a pose"""
    u = crowd_body.unit
    h = b.height
    hd, rh = o.head
    tz = o.staff.lean

    def grip(g: F64, wr: F64, z: Row) -> Frame:
        z = u(z)
        y = wr - g
        y = u(y - z * (y @ z) + 1e-6)
        return Frame(g, np.stack([np.cross(y, z), y, z], 1))

    def along(z: F64) -> F64:
        """a frame whose +z runs along z and whose +y looks back"""
        z = u(z)
        y = np.array([0, 1.0, 0])
        y = u(y - z * (y @ z))
        return np.stack([np.cross(y, z), y, z], 1)

    held: Row = (0.25, -0.2, 1)
    if b.left == "staff" or o.up > 0.3:
        held = tz
    elif o.cane:
        held = o.cane.top - o.cane.foot
    out = {
        "head": Frame(hd + (np.array([0, -0.012, -0.012]) if lod == 3 else 0), rh * b.head * (1, 1, 0.95, 0.84)[lod]),
        "chest": o.chest,
        "hat": Frame(hd + rh @ np.array([0, 0.012, 0.088]) * b.head, rh @ crowd_body.rot("x", -0.10)),
        "gripR": grip(o.grip_r, o.arm_r.wrist, tz),
        "gripL": grip(o.grip_l, o.arm_l.wrist, held),
    }
    for s, arm, leg in (("R", o.arm_r, o.legs[0]), ("L", o.arm_l, o.legs[1])):
        out["rest" + s] = Frame(arm.wrist, along(arm.elbow - arm.wrist) * h**0.5)
        out["boot" + s] = Frame(leg.foot, crowd_body.rot("z", leg.turn) @ crowd_body.rot("x", leg.pitch) * h)
        out["shin" + s] = Frame(leg.knee, along(leg.knee - leg.foot))
    if o.cane:
        out["cane"] = Frame(o.cane.foot, crowd_body.frame_to(o.cane.top - o.cane.foot, (0, -1, 0)))
    _s, e, w = o.arm_l
    out["basket"] = Frame(e * 0.45 + w * 0.55 + np.array([0.01, -0.01, -0.150]), crowd_body.rot("z", 0.5))
    return out

class Strip(NamedTuple):
    points: F64
    faces: Ints
    uv: F64

def sash(b: Body, lod: int, wd: float = 0.058) -> list[Strip]:
    """a cloth belt with a knot and two ends, in the frame of the waist"""
    n = (40, 20, 10, 8)[lod]
    a = np.linspace(0, 2 * PI, n, endpoint=False)
    k = b.bulk
    rows: list[F64] = []
    for z, r in ((-0.5, 0.000), (-0.42, 0.011), (-0.12, 0.014), (0.10, 0.0125), (0.40, 0.012), (0.5, 0.000)):
        rows.append(
            np.stack(
                [
                    (0.166 * k + r) * np.sin(a),
                    0.004 + ((0.1300 - 0.0130 * np.cos(a)) * k + r) * np.cos(a),
                    -0.062 + z * wd + 0.006 * np.sin(a * 2 + 1) + 0 * a,
                ],
                1,
            )
        )
    vs = np.concatenate(rows)
    i = np.arange(5)[:, None] * n + np.arange(n)[None]
    j = np.arange(5)[:, None] * n + (np.arange(n)[None] + 1) % n
    fs = np.concatenate([np.stack([i, j + n, j], -1).reshape(-1, 3), np.stack([i, i + n, j + n], -1).reshape(-1, 3)])
    uv = np.concatenate([np.stack([a * 0.15, np.full(n, z * wd)], 1) for z in (-0.5, -0.42, -0.12, 0.1, 0.4, 0.5)])
    o = [Strip(vs, fs, uv)]
    if lod < 2:
        for sg, l_, x0 in ((1, 0.34, 0.030), (-1, 0.27, 0.052)):
            t = np.linspace(0, 1, 9)
            c = np.stack(
                [
                    x0 + 0.012 * sg * t + 0.010 * np.sin(t * 5),
                    -0.004 - (0.143 * k + 0.020) - 0.030 * t**0.6 - 0.02 * t,
                    -0.062 - l_ * t,
                ],
                1,
            )
            w_ = 0.012 + 0.020 * np.clip(t * 3, 0, 1)
            f = np.array([[-1, -0.10], [-0.35, 0.16], [0.35, -0.12], [1, 0.10]])
            vs = (
                c[:, None]
                + np.stack(
                    [
                        f[None, :, 0] * w_[:, None],
                        -0.022 * f[None, :, 1] + 0 * w_[:, None],
                        0 * f[None, :, 0] * w_[:, None],
                    ],
                    -1,
                )
            ).reshape(-1, 3)
            i = np.arange(8)[:, None] * 4 + np.arange(3)[None]
            fs = np.concatenate(
                [np.stack([i, i + 1, i + 5], -1).reshape(-1, 3), np.stack([i, i + 5, i + 4], -1).reshape(-1, 3)]
            )
            o.append(
                Strip(
                    points=np.concatenate([vs, vs + np.array([0, 0.004, 0])]),
                    faces=np.concatenate([fs, fs[:, ::-1] + len(vs)]),
                    uv=np.concatenate([np.stack([np.tile(f[:, 0] * 0.03, 9), np.repeat(t * l_, 4)], 1)] * 2),
                )
            )
        g = np.linspace(0, 2 * PI, 9)[:-1]
        t = np.linspace(0, PI, 6)
        vs = np.concatenate(
            [
                np.stack(
                    [
                        0.040 + 0.027 * np.sin(q) * np.cos(g),
                        -(0.145 * k + 0.022) + 0.019 * np.sin(q) * np.sin(g),
                        np.full(8, -0.060 + 0.022 * math.cos(q)),
                    ],
                    1,
                )
                for q in t
            ]
        )
        i = np.arange(5)[:, None] * 8 + np.arange(8)[None]
        j = np.arange(5)[:, None] * 8 + (np.arange(8)[None] + 1) % 8
        fs = np.concatenate(
            [np.stack([i, j + 8, j], -1).reshape(-1, 3), np.stack([i, i + 8, j + 8], -1).reshape(-1, 3)]
        )
        o.append(Strip(vs, fs, vs[:, [0, 2]]))
    return o

# the cones of Body.prims() that show through the gaps, near and far; the last four are the legs
NEAR_CONES: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 18, 19, 22, 23)
FAR_CONES: Final[tuple[int, ...]] = (0, 1, 2, 4, 5, 6, 9, 18, 19, 22, 23)

def filler(b: Body, o: Pose, lod: int) -> Skin:
    """trunk and arms under the clothes (seen only through gaps), as round cones"""
    n = (14, 10, 6, 5)[lod]
    vs: list[F64] = []
    fs: list[Ints] = []
    m = 0
    cones = b.prims(o)
    ls = [cones[i] for i in (NEAR_CONES if lod < 2 else FAR_CONES)]
    a = 2 * PI * np.arange(n) / n
    q9 = 0.88 if lod < 2 else 0.74
    legs = len(ls) - 4
    for i_, (p, q, ra, rb) in enumerate(ls):
        if i_ >= legs:
            ra, rb = ra * 0.80, rb * 0.70
        g = crowd_body.frame_to(q - p)
        rg = [
            c + np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, d)], 1) @ g.T
            for c, r, d in ((p, ra * 0.3, -ra * q9), (p, ra * q9, 0), (q, rb * q9, 0), (q, rb * 0.3, rb * q9))
        ]
        vs.append(np.concatenate(rg))
        i = np.arange(3)[:, None] * n + np.arange(n)[None]
        j = np.arange(3)[:, None] * n + (np.arange(n)[None] + 1) % n
        fs.append(
            np.concatenate([np.stack([i, j, j + n], -1).reshape(-1, 3), np.stack([i, j + n, i + n], -1).reshape(-1, 3)])
            + m
        )
        m += 4 * n
    return Skin(np.concatenate(vs), np.concatenate(fs))

def _cloth_along(xs: F64, start: F64, to: F64) -> float | None:
    """how far from the start the outermost cloth near a ray lies, None where the ray meets none"""
    e = xs - start
    a = e @ to
    h = np.linalg.norm(e - a[:, None] * to, axis=1)
    m = (h < 0.024) & (a > 0) & (a < 0.24)
    return float(a[m].max()) if m.any() else None

def straps(o: Pose, xs: Floats, n: int = 20) -> Skin:
    """two broad bands from the load over the shoulders, laid on the cloth of this drawing"""
    c, r_ = o.chest
    y: F64 = (xs - c) @ r_
    vs: list[F64] = []
    fs: list[Ints] = []
    k0 = 0
    for q in (-1, 1):
        ks = np.array(
            [
                (q * 0.082, 0.170, 0.120),
                (q * 0.090, 0.110, 0.200),
                (q * 0.104, 0.010, 0.235),
                (q * 0.110, -0.095, 0.150),
                (q * 0.112, -0.140, 0.030),
                (q * 0.120, -0.135, -0.080),
            ]
        )
        u = np.linspace(0, len(ks) - 1.001, n)
        i = u.astype(int)
        w = (u - i)[:, None]
        g_1, g0, g1, g2 = [ks[np.clip(i + a, 0, len(ks) - 1)] for a in (-1, 0, 1, 2)]
        p = 0.5 * (
            2 * g0 + (g1 - g_1) * w + (2 * g_1 - 5 * g0 + 4 * g1 - g2) * w**2 + (-g_1 + 3 * g0 - 3 * g1 + g2) * w**3
        )
        p0 = np.stack([np.full(n, q * 0.088), np.full(n, 0.012), np.minimum(p[:, 2], 0.050)], 1)
        d = p - p0
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r = np.zeros(n)
        for j in range(n):
            far = _cloth_along(y, p0[j], d[j])
            r[j] = np.linalg.norm(p[j] - p0[j]) if far is None else far
        r = np.maximum(r, np.convolve(np.pad(r, 2, "edge"), np.ones(5) / 5, "valid"))
        r = np.convolve(np.pad(r, 1, "edge"), [0.25, 0.5, 0.25], "valid") + 0.0055
        p_ = p0 + d * r[:, None]
        ts: F64 = np.gradient(p_, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        ss = np.cross(ts, d)
        ss /= np.linalg.norm(ss, axis=1, keepdims=True)
        ns = np.cross(ss, ts)
        rg = np.stack(
            [
                p_ + ss * a + ns * b
                for a, b in ((-0.019, -0.004), (-0.018, 0.0022), (0, 0.0030), (0.018, 0.0022), (0.019, -0.004))
            ],
            1,
        )
        vs.append(c + rg.reshape(-1, 3) @ r_.T)
        i = np.arange(n - 1)[:, None] * 5 + np.arange(4)[None]
        f = np.concatenate(
            [np.stack([i, i + 1, i + 6], -1).reshape(-1, 3), np.stack([i, i + 6, i + 5], -1).reshape(-1, 3)]
        )
        fs.append(f + k0)
        k0 += n * 5
    return Skin(np.concatenate(vs), np.concatenate(fs))

@final
class Figure:
    """one person at one level: static topology + verts(xs, pose)"""

    def __init__(self, w: Person, lod: int, fine: Sewn, small: bool = False, act: Act = "walk") -> None:
        self.lod: int = lod
        self.small: bool = small
        self.b: Body = w.body
        self.c: Cloth = cloth_lod(w, lod, fine)
        self.thick: float = (0.0062, 0.0075, 0.0, 0.0)[lod]
        c = self.c
        if self.thick:
            f, ms, src = shell_topo(c)
        else:
            f, ms, src = c.faces, np.full(len(c.faces), Stuff.CLOTH), np.arange(len(c.uv))
        fs = [f]
        mss = [ms]
        uvs: list[F64] = [np.c_[c.uv[src], c.piece[src]]]
        dys: list[F64] = [c.dye[src].astype(float)]
        eds = [c.edge[src]]
        pts = [np.zeros(len(src))]
        k = len(src)
        self.par: list[Part] = parts_of(w, lod, small, "walk" if small else act)

        def add(
            vs: F64, f: Ints, m: Stuff, dy: float = 0, ed: float = 9, uv: F64 | None = None, pt: F64 | None = None
        ) -> None:
            nonlocal k
            fs.append(f + k)
            mss.append(np.full(len(f), m))
            uvs.append(vs if uv is None else uv)
            dys.append(np.full(len(vs), float(dy)))
            eds.append(np.full(len(vs), float(ed)))
            pts.append(np.zeros(len(vs)) if pt is None else pt)
            k += len(vs)

        for part in self.par:
            add(part.points, part.faces, part.stuff, pt=part.paint)
        self.sash: list[Strip] = sash(self.b, lod) if lod < 3 else []
        for vs, faces, uv in self.sash:
            add(
                vs=vs,
                f=faces,
                m=Stuff.CLOTH,
                dy=3 if w.name not in ("scarf", "pack") else 1,
                ed=0.05,
                uv=np.c_[uv, np.full(len(vs), 17.0)],
            )
        o = self.b.pose(0, fat=1)
        v, f = filler(self.b, o, min(lod, 3))
        add(v, f, Stuff.CLOTH, dy=2, uv=np.c_[v[:, [0, 2]], np.full(len(v), 18.0)])
        self.pack: bool = w.pack and lod < 2
        if self.pack:
            v, f = straps(o, fine.points * 0 + o.chest.at)
            add(v, f, Stuff.BOOT)
        self.lamp: list[Solid] = [] if small else crowd_parts.lamp(*LAMP, lod=lod)
        # how much higher a tall person carries the light
        self.e_: float = (self.b.height - 1) * 1.6 if w.name != "child" else 0.0
        for v, f, m in self.lamp:
            add(v, f, m, pt=(v[:, 2] - LAMP[0]) / (LAMP[1] - LAMP[0]) if m == Stuff.PAPER else None)
        self.staff: Solid | None = None
        if not small:
            t = np.linspace(0, 1, (15, 7, 3, 2)[lod])
            self.staff = crowd_parts.tube(
                ps=np.stack(
                    [
                        0.0022 * np.sin(t * 19),
                        0.0022 * np.sin(t * 13 + 1),
                        t * (LAMP[0] - (0.02 if lod < 3 else -0.01)) + 0.0,
                    ],
                    1,
                ),
                r=np.interp(t, [0, 0.04, 1], [0.0095, 0.0150, 0.0132]) + 0.0007 * np.sin(t * 70),
                w=(10, 7, 4, 3)[lod],
                stuff=Stuff.STAFF,
            )
            add(*self.staff)
        self.faces: Ints = np.concatenate(fs).astype(np.int32)
        self.stuff: Ints = np.concatenate(mss).astype(np.int16)
        self.uv: F32 = np.concatenate(uvs).astype(np.float32)
        self.dye: F32 = np.concatenate(dys).astype(np.float32)
        self.edge: F32 = np.clip(np.concatenate(eds), 0, 1).astype(np.float32)
        self.paint: F32 = np.concatenate(pts).astype(np.float32)

    def verts(self, xs: Floats, o: Pose) -> Floats:
        c = self.c
        b = self.b
        vs: list[Floats] = [shell(c, xs, self.thick) if self.thick else draped(c, xs)]
        fr = frames(b, o, self.lod)
        for part in self.par:
            p, r_ = fr[part.where]
            vs.append(p + part.points @ r_.T)
        o_, r_ = o.waist
        vs += [o_ + strip.points @ r_.T for strip in self.sash]
        vs.append(filler(b, o, min(self.lod, 3)).points)
        if self.pack:
            vs.append(straps(o, xs).points)
        if self.staff:
            x0, tz, lf = o.staff
            e_ = self.e_

            def raised(v: F64) -> F64:
                return (
                    x0
                    + np.c_[v[:, :2], np.zeros(len(v))]
                    + np.c_[
                        (v[:, 2] + lf + e_ - 1.3 * b.height) * tz[0],
                        (v[:, 2] + lf + e_ - 1.3 * b.height) * tz[1],
                        v[:, 2] + lf + e_,
                    ]
                )

            vs += [raised(solid.points) for solid in self.lamp]
            q = self.staff.points.copy()
            q[:, 2] = q[:, 2] * (1 + e_ / LAMP[0])
            vs.append(
                x0
                + np.c_[q[:, :2], np.zeros(len(q))]
                + np.c_[
                    (q[:, 2] + lf - 1.3 * b.height) * tz[0],
                    (q[:, 2] + lf - 1.3 * b.height) * tz[1],
                    q[:, 2] + lf + 0.004,
                ]
            )
        return np.concatenate(vs)

    def lampline(self, o: Pose, n: int = 8) -> F64:
        x0, tz, lf = o.staff
        z = np.linspace(LAMP[0] + 0.03, LAMP[1] - 0.03, n) + lf + self.e_
        h = self.b.height
        return np.stack([x0[0] + (z - 1.3 * h) * tz[0], x0[1] + (z - 1.3 * h) * tz[1], z], 1)

# ================================================================= simulation and baking
def show_face(w: Person, ss: Sewn, drawings: F32, poses: Sequence[Pose]) -> F32:
    """a hood that has slid down over the eyes is pushed back, as anybody does who wants to see: its edge turns up
    round the ears until it lies just over the brows, the rest of the hood gives way, less and less down to the nape.
    Nobody in a front row may be a hood with a bare chin in it. drawings (n, particles, 3) -> the same, changed"""
    rec = next((r for r in ss.info if r.name == "hood"), None)
    if rec is None or rec.face is None or w.name == "broad":
        return drawings  # his hood lies on his back
    ids = np.unique(rec.map)
    rim = rec.map[rec.face]
    hs = w.body.head
    qs: list[F64] = []
    turns: list[float] = []
    a_, b_ = np.array([0, 0.020, 0.034]), np.array([0.0955, 0.1150, 0.1080])
    y0, z0 = 0.005, 0.0
    want = 0.036
    for x, o in zip(drawings, poses):
        hd, r_ = o.head
        q = (x[ids] - hd) @ r_ / hs
        r = (x[rim] - hd) @ r_ / hs
        m = r[(np.abs(r[:, 0]) < 0.034) & (r[:, 2] > -0.075) & (r[:, 1] < -0.075)]
        qs.append(q)
        a = np.arctan2(m[:, 2] - z0, -(m[:, 1] - y0))
        ls = np.hypot(m[:, 2] - z0, m[:, 1] - y0)
        turns.append(max(0.0, float(np.max(np.arcsin(np.clip((want - z0) / ls, -1, 1)) - a))) if len(m) else 0.0)
    ts = np.array(turns)
    for _ in range(3):
        ts = np.convolve(np.pad(ts, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    changed = drawings.copy()
    for k, (q, t, o) in enumerate(zip(qs, ts, poses)):
        if t <= 0.01:
            continue
        y, z = q[:, 1] - y0, q[:, 2] - z0
        f = np.arctan2(z, -y)
        f = np.where(f < -PI * 0.6, f + 2 * PI, f)
        w_ = (1 - crowd_body.ss(f, PI * 0.10, PI * 1.02)) * crowd_body.ss(q[:, 2], -0.150, -0.060)
        a = t * w_
        c, s = np.cos(a), np.sin(a)
        swell = 1 + 0.10 * t * np.sin(PI * np.clip(w_, 0, 1))
        y, z = (y * c + z * s) * swell, (-y * s + z * c) * swell
        p = np.stack([q[:, 0] * (1 + 0.05 * w_ * t), y + y0, z + z0], 1) - a_
        ls = np.linalg.norm(p / b_, axis=1, keepdims=True)
        p = np.where((ls < 1) & (q[:, 2:] > -0.02), p / np.maximum(ls, 0.3), p) + a_
        hd, r_ = o.head
        changed[k][ids] = hd + (p * hs) @ r_.T  # and it lies on the hair, not in it
    return changed

def raw_file(w: Person, what: Act, s: Sewn) -> str:
    h = hashlib.md5()
    for n in ("crowd_body", "crowd_cloth", "crowd_wardrobe"):
        h.update(open(f"{HERE}/{n}.py", "rb").read())
    for q in (
        repr(w.body),
        inspect.getsource(w.wear),
        inspect.getsource(simulate),
        inspect.getsource(hand_led),
        inspect.getsource(lift),
        what,
        str(H0),
        str(len(s.points)),
    ):
        h.update(q.encode())
    return f"{HERE}/_cache/crowd_cloth/{w.name}_{what}_{h.hexdigest()[:12]}.npy"

class Worn(NamedTuple):
    """A suit, where its particles are in every drawing (drawings, particles, 3), and the poses."""

    suit: Sewn
    points: F32
    poses: list[Pose]

def simulate(w: Person, what: Act, small: bool = False, log: list[str] | None = None) -> Worn:
    ss = crowd_body.ss
    g = w.body.gaze
    b = w.body if what == "walk" else replace(w.body, gaze=(g[0] * 0.22, 0.10))
    suit = Suit()
    w.wear(suit, b.pose(0, walk=0, arm=0, fat=0), 1.0)
    s = suit.done()

    def press(o: Pose, _fat: float) -> Press:
        return Press(*o.chest, (0.150, -0.255, 0.135), PACKY + 0.9 * (1 - ss(o.f, 20, 42)))

    sv = crowd_cloth.Solver(s, H0, bend=0.75e-4, press=press if w.pack else None)
    steps = 6 if small else 4
    sts, wks = 46, 58
    rec = wks + 34 if what == "walk" else 74
    keep = 12

    def pose(f: float) -> Pose:
        fat = ss(f, 2, 18)
        arm = float(np.clip((f - 20) / 20, 0, 1))
        arm = arm * arm * (3 - 2 * arm)
        a_l = float(np.clip((f - 26) / 19, 0, 1))
        a_l = a_l * a_l * (3 - 2 * a_l)
        if what == "walk":
            ph = ((f - rec) * steps / 2 / CYC) % 1
            pm = ((f - rec) * 2 / CYC) % 1
            wk = ss(f, sts, wks)
            up = 0.0
        else:
            ph = pm = 0.12 + 0.17 * (b.seed % 5)
            wk = 0.0
            up = 0.0 if f < rec else lift(2563 + f - rec)
        if w.led:
            o = hand_led(b, ph, pm, wk, arm, fat, f / 24)
        else:
            o = b.pose(
                ph=ph,
                walk=wk,
                up=up,
                arm=arm,
                fat=fat,
                t=(f - rec) * 2 * PI / CYC / 1.7 if what == "walk" else f / 24,
                arm_l=a_l,
            )
        o.up = up
        o.f = f
        return o

    n = CYC + keep if what == "walk" else NUP
    kp = raw_file(w, what, s)
    fresh = not os.path.exists(kp)
    t0 = time.time()
    if fresh:
        wind = (0.25, 1.05, 0) if what == "walk" else (0.55, 0.35, 0)
        got: list[F32] = []
        for f in range(rec + n - 1):
            ps = [(pose(f + q / 4), ss(f + q / 4, 2, 18)) for q in ((0, 1, 2, 3, 4) if f == 0 else (1, 2, 3, 4))]
            x = sv.frame(b.prims, ps, wind=wind, gust=0.35, damp=6 if f < 20 else 1.5)
            if f + 1 >= rec:
                got.append(x.copy())
        xs = np.stack(got[:n])
        os.makedirs(os.path.dirname(kp), exist_ok=True)
        np.save(f"{kp}.{os.getpid()}.npy", xs.astype(np.float32))
        os.replace(f"{kp}.{os.getpid()}.npy", kp)
    else:
        xs = np.load(kp)
    if what == "walk":
        for k in range(keep):
            u = ss(k / keep, 0, 1)
            xs[k] = xs[k + CYC] * (1 - u) + xs[k] * u
        xs = xs[:CYC]
    if log is not None and fresh:
        st = sv.stretch()
        v_ = np.linalg.norm(np.diff(xs, axis=0), axis=2)
        log.append(
            ", ".join(
                [
                    f"{w.name} {what}: {len(s.points)} points",
                    f"{time.time() - t0:.0f} s",
                    f"stretch mean {st.mean():.3f} 99.9% {np.quantile(st, 0.999):.2f}",
                    f"speed cm/frame 99% {100 * np.quantile(v_, 0.99):.1f} max {100 * v_.max():.1f}",
                ]
            )
        )
    return Worn(s, xs, [pose(rec + k) for k in range(len(xs))])

def hand_led(b: Body, ph: float, pm: float, wk: float, arm: float, fat: float, t: float) -> Pose:
    """the small one reaches up with the right hand to the hand of the grown-up (in its own size)"""
    o = b.pose(ph, walk=wk, arm=0, fat=fat, t=t)
    m = WHO[NAMES.index("mother")].body.pose(pm, walk=wk, arm=1, fat=1)
    g = (m.grip_l - CHILD_AT + np.array([0.0, 0.0, -0.02])) / CHILD
    s_ = o.arm_r.shoulder
    tg = (s_ + np.array([-0.05, -0.03, -0.55])) * (1 - arm) + g * arm
    tg = tg + np.array([-0.14, -0.22, 0]) * math.sin(PI * arm)
    l1, l2 = 0.292 * (0.9 + 0.1 * o.zr), 0.262 * (0.9 + 0.1 * o.zr)
    e, wr = crowd_body.ik(s_, tg + crowd_body.unit(s_ - tg) * 0.07, l1, l2, (-0.5, 0.5, -0.4))
    o.arm_r = crowd_body.Arm(s_, e, wr)
    o.grip_r = tg
    return o

def bake(vs: Floats, fs: Ints, lamp_p: F64) -> tuple[F32, F32]:
    """vs (n,3): openness to the sky for every vertex, and light of the own lamp (strength, direction)"""
    ns = normals(vs, fs)
    points = wp.array(vs.astype("f4"), dtype=wp.vec3f, device=DEVICE)
    m = wp.Mesh(points, wp.array(fs.astype("i4").ravel(), dtype=int, device=DEVICE))
    n = len(vs)
    ao: wp.array[float] = wp.zeros(n, dtype=float, device=DEVICE)
    e: wp.array[wp.vec4f] = wp.zeros(n, dtype=wp.vec4f, device=DEVICE)
    wp.launch(
        k_bake,
        n,
        [
            m.id,
            points,
            wp.array(ns.astype("f4"), dtype=wp.vec3f, device=DEVICE),
            wp.array(lamp_p.astype("f4"), dtype=wp.vec3f, device=DEVICE),
            len(lamp_p),
            ao,
            e,
        ],
        device=DEVICE,
    )
    return ao.numpy(), e.numpy()

@wp.kernel
def k_bake(
    m: wp.uint64,
    vs: wp.array[wp.vec3f],
    ns: wp.array[wp.vec3f],
    ls: wp.array[wp.vec3f],
    nl: int,
    ao: wp.array[float],
    es: wp.array[wp.vec4f],
):
    i = wp.tid()
    n = ns[i]
    p = vs[i] + n * 0.004
    st = wp.rand_init(3, i)
    a = wp.float32(0.0)
    for _k in range(48):
        d = wp.sample_unit_sphere_surface(st)
        d = wp.normalize(d + n * 1.0001)
        w = 1.0
        if d[2] < 0.0:
            w = 0.45  # the ground gives back a part of the light
        r = wp.mesh_query_ray(m, p, d, 1.6)
        if not r.result:
            a += w
    ao[i] = a / 48.0
    s = wp.vec3f(0.0, 0.0, 0.0)
    e = wp.float32(0.0)
    for k in range(nl):
        d = ls[k] - p
        far = wp.length(d)
        d = d / far
        c = wp.dot(n, d)
        c = (c + 0.12) / 1.12
        if c <= 0.0:
            continue
        r = wp.mesh_query_ray(m, p, d, far - 0.045)
        if r.result:
            continue
        q = c / (far * far) * wp.sqrt(wp.max(0.0, 1.0 - d[2] * d[2])) / float(nl)
        e += q
        s = s + d * q
    s = s / wp.max(e, 1e-6)
    es[i] = wp.vec4f(e, s[0], s[1], s[2])

def quant(ps: Floats) -> tuple[Ints, F64]:
    """points (drawings, n, 3) as 16-bit numbers; lowest corner and size of a step"""
    lo = ps.min((0, 1))
    sc = (ps.max((0, 1)) - lo) / 65535.0
    return np.round((ps - lo) / sc).astype(np.uint16), np.r_[lo, sc].astype(np.float64)

def build_one(name: str, what: Act, d: str, log: list[str]) -> None:
    """simulate, dress all four levels, bake, write <name>_<what>.npz"""
    w = WHO[NAMES.index(name)]
    s, xs, o_all = simulate(w, what, log=log)
    led = simulate(SMALL, what, small=True, log=log) if w.leads else None
    xf = show_face(w, s, xs, o_all)
    out: dict[str, Floats | Ints] = {}
    for lod in range(4):
        g = Figure(w, lod, s, act=what)
        g2 = Figure(SMALL, lod, led.suit, small=True) if led else None
        vs: list[Floats] = []
        open_: list[F32] = []
        lit: list[F32] = []
        fs, m = g.faces, g.stuff
        uv, dye, edge, paint = g.uv, g.dye, g.edge, g.paint
        # the walkers near the lens show their backs: their hoods stay as they fell
        xl = xf if (what == "raise" or lod >= 2) else xs
        if g2:
            u2 = g2.uv * np.array([CHILD, CHILD, 1], np.float32)
            u2[:, 2] += 40
            fs = np.concatenate([fs, g2.faces + len(uv)])
            m = np.r_[m, g2.stuff]
            uv = np.concatenate([uv, u2])
            dye = np.r_[dye, g2.dye + 4]
            edge = np.r_[edge, g2.edge * CHILD]
            paint = np.r_[paint, g2.paint]
        for k, (x, o) in enumerate(zip(xl, o_all)):
            v = g.verts(x, o)
            if g2 and led:
                v = np.concatenate([v, CHILD_AT + g2.verts(led.points[k], led.poses[k]) * CHILD])
            occ = fs[~np.isin(m, (Stuff.PAPER, Stuff.CAPS, Stuff.STAFF))]
            a, e = bake(v, occ, g.lampline(o))
            vs.append(v)
            open_.append(a)
            lit.append(e)
        q, sc = quant(np.stack(vs))
        es = np.stack(lit)
        out[f"F{lod}"] = fs.astype(np.int32)
        out[f"M{lod}"] = m.astype(np.int8)
        out[f"uv{lod}"] = uv
        out[f"dye{lod}"] = dye.astype(np.int8)
        out[f"edge{lod}"] = edge
        out[f"paint{lod}"] = paint
        out[f"P{lod}"] = q
        out[f"S{lod}"] = sc
        out[f"A{lod}"] = np.round(np.clip(np.stack(open_), 0, 1) * 255).astype(np.uint8)
        out[f"E{lod}"] = np.round(np.sqrt(np.clip(es[..., 0] / 16, 0, 1)) * 65535).astype(np.uint16)
        out[f"D{lod}"] = np.round(np.clip(es[..., 1:], -1, 1) * 127).astype(np.int8)
        log.append(f"   level {lod}: {len(uv)} vertices, {len(fs)} triangles")
        if lod == 3:
            out["lamp"] = np.stack([g.lampline(o, 2) for o in o_all]).astype(np.float32)
    tmp = f"{d}/{name}_{what}.{os.getpid()}.npz"
    np.savez(tmp, allow_pickle=True, **out)
    os.replace(tmp, f"{d}/{name}_{what}.npz")

def build(names: Sequence[str] = NAMES, acts: Sequence[Act] = ("walk", "raise")) -> str:
    d = folder()
    os.makedirs(d, exist_ok=True)
    todo: list[tuple[str, Act]] = [(n, a) for a in acts for n in names if not os.path.exists(f"{d}/{n}_{a}.npz")]
    if todo:
        gpuslot.take(need=1500)
        for n, a in todo:
            log: list[str] = []
            t = time.time()
            build_one(n, a, d, log)
            say("\n".join(log))
            say(f"{n} {a} ready after {time.time() - t:.0f} s")
    return d

if __name__ == "__main__":
    given = sys.argv[1:]
    if "--build" in given:
        given = given[given.index("--build") + 1 :]
    every: tuple[Act, ...] = ("walk", "raise")
    say(build([a for a in given if a in NAMES] or NAMES, [a for a in every if a in given] or every))
