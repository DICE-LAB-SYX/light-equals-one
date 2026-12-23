from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import ctypes
from dataclasses import dataclass, field
from functools import cache
import json
import math
import os
import time
from typing import Final, Literal, NamedTuple, Protocol, final, overload

from char.lib import rig as _rig
from char.lib.gain import Gain, Gains
from common.bl import fill, pose, read, scene, skeleton
from common.kinds import F32, F64, U8, Bools, Floats, Ints, Point, Row, Texts, Vec, xyz
from common.say import say

import bpy
import numpy as np

# wind(t seconds, x (n,3)) -> acceleration m/s2 (n,3)
type Air = Callable[[float, F64], F64]
# points (n,3) -> height of the floor below them
type Ground = Callable[[F64], F64]
# function of the frame
type Curve = Callable[[float], float]
# shape(frame, goal (K,C,3), sim, a, b) -> (target (K,C,3), pull (K,C) 1/s2) or None: a drawn shape that some chains are
# drawn to; a, b: ends of the collider capsules now
type Drawn = Callable[[float, F64, Sim, F64, F64], tuple[F64, F64] | None]

FPS: Final[float] = 24.0
G: Final[float] = 9.81

# ------------------------------------------------------------------ chain data on the armature
def chains(rig: bpy.types.Object) -> list[_rig.Chain]:
    """All chains of the rig. Falls back to the bones themselves when 'dyn' was not stored (then parents and stiffness
    are guessed)."""
    if text := rig.get("dyn"):
        return [
            _rig.Chain(
                name=c["name"],
                parent=c["parent"],
                pts=np.array(c["pts"], float),
                stiff=c["stiff"],
                damp=c["damp"],
                grav=c["grav"],
                wind=c["wind"],
                radius=c["radius"],
                group=c["group"],
                collide=c["collide"],
                curl=c["curl"],
            )
            for c in json.loads(str(text))
        ]
    ls: list[_rig.Chain] = []
    bones = skeleton(rig).bones
    names: Iterable[str] = rig.get("chains", [])
    for n in names:
        b: list[bpy.types.Bone] = []
        while f"{n}.{len(b):02d}" in bones:
            b.append(bones[f"{n}.{len(b):02d}"])
        if b:
            ls.append(
                _rig.Chain(
                    name=n,
                    parent="head" if n.startswith("hair") else "hips",
                    pts=np.array([*(xyz(x.head_local) for x in b), xyz(b[-1].tail_local)], float),
                    stiff=0.1,
                    damp=0.05,
                    grav=1.0,
                    wind=1.0,
                    radius=0.015,
                    group=n.split("#")[0] if "#" in n else None,
                    collide=True,
                    curl=0.0,
                )
            )
    say("dyn: no chain data on the rig, guessed from the bones")
    return ls

# ------------------------------------------------------------------ small vector maths (arrays, quaternions w x y z)
def _dot(a: F64, b: F64) -> F64:
    return np.einsum("...i,...i->...", a, b)

def _len(a: F64) -> F64:
    return np.sqrt(np.einsum("...i,...i->...", a, a))

def _norm(a: F64) -> F64:
    """The length of every row, as numpy works it out: rounded differently from _len."""
    return np.linalg.norm(a, axis=1)

def _pick(where: Bools, yes: F64, no: F64) -> F64:
    return np.where(where, yes, no)

def _unit(a: F64) -> F64:
    return a / (_len(a)[..., None] + 1e-12)

def _cross(a: F64, b: F64) -> F64:
    o = np.empty(np.broadcast_shapes(a.shape, b.shape))
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    o[..., 0] = a1 * b2 - a2 * b1
    o[..., 1] = a2 * b0 - a0 * b2
    o[..., 2] = a0 * b1 - a1 * b0
    return o

def qmul(a: F64, b: F64) -> F64:
    o = np.empty(np.broadcast_shapes(a.shape, b.shape))
    w, x, y, z = (a[..., i] for i in range(4))
    ws, xs, ys, zs = (b[..., i] for i in range(4))
    o[..., 0] = w * ws - x * xs - y * ys - z * zs
    o[..., 1] = w * xs + x * ws + y * zs - z * ys
    o[..., 2] = w * ys - x * zs + y * ws + z * xs
    o[..., 3] = w * zs + x * ys - y * xs + z * ws
    return o

def qrot(q: F64, v: F64) -> F64:
    u = q[..., 1:]
    t = 2 * _cross(u, v)
    return v + q[..., :1] * t + _cross(u, t)

def qinv(q: F64) -> F64:
    return q * np.array([1.0, -1, -1, -1])

def qbetween(a: F64, b: F64) -> F64:
    """Smallest rotation taking unit a to unit b."""
    c = _dot(a, b)
    o = np.empty((*c.shape, 4))
    o[..., 0] = 1 + c
    o[..., 1:] = _cross(a, b)
    bad = o[..., 0] < 1e-6
    if bad.any():
        p = _cross(a, np.where(np.abs(a[..., :1]) < 0.8, np.array([1.0, 0, 0]), np.array([0, 1.0, 0])))
        o[bad] = np.concatenate([np.zeros((*p.shape[:-1], 1)), p], -1)[bad]
    return _unit(o)

def qmat(q: F64) -> F64:
    w, x, y, z = (q[..., i] for i in range(4))
    m = np.empty((*q.shape[:-1], 3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m

def matq(m: Floats) -> F64:
    m = np.asarray(m, float)
    t = np.stack(
        [
            1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
            1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ],
        -1,
    )
    i = np.asarray(t.argmax(-1))
    a = m[..., 2, 1] - m[..., 1, 2]
    b = m[..., 0, 2] - m[..., 2, 0]
    c = m[..., 1, 0] - m[..., 0, 1]
    d = m[..., 0, 1] + m[..., 1, 0]
    e = m[..., 0, 2] + m[..., 2, 0]
    f = m[..., 1, 2] + m[..., 2, 1]
    qs = np.stack(
        [
            np.stack([t[..., 0], a, b, c], -1),
            np.stack([a, t[..., 1], d, e], -1),
            np.stack([b, d, t[..., 2], f], -1),
            np.stack([c, e, f, t[..., 3]], -1),
        ],
        -2,
    )
    return _unit(np.take_along_axis(qs, i[..., None, None], -2)[..., 0, :])

def smooth(x: F64) -> F64:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def ramp(x: float) -> float:
    """smooth() for one number."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)

# ------------------------------------------------------------------ inner loops in C
CORE: Final[int] = 20
HERE: Final[str] = os.path.dirname(os.path.abspath(__file__))

@cache
def _library() -> ctypes.CDLL:
    p = os.path.join(HERE, f"dyn_core_{CORE}.dll")
    d = ctypes.CDLL(p)
    if (v := d.dc_version()) != CORE:
        raise RuntimeError(f"{p} is version {v}: build it again (dyn_core.bat {CORE})")
    return d

def core(name: str, *a: float | Floats | Ints | U8 | None) -> None:
    """Call dc_<name> of dyn_core_<CORE>.dll. Arrays go over as addresses: they must be contiguous, float64 / int32."""
    getattr(_library(), "dc_" + name)(
        *[
            ctypes.c_void_p(x.ctypes.data)
            if isinstance(x, np.ndarray)
            else ctypes.c_void_p(None)
            if x is None
            else ctypes.c_double(x)
            if isinstance(x, float)
            else ctypes.c_int(x)
            for x in a
        ]
    )

def i32(a: Row | Ints) -> Ints:
    return np.ascontiguousarray(a, np.int32)

def f64(a: Row) -> F64:
    return np.ascontiguousarray(a, np.float64)

# ------------------------------------------------------------------ body: contacts and sampling
class Capsule(NamedTuple):
    """Ends a and b in the rest pose (armature space), radius at a and b; soft: how much of the way it pushes a cloth
    per step, None = as hard as a body."""

    name: str
    bone: str
    a: Point
    b: Point
    ra: float
    rb: float
    soft: float | None = None

def _side(
    n: str, bone: str, a: Point, b: Point, ra: float, rb: float, soft: float | None = None
) -> tuple[Capsule, Capsule]:
    return (
        Capsule(f"{n}.L", f"{bone}.L", (1 * a[0], a[1], a[2]), (1 * b[0], b[1], b[2]), ra, rb, soft),
        Capsule(f"{n}.R", f"{bone}.R", (-1 * a[0], a[1], a[2]), (-1 * b[0], b[1], b[2]), ra, rb, soft),
    )

# The list names what may be touched (dyn.bake(colliders=[...]) with some left out); the shapes themselves come from the
# distance fields, only the petticoat is made of these capsules
COLLIDERS: Final[list[Capsule]] = [
    Capsule("skull", "head", (0, 0.026, 1.625), (0, 0.002, 1.60), 0.098, 0.094),
    Capsule("jaw", "head", (0, -0.02, 1.565), (0, -0.052, 1.522), 0.062, 0.034),
    Capsule("neck", "neck", (0, 0.012, 1.41), (0, 0.006, 1.51), 0.056, 0.044),
    Capsule("shoulders", "chest", (-0.095, 0.012, 1.372), (0.095, 0.012, 1.372), 0.064, 0.064),
    Capsule("chest", "chest", (0, 0.004, 1.33), (0, 0.002, 1.21), 0.108, 0.092),
    *_side("bust", "chest", (0.048, -0.05, 1.29), (0.040, -0.045, 1.24), 0.058, 0.055),
    Capsule("waist", "spine", (0, 0.0, 1.21), (0, 0.003, 1.07), 0.086, 0.09),
    Capsule("pelvis", "hips", (0, 0.005, 1.07), (0, 0.006, 0.96), 0.092, 0.108),
    *_side("upperarm", "upperarm", (0.128, 0.010, 1.398), (0.196, 0.014, 1.130), 0.052, 0.060),
    *_side("forearm", "forearm", (0.196, 0.014, 1.130), (0.272, -0.006, 0.925), 0.050, 0.040),
    *_side("hand", "hand", (0.272, -0.006, 0.925), (0.330, -0.018, 0.835), 0.032, 0.018),
    *_side("thigh", "thigh", (0.062, 0.005, 0.95), (0.056, 0.0, 0.52), 0.088, 0.066),
    *_side("shin", "shin", (0.056, 0.0, 0.52), (0.048, 0.016, 0.095), 0.062, 0.046),
    *_side("foot", "foot", (0.048, 0.03, 0.06), (0.050, -0.105, 0.03), 0.048, 0.036),
    # petticoat: soft shells round the legs that carry the skirt with every step
    *_side("petti_t", "thigh", (0.058, 0.0, 0.80), (0.050, -0.01, 0.52), 0.120, 0.180, soft=0.06),
    *_side("petti_s", "shin", (0.050, -0.01, 0.52), (0.045, 0.0, 0.20), 0.180, 0.190, soft=0.03),
]
# distance field -> the capsule that stands for it
FIELD: Final[dict[str, str]] = {
    "head": "skull",
    "neck": "neck",
    "chest": "chest",
    "spine": "waist",
    "hips": "pelvis",
    "shoulder": "shoulders",
    "x_arm": "shoulders",
    "upperarm": "upperarm",
    "x_elb": "upperarm",
    "forearm": "forearm",
    "hand": "hand",
    "thigh": "thigh",
    "shin": "shin",
    "foot": "foot",
}
# arms push first, the trunk has the last word
ORDER: Final[tuple[str, ...]] = (
    "hand",
    "forearm",
    "x_elb",
    "upperarm",
    "x_arm",
    "foot",
    "shin",
    "thigh",
    "shoulder",
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
)

@final
@dataclass(frozen=True, slots=True)
class Fields:
    """One distance field per bone: origin, size (n, 3) and place in `d` (metres), all with the same step h. wide: how
    far the edges of a lock lie from its middle, over: how far the outer cloth lies above a rib, twelve values each."""

    bones: list[str]
    org: F64
    n: Ints
    off: Ints
    h: float
    d: F32
    wide: dict[str, F64]
    over: dict[str, F64]

@cache
def fields() -> Fields:
    zs = np.load(os.path.join(HERE, "dyn_body.npz"))
    q = [str(b) for b in zs["bones"]]
    o = sorted(range(len(q)), key=lambda i: ORDER.index(q[i].split(".")[0]))
    names = [str(c) for c in zs["chains"]]
    return Fields(
        bones=[q[i] for i in o],
        org=f64(zs["org"][o]),
        n=i32(zs["n"][o]),
        off=i32(zs["off"][:-1][o]),
        h=float(zs["h"]),
        d=np.ascontiguousarray(zs["d"].astype(np.float32) * 1e-4),
        wide={c: w.astype(float) for c, w in zip(names, zs["wide"])},
        over={c: w.astype(float) for c, w in zip(names, zs["over"])},
    )

@final
class Body:
    """Samples the animated armature once per frame, then gives rigid transforms at any substep."""

    def __init__(self, rig: bpy.types.Object, bones: list[str]) -> None:
        self.rig: bpy.types.Object = rig
        self.names: list[str] = list(bones)
        self.i: dict[str, int] = {n: k for k, n in enumerate(self.names)}
        self.rest: Floats = np.array([np.array(skeleton(rig).bones[n].matrix_local) for n in self.names])
        self.h0: Floats = self.rest[:, :3, 3].copy()
        self.ri: Floats = np.linalg.inv(self.rest)
        self.palm: dict[str, F64] = {
            f"hand.{q}": np.array([m * 0.318, -0.012, 0.842]) for q, m in (("L", 1), ("R", -1))
        }
        # filled by sample: matrix of the rig, its scale, turn and head of every bone, per frame
        self.world: F64 = np.empty((0, 4, 4))
        self.scale: float = 1.0
        self.turn: F64 = np.empty((0, len(self.names), 4))
        self.head: F64 = np.empty((0, len(self.names), 3))

    def sample(self, frames: Ints) -> None:
        sc = scene()
        keep = sc.frame_current
        hid: list[bpy.types.Object] = []
        for o in sc.objects:
            if (
                o is not self.rig
                and o.type in ("MESH", "CURVE", "CURVES", "VOLUME", "FONT", "SURFACE", "META", "POINTCLOUD")
                and not o.hide_viewport
            ):
                o.hide_viewport = True
                hid.append(o)
        pb = [pose(self.rig).bones[n] for n in self.names]
        ms = np.empty((len(frames), len(pb), 4, 4))
        ws = np.empty((len(frames), 4, 4))
        try:
            for j, f in enumerate(frames):
                fi = math.floor(f)
                sc.frame_set(int(fi), subframe=float(f - fi))
                ws[j] = np.array(self.rig.matrix_world)
                for k, b in enumerate(pb):
                    ms[j, k] = np.array(b.matrix)
        finally:
            for o in hid:
                o.hide_viewport = False
            sc.frame_set(keep)
        self.world = ws
        self.scale = float(np.cbrt(np.linalg.det(ws[0, :3, :3])))
        d: F64 = ws[:, None] @ ms @ self.ri[None]
        r = d[..., :3, :3] / self.scale
        self.turn = matq(r)
        self.head = np.einsum("fbij,bj->fbi", d[..., :3, :3], self.h0) + d[..., :3, 3]
        for j in range(1, len(self.turn)):
            fl = _dot(self.turn[j], self.turn[j - 1]) < 0
            self.turn[j][fl] *= -1

    def substeps(self, n: int) -> tuple[F64, F64, F64]:
        """Cubic interpolation in time: Q (S+1,B,4), R (S+1,B,3,3), T (S+1,B,3); a scaled rest point p maps to R p +
        T."""

        def up(arr: F64) -> F64:
            fs = len(arr)
            p = (
                np.concatenate([2 * arr[:1] - arr[1:2], arr, 2 * arr[-1:] - arr[-2:-1]])
                if fs > 1
                else np.concatenate([arr] * 3)
            )
            u = np.arange((fs - 1) * n + 1) / n
            i = np.minimum(u.astype(int), max(fs - 2, 0))
            f = (u - i).reshape((-1,) + (1,) * (arr.ndim - 1))
            a, b, c, d = p[i], p[i + 1], p[i + 2], p[np.minimum(i + 3, fs + 1)]
            return 0.5 * (2 * b + (-a + c) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (-a + 3 * b - 3 * c + d) * f**3)

        q = _unit(up(self.turn))
        h = up(self.head)
        r = qmat(q)
        return q, r, h - np.einsum("sbij,bj->sbi", r, self.h0 * self.scale)

# ------------------------------------------------------------------ wind
@final
class Wind:
    """Callable wind(t seconds, x (n,3)) -> acceleration m/s2. Steady part + gusts that travel with the wind +
    travelling waves that run
    down hanging cloth and out along streaming hair (this is what draws the S curves) + divergence-free turbulence +
    swirl round an axis."""

    def __init__(
        self,
        dir: Row = (1, 0, 0),
        base: float = 2.0,
        gust: float = 1.0,
        gust_t: float = 2.4,
        gust_speed: float = 3.0,
        wave: float = 1.0,
        wave_len: float = 1.6,
        wave_speed: float = 1.4,
        turb: float = 0.4,
        lift: float = 0.0,
        billow: float = 0.0,
        swirl: float = 0.0,
        center: Row | Callable[[float], Row] | None = None,
        seed: int = 0,
        k: float = 1.0,
    ) -> None:
        self.d: F64 = np.array(dir, float)
        self.d /= np.linalg.norm(self.d) + 1e-9
        self.base: float = base
        self.gust: float = gust
        self.gust_t: float = gust_t
        self.gust_speed: float = gust_speed
        self.wave: float = wave
        self.wave_len: float = wave_len
        self.wave_speed: float = wave_speed
        self.turb: float = turb
        self.lift: float = lift
        self.billow: float = billow
        self.swirl: float = swirl
        self.k: float = k
        self.center: Row | Callable[[float], Row] | None = center
        r = np.random.default_rng(seed)
        self.ph: F64 = r.random((6,)) * 6.283
        self.v: F64 = r.random(64)
        a = np.array([0, 0, 1.0])
        self.n2: F64 = np.cross(self.d, a)
        self.n2 = self.n2 / np.linalg.norm(self.n2) if np.linalg.norm(self.n2) > 0.1 else np.array([1.0, 0, 0])
        self.n1: F64 = np.cross(self.n2, self.d)
        w = self.d * 0.8 - a * 0.75
        self.kw: F64 = w / np.linalg.norm(w)
        ks = r.normal(size=(7, 3))
        ks /= np.linalg.norm(ks, axis=1, keepdims=True)
        across = np.cross(ks, r.normal(size=(7, 3)))
        self.gust_axes: F64 = across / np.linalg.norm(across, axis=1, keepdims=True) / 2.0
        self.gust_waves: F64 = ks * (2 * np.pi / (0.80 + 1.3 * r.random((7, 1))))
        self.gust_speeds: F64 = 1.2 + 2.6 * r.random(7)
        self.gust_phases: F64 = r.random(7) * 6.283

    def noise(self, x: F64) -> F64:
        i = np.floor(x).astype(int)
        f = x - i
        f = f * f * (3 - 2 * f)
        return self.v[i % 64] * (1 - f) + self.v[(i + 1) % 64] * f

    def strength(self, t: float, xs: F64) -> F64:
        """Gust envelope 0..1 at time t (a gust front travels with the wind)."""
        x = t / self.gust_t - (xs @ self.d) / (self.gust_speed * self.gust_t)
        n = 0.72 * self.noise(x) + 0.28 * self.noise(x * 2.7 + 11.3)
        return smooth((n - 0.18) / 0.62)

    def __call__(self, t: float, xs: F64) -> F64:
        g = self.strength(t, xs)[:, None]
        a = self.d * (self.base + self.gust * g)
        th = 2 * np.pi * (xs @ self.kw - t * self.wave_speed) / self.wave_len
        am = self.wave * (0.55 + 0.45 * g[:, 0])
        a = (
            a
            + (am * np.sin(th + self.ph[0]))[:, None] * self.n1
            + (0.8 * am * np.sin(0.71 * th + self.ph[1]))[:, None] * self.n2
        )
        if self.turb:
            a = a + (self.turb * (0.6 + 0.6 * g)) * (
                np.sin(xs @ self.gust_waves.T - t * self.gust_speeds + self.gust_phases) @ self.gust_axes
            )
        if self.lift:
            a = a + np.array([0, 0, 1.0]) * (self.lift * (0.75 + 0.5 * g))
        if self.swirl or self.billow:
            at = self.center(t) if callable(self.center) else self.center
            c = np.asarray(xs.mean(0) if at is None else at, float)
            r = (xs - c) * np.array([1.0, 1, 0])
            q = _len(r)[:, None] + 0.05
            r = r / q * np.minimum(q / 0.30, 1.2)
            low = smooth((xs[:, 2].max() - 0.50 - xs[:, 2]) / 0.25)[:, None]
            # mostly below the waist: hair would wind round her
            a = (
                a
                + self.swirl * np.stack([-r[:, 1], r[:, 0], 0 * r[:, 0]], 1) * (0.12 + 0.88 * low)
                + (self.billow * (0.7 + 0.6 * g)) * r * low
            )
        return a * self.k

def calm(
    dir: Row = (1, 0.2, 0),
    k: float = 1.0,
    base: float = 0.25,
    gust: float = 0.45,
    gust_t: float = 3.2,
    wave: float = 0.40,
    wave_len: float = 1.8,
    wave_speed: float = 0.95,
    turb: float = 0.12,
    lift: float = 0.0,
) -> Wind:
    return Wind(dir, base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, k=k)

def sea_breeze(
    dir: Row = (1, 0.3, 0),
    k: float = 1.0,
    base: float = 1.5,
    gust: float = 2.2,
    gust_t: float = 2.2,
    wave: float = 1.7,
    wave_len: float = 1.6,
    wave_speed: float = 1.35,
    turb: float = 0.45,
    lift: float = 0.25,
) -> Wind:
    return Wind(dir, base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, k=k)

def strong_side(
    dir: Row = (1, 0.1, 0),
    k: float = 1.0,
    base: float = 4.6,
    gust: float = 4.2,
    gust_t: float = 1.7,
    wave: float = 3.6,
    wave_len: float = 1.5,
    wave_speed: float = 1.75,
    turb: float = 0.8,
    lift: float = 1.1,
) -> Wind:
    return Wind(dir, base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, k=k)

def updraft(
    dir: Row = (0.25, 0.15, 0),
    k: float = 1.0,
    base: float = 0.7,
    gust: float = 1.0,
    gust_t: float = 1.9,
    wave: float = 2.4,
    wave_len: float = 1.4,
    wave_speed: float = 1.5,
    turb: float = 0.7,
    lift: float = 3.5,
    billow: float = 1.6,
) -> Wind:
    return Wind(dir, base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, billow, k=k)

def storm(
    dir: Row = (1, 0.35, 0),
    k: float = 1.0,
    base: float = 6.5,
    gust: float = 8.0,
    gust_t: float = 1.15,
    wave: float = 5.2,
    wave_len: float = 1.45,
    wave_speed: float = 2.05,
    turb: float = 1.6,
    lift: float = 1.8,
) -> Wind:
    return Wind(dir, base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, k=k)

def spin(
    center: Row | Callable[[float], Row] | None = None,
    k: float = 1.0,
    base: float = 0.3,
    gust: float = 0.6,
    gust_t: float = 1.8,
    wave: float = 1.1,
    wave_len: float = 1.4,
    wave_speed: float = 1.5,
    turb: float = 0.3,
    lift: float = 1.6,
    billow: float = 6.5,
    swirl: float = 2.5,
) -> Wind:
    """center: what it turns round (by itself the middle of her), the one wind that asks for a place and no direction"""
    return Wind((0, 0, 1), base, gust, gust_t, 3.0, wave, wave_len, wave_speed, turb, lift, billow, swirl, center, k=k)

class Preset(Protocol):
    def __call__(self, dir: Row = ..., /, k: float = ...) -> Wind: ...

PRESETS: Final[dict[str, Preset]] = {
    "calm": calm,
    "sea_breeze": sea_breeze,
    "strong_side": strong_side,
    "updraft": updraft,
    "storm": storm,
    "spin": spin,
}

def mix(*keys: tuple[float, Air | None]) -> Air:
    """Cross-fade winds on the film clock: mix((0,calm()),(120,sea_breeze()),(200,storm())) - frames; None is still
    air."""
    ks = sorted(keys, key=lambda k: k[0])

    def w(t: float, xs: F64) -> F64:
        f = t * FPS
        i = max([j for j, k in enumerate(ks) if k[0] <= f] or [0])
        a = ks[i]
        b = ks[min(i + 1, len(ks) - 1)]
        u = (ramp((f - a[0]) / max(b[0] - a[0], 1e-6))) if b is not a else 0.0
        o = np.zeros_like(xs)
        if a[1] and u < 1:
            o = o + (1 - u) * a[1](t, xs)
        if b[1] and u > 0:
            o = o + u * b[1](t, xs)
        return o

    return w

# ------------------------------------------------------------------ what a take is made of
@final
@dataclass(frozen=True, slots=True)
class Lane:
    """A place on the floor that no cloth covers (a light that lies there, the point where a pen meets the paper): the
    hem stops just before it and what is too long piles up behind. The cloth stays on her side of `at`; the free lane
    runs from there in the direction of `to`, in the space of the rig's parent. fade: frames of coming and going. flat:
    the whole part that lies on the floor moves back instead of its edge alone, so the hem does not fold under."""

    at: Vec
    to: Vec
    frames: tuple[float, float]
    width: float = 0.07
    fade: float = 8.0
    flat: bool = False

@final
@dataclass(frozen=True, slots=True)
class Grab:
    """Cloth held by a hand from f0 to f1 (anim.Actor.grab stores it on the rig)."""

    bone: str
    f0: float
    f1: float
    group: str

@final
@dataclass(frozen=True, slots=True)
class Cloth:
    """How the cloth and the hair of one take are simulated.
    gain: multipliers by chain-name prefix: {'hair':Gain(stiff=.8,damp=1.2),'skirt':Gain(wind=.5)}.
    floor: height, function of points -> heights, or None. colliders: COLLIDERS without the parts that should not be
    touched. tip: how much of its curl streaming hair keeps at the ends (1 = normal, less = straighter).
    swell: factor by collider-name prefix on its radius (the petticoat shells collapse when she sits down).
    lap: 0..1 or function of the frame, for kneeling and sitting with a raised thigh: see Sim._off_thigh.
    rub: friction of cloth on the floor, share of the speed lost per quarter frame, number or function of the frame.
    petals: in a fast spin the hem opens into sixteen soft petals.
    on_twos: True / list of drawing frames: the simulation stays smooth, the keys are held.
    lead: what the body did before its first key: 'hold' stands still, 'run' keeps the velocity it has at f0, 'auto'
    decides."""

    wind: Air | None = None
    preroll: int = 48
    gain: Gains = field(default_factory=dict[str, Gain])
    floor: float | Ground | None = 0.0
    colliders: Sequence[Capsule] | None = None
    tip: float = 1.0
    swell: Mapping[str, float | Curve] = field(default_factory=dict[str, float | Curve])
    shape: Drawn | None = None
    lap: float | Curve | None = None
    rub: float | Curve = 0.0
    clear: Sequence[Lane] = ()
    petals: bool = True
    on_twos: bool | int | Sequence[int] = False
    grabs: Sequence[Grab] = ()
    lead: Literal["auto", "hold", "run"] = "auto"
    seed: int = 0
    substeps: int = 4
    iters: int = 2
    smoothing: float = 0.15
    verbose: bool = True

# ------------------------------------------------------------------ solver
# long locks: many small bones along the curve (rig.subdivided)
LONG: Final[tuple[str, str, str, str, str]] = ("hair_b", "hair_m", "hair_i", "hair_s", "hair_x")

@final
@dataclass(frozen=True, slots=True)
class Rod:
    """bend: length over which a lock bends, as share of its own length (at stiff .06); tau: damping of bends (s); tip:
    stiffness of the tip compared with the middle; cloth: the same length for ribs of the skirt (at stiff .14), cape:
    for capelet and cravat (at stiff 1);
    open: how far streaming hair draws out the curls of its ends; side: how much a curl that points against the stream
    opens; fan: how far the points at the end of a streaming lock draw in; whip: how much the air holds an end that
    flies fast; arc: smallest radius of a long lock over 2, 4 and 8 nodes; clump: how tight and how fast the locks of
    the back draw together while they stream;
    keep: what is left of the pull to the modelled shape below the ears: there only weight, bend and air move the hair;
    rest: damping against the walking body (1/s), so that a swing comes back once and is then nearly over, without
    making the hair trail more; mass: how much of its own speed a lock gives to its neighbours per quarter frame;
    swing: how much stronger than life hair / skirt, sashes and small things / capelet answer her body when it bobs,
    sways, sets off and stops. Small pushes are enlarged by it, big ones hardly (see run)."""

    bend: float = 0.105
    tau: float = 0.010
    tip: float = 0.35
    cloth: float = 0.060
    cape: float = 0.55
    open: float = 0.72
    side: float = 0.45
    fan: float = 0.66
    whip: float = 1.3
    arc: tuple[float, float, float] = (0.11, 0.14, 0.19)
    clump: tuple[float, float] = (0.55, 10.0)
    keep: float = 0.12
    rest: float = 1.3
    mass: float = 0.12
    swing: tuple[float, float, float] = (3.2, 1.3, 0.7)

ROD: Final[Rod] = Rod()

@final
@dataclass(frozen=True, slots=True)
class Surface:
    """Chains side by side that are one cloth: skirt, capelet. ids: chains in order, nv: rows of nodes that all of them
    have, ring: closed round her, sgn: which side of the normals is outside, rest: normals of the rest pose (K,C,3)."""

    name: str
    ids: Ints
    ii: Ints
    nv: int
    ring: bool
    sgn: float
    rest: F64

@final
@dataclass(frozen=True, slots=True)
class Samples:
    """Places on the chains that may touch something. Each is a weighted sum (w) of up to four nodes, ix = k*C+c or -1;
    so: offset in the rest pose that turns with link fr (-1: none), for the edges of wide locks; c: the chain."""

    ix: Ints
    w: F64
    so: F64
    fr: Ints
    c: Ints

    @property
    def n(self) -> int:
        return len(self.c)

@final
@dataclass(frozen=True, slots=True)
class _Loose:
    """Hair, ribbons, capelet against the body: radius per sample and field, and how an arm meets a lock (dc_body)."""

    at: Samples
    r: F64
    hk: U8

@final
@dataclass(frozen=True, slots=True)
class _Skirt:
    """The skirt against legs, petticoat and hands: radius per sample and field, radius of the cloth, then the capsules
    (which, how hard, how close in the rest pose) and the fields of hands and fore arms (which, how close)."""

    at: Samples
    r: F64
    rc: F64
    cap: list[int]
    cs: F64
    cgap: F64
    arm: Ints
    agap: F64

@final
@dataclass(frozen=True, slots=True)
class _Layer:
    """What lies outside a sheet stays outside it: clearance now and in still air, 1 where a lock gives way sideways,
    nearest node of the sheet."""

    at: Samples
    on: Surface
    gap: F64
    gap0: F64
    flat: F64
    near: Ints

@final
@dataclass(frozen=True, slots=True)
class _Rods:
    """The implicit bending system of all chains, factored: see dc_rods."""

    on: U8
    low: tuple[F64, F64, F64]
    first: tuple[F64, F64]
    m: F64
    b: F64
    bt: F64
    il: F64

@final
@dataclass(frozen=True, slots=True)
class _Flock:
    """Neighbours of the nodes `at` (chain c) on other locks: from start[i] to start[i+1] in nb and w; share: how much
    speed they exchange; rest: distance from the middle of the neighbours in the rest pose, close: as they are while
    the hair streams, late: how far down the lock that counts."""

    start: Ints
    nb: Ints
    w: F64
    at: Ints
    share: F64
    rest: F64
    close: F64
    c: Ints
    late: F64

@final
@dataclass(frozen=True, slots=True)
class _Clumps:
    """The thick locks of the back: nodes, their chains, how the middle line of a lock is made of them, its radius."""

    at: Ints
    c: Ints
    middle: F64
    r: F64

@final
@dataclass(frozen=True, slots=True)
class _Free:
    """A Lane in the world: the hem keeps before `at`, `way` leads along the lane, which is `long` metres."""

    at: F64
    way: F64
    long: float
    width: float
    lane: Lane

@final
@dataclass(slots=True)
class _Held:
    """A Grab and, from the moment the hand closes, the nodes it holds, how firmly, and where they lie in the hand."""

    grab: Grab
    nodes: tuple[Ints, Ints] | None = None
    w: F64 = field(default_factory=lambda: np.empty(0))
    o: F64 = field(default_factory=lambda: np.empty((0, 3)))

class _Now(NamedTuple):
    """Ends of the capsules and the frame of the running step."""

    a: F64
    b: F64
    frame: float

@final
class Sim:
    def __init__(self, rig: bpy.types.Object, how: Cloth) -> None:
        self.rig: bpy.types.Object = rig
        self.how: Cloth = how
        self.chain_list: list[_rig.Chain] = chains(rig)
        self.n: int = 2 * max(1, int(how.substeps))
        self.q: float = (4 / self.n) ** 2
        self.floor: float | Ground | None = how.floor
        rng = np.random.default_rng(how.seed)
        cs = len(self.chain_list)
        self.chain_count: int = cs
        names = [c.name for c in self.chain_list]
        idx = {n: i for i, n in enumerate(names)}
        self.num0: Ints = np.array([len(c.pts) for c in self.chain_list])
        self.sub: Ints = np.array(
            [
                2 if len(c.pts) > 2 and np.linalg.norm(np.diff(c.pts, axis=0), axis=1).mean() > 0.036 else 1
                for c in self.chain_list
            ]
        )
        pts = [
            _rig.smooth_nodes(c.pts, int(k)) if k > 1 else np.asarray(c.pts, float)
            for c, k in zip(self.chain_list, self.sub)
        ]
        self.num: Ints = i32([len(p) for p in pts])
        ks = int(self.num.max())
        self.link_count: int = ks
        bones = skeleton(rig).bones
        cols = [c for c in (COLLIDERS if how.colliders is None else how.colliders) if c.bone in bones]
        self.cols: list[Capsule] = cols
        base: list[str] = []
        self.link: Ints = np.full((cs, 2), -1)
        for i, c in enumerate(self.chain_list):
            p = c.parent or "hips"
            h, _, t = p.rpartition(".")
            if h in idx and t.isdigit():
                self.link[i] = (idx[h], int(t) * self.sub[idx[h]])  # hangs from another chain
            else:
                base.append(p)
        near = [b for b in fields().bones if b in bones]
        trunk = [n for n in ("hips", "chest", "head") if n in bones]
        self.body: Body = Body(rig, list(dict.fromkeys([*base, *(c.bone for c in cols), *near, *trunk])))

        def root(i: int) -> int:
            while self.link[i, 0] >= 0:
                i = self.link[i, 0]
            return self.body.i[self.chain_list[i].parent or "hips"]

        self.par: Ints = np.array([root(i) for i in range(cs)])
        self.dep: Ints = np.where(self.link[:, 0] >= 0)[0]
        self.sc: float = float(np.cbrt(abs(rig.matrix_world.determinant()))) or 1.0

        def pad(q: list[F64], n: int) -> F64:
            return np.stack([np.concatenate([p, np.repeat(p[-1:], n - len(p), 0)]) for p in q], 1)

        self.pos: F64 = f64(pad(pts, ks) * self.sc)
        # nodes of the solver, nodes of the rig
        self.rest_pos: F64 = pad([np.asarray(c.pts, float) for c in self.chain_list], int(self.num0.max())) * self.sc
        self.valid: Bools = np.arange(ks)[:, None] < self.num[None]
        self.lm: F64 = self.valid[1:].astype(float)
        e = self.pos[1:] - self.pos[:-1]
        self.len: F64 = f64(_len(e))
        self.t0: F64 = f64(np.where(self.lm[..., None] > 0, e / (self.len[..., None] + 1e-12), np.array([0, 0, -1.0])))
        self.m1: F64 = self.valid.astype(float)
        self.m1[0] = 0
        self.mass: F64 = np.ones((ks, cs))  # m1: 1 = free to move
        for c in range(cs):
            n = self.num[c]
            ls = self.len[: n - 1, c]
            self.mass[:n, c] = (
                np.r_[ls[0], 0.5 * (ls[1:] + ls[:-1]), 0.5 * ls[-1]]
                if n > 2
                else np.r_[ls[0], np.full(n - 1, 0.5 * ls[-1])]
            )
        # inverse masses, relative
        self.w: F64 = f64(self.m1 * np.clip((self.mass * self.valid).sum(0) / self.valid.sum(0) / self.mass, 0.5, 2.0))
        arc = np.concatenate([np.zeros((1, cs)), np.cumsum(self.len, 0)])
        u: F64 = arc / arc[-1]
        self.u: F64 = u
        self.arc: F64 = arc

        def felt(pick: Callable[[Gain], float]) -> F64:
            """one of the factors, for every chain"""
            o = np.ones(cs)
            for p, d in how.gain.items():
                for i, n in enumerate(names):
                    if n.startswith(p):
                        o[i] *= pick(d)
            return o

        self.clear: list[_Free] = []
        self.grabs: list[_Held] = []
        self.grabbing: bool = False
        self.now: _Now | None = None
        self.face: tuple[F64, F64] | None = None
        self.flo: Bools = np.zeros((ks, cs), bool)
        # only '<sheet>#NN' names are cloth
        self.grp: list[str | None] = [
            c.group if c.group and c.name.rpartition("#")[2].isdigit() else None for c in self.chain_list
        ]
        free = np.array([x is None for x in self.grp])
        self.free: Bools = free
        jit = np.where(free, 1 + 0.16 * (rng.random(cs) - 0.5) * 2, 1.0)
        lng = np.array([n.startswith(LONG) for n in names]) & (arc[-1] > 0.25 * self.sc)
        self.long: Bools = lng
        self.lng: Ints = np.where(lng)[0]  # (the small loop behind her ear has a long lock's name, but is only 12 cm)
        damp = felt(lambda q: q.damp)
        st = np.array([float(c.stiff) for c in self.chain_list]) * felt(lambda q: q.stiff) * jit
        dm = np.array([float(c.damp) for c in self.chain_list]) * damp
        self.gr: F64 = np.array([float(c.grav) for c in self.chain_list]) * felt(lambda q: q.grav)
        self.rad: F64 = np.array([float(c.radius) for c in self.chain_list]) * self.sc
        self.collide: Bools = np.array(
            [bool(c.collide) or c.name.startswith(("orn_ear", "cravat", "jabot")) for c in self.chain_list]
        )
        wn = (
            np.array([float(c.wind) for c in self.chain_list])
            * felt(lambda q: q.wind)
            * np.where(free, 1 + 0.10 * (rng.random(cs) - 0.5) * 2, 1.0)
        )
        k2 = FPS * FPS
        # the locks of the back differ in weight and in what the wind does to them, but not so much that single ones
        # leave the mass
        back = lng & (self.pos[-1, :, 1] > 0.02 * self.sc)
        for q in (self.gr, wn):
            if back.any():
                q[back] = q[back] ** 0.4 * np.exp(np.log(q[back] + 1e-9).mean()) ** 0.6
        # hair lying on the skull stays on the skull
        hold = np.zeros((ks, cs))
        hd = self.body.i.get("head")
        c0, rr = np.array([0, 0.018, 1.612]) * self.sc, np.array([0.092, 0.100, 0.112]) * self.sc
        for i in range(cs):
            if self.par[i] == hd and self.link[i, 0] < 0:
                q = np.linalg.norm((self.pos[:, i] - c0) / rr, axis=1) - 1
                d = np.clip(1 - (q - 0.10) / 0.38, 0, 1)
                hold[:, i] = np.minimum.accumulate(d) ** 2
                if self.pos[-1, i, 1] < -0.055 * self.sc and self.pos[-1, i, 2] > 1.50 * self.sc:
                    hold[:, i] *= (1 - smooth(u[:, i] / 0.55)) ** 2  # fringe: only the roots are held
        # how far a chain may swing away from its rest direction (radians): capelets stay on the shoulders, the fringe
        # out of the eyes
        torso = [self.body.i.get(n, -9) for n in ("hips", "head")]
        self.wear: Bools = np.array([self.par[i] not in torso and self.link[i, 0] < 0 for i in range(cs)])
        cape = self.wear & ~free
        fringe = np.array(
            [self.par[i] == hd and self.link[i, 0] < 0 and names[i].startswith("hair_f") for i in range(cs)]
        )
        self.fringe: Bools = fringe
        self.cape: Bools = cape
        self.cape_big: Bools = np.array([x is not None and self.grp.count(x) > 5 for x in self.grp])
        self.lim: F64 = np.full((ks, cs), 9.0)
        self.lim[:, self.wear] = 0.55
        self.lim[:, cape] = (0.30 + 0.60 * u**0.8)[:, cape]
        self.lim[:, fringe] = 0.085
        self.brow: Ints = np.where(fringe)[0]
        tight = np.array([n.startswith("hair_") for n in names]) & ~lng & ~fringe
        self.lim[:, tight] = np.array([0.13 if n.startswith("hair_x") else 0.16 for n in names])[tight]
        self.tight: Bools = tight
        self.strip: Bools = np.array([n.startswith(("sash", "tail", "otail")) and "tassel" not in n for n in names])
        self.sash: int | None = names.index("sash") if "sash" in names else None
        q_ = [c.name for c in cols]
        self.bloom: int | None = (
            names.index("hipL_cloth")
            if "hipL_cloth" in names and self.link[names.index("hipL_cloth"), 0] >= 0
            else None
        )
        self.legs: tuple[int, int] | None = (
            (q_.index("thigh.L"), q_.index("thigh.R")) if "thigh.L" in q_ and "thigh.R" in q_ else None
        )
        self.arms: tuple[int, int] | None = (
            (q_.index("upperarm.L"), q_.index("upperarm.R")) if "upperarm.L" in q_ and "upperarm.R" in q_ else None
        )
        self.tails: Bools = np.array([n.startswith(("tail", "otail")) and "tassel" not in n for n in names])
        self.rib: Ints = np.where([n.startswith(("orn_rib", "orn_tas")) for n in names])[0]
        self.gr[self.rib] *= 1.5
        self.gr[self.tails] *= 1.35
        self.gr = self.gr * np.where(cape, 1.7, 1.0)
        wn = wn * np.where(cape, 0.60, np.where(fringe, 1.35, 1.0))
        self.flut: F64 = np.where(cape, 0.40, 1.0)
        # spring to the shape carried by the parent, 1/s2
        self.kg: F64 = (
            k2
            * st
            * ((1 - u) ** 2 * 0.94 + 0.06 * (1 - u))
            * np.where(lng, 1 - (1 - ROD.keep) * smooth((u - 0.03) / 0.24), 1.0)
            + hold * 700
        ) * self.valid
        self.cd: F64 = dm * FPS * (0.55 + 0.95 * u) * np.where(self.tails, 0.45, 1.0)  # air drag 1/s, more at the tip
        self.kg[:, self.tails] *= 0.45
        self.ci: F64 = 2 * np.sqrt(self.kg) * 0.16 + hold * 8  # damping against the parent's motion
        front = np.array([n.startswith("hair_s") for n in names])
        self.front: Bools = front
        self.fr_: Ints = np.where(front)[0]
        # the locks in front of the shoulders lie on the chest: they are carried by it and do not whip
        self.gr = self.gr * np.where(front, 1.12, 1.0)
        # and against the way her body goes
        self.bd: F64 = np.where(
            front, 3.2 * ROD.rest, np.where(lng, ROD.rest, np.where(free, 0.6 * ROD.rest, 0.0))
        ) * np.sqrt(damp)
        self.sw: F64 = (
            (
                felt(lambda q: q.swing)
                * np.where(
                    front,
                    0.4 * ROD.swing[0],
                    np.where(
                        lng,
                        ROD.swing[0],
                        np.where(
                            cape,
                            ROD.swing[2],
                            np.where(
                                fringe | tight,
                                0.0,
                                np.where([n.startswith("orn_") for n in names], 0.45, 1.0) * ROD.swing[1],
                            ),
                        ),
                    ),
                )
            )[None]
            * np.where(lng, smooth((u - 0.05) / 0.40), smooth(u / 0.35))
            * self.valid
            * (1 - hold)
        )
        self.nu: F64 = self.rate(0.10) * felt(lambda q: q.visc)
        self.wh: F64 = (ROD.whip / self.sc * smooth((u - 0.25) / 0.6) * (lng & ~self.front) * self.valid)[..., None]
        self.wn: F64 = wn * (0.18 + 0.82 * np.sin(np.minimum(u * 1.25, 1) * np.pi / 2)) * self.valid * (1 - hold)
        self.carry: F64 = np.where(free, felt(lambda q: q.carry), 0.0)  # skirts keep their full swirl
        self.curlw: F64 = np.where(lng[None], ROD.open * smooth((u - 0.38) / 0.34), 0.0)
        self.tipn: F64 = np.where(lng[None], smooth((u - 0.38) / 0.34), 0.0)
        self.flutter: F64 = felt(lambda q: q.flutter)
        self.gvec: F64
        self.pre: F64
        self.gvec, self.pre = self._preload()
        self.low: Bools = ~free & (self.par == self.body.i.get("hips", -1))
        self.sheet: Bools = np.zeros(cs, bool)
        self.nb_l: Ints = np.arange(cs)
        self.nb_r: Ints = np.arange(cs)
        self.surf: list[Surface] = []
        self.pa: Ints
        self.pb: Ints
        self.pa, self.pb = self._groups()
        self.lat: tuple[F64, F64, F64] = self._widths()
        both = (self.nb_l != np.arange(cs)) & (self.nb_r != np.arange(cs))
        m_ = np.where(both)[0]
        self.mid: Ints = m_
        self.mid0: F64 = self.pos[:, m_] - 0.5 * (self.pos[:, self.nb_l[m_]] + self.pos[:, self.nb_r[m_]])
        self.midw: F64 = (self.valid[:, m_] & self.valid[:, self.nb_l[m_]] & self.valid[:, self.nb_r[m_]]) * self.m1[
            :, m_
        ]
        self.rods: _Rods = self._rod_setup(st, felt(lambda q: q.bend))
        self.coh: _Flock | None = self._cohesion(felt(lambda q: q.cohesion))
        self.gath: _Clumps | None = self._clumps()
        # a long lock bends in wide arcs only: over 2, 4 and 8 nodes its radius has a lower limit (the locks in front,
        # which lie over her shoulders, may bend more closely; the modelled curl is always allowed). So the end of a
        # lock that is flung out swings over instead of curling up
        self.unf: list[tuple[int, F64]] = []
        for m, r_ in zip((2, 4, 8), ROD.arc):
            if ks > m:
                a_ = arc[m:] - arc[:-m]
                rs = (
                    r_
                    * self.sc
                    * np.where(self.front, 0.34 if m < 8 else 0.02, 1.0)
                    * np.interp(0.5 * (u[m:] + u[:-m]), [0, 0.85, 1], [1, 1, 0.75])
                )
                self.unf.append(
                    (
                        m,
                        np.where(
                            self.valid[m:],
                            np.minimum(
                                2 * rs * np.sin(np.minimum(a_ / (2 * rs), 1.45)),
                                0.98 * _len(self.pos[m:] - self.pos[:-m]),
                            ),
                            0.0,
                        )[:, self.lng],
                    )
                )
        # what may come to lie on the floor, and the direction in which it points away from her
        self.fl: Ints = np.where((self.par == self.body.i.get("hips", -1)) & (self.link[:, 0] < 0))[0]
        o = self.pos[-1] - self.pos[0] + 0.25 * self.pos[0] * np.array([1.0, 1, 0])
        o[:, 2] = 0
        self.out: F64 = np.where(_len(o)[:, None] > 0.02, o, np.array([0, 1.0, 0]))
        self.az: F64 = np.degrees(np.arctan2(self.out[:, 0], -self.out[:, 1]))
        # the body: distance fields and capsules at the size of the rig
        fb = fields()
        nb = len(fb.bones)
        self.fd: F32 = fb.d if abs(self.sc - 1) < 1e-6 else fb.d * np.float32(self.sc)
        self.fg: tuple[Ints, Ints, F64, float] = (fb.off, fb.n, f64(fb.org * self.sc), fb.h * self.sc)
        self.fi: Ints = np.array([self.body.i.get(b, 0) for b in fb.bones])
        self.part: Texts = np.array([b.split(".")[0] for b in fb.bones])
        self.flank: Texts = np.array([b[-2:] if b[-2:] in (".L", ".R") else "" for b in fb.bones])
        self.stand: list[int] = [
            next((j for j, c in enumerate(cols) if c.name in (FIELD[q], FIELD[q] + o)), -1)
            for q, o in zip(self.part, self.flank)
        ]
        self.live: Bools = np.array([b in self.body.i and j >= 0 for b, j in zip(fb.bones, self.stand)])
        self.a0: F64 = np.array([c.a for c in cols]).reshape(-1, 3) * self.sc
        self.b0: F64 = np.array([c.b for c in cols]).reshape(-1, 3) * self.sc
        self.cr: F64 = np.array([[c.ra, c.rb] for c in cols]).reshape(-1, 2) * self.sc
        self.cb: Ints = np.array([self.body.i[c.bone] for c in cols], int)
        self.soft: list[int] = [j for j, c in enumerate(cols) if c.soft is not None or c.name == "pelvis"]
        self.radx: F64 = np.zeros(nb)
        self.capk: F64 = np.ones(len(cols))
        # what may touch what
        self.chest: int = self.body.i.get("chest", 0)
        self.home: F64 = self._homes()
        self.loose: _Loose = self._loose()
        self.skirt: _Skirt | None = self._skirt()
        self.worn: Ints
        self.wn0: F64
        self.worn, self.wn0 = self._worn()
        self.over: F64 = self._above()
        self.layers: list[_Layer] = self._layers()
        self.ring: Ints = np.array([i for q in self.surf if q.ring and self.low[q.ids[0]] for i in q.ids], int)
        self.l0: F64 = np.where(self.sheet, 0.55, 0.60)
        self.l1: F64 = np.where(self.sheet, 1.35, 1.45)  # leash in fast turns, radians
        # flutter of cloth: waves that run round and down a sheet
        self.f1: F64 = np.zeros((ks, cs))
        self.f2: F64 = np.zeros((ks, cs))
        self.petal: F64 = np.zeros((ks, cs))
        for q in self.surf:
            ids = q.ids
            w = _norm(np.diff(self.pos[-1, np.r_[ids, ids[:1]]] if q.ring else self.pos[-1, ids], axis=0))
            x = np.r_[0, np.cumsum(w)][: len(ids)]
            tot = w.sum()
            m = [max(1, round(tot / item)) if q.ring else tot / item for item in (0.62 * self.sc, 0.37 * self.sc)]
            r = rng.random(2) * 6.283
            self.f1[:, ids] = 2 * np.pi * m[0] * x / tot - 4.2 * self.arc[:, ids] / self.sc + r[0]
            self.f2[:, ids] = -2 * np.pi * m[1] * x / tot - 6.3 * self.arc[:, ids] / self.sc + r[1]
            if how.petals and q.ring and len(ids) % 2 == 0 and self.low[ids[0]]:
                self.petal[:, ids] = 9.0 * u[:, ids] ** 2 * np.where(np.arange(len(ids)) % 2, -1.0, 1.0)
        # the running step: turn of every link, normals of the cloth, how open the curls are at every frame; then what
        # contacts have moved in this step, the velocity of what was touched and its weight, the nodes before the step
        self.f: F64 = np.empty((ks - 1, cs, 4))
        self.ns: F64 = np.zeros((ks, cs, 3))
        self.stream: F64 = np.zeros((0, cs))
        self.cor: F64 = np.zeros((ks, cs, 3))
        self.cv: F64 = np.zeros((ks, cs, 3))
        self.cw: F64 = np.zeros((ks, cs))
        self.xp: F64 = self.pos
        # the body at every step: ends of the capsules, turn and place of the fields; now: turn and place of the chest,
        # place and axis of the hips
        self.c_a: F64 = np.empty((0, len(cols), 3))
        self.c_b: F64 = np.empty((0, len(cols), 3))
        self.f_r: F64 = np.empty((0, nb, 3, 3))
        self.f_t: F64 = np.empty((0, nb, 3))
        self.c_r: F64 = np.eye(3)
        self.c_t: F64 = np.zeros(3)
        self.hip: tuple[F64, F64] = (np.zeros(3), np.array([0, 0, 1.0]))

    # ---- set up
    @overload
    def rate(self, x: float) -> float: ...
    @overload
    def rate(self, x: F64) -> F64: ...
    def rate(self, x: float | F64) -> float | F64:
        """numbers tuned at four steps a frame: corrections that act as springs, shares lost per step"""
        left: float | F64 = 1 - x
        return 1 - left ** (4 / self.n)

    def _preload(self) -> tuple[F64, F64]:
        """gravity, and what of it the links cannot carry in the rest pose: that becomes part of the shape. The tails of
        the bow at her back keep the way they fan out sideways, but not their distance from the skirt: that carries
        them (or they would stand out like a scabbard when she goes down)"""
        ks, c = self.link_count, self.chain_count
        g = np.zeros((ks, c, 3))
        g[..., 2] = -G * self.gr * self.valid
        pre = np.zeros((ks, c, 3))
        ts = np.zeros((c, 3))
        t0 = self.t0.copy()
        t0[:, self.tails, 1] *= 0.25
        t0 = _unit(t0)
        for k in range(ks - 1, 0, -1):
            m = self.mass[k][:, None]
            tot = m * g[k] + ts
            d = t0[k - 1]
            t = np.maximum(_dot(tot, d), 0) * self.valid[k]
            pre[k] = -(tot - d * t[:, None]) / m * self.valid[k][:, None]
            ts = d * t[:, None]
        return g, pre

    def _rod_setup(self, st: F64, bend: F64) -> _Rods:
        """Every chain bends like an elastic rod: energy 1/2 B |k - k0|^2 (k: how the direction turns along it, k0:
        the modelled curl, carried along). Solved implicitly: five bands per chain, factored once."""
        k, cs = self.link_count, self.chain_count
        h = 1 / (FPS * self.n)
        tau = ROD.tau

        def z() -> F64:
            return np.zeros((k, cs))

        o = _Rods(
            on=np.zeros(cs, np.uint8),
            low=(z(), z(), z()),
            first=(np.zeros(cs), np.zeros(cs)),
            m=z(),
            b=z(),
            bt=z(),
            il=np.zeros((k - 1, cs)),
        )
        for c in range(cs):
            n = int(self.num[c])
            if n < 3:
                continue
            o.on[c] = 1
            soft = self.strip[c]
            items = self.len[: n - 1, c]
            ls = items.sum()
            m = self.mass[:n, c]
            u = self.u[:n, c]
            r = (
                ROD.bend * (1.35 if self.front[c] else 1.0) * np.sqrt((min(st[c], 0.05) if soft else st[c]) / 0.06)
                if self.free[c]
                else ROD.cloth * np.sqrt(st[c] / 0.14)
                if self.low[c]
                else ROD.cape * np.sqrt(st[c])
            ) * np.sqrt(bend[c])
            bs = 0.5 * G * max(self.gr[c], 0.3) * ls**3 * r * r * np.interp(u, [0, 0.25, 1], [1.6, 1.0, ROD.tip])
            ds = np.zeros((n - 1, n))
            ds[0, 0], ds[0, 1] = -1 / items[0], 1 / items[0]
            for i in range(1, n - 1):
                ds[i, i - 1] = 1 / items[i - 1]
                ds[i, i] = -1 / items[i - 1] - 1 / items[i]
                ds[i, i + 1] = 1 / items[i]
            tv = tau * (1 + (3.0 * smooth((u[: n - 1] - 0.4) / 0.5) if self.long[c] else 0.0 * u[: n - 1]))
            b = bs[: n - 1] / np.r_[0.25 * items[0], 0.5 * (items[1:] + items[:-1])]
            a = np.diag(m / h**2) + ds.T @ np.diag(b * (1 + tv / h)) @ ds
            fs = np.linalg.cholesky(a[1:, 1:])
            o.m[:n, c] = m / h**2
            o.b[: n - 1, c] = b
            o.bt[: n - 1, c] = b * tv / h  # bends towards the ends die down four times as fast
            o.il[: n - 1, c] = 1 / items
            for j in range(3):
                o.low[j][1 + j : n, c] = np.diagonal(fs, -j)
            o.first[0][c] = a[1, 0]
            o.first[1][c] = a[2, 0]
        return o

    def _groups(self) -> tuple[Ints, Ints]:
        """Finds the surfaces and the lateral neighbours of every chain -> the pairs of neighbours, in an order in which
        no chain comes twice in a row."""
        gs: dict[str, list[int]] = {}
        for i, x in enumerate(self.grp):
            if x is not None:
                gs.setdefault(x, []).append(i)
        col: tuple[list[tuple[int, int]], ...] = ([], [], [])

        def key(i: int) -> int:
            return int(self.chain_list[i].name.rpartition("#")[2])

        def gap(kk: int, a: int, b: int) -> float:
            e: F64 = self.pos[kk, a] - self.pos[kk, b]
            return float(np.linalg.norm(e))

        for x, ids in gs.items():
            ids = sorted(ids, key=key)
            n = len(ids)
            if n < 2:
                continue
            kk = min(3, self.link_count - 1)
            d = np.array([gap(kk, ids[j], ids[(j + 1) % n]) for j in range(n)])
            ring = bool(n > 4 and d[-1] < 1.8 * np.median(d[:-1]))
            m = n if ring else n - 1
            for j in range(m):
                a, b = ids[j], ids[(j + 1) % n]
                self.nb_r[a] = b
                self.nb_l[b] = a
                col[2 if (j == n - 1 and n % 2) else j % 2].append((a, b))
            self.sheet[ids] = True
            nv = int(self.num[ids].min())
            whole = np.zeros_like(self.pos)
            core("normals", self.link_count, self.chain_count, self.pos, n, i32(ids), nv, int(ring), 1.0, whole)
            ns = whole[:, ids]
            xs = self.pos[:, ids]
            ax = (xs.mean(1, keepdims=True) if ring else np.array([0, 0.015 * self.sc, 0])) * np.array(
                [1, 1, 0]
            ) + xs * np.array([0, 0, 1])
            sgn = 1.0 if _dot(ns, xs - ax).sum() >= 0 else -1.0
            self.surf.append(
                Surface(name=x, ids=np.array(ids), ii=i32(ids), nv=nv, ring=ring, sgn=sgn, rest=whole * sgn)
            )
        ab = np.array([p for v in col for p in v]).reshape(-1, 2)
        return i32(ab[:, 0]), i32(ab[:, 1])

    def _widths(self) -> tuple[F64, F64, F64]:
        """Distances of the lateral neighbours. Pleats open: weak resistance at first, a hard limit at nearly twice the
        width of the hem."""
        ds = _len(self.pos[:, self.pa] - self.pos[:, self.pb]) * (self.valid[:, self.pa] & self.valid[:, self.pb])
        u = self.u[:, self.pa]
        wide = np.where(self.low[self.pa][None], 1.05, np.where(self.cape_big[self.pa][None], 0.50, 0.12))
        return f64(ds), f64(ds * (1.01 + 0.10 * u)), f64(ds * (1.01 + wide * u))

    def _samples(self, m: Bools, across: bool = False, edges: bool = True) -> Samples:
        """places on the chains m (C,): nodes and middles of the links, for sheets (across) the middles between
        neighbours, for wide locks both edges"""
        cs = self.chain_count
        ix: list[Ints] = []
        w: list[F64] = []
        so: list[F64] = []
        fr: list[Ints] = []
        ch: list[Ints] = []

        def add(
            nodes: list[Ints], wt: float | tuple[float, ...], c: Ints, o: F64 | None = None, f: Ints | None = None
        ) -> None:
            n = len(nodes[0])
            q = np.full((n, 4), -1)
            q[:, : len(nodes)] = np.stack(nodes, 1)
            ix.append(q)
            v = np.zeros((n, 4))
            v[:, : len(nodes)] = wt
            w.append(v)
            so.append(np.zeros((n, 3)) if o is None else o)
            fr.append(np.full(n, -1) if f is None else f)
            ch.append(c)

        k, c = np.where(self.valid & (self.m1 > 0) & m[None])
        add([k * cs + c], 1.0, c)
        k, c = np.where((self.lm > 0) & m[None])
        if not (across and self.low[m].any()):
            add([k * cs + c, (k + 1) * cs + c], 0.5, c)
        if across and len(self.pa):
            q = m[self.pa] & m[self.pb]
            a, b = self.pa[q], self.pb[q]
            ok = self.valid[1:, a] & self.valid[1:, b]
            k, j = np.where(ok)
            add([k * cs + a[j], k * cs + b[j], (k + 1) * cs + a[j], (k + 1) * cs + b[j]], 0.25, a[j])
            k, j = np.where(ok & ~self.low[a][None])
            for f in (0.25, 0.5, 0.75):  # the capelet lies round the sleeve: between its ribs it is looked at closely
                add([(k + 1) * cs + a[j], (k + 1) * cs + b[j]], (1 - f, f), a[j])
                if f != 0.5:
                    add(
                        nodes=[k * cs + a[j], k * cs + b[j], (k + 1) * cs + a[j], (k + 1) * cs + b[j]],
                        wt=((1 - f) / 2, f / 2, (1 - f) / 2, f / 2),
                        c=a[j],
                    )
        if edges:
            wide = fields().wide
            for i in np.where(m & self.free)[0]:
                if (v := wide.get(self.chain_list[i].name)) is None:
                    continue
                x = np.clip(self.u[1 : self.num[i], i] * 12 - 0.5, 0, 11)
                j = np.minimum(x.astype(int), 10)
                f = (x - j)[:, None]
                o = (v[j] * (1 - f) + v[j + 1] * f) * self.sc
                k = np.arange(1, int(self.num[i]))
                ls = _len(o)
                g = (ls > 0.010 * self.sc) & (self.m1[k, i] > 0)
                for sg in (1, -1):
                    add(
                        nodes=[(k * cs + i)[g]],
                        wt=1.0,
                        c=np.full(g.sum(), i),
                        o=sg * 0.8 * o[g] * np.minimum(1, 0.040 * self.sc / (ls[g] + 1e-9))[:, None],
                        f=((k - 1) * cs + i)[g],
                    )
        return Samples(
            ix=i32(np.concatenate(ix)),
            w=f64(np.concatenate(w)),
            so=f64(np.concatenate(so)),
            fr=i32(np.concatenate(fr)),
            c=i32(np.concatenate(ch)),
        )

    @staticmethod
    def _at(q: Samples, xs: F64) -> F64:
        y = xs.reshape(-1, 3)
        return (y[np.maximum(q.ix, 0)] * q.w[..., None]).sum(1) + q.so

    def _is(self, *q: str) -> Bools:
        """which of the distance fields belong to these parts of the body, and may be touched"""
        return np.isin(self.part, q) & self.live

    def _dist(self, ps: F64) -> F64:
        """distances of points from every field in the rest pose"""
        nb = len(self.part)
        o = np.zeros((len(ps), nb))
        core("dist", len(ps), f64(ps), nb, self.fd, *self.fg, f64(np.tile(np.eye(3), (nb, 1, 1))), np.zeros((nb, 3)), o)
        return o

    # In the rest pose nothing may push: clearances are limited to the rest distance
    def _loose(self) -> _Loose:
        """Loose things and the capelet."""
        q = self._samples(self.collide & ~self.low, across=True)
        c = q.c
        d = self._dist(self._at(q, self.pos))
        right = self.pos[1] @ [1.0, 0, 0]
        side = np.where(right > 0.03 * self.sc, ".L", np.where(right < -0.03 * self.sc, ".R", ""))
        head = self.par == self.body.i.get("head", -1)
        hung = (~head) & (~self.sheet) & (~self.wear)
        use = np.zeros((len(c), len(self.part)), bool)
        # the locks that frame her face belong to the head: a raised arm and the capelet on it do not push them off
        # the cheek
        legs = self._is("thigh", "shin", "foot")
        use |= (head & ~self.fringe & ~self.tight)[c][:, None] & ~legs[None] & self.live[None]
        use |= self.fringe[c][:, None] & self._is("head")[None]
        use |= self.tight[c][:, None] & self._is("head", "neck")[None]
        use |= hung[c][:, None] & self._is("spine", "hips", "forearm", "hand")[None]
        use |= (
            (self.wear & ~self.cape | self.cape_big)[c][:, None]
            & self._is("neck", "chest", "spine", "shoulder", "x_arm", "upperarm", "x_elb")[None]
            & ((self.flank[None] == "") | (self.flank[None] == side[c][:, None]))
        )
        use |= (self.cape & ~self.cape_big)[c][:, None] & self._is("chest", "neck")[None]
        r = np.where(self.long[c], np.minimum(self.rad[c], 0.016 * self.sc), self.rad[c])
        r = np.where(q.fr >= 0, 0.007 * self.sc, r)[:, None]
        # the capelet: at least 7 mm over the sleeve, whatever the rest pose does
        lo = np.where(
            (self.cape[c] & (self.u.ravel()[q.ix[:, 0]] > 0.30))[:, None]
            & self._is("x_arm", "upperarm", "x_elb")[None],
            0.007 * self.sc,
            -9.0,
        )
        # how arms meet hair (dc_body): back hair belongs behind them, the locks in front of the shoulders slip
        # inwards off the upper arm and stay between fore arm and chest. No arm drags hair along or lifts it
        back = self.long & (self.pos[-1, :, 1] > 0.02 * self.sc)
        hk = np.zeros((len(c), len(self.part)), np.uint8)
        hk[(back[c][:, None]) & self._is("x_arm", "upperarm", "x_elb", "forearm", "hand")[None]] = 1
        hk[(self.front[c][:, None]) & self._is("x_arm", "upperarm", "x_elb")[None]] = 2
        hk[(self.front[c][:, None]) & self._is("forearm", "hand")[None]] = 3
        return _Loose(at=q, r=f64(np.where(use, np.maximum(np.minimum(r, d - 1e-4), lo), -9.0)), hk=hk)

    def _homes(self) -> F64:
        """where a lock belongs that an arm meets: behind the arm, or (in front of the shoulders) inwards"""
        o = np.zeros((self.chain_count, 2, 3))
        o[:] = [0, 1.0, 0]
        sx = np.sign(self.pos[1, :, 0])
        o[self.front, 1] = np.stack([-sx, 0 * sx, 0 * sx], 1)[self.front]
        return o

    def _skirt(self) -> _Skirt | None:
        """The skirt. The pelvis is a capsule for it: its field has the peplum on, and that lies over the skirt."""
        q = self._samples(self.collide & self.low, across=True, edges=False)
        c = q.c
        if not len(c):
            return None
        p = self._at(q, self.pos)
        d = self._dist(p)
        use = self._is("thigh", "shin", "foot")[None]
        r = self.rad[c][:, None]
        hard = [self.cols[j].soft for j in self.soft]
        e, _, _ = self._caps(p, self.a0[self.soft], self.b0[self.soft])
        arm = np.where(self._is("forearm", "hand"))[0]
        return _Skirt(
            at=q,
            r=f64(np.where(use, np.minimum(r + 0.008 * self.sc, d - 1e-4), -9.0)),
            rc=f64(self.rad[c]),
            cap=self.soft,
            cs=f64([1.0 if s is None else s * self.q for s in hard]),
            cgap=f64(np.minimum(e - 1e-4, self.cr[self.soft].max(1) + r)),
            arm=i32(arm),
            agap=f64(np.minimum(d[:, arm] - 1e-4, 0.030 * self.sc)),
        )

    def _worn(self) -> tuple[Ints, F64]:
        """cravat, jabot, capelet: may swing out, never sink deeper into the body than they lie in the rest pose ->
        these chains, and which way is out for each of their nodes"""
        cs = self.chain_count
        w = [int(c) for c in np.where(self.wear)[0]]
        short = self.fringe | self.tight
        out = np.zeros((self.link_count, cs, 3))
        out[:, short] = _unit(
            (self.pos[:, short] - np.array([0, 0.018, 1.612]) * self.sc) / np.array([0.092, 0.100, 0.112]) ** 2
        )
        far = np.array([x.name.startswith(("petti", "thigh", "shin", "foot", "hand")) for x in self.cols])
        for c in w:
            d, _, v = self._caps(self.pos[:, c], self.a0, self.b0)
            j = np.where(far[None], 9.0, d - self.cr.mean(1)).argmin(1)
            out[:, c] = _unit(v[np.arange(self.link_count), j])
        for y in self.surf:
            if {int(i) for i in y.ids} <= set(w):
                out[:, y.ids] = y.rest[:, y.ids]
        return np.array(w + [int(c) for c in np.where(short)[0]], int), out

    def _above(self) -> F64:
        """how far the outer cloth lies above the ribs, per node"""
        o = np.zeros((self.link_count, self.chain_count))
        over = fields().over
        for i in np.where(self.sheet)[0]:
            o[:, i] = (
                np.interp(self.u[:, i], (np.arange(12) + 0.5) / 12, over.get(self.chain_list[i].name, np.zeros(12)))
                * self.sc
            )
        return o

    def _layers(self) -> list[_Layer]:
        """layers of cloth: what lies outside a sheet in the rest pose stays outside it (hair on the capelet and on the
        skirt)"""
        cs = self.chain_count
        o: list[_Layer] = []
        f0 = np.zeros((self.link_count - 1, cs, 4))
        f0[..., 0] = 1
        for y in self.surf:
            if len(y.ids) < 3:
                continue
            m = self.collide.copy() if len(y.ids) > 5 else self.long & (self.pos[-1, :, 1] < 0)
            m[y.ids] = False
            m[self.tight] = False
            q = self._samples(m)
            n = q.n
            hs = np.full((n, 2), 9.0)
            core(
                "sheet",
                cs,
                n,
                q.ix,
                q.w,
                q.so,
                q.fr,
                f0,
                np.zeros(n),
                np.zeros(n),
                np.array([0, 0, 1.0]),
                i32(np.full(n, -1)),
                1,
                hs,
                len(y.ii),
                y.ii,
                y.nv,
                int(y.ring),
                y.rest,
                self.over,
                self.pos.copy(),
                self.pos,
                self.w,
                np.zeros_like(self.pos),
                np.zeros_like(self.pos),
                np.zeros((self.link_count, cs)),
                1.0,
                0.1,
                0.1,
                1.0,
                1.0,
                0.0,
            )
            h, ls = hs.T
            by = ls < 0.030 * self.sc
            keep = ~(by & (h < np.where((~self.long)[q.c], -0.014, -0.004) * self.sc))
            for i in np.unique(q.c):
                a = q.c == i
                b = a & by & (h < 8)
                if self.sheet[i] and not (
                    b.any() and (h[b] > -0.002 * self.sc).mean() > 0.9 and b.sum() >= 0.5 * a.sum()
                ):
                    keep &= ~a  # other sheets only when they really lie on top
                if b.any() and (h[b] < -0.012 * self.sc).mean() > 0.5:
                    keep &= ~a  # lies underneath
            keep &= ~self.fringe[q.c]
            if not keep.any():
                continue
            want = np.where(q.fr >= 0, 0.006, 0.010)
            hung = (~self.long)[q.c] & (self.par != self.body.i.get("head", -1))[q.c]
            want = np.where(hung, 0.045, want) * self.sc
            # sashes, tails and tassels keep the height at which they lie on the skirt: that is also their order among
            # themselves
            g = np.where(
                by & (h < 8),
                np.minimum(np.where(h > 0, h * 0.96, h - 0.0005 * self.sc), want),
                np.minimum(want, 0.010 * self.sc),
            )
            at = Samples(
                ix=np.ascontiguousarray(q.ix[keep]),
                w=np.ascontiguousarray(q.w[keep]),
                so=np.ascontiguousarray(q.so[keep]),
                fr=np.ascontiguousarray(q.fr[keep]),
                c=np.ascontiguousarray(q.c[keep]),
            )
            gap = f64(g[keep])
            o.append(
                _Layer(
                    at=at,
                    on=y,
                    gap=gap,
                    gap0=gap.copy(),
                    flat=f64(self.front[at.c] * 1.0),
                    near=i32(np.full(at.n, -1)),
                )
            )
        return o

    @staticmethod
    def _caps(ss: F64, arr: F64, bs: F64) -> tuple[F64, F64, F64]:
        ba = bs - arr
        bb = _dot(ba, ba) + 1e-12
        pa = ss[:, None] - arr[None]
        h = np.clip(np.einsum("nmi,mi->nm", pa, ba) / bb, 0, 1)
        d = pa - h[..., None] * ba[None]
        return _len(d), h, d

    def _cohesion(self, close: F64) -> _Flock | None:
        """Loose locks that lie side by side move as one mass: for every node its neighbours on other chains with
        their weights."""
        ids = np.where(self.free & self.long)[0]
        if len(ids) < 6:
            return None
        s_ = self.pos.copy()
        # neighbours are those of the middle of the lock: the curls at the ends turn away from each other, the locks
        # still belong together
        hf = np.array([int(np.searchsorted(self.u[: self.num[c], c], 0.5)) for c in range(self.chain_count)])
        for c in ids:
            j = hf[c]
            s_[j:, c] = self.pos[j, c] + np.outer(self.arc[j:, c] - self.arc[j, c], [0, 0, -1.0])
        k, c = np.where(self.valid[:, ids] & (self.m1[:, ids] > 0))
        c = ids[c]
        x: F64 = s_[k, c]
        u = self.u[k, c]
        d = np.linalg.norm(x[:, None] - x[None], axis=2)
        w = np.exp(-((d / (0.05 * self.sc)) ** 2)) * (np.abs(u[:, None] - u[None]) < 0.25) * (c[:, None] != c[None])
        w[w < 0.02] = 0
        t = w.sum(1)
        i, j = np.nonzero(w)
        at = k * self.chain_count + c
        xr: F64 = self.pos[k, c]
        share = np.minimum(0.9, (ROD.mass + 0.33 * smooth((u - 0.45) / 0.4) * ~self.front[c]) * close[c])

        def apart(p: F64) -> F64:
            """how far the points lie from the middle of their neighbours"""
            e: F64 = (w @ p) / (t[:, None] + 1e-9) - p
            return np.linalg.norm(e, axis=1) * (t > 0.05)

        return _Flock(
            start=i32(np.r_[0, np.cumsum((w > 0).sum(1))]),
            nb=i32(at[j]),
            w=f64(w[i, j]),
            at=i32(at),
            share=f64(self.rate(share) * t / (t + 0.25)),
            rest=f64(apart(xr)),
            close=apart(x),
            c=c,
            late=smooth((u - 0.35) / 0.45),
        )

    def _clumps(self) -> _Clumps | None:
        """The hair of the back belongs to six thick locks (three a side, by the direction in which it lies round
        her). While it streams, each of them draws together towards its ends: few full points, not two dozen
        quills."""
        ids = np.where(self.free & self.long & ~self.front)[0]
        if len(ids) < 12:
            return None

        def half(c: int, k: int) -> float:
            """coordinate k of the place half way down the lock c"""
            arc: F64 = self.arc[: self.num[c], c]
            line: F64 = self.pos[: self.num[c], c, k]
            return float(np.interp(0.5 * float(arc[-1]), arc, line))

        mid = np.array([[half(int(c), k) for k in range(3)] for c in ids])
        a = np.degrees(np.arctan2(mid[:, 0], mid[:, 1]))
        g_ = np.sign(a) * np.where(np.abs(a) < 32, 1, np.where(np.abs(a) < 44, 2, 3))
        k, j = np.where(self.valid[:, ids] & (self.m1[:, ids] > 0))
        c = ids[j]
        ar = self.arc[k, c]
        ls = self.arc[self.num[c] - 1, c]
        n = len(c)
        gs = np.arange(0, 1.25, 0.05) * self.sc
        ts = np.zeros((n, n))
        rs = np.full(n, 9.0)
        for q in np.unique(g_):
            m = np.where(g_[j] == q)[0]
            to = np.zeros((len(gs), n))
            for i in np.where(g_ == q)[0]:
                w_ = m[j[m] == i]
                x = ar[w_]
                li = self.arc[self.num[ids[i]] - 1, ids[i]]
                ok = gs <= li + 1e-6
                part = np.zeros((len(gs), len(x)))
                for z in range(len(x)):
                    part[:, z] = np.interp(gs, x, np.eye(len(x))[z])
                to[:, w_] += part * (ok * (smooth((li - gs) / (0.18 * self.sc)) + 0.05))[:, None]
            to /= to.sum(1, keepdims=True) + 1e-12
            far = (
                gs.searchsorted(max(self.arc[self.num[ids[i]] - 1, ids[i]] for i in np.where(g_ == q)[0]), "right") - 1
            )
            b = np.minimum(ar[m] / (0.05 * self.sc), far - 1e-6)
            i0 = b.astype(int)
            f = (b - i0)[:, None]
            ts[m] = to[i0] * (1 - f) + to[np.minimum(i0 + 1, far)] * f
            cm = mid[g_ == q].mean(0)
            u = ar[m] / ls[m]
            rs[m] = np.maximum(np.linalg.norm(mid[j[m]] - cm, axis=1), 0.012 * self.sc) * (
                1 - ROD.clump[0] * smooth((u - 0.60) / 0.38)
            ) + np.where(u < 0.5, 9.0, 0.02 * self.sc * (1 - smooth((u - 0.5) / 0.2)))
        return _Clumps(at=k * self.chain_count + c, c=c, middle=ts, r=rs)

    def _gather(self, g: _Clumps, ys: F64, opn: F64, h: float) -> None:
        z = ys.reshape(-1, 3)
        x = z[g.at]
        e = x - g.middle @ x
        t = _unit(x - z[g.at - self.chain_count])
        e = e - t * _dot(e, t)[:, None]
        d = _len(e) + 1e-9
        ex = np.maximum(d - g.r - (1 - opn[g.c]) * 0.25 * self.sc, 0)
        if ex.any():
            z[g.at] -= e / d[:, None] * np.minimum(ex * (1 - math.exp(-ROD.clump[1] * h)), 0.003 * self.sc)[:, None]

    # ---- constraint projections
    def _over_thigh(self, c: int, legs: tuple[int, int], gn: F64, arr: F64, bs: F64) -> tuple[F64, float] | None:
        """A silk sash does not balance on a raised thigh like a board: it crosses it, falls over on its own side of
        the body (on the knee lies her hand) and hangs down there. Drawn path for the chain c -> (target (K,3), 0..1)"""
        q = self.sc
        up = np.array([0, 0, 1.0])
        left = self.pos[0, c, 0] > 0
        near, other = legs if left else legs[::-1]
        a, b, o_ = arr[near], bs[near], arr[other]
        ax: F64 = b - a
        ax = ax / np.linalg.norm(ax)
        lie = ramp(float((ax[2] + 0.88) / 0.50))  # 0 the thigh hangs, 1 it is raised
        if lie <= 0:
            return None
        out = np.cross(up, ax)
        out /= np.linalg.norm(out) + 1e-9
        out = -out * np.sign(out @ (o_ - a))
        root = gn[0, c]
        h = (root - a) @ ax

        def at(along: float, u_: float, o: float) -> F64:
            return a + ax * (h + along * q) + up * u_ * q + out * o * q

        path = np.array(
            [
                root,
                at(0.020, 0.112, 0.015),
                at(0.045, 0.100, 0.075),
                at(0.050, 0.035, 0.130),
                at(0.045, -0.10, 0.165),
                at(0.040, -0.34, 0.200),
            ]
        )
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        return np.stack([np.interp(self.arc[:, c], d, path[:, n]) for n in range(3)], 1), lie

    def _head_things(self, ys: F64, gn: F64) -> None:
        """The fringe moves as one piece (its locks never part and bare the hairline). The ribbons and the tassel at
        her ear have weight: they may fly out, but hardly rise above the horizontal and never come forward over ear
        and cheek."""
        q = self.brow
        if len(q) > 1:
            d = ys[:, q] - gn[:, q]
            ys[:, q] += (0.93 * (d.mean(1, keepdims=True) - d)) * self.m1[:, q][..., None]
        q = self.rib
        if len(q):
            v = ys[:, q] - ys[0, q]
            ls = _len(v) + 1e-9
            z = v[..., 2] / ls
            hi = z > -0.20
            z2 = _pick(hi, -0.20 + 0.32 * (1 - np.exp(-np.maximum(z + 0.20, 0) / 0.32)), z)
            k = np.sqrt(np.maximum(1 - z2 * z2, 0) / np.maximum(1 - z * z, 1e-6))
            t = v * np.stack([k, k, np.where(np.abs(z) > 1e-6, z2 / np.where(np.abs(z) > 1e-6, z, 1.0), 1.0)], -1)
            ys[:, q] = np.where((hi & (self.m1[:, q] > 0))[..., None], ys[0, q] + t, ys[:, q])
            if self.face is not None:
                rh, th = self.face
                qs = (ys[:, q] - th) @ rh
                m = self.m1[:, q]
                dy = np.maximum(0.037 * self.sc - qs[..., 1], 0) * 0.7 * m
                sg = np.sign(self.pos[1, q, 0])
                dx = np.maximum(self.pos[:, q, 0] * sg - 0.002 * self.sc - qs[..., 0] * sg, 0) * 0.7 * m * sg
                # neither before her ear nor into the hair
                ys[:, q] += dy[..., None] * rh[:, 1] + dx[..., None] * rh[:, 0]
        # The locks in front of her shoulders hang: whatever throws them up (a capelet on arms that fly up, a chest
        # that leans back), they do not stand over the temple they grow from, and off a raised arm they slip inwards
        # onto the chest
        q = self.fr_
        if len(q):
            v = ys[:, q] - ys[0, q]
            ls = _len(v) + 1e-9
            z = v[..., 2] / ls
            hi = z > -0.45
            z2 = _pick(hi, -0.45 + 0.40 * (1 - np.exp(-np.maximum(z + 0.45, 0) / 0.40)), z)
            k = np.sqrt(np.maximum(1 - z2 * z2, 0) / np.maximum(1 - z * z, 1e-6))
            t = v * np.stack([k, k, z2 / np.where(np.abs(z) > 1e-6, z, -1e-6)], -1)
            ys[:, q] = np.where((hi & (self.m1[:, q] > 0))[..., None], ys[0, q] + t, ys[:, q])
            if self.arms and self.now:
                a, b = self.now.a, self.now.b
                rc = self.c_r
                sg = np.sign(self.pos[1, q, 0])
                up_ = [
                    (ramp(float(((b[j] - a[j]) @ rc[:, 2] / (_len(b[j] - a[j]) + 1e-9) + 0.15) / 0.55)))
                    for j in self.arms
                ]
                w = np.where(sg > 0, up_[0], up_[1])
                if w.max() > 0:
                    x: F64 = (ys[:, q] - self.c_t) @ rc[:, 0] * sg
                    e = np.minimum(np.maximum(x - 0.105 * self.sc, 0) * 0.35, 0.006 * self.sc) * w * self.m1[:, q]
                    ys[:, q] -= (e * sg)[..., None] * rc[:, 0]

    def _under_flower(self, c: int, f: int, ys: F64) -> None:
        """The sash c passes under the flower f and the bow at her hip: when she stands up it slides across that place,
        but never over the flower."""
        n = self.ns[self.link[f, 1], self.link[f, 0]]
        n = n / (np.linalg.norm(n) + 1e-9)
        v = ys[:, c] - ys[0, f]
        h: F64 = v @ n
        r_ = _len(v - h[:, None] * n)
        e = (
            np.maximum(h - 0.002 * self.sc, 0)
            * smooth((0.13 * self.sc - r_) / (0.05 * self.sc))
            * smooth((0.12 * self.sc - h) / (0.05 * self.sc))
            * self.m1[:, c]
        )
        ys[:, c] -= np.minimum(0.7 * e, 0.008 * self.sc)[:, None] * n

    def _unfold(self, ys: F64) -> None:
        q = self.lng
        for m, mn in self.unf:
            d = ys[m:, q] - ys[:-m, q]
            ls = _len(d) + 1e-6
            e = np.maximum(mn - ls, 0)
            if e.any():
                v = d * (0.5 * np.minimum(0.6 * e, 0.004 * self.sc) / ls)[..., None]
                c = np.zeros((self.link_count, len(q), 3))
                c[m:] += v
                c[:-m] -= v
                ys[:, q] += c * self.m1[:, q][..., None]

    @staticmethod
    def strict(xs: F64, ln: F64, ok: Bools) -> None:
        for k in range(len(ln)):
            e = xs[..., k + 1, :, :] - xs[..., k, :, :]
            xs[..., k + 1, :, :] = np.where(
                ok[k][:, None], xs[..., k, :, :] + e * (ln[k] / (_len(e) + 1e-12))[..., None], xs[..., k, :, :]
            )

    def _near(self, xs: F64) -> None:
        for q in self.surf:
            core("normals", self.link_count, self.chain_count, xs, len(q.ii), q.ii, q.nv, int(q.ring), q.sgn, self.ns)
            if self.low[q.ids[0]]:  # a skirt is always outside the body axis, even when it is badly folded
                ids = q.ids
                n = self.ns[:, ids]
                h = self.hip[0]
                a = self.hip[1]
                r = xs[:, ids] - h
                r = _unit(r - a * (r @ a)[..., None])
                if self.how.lap is not None and self.now:
                    r = self._off_thigh(self.how.lap, self.now, xs[:, ids], r)
                self.ns[:, ids] = _unit(n * np.maximum(_dot(n, r), 0)[..., None] + 0.45 * r)

    def _collide(self, xs: F64, i: int, find: bool) -> None:
        x0 = xs[:, self.lng].copy()
        r, ts, r0, t0, h = self.f_r[i], self.f_t[i], self.f_r[i - 1], self.f_t[i - 1], 1 / (FPS * self.n)
        q = self.loose
        f = self.fg
        nb = len(r)
        if q.at.n:
            core(
                "body",
                q.at.n,
                q.at.ix,
                q.at.w,
                q.at.so,
                q.at.fr,
                q.at.c,
                self.f,
                q.r,
                q.hk,
                f64(self.home @ self.c_r.T),
                f64(self.c_r[:, 2]),
                0.006 * self.sc,
                nb,
                self.fd,
                *f,
                r,
                ts,
                r0,
                t0,
                self.radx,
                xs,
                self.w,
                self.cor,
                self.cv,
                self.cw,
                h,
                1.0,
                1.0 * self.sc,
            )
        if q := self.skirt:
            j = q.cap
            core(
                "skirt",
                q.at.n,
                q.at.ix,
                q.at.w,
                q.r,
                q.rc,
                nb,
                self.fd,
                *f,
                r,
                ts,
                r0,
                t0,
                self.radx,
                len(j),
                self.c_a[i][j],
                self.c_b[i][j],
                f64(self.cr[j] * self.capk[j][:, None]),
                q.cs,
                q.cgap,
                0 if self.grabbing else len(q.arm),
                q.arm,
                q.agap,
                0.60 * self.sc,
                self.ns,
                xs,
                self.w,
                self.cor,
                self.cv,
                self.cw,
                h,
                1.6 * self.sc,
            )
        for q in self.layers:
            y = q.on
            core(
                "sheet",
                self.chain_count,
                q.at.n,
                q.at.ix,
                q.at.w,
                q.at.so,
                q.at.fr,
                self.f,
                q.gap,
                q.flat,
                f64(self.c_r[:, 2]),
                q.near,
                int(find),
                None,
                len(y.ii),
                y.ii,
                y.nv,
                int(y.ring),
                self.ns,
                self.over,
                xs,
                self.xp,
                self.w,
                self.cor,
                self.cv,
                self.cw,
                h,
                0.075 * self.sc,
                0.060 * self.sc,
                0.35,
                0.6 * self.sc,
                0.0,
            )
        # no long lock sweeps across her face: in front of it, above the chin, it is led down
        if len(self.fr_) and self.face is not None:
            rh, th = self.face
            qs = (xs[:, self.fr_] - th) @ rh
            up = qs[..., 2] - 1.485 * self.sc
            w_ = (
                (1 - smooth((np.abs(qs[..., 0]) - 0.075 * self.sc) / (0.040 * self.sc)))
                * smooth((-0.030 * self.sc - qs[..., 1]) / (0.030 * self.sc))
                * self.m1[:, self.fr_]
            )
            g = np.clip(0.30 * up, 0, 0.0075 * self.sc) * w_
            sd = np.sign(self.pos[1, self.fr_, 0])
            f = np.clip(0.18 * up, 0, 0.0045 * self.sc) * w_
            v = -g[..., None] * rh[:, 2] + (f * sd)[..., None] * rh[:, 0]
            xs[:, self.fr_] += v
            self.cor[:, self.fr_] += v
        # what pushes a lock at one place bends it over a hand's breadth: the neighbours go along, or every contact
        # would be a corner
        if len(self.lng):
            d = xs[:, self.lng] - x0
            on = (_len(d) > 1e-7) * 1.0
            e = d.copy()
            t = on.copy()
            for j, w in ((1, 0.75), (2, 0.40), (3, 0.12)):
                e[j:] += w * d[:-j]
                e[:-j] += w * d[j:]
                t[j:] += w * on[:-j]
                t[:-j] += w * on[j:]
            e = e / np.maximum(t, 1.0)[..., None] * self.m1[:, self.lng][..., None]
            xs[:, self.lng] = x0 + e
            self.cor[:, self.lng] += e - d
        if (floor := self.floor) is not None:
            z = floor(xs.reshape(-1, 3)).reshape(xs.shape[:2]) if callable(floor) else floor
            z = np.maximum(z + np.minimum(self.rad, 0.02) * self.m1 - xs[..., 2], 0) * self.m1
            if callable(floor):
                k, c = np.where(z > 0.05 * self.sc)
                if len(k):
                    p = xs[k, c]
                    d = 0.05 * self.sc
                    east, west = floor(p + np.array([1, 0, 0.0]) * d), floor(p + np.array([-1, 0, 0.0]) * d)
                    north, south = floor(p + np.array([0, 1, 0.0]) * d), floor(p + np.array([0, -1, 0.0]) * d)
                    g = np.stack([east - west, north - south, np.zeros(len(p))], 1)
                    v = -_unit(g) * np.minimum(_len(g), 0.0035 * self.sc)[:, None]
                    xs[k, c] += v
                    self.cor[k, c] += v
                    z[k, c] = 0.0
            xs[..., 2] += z
            self.cor[..., 2] += z
            self.flo |= z > 0
        if self.now:
            for c in self.clear:
                self._keep_clear(c, xs, self.now.frame)

    def _keep_clear(self, c: _Free, xs: F64, f: float) -> None:
        """Cloth keeps out of a lane on the floor (see Lane)."""
        k = ramp((f - c.lane.frames[0]) / c.lane.fade) * (1 - ramp((f - c.lane.frames[1]) / c.lane.fade))
        if k <= 0:
            return
        q = self.fl
        d, w = c.way, c.width
        qs = xs[:, q, :2] - c.at
        a = qs @ d + 0.018 * self.sc
        z = xs[:, q, 2] - (0.0 if callable(self.floor) or self.floor is None else self.floor)
        b = np.abs(qs @ np.array([-d[1], d[0]]))
        # what lies on the floor goes back as a whole, the hem keeps pointing outwards; what is too long stands as
        # a soft fold behind it
        if c.lane.flat:
            e = (
                np.maximum(a, 0)
                * smooth((1.9 * w - b) / (0.9 * w))
                * smooth((0.16 * self.sc - z) / (0.07 * self.sc))
                * self.valid[:, q]
                * (a < c.long)
            ).max(0)
            e = (
                np.minimum(e * k * 0.5, 0.004 * self.sc)
                * smooth((0.30 * self.sc - z) / (0.18 * self.sc))
                * smooth((self.u[:, q] - 0.30) / 0.25)
                * self.m1[:, q]
            )
        else:
            e = (
                np.minimum(
                    np.maximum(a, 0)
                    * k
                    * smooth((0.16 * self.sc - z) / (0.07 * self.sc))
                    * smooth((1.9 * w - b) / (0.9 * w))
                    * 0.5,
                    0.004 * self.sc,
                )
                * self.m1[:, q]
                * (a < c.long)
            )
        xs[:, q, :2] -= e[..., None] * d
        self.cor[:, q, :2] -= e[..., None] * d

    def _off_thigh(self, lap: float | Curve, now: _Now, xs: F64, r: F64) -> F64:
        """Outside, for cloth that lies over a raised thigh, is away from that thigh and upwards, not away from the
        axis of the body: without this the direction flips and the lap boils. r: directions so far; lap (0..1 or a
        function of the frame) says how much"""
        a, b = now.a, now.b
        k = float(lap(now.frame) if callable(lap) else lap)
        if k <= 0:
            return r
        for i in [i for i, c in enumerate(self.cols) if c.name.startswith("thigh")]:
            ax: F64 = b[i] - a[i]
            ls = np.linalg.norm(ax)
            ax = ax / ls
            lie = ramp(float((ax[2] + 0.85) / 0.5))  # 0 = the thigh hangs, 1 = it is raised
            if lie <= 0:
                continue
            p: F64 = xs - a[i]
            h = np.clip(p @ ax, 0, ls)
            e = p - h[..., None] * ax
            d = _len(e)
            up = np.array([0, 0, 1.0]) - ax * ax[2]
            o = _unit(_unit(e) + 1.1 * _unit(up))
            w = (
                k
                * lie
                * smooth((0.26 * self.sc - d) / (0.10 * self.sc))
                * smooth((h + 0.02 * self.sc) / (0.10 * self.sc))
            )
            r = _unit(r * (1 - w)[..., None] + o * w[..., None])
        return r

    def _grab(self, xs: F64, frame: float, rs: F64, ts: F64) -> None:
        """Cloth held by a hand: the nearest nodes of a sheet are drawn into the hand and follow it. rs, ts: turn and
        place of the bones now."""
        self.grabbing = False
        for s in self.grabs:
            g = s.grab
            if frame < g.f0 or frame > g.f1 + 5 or g.bone not in self.body.i:
                continue
            b = self.body.i[g.bone]
            h: F64 = rs[b] @ (self.body.palm[g.bone] * self.sc) + ts[b]
            self.grabbing = True
            if s.nodes is None:
                m = np.array([c.group == g.group for c in self.chain_list])
                ds = np.where(self.valid & m[None] & (self.m1 > 0), _len(xs - h), 9.0)
                ds[:3] = 9.0
                o = np.argsort(ds.ravel())[:8]
                k, c = np.unravel_index(o, ds.shape)
                s.nodes = (k, c)
                d = ds.ravel()[o]
                s.w = np.exp(-(((d - d.min()) / (0.05 * self.sc)) ** 2))
                s.o = (xs[s.nodes] - h) @ rs[b]
                if d.min() > 0.22 * self.sc:
                    say(f"dyn: {g.bone} is {d.min():.2f} m away from the cloth it should hold")
            u = ramp((frame - g.f0) / 6) * (1 - ramp((frame - g.f1) / 5))
            tgt = h + (s.o * (1 - 0.75 * u)) @ rs[b].T
            xs[s.nodes] += (tgt - xs[s.nodes]) * (s.w * u * 0.55)[:, None]

    def _bell(self, gx: F64, rp: F64, w: float, t: float) -> F64:
        """Goal shape of a skirt in a fast spin: every rib opens to a wide even bell, sixteen soft petals and a slow
        wave run round the hem."""
        ids = self.ring
        ax = rp[ids][:, :, 2]
        o = np.einsum("cij,cj->ci", rp[ids], self.out[ids])
        o = _unit(o - ax * _dot(o, ax)[:, None])
        e = gx[1:, ids] - gx[:-1, ids]
        ls = _len(e)
        um = 0.5 * (self.u[1:, ids] + self.u[:-1, ids])
        al = np.arccos(np.clip(-_dot(e, ax[None]) / (ls + 1e-9), -1, 1))
        wave = 0.10 * np.sin(self.f1[1:, ids] - 5.2 * t) + 0.16 * self.petal[1:, ids] / 9.0
        al = np.minimum(al + w * (np.radians(30 + 16 * um) + wave * um), 1.42)
        d = ls[..., None] * (o[None] * np.sin(al)[..., None] - ax[None] * np.cos(al)[..., None])
        gx = gx.copy()
        gx[1:, ids] = gx[0, ids] + np.cumsum(d, 0)
        return gx

    def _laid(self, gx: F64, rp: F64) -> F64:
        """Skirts, sashes and tails that reach the floor (kneeling, sitting on a step) are laid out on it, pointing
        away from the body, instead of being pressed through it."""
        ids = self.fl
        floor = self.floor
        if floor is None or not len(ids):
            return gx

        def fz(p: F64) -> F64:
            return floor(p) if callable(floor) else np.full(len(p), float(floor))

        r = np.minimum(self.rad[ids], 0.02)
        qs = gx[:, ids]
        if not (qs[..., 2] < fz(qs.reshape(-1, 3)).reshape(qs.shape[:2]) + r).any():
            return gx
        e = qs[1:] - qs[:-1]
        out = np.einsum("cij,cj->ci", rp[ids], self.out[ids])
        out[:, 2] = 0
        out = _unit(out)
        qs = qs.copy()
        ls = self.len[:, ids]
        for k in range(len(e)):
            p = qs[k] + e[k]
            z = fz(p) + r
            dz = np.clip(z - qs[k][:, 2], -ls[k], ls[k])
            h = np.sqrt(np.maximum(ls[k] ** 2 - dz**2, 0))
            q = qs[k] + out * h[:, None]
            q[:, 2] = qs[k][:, 2] + dz
            qs[k + 1] = np.where((p[:, 2] < z)[:, None], q, p)
        gx = gx.copy()
        gx[:, ids] = qs
        return gx

    def _stage(self, frame: float) -> None:
        """What changes with the frame: the size of the colliders (Cloth.swell)."""
        if self.how.swell:
            self.capk[:] = 1
            for p, v in self.how.swell.items():
                self.capk[[j for j, c in enumerate(self.cols) if c.name.startswith(p)]] = float(
                    v(frame) if callable(v) else v
                )
            self.radx[:] = [0.0 if j < 0 else (self.capk[j] - 1) * self.cr[j].mean() for j in self.stand]

    # ---- run
    def run(self, frames: Ints, wind: Air | None = None, vmax: float = 7.0) -> F64:
        """frames: consecutive film frames (already sampled in self.body); vmax: no node is faster than this against her
        body (m/s). Returns node positions (F,K,C,3) in world space."""
        n = self.n
        h = 1 / (FPS * n)
        qs, r, t = self.body.substeps(n)
        s = len(qs)
        par = self.par
        m3 = self.m1[..., None]
        ws = self.w
        g = self.gvec
        k, c_all = self.link_count, self.chain_count
        t0 = frames[0] / FPS
        nb = len(self.body.names)
        omg = np.zeros((s, nb))
        omg[1:] = 2 * np.arccos(np.clip(np.abs(_dot(qs[1:], qs[:-1])), 0, 1)) / h
        k_ = np.ones(2 * n + 1) / (2 * n + 1)
        omg = np.stack([np.convolve(np.pad(omg[:, j], n, "edge"), k_, "valid") for j in range(nb)], 1)
        tail = omg.copy()
        fd = math.exp(-1 / (9.0 * n))
        for i in range(1, s):
            tail[i] = np.maximum(omg[i], tail[i - 1] * fd)  # remembers a fast turn for some frames after it stopped
        hp = self.body.i.get("hips", 0)
        bell = np.zeros(s)
        if len(self.ring):  # opens a little behind the rotation, closes slowly
            b_ = smooth((tail[:, hp] - 4.5) / 4.5)
            for i in range(1, s):
                bell[i] = bell[i - 1] + (b_[i] - bell[i - 1]) * (
                    1 - math.exp(-h / (0.10 if b_[i] > bell[i - 1] else 0.22))
                )

        def goal(i: int) -> tuple[F64, F64, F64]:
            rps, tp = r[i][par], t[i][par]
            gx = g0 = np.einsum("cij,kcj->kci", rps, self.pos) + tp
            if bell[i] > 0.002:
                gx = self._bell(gx, rps, bell[i], t0 + i * h)
            return self._laid(gx, rps), rps, g0  # shape to aim at, frames, and the plain rigid copy (for velocities)

        a_all = np.einsum("smij,mj->smi", r[:, self.cb], self.a0) + t[:, self.cb]
        bs = np.einsum("smij,mj->smi", r[:, self.cb], self.b0) + t[:, self.cb]
        self.c_a, self.c_b = f64(a_all), f64(bs)
        self.f_r = f64(r[:, self.fi])
        self.f_t = f64(t[:, self.fi])
        k_ = np.exp(-0.5 * (np.arange(-3 * n, 3 * n + 1) / (1.1 * n)) ** 2)
        k_ /= k_.sum()
        src = [self.body.i[b] for b in ("hips", "chest", "head") if b in self.body.i]
        v_ = np.array([np.einsum("sij,j->si", r[:, b], self.body.h0[b] * self.sc) + t[:, b] for b in src]).mean(0)
        v_ = np.asarray(np.gradient(v_, axis=0), float) / h if s > 1 else np.zeros((s, 3))
        v_ = np.stack([np.convolve(np.pad(v_[:, j], 3 * n, "edge"), k_, "valid") for j in range(3)], 1)
        push = np.asarray(np.gradient(v_, axis=0), float) / h if s > 1 else np.zeros((s, 3))
        # her own acceleration, felt by hair and cloth: small ones in full, big ones held back
        push = -push / (1 + _len(push)[:, None] / (1.6 * self.sc))
        self._stage(frames[0])
        x, rp, gp = goal(0)
        x = f64(x).copy()
        vs = np.zeros_like(x)
        self.f[:] = qs[0][par]
        sg = self.kg * h * h
        sg = (sg / (1 + sg))[..., None] * m3
        ed = np.exp(-self.cd * h)[..., None]
        ei = (1 - np.exp(-self.ci * h))[..., None]
        eb = (1 - np.exp(-self.bd * h))[None, :, None]
        vt = (
            np.gradient(t[:, hp] + np.einsum("sij,j->si", r[:, hp], self.body.h0[hp] * self.sc), axis=0) / h
            if s > 1
            else np.zeros((s, 3))
        )
        nu = self.nu[None, :, None]
        self.ns[:] = 0
        self._axis(0, r, n)
        self._near(x)
        phi = 0.0
        wn = self.wn[..., None]
        out = np.empty((len(frames), *x.shape))
        out[0] = x
        self.stream = np.zeros((len(frames), c_all))
        vm = vmax * self.sc
        nb_l, nb_r = self.nb_l, self.nb_r
        ch_ = self.body.i.get("chest", -1)
        hd_ = self.body.i.get("head", -1)
        lng = self.long
        opn = np.zeros(c_all)
        windy = np.zeros(c_all)
        lay = np.zeros(c_all)
        lies = np.zeros(c_all, bool)
        sd_ = np.sign(self.pos[1, :, 0])
        dep = self.dep
        one = np.ones((k, c_all))
        us = self.u * self.valid * lng
        us = us / (us.sum(0) + 1e-9)
        cc = np.arange(c_all)
        ka = np.array([np.searchsorted(self.u[: self.num[c], c], 0.30) for c in cc])
        kb = np.array([min(self.num[c] - 1, np.searchsorted(self.u[: self.num[c], c], 0.82)) for c in cc])
        vis = self.rate(0.24)
        em = _unit(self.pos[kb, cc] - self.pos[ka, cc])
        et = _unit(self.pos[self.num - 1, cc] - self.pos[kb, cc])
        bow = et - em * _dot(em, et)[:, None]
        bow = bow / (_len(bow)[:, None] + 0.06)
        curl = np.ones(c_all)
        rough = np.where(self.long, 0.10, np.where(self.sheet, 0.10, np.where(self.strip, 0.12, 0.45)))
        fr = np.array([self.rate(np.float64(q)) for q in rough])[None, :, None]
        lash = self.rate(0.40)
        # speed at which a contact may let go: what lies on her comes to rest instead of bouncing in small hops
        let = np.where(self.low, 0.25, np.where(self.sheet, 0.10, 0.02))[None] * self.sc
        air_ = np.zeros_like(x)
        gale = np.zeros_like(x)
        vos = np.zeros_like(x)
        for i in range(1, s):
            f = frames[0] + i / n
            self._stage(f)
            gn, rp, gr = goal(i)
            q = qs[i][par]
            rb = rp  # rb: rotation of the body part, rp: frame that carries the rest shape
            if len(dep):  # chains hanging from other chains
                pc, pk = self.link[dep].T
                qd = self.f[np.minimum(pk, self.num[pc] - 2), pc]
                rd = qmat(qd)
                td = x[pk, pc] - np.einsum("cij,cj->ci", rd, self.pos[pk, pc])
                gn = gn.copy()
                gn[:, dep] = np.einsum("cij,kcj->kci", rd, self.pos[:, dep]) + td
                q = q.copy()
                q[dep] = qd
                rp = rp.copy()
                rp[dep] = rd
            vg = (gr - gp) / h
            # fast spins hand part of the rotation over: hair neither winds up round her nor stands out like a propeller
            cy = (0.46 * smooth((omg[i, par] - 3.0) / 5.0) + 0.18 * smooth((omg[i, par] - 8.0) / 4.0)) * self.carry
            if cy.max() > 0.01:
                hd = self._hd(self.body, i, n)[par]
                rr = np.einsum("cij,ckj->cik", rb, r[i - 1][par])
                x = x + (cy[:, None] * (np.einsum("cij,kcj->kci", rr, x - hd) + hd - x)) * m3
            vs = vs + (vg - vs) * ei
            vs = vs + (vt[i] - vs) * (eb * (1 - 0.80 * (opn * self.front * windy))[None, :, None])
            vs = vs * ed
            # the faster an end flies, the more the air holds it: no whip crack
            vs = vt[i] + (vs - vt[i]) / (1 + self.wh * _len(vs - vt[i])[..., None] * h)
            if self.sheet.any():
                vss = vs.copy()
                vss[1:-1] += nu * 2 * (0.5 * (vs[:-2] + vs[2:]) - vs[1:-1])
                vss = np.where(self.valid[..., None], vss, 0)
                vs = np.where(self.sheet[None, :, None], vss + vis * (0.5 * (vss[:, nb_l] + vss[:, nb_r]) - vss), vs)
            if self.coh is not None:
                q_ = self.coh
                vs = f64(vs)
                vos[:] = vs
                core("cohere", k * c_all, len(q_.at), q_.start, q_.nb, q_.w, q_.at, q_.share, vs, vos)
                vs, vos = vos, vs
            tw = tail[i, par]
            le = smooth((tw - 3.0) / 3.5)
            fast = np.where(self.sheet, smooth((tw - 5.0) / 4.0), 0)
            l0 = self.l0 * (1 - 0.62 * fast)
            # leash: in a fast turn nothing may lag or overshoot by more than about a quarter turn, so skirts cannot
            # wring and hair cannot wrap round her
            l1 = self.l1 * (1 - 0.45 * fast)
            if le.max() > 0.01:
                hd = self._hd(self.body, i, n)[par]
                ax = rb[:, :, 2]
                rr = np.einsum("cij,ckj->cik", rb, r[i - 1][par])
                rx = x - hd
                rg = gn - hd
                rx = rx - ax * _dot(rx, ax)[..., None]
                rg = rg - ax * _dot(rg, ax)[..., None]
                de = np.abs(np.arctan2(_dot(_cross(rg, rx), np.broadcast_to(ax, rx.shape)), _dot(rg, rx)))
                vr = (np.einsum("cij,kcj->kci", rr, x - hd) + hd - x) / h * (1 - cy)[:, None]
                vs = (
                    vs
                    + (vr - vs) * (le * lash * smooth((de - l0) / (l1 - l0)) * (_len(rg) > 0.03 * self.sc))[..., None]
                )
            up_ = np.ones(c_all)  # a raised arm carries its half of the capelet along instead of slipping out under it
            if len(self.worn) and ch_ >= 0:
                qa = 2 * np.arccos(np.clip(np.abs(_dot(qs[i][par], qs[i][ch_][None])), 0, 1))
                up_ = np.where(self.cape, 1 - 0.58 * smooth((qa - 0.55) / 0.75), 1.0)
            # what is left of the forces that keep the curl
            hold = (1 - 0.62 * np.minimum(1.0, opn * curl)[None] * self.tipn)[..., None]
            a = g + np.einsum("cij,kcj->kci", rp, self.pre) * hold + self.sw[..., None] * push[i]
            if push[i, 2] > 0:
                # (when she goes down the tails of the bow come along)
                a[:, self.tails, 2] -= self.sw[:, self.tails] * push[i, 2]
            if wind is not None:
                if i % 2:
                    # the air changes slowly: every second step is enough
                    air_ = wind(t0 + (i + 0.5) * h, x.reshape(-1, 3)).reshape(x.shape)
                gale = wn * air_
                if self.surf:  # cloth: pressure on the surface plus running waves
                    m = _len(gale)
                    nw = np.abs(_dot(self.ns, gale)) / (m + 1e-9)
                    phi += 2 * np.pi * h * (0.75 + 0.085 * float(m[:, self.sheet].max()))
                    fl = (
                        self.flut
                        * self.flutter
                        * (0.95 * np.sin(self.f1 - phi) + 0.70 * np.sin(self.f2 - 1.37 * phi))
                        * m
                    )
                    gale = np.where(
                        self.sheet[None, :, None],
                        gale * (0.55 + 0.60 * nw)[..., None] + self.ns * fl[..., None],
                        gale,
                    )
                up = a[..., 2] + gale[..., 2]
                lid = np.where(self.front, -5.0, 1.0)
                gale[..., 2] += np.where(up > lid, lid + 3 * np.tanh((up - lid) / 3) - up, 0)
                a = a + gale  # (no updraught lifts the locks in front into her face)
            if lng.any():  # curls open while the air streams (wind or her own speed), and close again slowly
                blow = (_len(gale) * us).sum(0)
                calm_ = 1 - (ramp(float((tail[i, ch_] - 1.6) / 2.0))) if ch_ >= 0 else 1.0
                # in a real wind the locks in front stream as well (not while she throws herself round: then they keep
                # to her chest), and may come to lie on the shoulder
                windy = windy + (smooth((blow - 1.5) / 3.0) * calm_ - windy) * (
                    1 - math.exp(-h / (0.25 if calm_ > 0.5 else 0.08))
                )
                if wind is not None and len(self.fr_):
                    d_: F64 = (gale * us[..., None]).sum(0) @ r[i][ch_]
                    over_ = sd_ * d_[:, 0] + 0.5 * d_[:, 1]
                    tg_ = smooth(windy / 0.4) * smooth((over_ / (blow + 1e-6) + 0.05) / 0.45)
                    # but only the lock that is blown over its own shoulder; what has come to lie there stays
                    # supported when the wind drops
                    lay = lay + (tg_ - lay) * (1 - np.exp(-h / np.where((tg_ < lay) & lies, 6.0, 0.12)))
                for y_ in self.layers:
                    y_.flat[:] = (self.front * (1 - lay))[y_.at.c]
                    # and there the wind pulls it over the hem: a little more room
                    y_.gap[:] = y_.gap0 + (0.009 * self.sc * self.front * lay)[y_.at.c]
                air = blow + 0.55 * _len(vg).mean(0) + 0.8 * (_len(vs - vg) * us).sum(0)
                o_ = smooth((air - 0.6) / 1.6)
                e0 = x[kb, cc] - x[ka, cc]
                e1 = gr[kb, cc] - gr[ka, cc]
                away = np.arccos(np.clip(_dot(e0, e1) / (_len(e0) * _len(e1) + 1e-9), -1, 1))
                # and the curls belong to hair that hangs: the further a lock swings out, the straighter its end
                o_ = np.maximum(o_, smooth((away - 0.10) / 0.42)) * lng
                opn = opn + (o_ - opn) * (1 - np.exp(-h / np.where(o_ > opn, 0.16, 0.80)))
                e0, e1 = _unit(e0), _unit(e1)
                go = e0 - e1
                al = _dot(qrot(qbetween(e1, e0), np.einsum("cij,cj->ci", rb, bow)), go) / (_len(go) + 0.10)
                # all ends turn the way the hair streams: a curl that points against it is drawn out completely
                curl = curl + (np.clip(1 - ROD.side * al, 0, 1 / ROD.open) - curl) * (1 - math.exp(-h / 0.20))
            sp = _len(vs - vg)
            over = sp > vm
            if over.any():
                vs = np.where(over[..., None], vg + (vs - vg) * (vm / (sp + 1e-9))[..., None], vs)
            y = x + (vs * h + a * h * h) * m3
            y[0] = gn[0]
            y += sg * hold * (gn - y)
            if bell[i] > 0.002:
                kb_ = 130 * bell[i] * h * h
                y[:, self.ring] += (kb_ / (1 + kb_)) * m3[:, self.ring] * (gn[:, self.ring] - y[:, self.ring])
            y = f64(y)
            x = f64(x)
            core(
                "rods",
                k,
                c_all,
                self.num,
                self.rods.on,
                y,
                x,
                f64(q),
                self.t0,
                *self.rods.low,
                *self.rods.first,
                self.rods.m,
                self.rods.b,
                self.rods.bt,
                self.rods.il,
                f64(one - opn[None] * curl[None] * self.curlw),
                self.f,
            )
            if self.coh is not None:
                q_ = self.coh
                o_ = (opn * lng * ~self.front)[q_.c] * q_.late
                # while the hair streams its ends draw together: few full points instead of many single ones
                core(
                    "tether",
                    len(q_.at),
                    q_.start,
                    q_.nb,
                    q_.w,
                    q_.at,
                    f64(q_.rest + (np.minimum(q_.close, q_.rest) * 0.8 - 0.022 * self.sc - q_.rest) * o_),
                    0.030 * self.sc,
                    260.0 * h * h,
                    y,
                )
            if self.gath is not None:
                self._gather(self.gath, y, opn, h)
            if len(self.lng):
                self._unfold(y)
            if self.legs and self.sash is not None:
                if t_ := self._over_thigh(self.sash, self.legs, gn, a_all[i], bs[i]):
                    k_ = 320.0 * t_[1] * h * h * smooth(self.u[:, self.sash] / 0.12) * self.m1[:, self.sash]
                    y[:, self.sash] += (k_ / (1 + k_))[:, None] * (t_[0] - y[:, self.sash])
            # a drawn shape for some of the cloth, softly, before contacts and lengths have their say
            if self.how.shape and (sh_ := self.how.shape(f, gn, self, a_all[i], bs[i])):
                # (sashes and bow tails are not part of the drawing: they lie on it)
                ks_ = sh_[1] * ~self.strip[None] * h * h
                y += (ks_ / (1 + ks_))[..., None] * m3 * (sh_[0] - y)
            if len(self.mid):  # cloth: neighbours form a smooth surface
                m = self.mid
                y[:, m] += (np.where(self.low[m] | self.cape_big[m], 0.05 * self.q, 0.12) * self.midw)[..., None] * (
                    0.5 * (y[:, nb_l[m]] + y[:, nb_r[m]]) + np.einsum("cij,kcj->kci", rp[m], self.mid0) - y[:, m]
                )
            self.now = _Now(a_all[i], bs[i], f)
            self.c_r = r[i][self.chest]
            self.c_t = t[i][self.chest]
            self.face = (r[i][hd_], t[i][hd_]) if hd_ >= 0 else None
            self._axis(i, r, n)
            self._near(y)
            self.cor[:] = 0
            self.cv[:] = 0
            self.cw[:] = 0
            self.flo[:] = False
            self.xp = x
            for it in range(self.how.iters):
                if len(self.pa):
                    core("lateral", k, c_all, len(self.pa), self.pa, self.pb, *self.lat, 0.42, 0.05 * self.q, y, ws)
                if self.grabs:
                    self._grab(y, f, r[i], t[i])
                self._collide(y, i, it == 0 and (i - 1) % n == 0)
                self._head_things(y, gn)
                if self.sash is not None and self.bloom is not None:
                    self._under_flower(self.sash, self.bloom, y)
                if len(self.worn):
                    w = self.worn
                    v = y[:, w] - y[0, w]
                    gv = gn[:, w] - gn[0, w]
                    lv = _len(v) + 1e-9
                    gh = gv / (_len(gv)[..., None] + 1e-9)
                    cs = np.clip(_dot(v, gh) / lv, -1, 1)
                    th = np.arccos(cs)
                    lm = self.lim[:, w] * up_[None, w]
                    a0 = 0.55 * lm
                    a1 = a0 + (lm - a0) * (1 - np.exp(-np.maximum(th - a0, 0) / (lm - a0)))
                    eh = _unit(v - gh * (cs * lv)[..., None])
                    y[:, w] = np.where(
                        ((th > a0) & (self.m1[:, w] > 0))[..., None],
                        y[0, w] + lv[..., None] * (gh * np.cos(a1)[..., None] + eh * np.sin(a1)[..., None]),
                        y[:, w],
                    )
                    n0 = np.einsum("cij,kcj->kci", rp[w], self.wn0[:, w])
                    dp = np.maximum(-0.0012 * self.sc - _dot(y[:, w] - gn[:, w], n0), 0) * self.m1[:, w]
                    y[:, w] += dp[..., None] * n0
                core("length", k, c_all, self.num, y, ws, self.len, 2)
            self._pad(y)
            vs = (y - x) / h
            cl = _len(self.cor)
            hit = cl > 1e-6
            # which of the locks in front lie on something now: pushed upwards by cloth that is not itself being
            # thrown up by an arm
            if lay.any():
                q_ = self.fr_
                u_ = self.c_r[:, 2]
                p_ = np.array([0.10, 0, 1.40]) * self.sc
                vc = ((r[i][ch_] - r[i - 1][ch_]) @ p_ + t[i][ch_] - t[i - 1][ch_]) / h
                on = hit[:, q_] & (self.cw[:, q_] > 1e-9) & ((self.cor[:, q_] @ u_) > 0.45 * cl[:, q_])
                ri = np.where(on, (self.cv[:, q_] / (self.cw[:, q_][..., None] + 1e-12) - vc) @ u_, -9.0).max(0)
                lies[:] = False
                lies[q_] = on.any(0) & (ri < 0.6 * self.sc)
            if hit.any():  # contacts: no bounce, a little friction against what they touch
                nn = self.cor / (cl[..., None] + 1e-12)
                vb = np.where((self.cw > 1e-9)[..., None], self.cv / (self.cw[..., None] + 1e-12), vg)
                vo = _dot(vs - vb, nn)
                vs = vs - np.where(hit, np.maximum(vo - let, 0), 0)[..., None] * nn
                # sashes, tails and tassels hold on to what they lie on, hair slides
                vs = np.where(hit[..., None], vs + fr * (vb - vs), vs)
            if len(self.fr_):
                q = self.fr_
                # nothing throws the locks in front of her shoulders up
                vs[:, q, 2] = np.minimum(vs[:, q, 2], np.maximum(vt[i][2], 0) + 0.35 * self.sc)
            rub = self.how.rub if isinstance(self.how.rub, (int, float)) else self.how.rub(f)
            if rub and self.flo.any():
                # cloth that lies on the floor stays where it lies (hair slides)
                vs[..., :2] = np.where(
                    (self.flo & (par == hp))[..., None], vs[..., :2] * (1 - self.rate(rub)), vs[..., :2]
                )
            x = y
            gp = gr
            if i % n == 0:
                out[i // n] = x
                self.stream[i // n] = opn
        return out

    def _axis(self, i: int, rs: F64, n: int) -> None:
        j = self.body.i.get("hips", 0)
        self.hip = (self._hd(self.body, i, n)[j], rs[i][j][:, 2])

    @staticmethod
    def _hd(body: Body, i: int, n: int) -> F64:
        """Head positions of the sampled bones at substep i (pivot for handed-over rotation)."""
        f = i / n
        j = min(int(f), len(body.head) - 1)
        k = min(j + 1, len(body.head) - 1)
        return body.head[j] * (1 - f + j) + body.head[k] * (f - j)

    def _pad(self, xs: F64) -> None:
        if self.num.min() < self.link_count:
            last = xs[self.num - 1, np.arange(self.chain_count)]
            xs[:] = np.where(self.valid[..., None], xs, last[None])

# ------------------------------------------------------------------ keys
def channelbag(ob: bpy.types.Object) -> bpy.types.ActionChannelbag:
    """Action, slot and channelbag of an object, created when missing (Blender 5.3 layered actions)."""
    from bpy_extras import anim_utils

    if (ad := ob.animation_data_create()) is None:
        raise TypeError(f"{ob.name} takes no keys")
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(ob.name)
        ad.action = act
    sl = (
        ad.action_slot
        or next((x for x in act.slots if x.target_id_type in ("OBJECT", "UNSPECIFIED")), None)
        or act.slots.new(id_type="OBJECT", name=ob.name)
    )
    if ad.action_slot is None:
        ad.action_slot = sl
    return anim_utils.action_ensure_channelbag_for_slot(act, sl)

def write(cb: bpy.types.ActionChannelbag, path: str, frames: Row | Ints, vals: Floats, step: bool = False) -> None:
    """Replace keys of path inside [frames[0],frames[-1]] by vals (n,dim), keep the others. step: held drawings (on
    twos)."""
    fr = np.asarray(frames, np.float32)
    vals = np.asarray(vals, np.float32).reshape(len(fr), -1)
    for i in range(vals.shape[1]):
        fc = cb.fcurves.find(path, index=i) or cb.fcurves.new(path, index=i)
        kp = fc.keyframe_points
        n0 = len(kp)
        co = np.empty(n0 * 2, np.float32)
        ip = np.empty(n0, np.int32)
        if n0:
            read(kp, "co", co)
            read(kp, "interpolation", ip)
            co = co.reshape(-1, 2)
            m = (co[:, 0] < fr[0] - 0.01) | (co[:, 0] > fr[-1] + 0.01)
            co, ip = co[m], ip[m]
        else:
            co = co.reshape(-1, 2)
        new = np.stack([fr, vals[:, i]], 1)
        al = np.concatenate([co, new])
        ai = np.concatenate([ip, np.full(len(fr), 0 if step else 1, np.int32)])
        o = np.argsort(al[:, 0], kind="stable")
        al, ai = al[o], ai[o]
        n = len(al)
        if n > n0:
            kp.add(n - n0)
        elif n < n0:
            kp.clear()
            kp.add(n)
        fill(kp, "co", al.ravel())
        fill(kp, "interpolation", ai)
        hl = al.copy()
        hl[:, 0] -= 0.33
        hr = al.copy()
        hr[:, 0] += 0.33
        fill(kp, "handle_left", hl.ravel())
        fill(kp, "handle_right", hr.ravel())

def xsheet(f0: int, f1: int, on_twos: bool | int | Sequence[int], rig: bpy.types.Object | None = None) -> Ints:
    """Frames that get a new drawing. on_twos: False (all), True (the sheet stored on the rig by anim, else every
    second), step number, or a list."""
    al = np.arange(int(f0), int(f1) + 1)
    if on_twos is False:
        return al
    if on_twos is True:
        on_twos = json.loads(str(sheet)) if rig is not None and (sheet := rig.get("xsheet")) else 2
    if isinstance(on_twos, int):
        return np.unique(np.r_[int(f0), al[al % on_twos == 0]])
    return np.unique(np.r_[int(f0), np.array([f for f in on_twos if f0 <= f <= f1], int)])

def _first_key(rig: bpy.types.Object, bones: list[str]) -> float | None:
    ad = rig.animation_data
    if not ad or not ad.action:
        return None
    t: list[float] = []
    keep = {f'pose.bones["{b}"]' for b in bones}
    for fc in channelbag(rig).fcurves:
        if fc.data_path.split(".rotation")[0].split(".location")[0] in keep or not fc.data_path.startswith("pose"):
            t.append(fc.range()[0])
    return min(t) if t else None

def _links(ps: F64, num: Ints) -> tuple[F64, Bools]:
    """directions of the links of padded chains (K,C,3), which of them exist"""
    ok = np.arange(1, len(ps))[:, None] < num[None]
    e = ps[1:] - ps[:-1]
    return np.where(ok[..., None], e / (_len(e)[..., None] + 1e-12), np.array([0, 0, -1.0])), ok

def frames_of(xs: F64, qp: F64, t0: F64, ok: Bools) -> F64:
    """Link orientations: parallel transport from the parent (no twist added). xs (F,K,C,3), qp (F,C,4) ->
    (F,K-1,C,4)."""
    out = np.empty((len(xs), len(t0), xs.shape[2], 4))
    q = qp.copy()
    for k in range(len(t0)):
        d = qrot(q, np.broadcast_to(t0[k], (*q.shape[:-1], 3)))
        t = _unit(xs[:, k + 1] - xs[:, k])
        q = np.where(ok[k][:, None], qmul(qbetween(d, t), q), q)
        out[:, k] = q
    return out

def surface_roll(s: Sim, xs: F64, qf: F64, t0s: F64, ok: Bools) -> F64:
    """Turn sheet bones about their own axis so that they follow the neighbouring panels."""
    ids = np.where(s.sheet)[0]
    if not len(ids):
        return qf
    p = s.rest_pos
    l_ = p[:, s.nb_r[ids]] - p[:, s.nb_l[ids]]
    e0 = 0.5 * (l_[1:] + l_[:-1])
    lx = xs[:, :, s.nb_r[ids]] - xs[:, :, s.nb_l[ids]]
    e = 0.5 * (lx[:, 1:] + lx[:, :-1])
    t = _unit(xs[:, 1:, ids] - xs[:, :-1, ids])
    t0 = t0s[:, ids]
    a0 = _unit(e0 - t0 * _dot(e0, t0)[..., None])
    q = qf[:, :, ids]
    a = qrot(q, np.broadcast_to(a0, (*q.shape[:-1], 3)))
    eh = e - t * _dot(e, t)[..., None]
    w = smooth((_len(eh) / (_len(e0) + 1e-9) - 0.15) / 0.5)
    b = _unit(eh)
    ang = np.arctan2(_dot(_cross(a, b), t), _dot(a, b))
    w = w * smooth((math.pi * 0.80 - np.abs(ang)) / 0.6)
    ang = ang * w * 0.85
    r = np.empty((*ang.shape, 4))
    r[..., 0] = np.cos(ang / 2)
    r[..., 1:] = t * np.sin(ang / 2)[..., None]
    qf = qf.copy()
    qf[:, :, ids] = np.where(ok[:, ids][..., None], qmul(r, q), q)
    return qf

def strip_roll(s: Sim, xs: F64, qf: F64) -> F64:
    """Sashes and bow tails lie flat: where they are close to the skirt they turn about their own axis until their
    face follows its surface, as they do in the rest pose. xs (F,K0,C,3) metres"""
    q = next((y for y in s.surf if y.ring and s.low[y.ids[0]]), None)
    cs = [int(c) for c in np.where(s.strip)[0]]
    if q is None or not cs:
        return qf
    ids, sgn = q.ids, q.sgn
    nv = int(s.num0[ids].min())

    def nrm(zs: F64) -> F64:
        e = np.roll(zs, -1, -2) - np.roll(zs, 1, -2)
        f = np.gradient(zs, axis=-3)
        return _unit(_cross(f, e)) * sgn

    ps = s.rest_pos[:nv][:, ids]
    nps = nrm(ps)
    g_ = xs[:, :nv][:, :, ids]
    ng = nrm(g_)
    fs = len(xs)
    pf, npf = ps.reshape(-1, 3), nps.reshape(-1, 3)
    gf, ngf = g_.reshape(fs, -1, 3), ng.reshape(fs, -1, 3)
    qf = qf.copy()

    def near(p: F64, zs: F64, ns: F64, w: float = 0.05) -> tuple[F64, F64]:
        d2 = ((zs - p[..., None, :]) ** 2).sum(-1)
        g = np.exp(-(d2 - d2.min(-1, keepdims=True)) / (w * s.sc) ** 2 * 4)[..., None]
        return _unit((ns * g).sum(-2)), np.sqrt(d2.min(-1))

    for c in cs:
        n = int(s.num0[c]) - 1
        a_all = np.zeros((fs, n))
        ws = np.zeros((fs, n))
        for k in range(n):
            n0, _ = near(0.5 * (s.rest_pos[k, c] + s.rest_pos[k + 1, c]), pf, npf)
            n1, d = near(0.5 * (xs[:, k, c] + xs[:, k + 1, c]), gf, ngf)
            t = _unit(xs[:, k + 1, c] - xs[:, k, c])
            a = qrot(qf[:, k, c], np.broadcast_to(n0, (fs, 3)))
            a = _unit(a - t * _dot(a, t)[:, None])
            b = n1 - t * _dot(n1, t)[:, None]
            lb = _len(b)
            a_all[:, k] = np.arctan2(_dot(_cross(a, _unit(b)), t), _dot(a, _unit(b)))
            ws[:, k] = (
                smooth((0.11 * s.sc - d) / (0.05 * s.sc))
                * smooth((lb - 0.25) / 0.35)
                * smooth((2.6 - np.abs(a_all[:, k])) / 0.7)
                * (1 if k else 0.0)
            )
        a = a_all * ws
        e = np.pad(a, ((0, 0), (1, 1)), "edge")
        a = 0.25 * e[:, :-2] + 0.5 * e[:, 1:-1] + 0.25 * e[:, 2:]
        for k in range(n):
            t = _unit(xs[:, k + 1, c] - xs[:, k, c])
            r_ = np.concatenate([np.cos(a[:, k] / 2)[:, None], t * np.sin(a[:, k] / 2)[:, None]], 1)
            qf[:, k, c] = qmul(r_, qf[:, k, c])
    return qf

def spline(xs: F64, at: F64) -> F64:
    """natural cubic spline through equally counted nodes xs (F,n,3) at parameters `at` (in nodes): the curvature runs
    through without a step"""
    n = xs.shape[1]
    a_all = np.zeros((n, n))
    a_all[0, 0] = a_all[-1, -1] = 1
    for i in range(1, n - 1):
        a_all[i, i - 1 : i + 2] = (1, 4, 1)
    r = np.zeros_like(xs)
    r[:, 1:-1] = 6 * (xs[:, 2:] - 2 * xs[:, 1:-1] + xs[:, :-2])
    ms = np.einsum("ij,fjx->fix", np.linalg.inv(a_all), r)
    i = np.clip(np.floor(at).astype(int), 0, n - 2)
    f = (at - i)[None, :, None]
    a = xs[:, i]
    b = xs[:, i + 1]
    ma, mb = ms[:, i], ms[:, i + 1]
    return a * (1 - f) + b * f + ((1 - f) ** 3 - (1 - f)) * ma / 6 + (f**3 - f) * mb / 6

def _put(rig: bpy.types.Object, s: Sim, xs: F64, frames: Ints, step: bool = False) -> F64:
    """World node positions of the solver at frames -> bone keys in armature space; returns the nodes there."""
    f = len(frames)
    wi = np.linalg.inv(s.body.world)
    xa = np.einsum("fij,fkcj->fkci", wi[:, :3, :3], xs) + wi[:, None, None, :3, 3]
    q_w = matq(s.body.world[:, :3, :3] / s.body.scale)
    qp = qmul(qinv(q_w)[:, None], s.body.turn[:, s.par])
    s.strict(xa, s.len / s.sc, s.lm > 0)
    k0 = len(s.rest_pos)
    p0 = s.rest_pos / s.sc
    t0, ok = _links(p0, s.num0)
    at = np.minimum(np.arange(k0)[:, None] * s.sub[None], s.num[None] - 1)
    xc = xa[:, at, np.arange(s.chain_count)[None]]  # nodes of the rig
    if len(s.dep):  # roots that ride on other chains
        qf = surface_roll(s, xc * s.sc, frames_of(xc, qp, t0, ok), t0, ok)
        for d in s.dep:
            pc, pk = s.link[d]
            pk = pk // s.sub[pc]
            q = qf[:, min(pk, s.num0[pc] - 2), pc]
            p = xc[:, pk, pc] + qrot(q, np.broadcast_to(p0[0, d] - p0[pk, pc], (f, 3)))
            m = (p - xc[:, 0, d])[:, None]
            xc[:, :, d] += m
            xa[:, :, d] += m
            qp[:, d] = q
    qs = strip_roll(s, xc * s.sc, surface_roll(s, xc * s.sc, frames_of(xc, qp, t0, ok), t0, ok))
    cb = channelbag(rig)
    nm = [c.name for c in s.chain_list]
    bones = skeleton(rig).bones

    def keys(name: str, q: F64, at: F64) -> None:
        b = bones[name]
        m = np.array(b.matrix_local)
        q0 = matq(m[:3, :3])
        q = qmul(qinv(q0), qmul(q, q0))
        sg = np.cumprod(np.r_[1.0, np.where(_dot(q[1:], q[:-1]) < 0, -1.0, 1.0)]) if f > 1 else np.ones(1)
        q = q * sg[:, None] * (1 if q[0, 0] >= 0 else -1)
        loc = (at - m[:3, 3]) @ m[:3, :3]
        p = f'pose.bones["{name}"]'
        write(cb, p + ".location", frames, loc, step)
        write(cb, p + ".rotation_quaternion", frames, q, step)

    for c in range(s.chain_count):
        n = int(s.num0[c]) - 1
        j = 0
        while f"{nm[c]}.00~{j}" in bones:
            j += 1
        if j:  # long hair: many small bones along the smooth curve, turned without twist from the root on
            at = np.arange(n * j + 1) / j * int(s.sub[c])
            y = spline(xa[:, : s.num[c], c], at)
            y0 = spline(s.pos[None, : s.num[c], c] / s.sc, at)[0]
            t = _unit(np.diff(y0, axis=0))
            t1 = _unit(np.diff(y, axis=1))
            q = qp[:, c].copy()
            # the end of a lock is modelled as a fan of points that flick to all sides: while it streams they draw in
            # towards its middle line and run side by side
            for k in range(n * j):
                g = ramp(((k + 0.5) / (n * j) - 0.52) / 0.42)
                b = f'pose.bones["{nm[c]}.{k // j:02d}~{k % j}"].scale'
                if g > 0:
                    v = 1 - ROD.fan * g * s.stream[:, c]
                    write(cb, b, frames, np.stack([v, np.ones(f), v], 1), step)
            for k in range(n * j):
                d = qrot(q, np.broadcast_to(t[k], (f, 3)))
                q = qmul(qbetween(d, t1[:, k]), q)
                b = f"{nm[c]}.{k // j:02d}~{k % j}"
                keys(
                    b,
                    q,
                    y[:, k] + qrot(q, np.broadcast_to(np.array(bones[b].head_local) - y0[k], (f, 3))),
                )
            continue
        for k in range(n):
            keys(f"{nm[c]}.{k:02d}", qs[:, k, c], xc[:, k, c])
    return xa

# ------------------------------------------------------------------ public
def bake(
    rig: bpy.types.Object,
    f0: int,
    f1: int,
    wind: Air | None = None,
    preroll: int = 48,
    gain: Gains | None = None,
    floor: float | Ground | None = 0.0,
    colliders: Sequence[Capsule] | None = None,
    tip: float = 1.0,
) -> Sim:
    """Simulate all chains over film frames f0..f1 and key them, for a take without anything special (see Cloth for
    everything that can be said, and for these parameters). Animate the body first."""
    how = Cloth(
        wind=wind, preroll=preroll, gain={} if gain is None else gain, floor=floor, colliders=colliders, tip=tip
    )
    return simulate(rig, f0, f1, how)

def simulate(rig: bpy.types.Object, f0: int, f1: int, how: Cloth) -> Sim:
    """Simulate all chains over film frames f0..f1 and key them. Animate the body first."""
    t0 = time.time()
    f0, f1 = int(f0), int(f1)
    preroll = how.preroll
    sim = Sim(rig, how)
    if stored := rig.get("grabs"):
        sim.grabs += [_Held(Grab(**g)) for g in json.loads(str(stored))]
    sim.grabs += [_Held(g) for g in how.grabs]
    body = sim.body
    mp = np.array(rig.parent.matrix_world) if rig.parent else np.eye(4)

    def wd(p: Vec) -> F64:
        return (mp @ np.array([p[0], p[1], 0.0, 1.0]))[:2]

    for c in how.clear:
        a_, b_ = wd(c.at), wd(c.to)
        n_ = np.linalg.norm(b_ - a_)
        sim.clear.append(_Free(at=a_, way=(b_ - a_) / n_, long=max(n_, 0.12) + 0.10, width=c.width * sim.sc, lane=c))
    draw = xsheet(f0, f1, how.on_twos, rig)
    al = np.arange(f0 - preroll, f1 + 1)
    sim.curlw = sim.curlw * (1 - (1 - ROD.open) * min(1.0, 0.4 + 0.6 * how.tip)) / ROD.open
    if len(draw) < f1 - f0 + 1:  # body is held on twos: read the drawings only and glide between them
        k = 2 if how.on_twos is True or not isinstance(how.on_twos, int) else how.on_twos
        pre = np.arange(f0 - preroll - (k if preroll % k else 0), f0, k)
        src = np.unique(np.r_[pre, draw, f1])
        body.sample(src)
        q, h, wds = body.turn, body.head, body.world
        i = np.clip(np.searchsorted(src, al, side="right") - 1, 0, len(src) - 2)
        u = ((al - src[i]) / (src[i + 1] - src[i]))[:, None, None]
        ps = np.concatenate([2 * h[:1] - h[1:2], h, 2 * h[-1:] - h[-2:-1]])
        a, b, c, d = ps[i], ps[i + 1], ps[i + 2], ps[i + 3]
        body.head = 0.5 * (2 * b + (-a + c) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (-a + 3 * b - 3 * c + d) * u**3)
        body.turn = _unit(q[i] * (1 - u) + q[i + 1] * u)
        body.world = wds[i]
    else:
        body.sample(al)
    fk = _first_key(rig, body.names)
    if how.lead != "hold" and fk is not None and fk > al[0]:
        j = int(np.searchsorted(al, max(fk, al[0])))
        j = min(j, len(al) - 2)
        v = (body.head[j + 1] - body.head[j]).mean(0)
        v = v * np.array([1, 1, 0])
        if how.lead == "run" or np.linalg.norm(v) * FPS > 0.25 * sim.sc:
            body.head[:j] = body.head[j] - (j - np.arange(j))[:, None, None] * v
    t1 = time.time()
    x = sim.run(al, how.wind)
    t2 = time.time()

    def keep(m: Bools) -> None:
        body.turn = body.turn[m]
        body.head = body.head[m]
        body.world = body.world[m]
        sim.stream = sim.stream[m]

    keep(al >= f0)
    x = x[al >= f0]
    # light temporal filter: far from the root in the frame of the character, near it in the frame of the bone it
    # grows on (else a head that is thrown round leaves its own fringe two centimetres behind)
    if how.smoothing and len(x) > 4:
        wi = np.linalg.inv(body.world)
        z: F64 = np.einsum("fij,fkcj->fkci", wi[:, :3, :3], x) + wi[:, None, None, :3, 3]
        z[1:-1] += how.smoothing * (0.5 * (z[:-2] + z[2:]) - z[1:-1])
        z = np.einsum("fij,fkcj->fkci", body.world[:, :3, :3], z) + body.world[:, None, None, :3, 3]
        rp = qmat(body.turn[:, sim.par])
        tp = body.head[:, sim.par] - np.einsum("fcij,cj->fci", rp, body.h0[sim.par] * sim.sc)
        es: F64 = np.einsum("fcji,fkcj->fkci", rp, x - tp[:, None])
        es[1:-1] += how.smoothing * (0.5 * (es[:-2] + es[2:]) - es[1:-1])
        es = np.einsum("fcij,fkcj->fkci", rp, es) + tp[:, None]
        w = smooth((sim.arc / sim.sc - 0.06) / 0.26)[None, ..., None]
        x = es * (1 - w) + z * w
    if len(draw) < len(x):
        m = np.isin(np.arange(f0, f1 + 1), draw)
        keep(m)
        x = x[m]
    nodes = _put(rig, sim, x, draw, step=len(draw) < f1 - f0 + 1)
    scene().frame_set(scene().frame_current)
    if how.verbose:
        v = np.linalg.norm(np.diff(nodes, axis=0), axis=-1).max() if len(x) > 1 else 0
        say(
            f"DYN {sim.chain_count} chains x {len(al)} frames: sample {t1 - t0:.1f}s sim {t2 - t1:.1f}s "
            + f"keys {time.time() - t2:.1f}s, fastest node {v * FPS:.1f} m/s"
        )
    return sim

def clear(rig: bpy.types.Object, span: tuple[float, float] | None = None) -> None:
    """Remove chain keys (all, or inside a range) and return the chains to the rest pose."""
    cb = channelbag(rig)
    pre = tuple(f'pose.bones["{c.name}.' for c in chains(rig))
    for fc in list(cb.fcurves):
        if fc.data_path.startswith(pre):
            if span is None:
                cb.fcurves.remove(fc)
            else:
                for k in reversed([k for k in fc.keyframe_points if span[0] <= k.co[0] <= span[1]]):
                    fc.keyframe_points.remove(k, fast=True)
    if span is None and rig.pose:
        for b in rig.pose.bones:
            if f'pose.bones["{b.name}"]'.startswith(pre):
                b.location = (0, 0, 0)
                b.rotation_quaternion = (1, 0, 0, 0)
