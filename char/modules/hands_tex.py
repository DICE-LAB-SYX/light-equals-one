from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from typing import Final, NamedTuple

from char.lib.catmull import smooth_path
from char.modules import handnet, hands_geo
from char.modules.hands_geo import BASE, FINGERS, SK, TUBE, avg, edges_of, field, finger, nail_edge, slope
from common.kinds import F32, F64, Bools, Floats, Ints, Point, Row
from common.paths import ROOT

from PIL import Image
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

# numbers along a stroke, evenly spaced from its beginning to its end
type Course = tuple[float, ...]

D_: Final[str] = ROOT + "/char/tex/hands/"

def ss(a: float | F64, c: float | F64, x: Floats) -> F64:
    t = np.clip((np.asarray(x, float) - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)

def srgb(h: str) -> F64:
    h = h.lstrip("#")
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

SKIN: Final[F64] = srgb("#FCE8E2")

def against_skin(h: str) -> F64:
    return srgb(h) / SKIN  # a colour as a factor on her skin

ROSE: Final[F64] = against_skin("#F6BAB0")
DEEP: Final[F64] = against_skin("#D98474")
INK: Final[F64] = against_skin("#9A4E3D")
FOLD: Final[F64] = against_skin("#CF8A7A")
COOL: Final[F64] = np.array([0.950, 0.985, 1.03])
PALE: Final[F64] = np.array([1.0, 1.012, 1.0])
TOP: Final[float] = 1.10  # TOP: the picture of the lines may also lighten, by a tenth

def noise(ps: F64, size: float, seed: int = 0) -> F64:
    """soft noise in space, about -1..1"""
    g = np.random.default_rng(seed).normal(0, 1, (40, 40, 40))
    q = (np.asarray(ps, float) + 0.2) / size
    return map_coordinates(g, (q % 36 + 2).T, order=3, mode="wrap") * 1.15

# ---------------------------------------------------------------- places on the skin
def drop(ab: F64 | Sequence[tuple[float, float]]) -> F64:
    """(a,b) -> point of the palm. It is found from inside, so that the thumb that hangs over the palm is not in the
    way"""
    places = np.asarray(ab, float)
    p = np.stack([places[:, 0], places[:, 1], np.full(len(places), -0.004)], 1)
    for _ in range(60):
        d = field(p)[0]
        p[:, 2] += np.clip(d * 0.8, -0.004, 0.004) * (p[:, 2] < -0.0005)
    for _ in range(12):
        g = slope(p)
        # what passed the edge of the hand comes back to it
        p = p - g * (field(p)[0] / ((g * g).sum(1) + 1e-6))[:, None]
    return p

def onto(f: str, t: F64, ang: F64) -> F64:
    """place on a finger: t joints along it, ang degrees round it from the middle of the belly (+ towards the thumb,
    180 = back)"""
    ts = TUBE[f]

    def g(arr: F64) -> F64:
        return np.stack([np.interp(t, ts.t, arr[:, k]) for k in range(3)], 1)

    c, b, s = g(ts.centers), g(ts.backs), g(ts.sides)
    r = np.radians(ang)[:, None]
    d = -b * np.cos(r) + s * np.sin(r)
    ls = np.full(len(t), 0.0165)
    for _ in range(60):
        ls -= np.clip(field(c + d * ls[:, None])[0] * 0.8, -0.003, 0.003)
    return c + d * ls[:, None]

# ---------------------------------------------------------------- blood and form
def curve(vs: F64, ns: F64, fs: Ints) -> F64:
    """1 / radius of the form at every vertex, as Ctx.finish does it"""
    e = edges_of(fs)
    i, j = e[:, 0], e[:, 1]
    n = len(vs)
    d: F64 = vs[j] - vs[i]
    k = ((ns[j] - ns[i]) * d).sum(1) / ((d * d).sum(1) + 1e-12)
    c = np.bincount(e.ravel(), minlength=n)
    ks = (np.bincount(i, k, n) + np.bincount(j, k, n)) / np.maximum(c, 1)
    for _ in range(60):
        ks = 0.4 * ks + 0.6 * avg(e, ks, n, c)
    return np.abs(ks)

def blood(vs: F64, ns: F64, fs: Ints) -> F64:
    """a colour per vertex, as a factor on her skin"""
    kap = curve(vs, ns, fs)
    a, b = vs[:, 0], vs[:, 1]
    n = len(vs)
    ds = np.stack([finger(vs, f) for f in FINGERS], 1)
    k = ds.argmin(1)
    near = np.sort(ds, 1)
    t = np.zeros(n)
    up = np.zeros(n)
    sd = np.zeros(n)
    bs = np.zeros(n)
    for i, f in enumerate(FINGERS):
        m = k == i
        q = TUBE[f].coords(vs[m])
        t[m] = q.t
        up[m] = q.up / np.maximum(np.hypot(q.side, q.up), 1e-6)
        sd[m] = q.side / np.maximum(np.hypot(q.side, q.up), 1e-6)
    g = np.where(k == 0, ss(0.75, 1.10, t), ss(0.10, 0.42, t))
    dors = ss(-0.25, 0.45, up)
    belly = 1 - dors

    def bell(x: F64, m: float, s: float) -> F64:
        return np.exp(-(((x - m) / s) ** 2))

    thumb = k == 0

    def near_(p: F64, r: float) -> F64:
        way, _i = cKDTree(p).query(vs)
        return np.exp(-((way / r) ** 2))

    bs += 0.17 * ss(10, 80, kap) * ss(-0.020, 0.010, a)  # thin forms are rosier (CHARMAT 0.1)
    # fingers
    bs += (
        g
        * belly
        * (
            (0.50 - 0.17 * thumb) * ss(2.10, 2.90, t)
            + 0.17 * bell(t, 2.0, 0.13)
            + 0.18 * bell(t, 1.0, 0.11)
            + 0.18 * bell(t, 0.30, 0.12) * (~thumb)
        )
    )
    bs += (
        g
        * dors
        * (
            0.42 * ss(2.25, 2.85, t)
            + 0.28 * bell(t, 2.02, 0.17) * (1 - 0.55 * np.abs(sd))
            + 0.44 * bell(t, 1.0, 0.16) * (1 - 0.55 * np.abs(sd))
        )
    )
    # knuckles
    kn = np.stack([np.array(BASE[f]) + np.array([-0.0005, 0, 0.0100]) for f in FINGERS[1:]])
    bs += 0.20 * near_(kn, 0.0110) * ss(-0.1, 0.5, ns[:, 2])
    # palm: pads, outer edge, ball of the thumb, heel
    palm = (1 - g) * ss(0.35, -0.25, ns[:, 2])
    pads = drop([(0.0735, 0.0145), (0.0745, -0.0008), (0.0700, -0.0148), (0.0735, 0.0235)])
    bs += palm * 0.27 * near_(pads, 0.0090)
    bs += (1 - g) * 0.36 * ss(-0.0170, -0.0290, b) * ss(-0.010, 0.014, a) * ss(0.080, 0.064, a)
    out = np.linspace(0.002, 0.044, 16)
    ball = np.interp(out, [0.002, 0.012, 0.022, 0.032, 0.044], [0.0125, 0.0195, 0.0262, 0.0312, 0.0355])
    th = drop(np.stack([out, ball], 1))
    bs += (1 - 0.6 * g) * 0.28 * near_(th, 0.0110)
    bs += palm * 0.20 * bell(a, 0.0035, 0.011)
    bs += palm * 0.24 * ss(0.70, 1.45, np.hypot((a - 0.044) / 0.030, (b + 0.001) / 0.020))
    # skin is thin here and thick there: clouds of warmth, a centimetre and half a centimetre wide
    bs = bs * (1 + 0.12 * noise(vs, 0.0095, 1)) + 0.034 * noise(vs, 0.0100, 2) + 0.018 * noise(vs, 0.0045, 3) + 0.03
    # between the fingers
    gap = near[:, 1]
    w = ss(0.0062, 0.0006, gap) * ss(-0.003, 0.0015, near[:, 0] + 0.0015) * ss(0.0560, 0.0720, a)
    ws = 0.34 * w * ss(0.0850, 0.0760, a) + 0.95 * w * ss(0.0765, 0.0845, a)
    bs = bs * (1 - 0.20 * (1 - g) * ss(-0.1, 0.4, ns[:, 2]) - 0.10 * g * dors)
    bs = np.clip(bs, 0, 1.0)
    ms = (1 - bs[:, None]) + bs[:, None] * ROSE
    ms = ms * ((1 - ws[:, None]) + ws[:, None] * DEEP)
    # pale middle, cool veins of the wrist
    pl = palm * np.exp(-((np.hypot((a - 0.045) / 0.020, (b + 0.002) / 0.013)) ** 2))
    ms = ms * (1 + pl[:, None] * (PALE - 1))
    # and a little warmer here, cooler there
    ms = ms * (1 + 0.0035 * noise(vs, 0.0140, 4)[:, None] * np.array([0.3, 1.0, -1.2]))
    for pts, s in (
        ([(-0.050, 0.006), (-0.030, 0.0065), (-0.012, 0.0050), (0.006, 0.0075)], 0.42),
        ([(-0.050, -0.007), (-0.028, -0.0050), (-0.008, -0.0060), (0.004, -0.0035)], 0.34),
        ([(-0.030, 0.0065), (-0.016, 0.0120), (-0.002, 0.0150)], 0.26),
    ):
        p = drop(smooth_path(np.array([(x, y, 0.0) for x, y in pts]), 24)[:, :2])
        ms = ms * (1 + (COOL - 1) * (s * near_(p, 0.0021) * ss(0.2, -0.3, ns[:, 2]))[:, None] * 1.0)
    # the arm goes into the shade of the cuff
    return ms * (1 - 0.10 * ss(-0.012, -0.046, np.minimum(a, 0))[:, None] * np.array([0.6, 1.0, 1.05]))

# ---------------------------------------------------------------- charts
RES: Final[tuple[int, int]] = (5120, 2560)

class Chart(NamedTuple):
    """a piece of the paper: its corner in pixels, pixels per metre, the metres it begins at and how many it holds"""

    at: tuple[int, int]
    px: tuple[float, float]
    lo: tuple[float, float]
    size: tuple[float, float]

def _place() -> dict[str, Chart]:
    charts = {
        "palm": Chart(at=(8, 8), px=(20e3, 20e3), lo=(-0.024, -0.0375), size=(0.1205, 0.0780)),
        "back": Chart(at=(8, 1584), px=(9e3, 9e3), lo=(-0.0585, -0.0375), size=(0.1535, 0.0780)),
        "wrist": Chart(at=(1400, 1584), px=(9e3, 9e3), lo=(-0.0585, -0.0375), size=(0.0385, 0.0780)),
        "under": Chart(at=(3300, 1932), px=(14e3, 14e3), lo=(0.0245, -0.0025), size=(0.0420, 0.0390)),
        "fold": Chart(at=(3900, 1932), px=(14e3, 14e3), lo=(0.0245, -0.0025), size=(0.0420, 0.0390)),
    }
    for i, f in enumerate(FINGERS):
        charts[f] = Chart(
            at=(2440 + (i % 2) * 1336, 8 + (i // 2) * 640),
            px=(14.4e3, 12.6e3),
            lo=(-0.0130, -0.0250),
            size=(0.0920, 0.0500),
        )
        charts["tip_" + f] = Chart(
            at=(2440 + i * 170, 1932), px=(14e3, 14e3), lo=(-0.0058, -0.0058), size=(0.0116, 0.0116)
        )
    return charts

CH: Final[dict[str, Chart]] = _place()
RM: Final[float] = 0.0066  # radius that turns an angle round a finger into metres of paper
START: Final[dict[str, float]] = {"thumb": 0.95, "index": 0.33, "middle": 0.30, "ring": 0.32, "pinky": 0.26}
# the line of life, (a,b)
LIFE: Final[tuple[tuple[float, float], ...]] = (
    (0.0590, 0.0262),
    (0.0560, 0.0208),
    (0.0500, 0.0148),
    (0.0405, 0.0092),
    (0.0300, 0.0060),
    (0.0195, 0.0047),
    (0.0105, 0.0058),
    (0.0045, 0.0082),
)

def chart(vs: F64, fs: Ints, ns: F64) -> tuple[F64, dict[str, tuple[F64, Ints]]]:
    """-> uv per loop (len(fs)*4,2) and, for painting, {chart: (paper coordinates of the corners of its faces, their
    vertices)}"""
    corners: F64 = vs[fs]
    cs = corners.mean(1)
    nf: F64 = ns[fs].mean(1)
    nf /= np.linalg.norm(nf, axis=1, keepdims=True)
    ds = np.stack([finger(cs, f) for f in FINGERS], 1)
    k = ds.argmin(1)
    uv = np.zeros((len(fs), 4, 2))
    got: dict[str, tuple[F64, Ints]] = {}
    done = np.zeros(len(fs), bool)

    def put(name: str, m: Bools, xy: F64) -> None:
        c = CH[name]
        got[name] = (xy, fs[m])
        uv[m] = (np.array(c.at) + (xy - np.array(c.lo)) * np.array(c.px)) / np.array(RES)
        done[m] = True

    gap = np.sort(ds, 1)[:, 1]
    wall = np.abs(nf[:, 2]) < 0.60
    # the walls between two fingers belong to the fingers down to their very root: seen from the palm they lie on top
    # of one another
    for i, f in enumerate(FINGERS):
        ts = TUBE[f]
        t = ts.coords(cs).t
        m = (
            (k == i)
            & (ds[:, i] < 0.0030)
            & ((t > START[f]) | (wall & (t > 0.02) & (gap < 0.0070)) if f != "thumb" else t > START[f])
        )
        idx = np.nonzero(m)[0]
        if not len(idx):
            continue
        j, h = ts.near(cs[idx])
        ax = ts.at(ts.tangents, j, h)
        tip = ((nf[idx] * ax).sum(1) > 0.70) & (t[idx] > 2.4)
        q = ts.coords(corners[idx].reshape(-1, 3))
        s = (
            np.interp(q.t, ts.t, ts.line).reshape(-1, 4)
            - np.interp(START[f], ts.t, ts.line)
            + 0.0030
            + np.maximum(q.past, 0).reshape(-1, 4)
        )
        ang = np.arctan2(q.side, -q.up).reshape(-1, 4)
        mid = np.arctan2(np.sin(ang).mean(1), np.cos(ang).mean(1))
        mid = (mid + math.pi / 2) % (2 * math.pi) - math.pi / 2
        # seam on the side away from the thumb
        ang = mid[:, None] + (ang - mid[:, None] + math.pi) % (2 * math.pi) - math.pi
        m1 = np.zeros(len(fs), bool)
        m1[idx[~tip]] = True
        put(f, m1, np.stack([s, (ang - math.pi / 2) * RM], -1)[~tip])
        if tip.any():
            e = ts.centers[-1]
            x: F64 = corners[idx[tip]] - e
            m2 = np.zeros(len(fs), bool)
            m2[idx[tip]] = True
            put("tip_" + f, m2, np.stack([x @ ts.sides[-1], x @ ts.backs[-1]], -1))
    r = ~done
    low = r & (nf[:, 2] < 0) & (cs[:, 0] < -0.0215)
    pm = r & (nf[:, 2] < 0) & ~low
    bk = r & (nf[:, 2] >= 0)
    # where the ball of the thumb hangs over the line of life, the palm lies in two or three layers: the hidden ones
    # get paper of their own
    box = (cs[:, 0] > 0.0262) & (cs[:, 0] < 0.0650) & (cs[:, 1] > -0.0010) & (cs[:, 1] < 0.0350)
    i = np.nonzero(pm)[0]
    hid = np.zeros(len(fs), bool)
    inside = i[box[i]]
    beside = cKDTree(cs[inside, :2]).query_ball_tree(cKDTree(cs[i, :2]), 0.0016)
    for f, n_ in zip(inside, beside, strict=True):
        hid[f] = cs[f, 2] > -0.0134 and (cs[i[n_], 2] < cs[f, 2] - 0.0045).any()
    fold = bk & box & (cs[:, 2] < -0.0045) & (ds.min(1) > -0.0060)
    for name, m in (("palm", pm & ~hid), ("under", hid), ("fold", fold), ("wrist", low), ("back", bk & ~fold)):
        if m.any():
            put(name, m, corners[m][..., :2])
    return uv.reshape(-1, 2), got

# ---------------------------------------------------------------- strokes
class Side(NamedTuple):
    """the shade on one side of a stroke, at every point: how far it reaches (mm) and how strong it is"""

    reach: F64
    strength: F64

@dataclass(slots=True, frozen=True)
class Line:
    """a stroke: points on the skin, its length, at every point width in mm and strength, the shade on either side; to:
    a point on the `left` side"""

    path: F64
    length: float
    w: F64
    o: F64
    left: Side | None
    right: Side | None
    to: Row | None

def _along(n: int, k: Course) -> F64:
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(k)), k)

def lines() -> list[Line]:
    """A young hand: three great lines, one fold at the thumb, one crease at every joint and now and then a faint second
    one"""
    s_all: list[Line] = []

    def add(
        ps: F64,
        w: Course,
        o: Course,
        left: tuple[Course, Course] | None = None,
        right: tuple[Course, Course] | None = None,
        k: float = 1.0,
        to: Row | None = None,
    ) -> None:
        """left / right: (reach in mm, strength) of the shade on either side, all along the stroke"""
        ls = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))])
        whole = float(ls[-1])
        n = max(24, int(whole / 0.00020))
        u = np.linspace(0, 1, n)

        def side(x: tuple[Course, Course] | None) -> Side | None:
            return None if x is None else Side(_along(n, x[0]), _along(n, x[1]) * k)

        s_all.append(
            Line(
                path=np.stack([np.interp(u * whole, ls, ps[:, q]) for q in range(3)], 1),
                length=whole,
                w=_along(n, w),
                o=_along(n, o) * k,
                left=side(left),
                right=side(right),
                to=to,
            )
        )

    def palm(*pts: tuple[float, float]) -> F64:
        return drop(smooth_path(np.array([(x, y, 0.0) for x, y in pts]), 90)[:, :2])

    def ring(f: str, t: float, a0: float, a1: float, bow: float = 0.0) -> F64:
        q = np.linspace(-1, 1, 40)
        return onto(f, t + bow * (1 - q * q), (a0 + a1) / 2 + (a1 - a0) / 2 * q)

    mid: Point = (0.045, -0.003, -0.016)
    wri: Point = (-0.060, 0.0, -0.016)
    # the three great lines. Each is strong where the skin folds deepest, runs out thin, and its fold lies in shade
    add(
        ps=palm(*LIFE),
        w=(0.14, 0.34, 0.35, 0.29, 0.24, 0.19, 0.13, 0.07),
        o=(0.45, 0.95, 0.97, 0.86, 0.72, 0.55, 0.32, 0.05),
        left=((3.5, 5.6, 4.8, 3.4, 2.6, 1.9, 1.2, 0.5), (0.5, 1.0, 0.95, 0.75, 0.55, 0.38, 0.20, 0.0)),
        right=((0.7, 0.8, 0.8, 0.7, 0.6, 0.5, 0.4, 0.4), (0.4, 0.5, 0.45, 0.35, 0.28, 0.18, 0.1, 0.0)),
        to=mid,
    )
    add(
        ps=palm(
            (0.0606, 0.0246),
            (0.0585, 0.0172),
            (0.0546, 0.0076),
            (0.0494, -0.0035),
            (0.0436, -0.0125),
            (0.0382, -0.0190),
        ),
        w=(0.14, 0.32, 0.28, 0.21, 0.14, 0.05),
        o=(0.40, 0.92, 0.82, 0.58, 0.32, 0.03),
        left=((1.2, 1.2, 0.9, 0.7, 0.5, 0.4), (0.6, 0.5, 0.35, 0.25, 0.12, 0.0)),
        right=((2.6, 3.6, 2.8, 1.9, 1.2, 0.6), (0.45, 0.90, 0.65, 0.40, 0.18, 0.0)),
        to=wri,
    )
    add(
        ps=palm(
            (0.0552, -0.0290),
            (0.0572, -0.0225),
            (0.0606, -0.0115),
            (0.0644, -0.0010),
            (0.0692, 0.0072),
            (0.0752, 0.0122),
            (0.0785, 0.0135),
        ),
        w=(0.14, 0.30, 0.33, 0.27, 0.21, 0.13, 0.05),
        o=(0.25, 0.82, 0.90, 0.78, 0.58, 0.30, 0.03),
        left=((0.8, 1.1, 1.1, 0.9, 0.7, 0.5, 0.3), (0.2, 0.45, 0.45, 0.35, 0.22, 0.1, 0.0)),
        right=((1.8, 2.9, 3.0, 2.5, 1.8, 1.0, 0.5), (0.35, 0.85, 0.90, 0.70, 0.45, 0.2, 0.0)),
        to=wri,
    )
    # the fold of the thumb, a trace of the line of fate, one stroke at the edge of the hand
    add(
        ps=palm((0.0335, -0.0016), (0.0425, -0.0006), (0.0510, 0.0014)),
        w=(0.05, 0.14, 0.05),
        o=(0.0, 0.30, 0.0),
        right=((0.6, 1.1, 0.5), (0.0, 0.25, 0.0)),
    )
    add(palm((0.0450, 0.0225), (0.0370, 0.0172), (0.0290, 0.0140)), (0.05, 0.13, 0.05), (0.0, 0.22, 0.0))
    add(palm((0.0640, -0.0288), (0.0650, -0.0242), (0.0664, -0.0210)), (0.16, 0.15, 0.05), (0.45, 0.35, 0.0))
    # roots of the fingers, middle joints, end joints: short and bent, never right across
    for f, t0, k in (("index", 0.325, 1.0), ("middle", 0.300, 1.0), ("ring", 0.315, 1.0), ("pinky", 0.375, 0.9)):
        add(
            ps=ring(f, t0, -54, 56, 0.034),
            w=(0.05, 0.22, 0.29, 0.23, 0.05),
            o=(0.0, 0.62, 0.80, 0.58, 0.0),
            left=((0.6, 1.6, 2.1, 1.6, 0.6), (0.0, 0.7, 0.9, 0.7, 0.0)),
            right=((0.4, 0.9, 1.1, 0.9, 0.4), (0.0, 0.4, 0.5, 0.4, 0.0)),
            k=k,
            to=wri,
        )
        add(
            ps=ring(f, 0.985, -46, 52, 0.022),
            w=(0.05, 0.20, 0.27, 0.19, 0.05),
            o=(0.0, 0.58, 0.76, 0.46, 0.0),
            left=((0.4, 1.1, 1.5, 1.1, 0.4), (0.0, 0.6, 0.8, 0.55, 0.0)),
            right=((0.4, 0.8, 1.0, 0.8, 0.4), (0.0, 0.4, 0.5, 0.35, 0.0)),
            k=k,
            to=wri,
        )
        add(ring(f, 1.050, -34, 14, 0.014), (0.05, 0.14, 0.05), (0.0, 0.30, 0.0), k=k)
        add(
            ps=ring(f, 1.985, -38, 46, 0.024),
            w=(0.05, 0.17, 0.23, 0.16, 0.05),
            o=(0.0, 0.46, 0.64, 0.36, 0.0),
            left=((0.4, 0.9, 1.2, 0.9, 0.4), (0.0, 0.5, 0.7, 0.4, 0.0)),
            right=((0.4, 0.7, 0.9, 0.7, 0.4), (0.0, 0.35, 0.45, 0.3, 0.0)),
            k=k,
            to=wri,
        )
        # back: a wrinkle over the joint and a faint bracket on either side
        add(
            ps=ring(f, 1.000, 152, 212, 0.004),
            w=(0.05, 0.18, 0.22, 0.16, 0.05),
            o=(0.0, 0.44, 0.56, 0.38, 0.0),
            left=((0.4, 1.0, 1.2, 1.0, 0.4), (0.0, 0.4, 0.5, 0.4, 0.0)),
            k=k,
            to=wri,
        )
        add(ring(f, 0.938, 166, 200, -0.020), (0.05, 0.13, 0.05), (0.0, 0.24, 0.0), k=k)
        add(ring(f, 1.064, 160, 196, 0.024), (0.05, 0.13, 0.05), (0.0, 0.24, 0.0), k=k)
        add(ring(f, 1.985, 158, 206, 0.010), (0.05, 0.15, 0.05), (0.0, 0.34, 0.0), k=k)
    add(
        ps=ring("thumb", 1.975, -46, 52, 0.022),
        w=(0.05, 0.22, 0.28, 0.20, 0.05),
        o=(0.0, 0.56, 0.70, 0.44, 0.0),
        left=((0.4, 1.3, 1.7, 1.3, 0.4), (0.0, 0.6, 0.75, 0.5, 0.0)),
        right=((0.4, 0.9, 1.2, 0.9, 0.4), (0.0, 0.4, 0.5, 0.35, 0.0)),
        to=wri,
    )
    add(ring("thumb", 2.040, -30, 14, 0.014), (0.05, 0.14, 0.05), (0.0, 0.28, 0.0))
    add(
        ps=ring("thumb", 1.060, -52, 54, 0.032),
        w=(0.05, 0.20, 0.24, 0.18, 0.05),
        o=(0.0, 0.44, 0.54, 0.38, 0.0),
        left=((0.4, 1.6, 2.2, 1.6, 0.4), (0.0, 0.55, 0.70, 0.5, 0.0)),
        right=((0.4, 0.8, 1.0, 0.8, 0.4), (0.0, 0.3, 0.4, 0.3, 0.0)),
        to=wri,
    )
    add(ring("thumb", 1.985, 152, 210, 0.006), (0.05, 0.18, 0.21, 0.16, 0.05), (0.0, 0.40, 0.50, 0.34, 0.0))
    add(ring("thumb", 1.925, 166, 200, -0.018), (0.05, 0.13, 0.05), (0.0, 0.22, 0.0))
    # bracelets of the wrist
    add(
        ps=palm((0.0012, -0.0165), (-0.0002, -0.0080), (0.0004, 0.0010), (0.0022, 0.0095), (0.0058, 0.0165)),
        w=(0.05, 0.20, 0.24, 0.20, 0.05),
        o=(0.0, 0.46, 0.58, 0.42, 0.0),
        left=((0.5, 1.5, 1.8, 1.4, 0.5), (0.0, 0.5, 0.6, 0.45, 0.0)),
        right=((0.5, 1.0, 1.2, 1.0, 0.5), (0.0, 0.35, 0.45, 0.35, 0.0)),
        to=wri,
    )
    add(
        ps=palm((-0.0078, -0.0100), (-0.0086, -0.0030), (-0.0076, 0.0060)),
        w=(0.05, 0.15, 0.05),
        o=(0.0, 0.30, 0.0),
        left=((0.4, 1.0, 0.4), (0.0, 0.3, 0.0)),
        to=wri,
    )
    # the bed of the nail
    for f in FINGERS:
        add(
            ps=nail_edge(f),
            w=(0.10, 0.18, 0.25, 0.27, 0.25, 0.18, 0.10),
            o=(0.05, 0.40, 0.66, 0.62, 0.66, 0.40, 0.05),
            left=((0.3, 0.8, 1.0, 1.1, 1.0, 0.8, 0.3), (0.0, 0.4, 0.6, 0.65, 0.6, 0.4, 0.0)),
            to=SK[f].at[1],
        )
    return s_all

def raster(xy: F64, xs: F64, w: int, h: int) -> tuple[F32, F64]:
    """fill the faces (n,4,2) in pixels with their corner values (n,4,k) -> picture (h,w,k) and how far each pixel is
    from the next face; what no face covers takes the value of its nearest neighbour"""
    gs = np.full((h, w, xs.shape[-1]), np.nan, np.float32)
    tri = np.concatenate([xy[:, [0, 1, 2]], xy[:, [0, 2, 3]]])
    val = np.concatenate([xs[:, [0, 1, 2]], xs[:, [0, 2, 3]]])
    lo = np.floor(tri.min(1) - 0.5).astype(int)
    hi = np.ceil(tri.max(1) + 0.5).astype(int)
    size: Ints = (hi - lo).max(1) + 1
    steps: list[int] = np.unique(np.minimum(2 ** np.ceil(np.log2(size)).astype(int), 4096)).tolist()
    for k in steps:
        these = np.nonzero((size <= k) & (size > k // 2))[0]
        for m in np.array_split(these, max(1, int(len(these) * k * k / 6e6))):
            if not len(m):
                continue
            oy, ox = np.mgrid[0:k, 0:k]
            px = lo[m][:, 0, None] + ox.ravel()
            py = lo[m][:, 1, None] + oy.ravel()
            a, b, c = (tri[m, j][:, None] for j in range(3))
            x, y = px + 0.5, py + 0.5
            den = (b[..., 1] - c[..., 1]) * (a[..., 0] - c[..., 0]) + (c[..., 0] - b[..., 0]) * (a[..., 1] - c[..., 1])
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            u = ((b[..., 1] - c[..., 1]) * (x - c[..., 0]) + (c[..., 0] - b[..., 0]) * (y - c[..., 1])) / den
            v = ((c[..., 1] - a[..., 1]) * (x - c[..., 0]) + (a[..., 0] - c[..., 0]) * (y - c[..., 1])) / den
            q = 1 - u - v
            ok = (u > -0.004) & (v > -0.004) & (q > -0.004) & (px >= 0) & (py >= 0) & (px < w) & (py < h)
            i, j = np.nonzero(ok)
            t: F64 = val[m][i]
            gs[py[i, j], px[i, j]] = (
                u[i, j][:, None] * t[:, 0] + v[i, j][:, None] * t[:, 1] + q[i, j][:, None] * t[:, 2]
            )
    bad = np.isnan(gs[..., 0])
    d, (iy, ix) = distance_transform_edt(bad, return_indices=True)
    return gs[iy, ix], d

@dataclass(slots=True, frozen=True)
class Inked:
    """a line ready to be drawn. side: direction to its left on the skin, up: out of the skin; what is more than gap
    (mm) from its points lies past its ends; dry, jit: how the brush gives less here and there and trembles; lo, hi:
    the box in which it leaves a trace"""

    line: Line
    gap: float
    side: F64
    up: F64
    tree: cKDTree
    lo: F64
    hi: F64
    dry: F64
    jit: F64

    @classmethod
    def of(cls, s: Line, rng: np.random.Generator) -> Inked:
        ps = s.path
        t: F64 = np.gradient(ps, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        g = slope(ps)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        side = np.cross(g, t)
        if s.to is not None:
            side *= np.sign((side * (np.asarray(s.to, float) - ps)).sum())
        k = max(4, int(s.length / 0.0016))
        u = np.linspace(0, 1, len(ps)) * k
        return cls(
            line=s,
            gap=float(np.linalg.norm(np.diff(ps[:2], axis=0))) * 520,
            side=side,
            up=g,
            tree=cKDTree(ps),
            lo=ps.min(0) - 0.007,
            hi=ps.max(0) + 0.007,
            dry=np.interp(u, np.arange(k + 1), rng.uniform(0.72, 1.0, k + 1)),
            jit=np.interp(u, np.arange(k + 1), rng.normal(0, 1, k + 1)),
        )

    def near(self, xs: F64) -> Bools:
        return ((xs > self.lo) & (xs < self.hi)).all(-1)

    def draw(self, ms: F32, pm: F64, nm: Floats, use: Bools) -> None:
        """darken the pixels ms that lie at the points pm with the normals nm"""
        s = self.line
        m = np.nonzero(use & self.near(pm))[0]
        if not len(m):
            return
        d, i = self.tree.query(pm[m], distance_upper_bound=0.0068)
        ok = np.isfinite(d)
        m, d, i = m[ok], d[ok], i[ok]
        if not len(m):
            return
        face = ss(0.10, 0.55, (nm[m] * self.up[i]).sum(1))
        v: F64 = pm[m] - s.path[i]
        e = (v * self.side[i]).sum(1) * 1e3
        d = d * 1e3
        past = np.maximum(np.sqrt(np.maximum(d * d - e * e, 0)) - self.gap, 0)
        wd = s.w[i] * (1 + 0.10 * self.jit[i]) * 0.5
        # the shade of the fold: full beside the line, gone after its reach, with a soft but readable edge
        for sg, q in ((1, s.left), (-1, s.right)):
            if q is None:
                continue
            x = np.maximum(e * sg, 0) / np.maximum(q.reach[i], 0.05)
            a = (
                0.88
                * q.strength[i]
                * (1 - ss(0.10, 1.0, x)) ** 1.25
                * np.exp(-((past / 0.9) ** 2))
                * (e * sg >= 0)
                * face
            )
            ms[m] *= 1 - a[:, None] * (1 - FOLD)
        a = s.o[i] * self.dry[i] * ss(wd + 0.055, wd - 0.055, np.hypot(e, past)) * face
        ms[m] *= 1 - a[:, None] * (1 - INK)

def _write(light: Floats, p: str) -> None:
    """a picture in linear light -> a file that is there at once or not at all"""
    o = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.clip(light, 0, 1) ** (1 / 2.4) - 0.055)
    os.makedirs(D_, exist_ok=True)
    Image.fromarray((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]).save(p + ".tmp.png")
    os.replace(p + ".tmp.png", p)

def _key(*sources: str) -> str:
    h = hashlib.md5()
    for q in sources:
        with open(q, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]

def paint(vs: F64, ns: F64, got: dict[str, tuple[F64, Ints]]) -> str:
    """the lines of her hand on the charts of chart() -> path of the picture"""
    p = f"{D_}lines_{_key(__file__, hands_geo.__file__, handnet.__file__)}.png"
    if os.path.exists(p):
        return p
    img = np.ones((RES[1], RES[0], 3), np.float32)
    rng = np.random.default_rng(5)
    s_all = [Inked.of(s, rng) for s in lines()]
    for name, (xy, fv) in got.items():
        c = CH[name]
        w, h = int(c.size[0] * c.px[0]), int(c.size[1] * c.px[1])
        xs: F64 = vs[fv]
        if not any(s.near(xs).any() for s in s_all):
            continue
        gs, far = raster((xy - np.array(c.lo)) * np.array(c.px), np.concatenate([xs, ns[fv]], -1), w, h)
        flat = gs.reshape(-1, 6)
        pm = flat[:, :3].astype(float)
        nm = flat[:, 3:] / np.maximum(np.linalg.norm(flat[:, 3:], axis=1, keepdims=True), 1e-6)
        ms = np.ones((len(pm), 3), np.float32)
        for s in s_all:
            s.draw(ms, pm, nm, far.ravel() < 6)
        x0, y0 = c.at
        img[y0 : y0 + h, x0 : x0 + w] = np.minimum(img[y0 : y0 + h, x0 : x0 + w], ms.reshape(h, w, 3))
    _write(img / TOP, p)
    return p

def nail_map(w: int = 384, h: int = 512) -> str:
    """rose bed, pale moon at the root, a white free edge that begins in a soft smile, a breath of light down one
    side. u across, v from the root to the edge"""
    p = f"{D_}nail_{_key(__file__)}.png"
    if os.path.exists(p):
        return p
    v, u = np.mgrid[0:h, 0:w]
    u = (u + 0.5) / w * 2 - 1
    v = (v + 0.5) / h

    def mix(a: F64, b: F64, k: F64) -> F64:
        return a * (1 - k[..., None]) + b * k[..., None]

    cs = np.broadcast_to(srgb("#F6C1B6"), (h, w, 3)).copy()
    cs = mix(cs, srgb("#F8CDC2"), ss(0.10, 0.62, v) * (1 - np.abs(u) ** 2) * 0.75)
    cs = mix(cs, srgb("#EDAA9E"), ss(0.62, 1.02, np.abs(u)) * 0.5)
    cs = mix(cs, srgb("#FBE0D8"), ss(0.035, -0.035, v - (0.20 - 0.16 * u * u)) * 0.62)
    e = v - (0.830 - 0.10 * u * u)
    cs = mix(cs, srgb("#F2B3A7"), np.exp(-((e / 0.030) ** 2)) * 0.45)
    cs = mix(cs, srgb("#FAE3D8"), ss(-0.010, 0.040, e) * 0.85)
    cs = mix(cs, srgb("#FFF6F1"), np.exp(-(((u + 0.30) / 0.22) ** 2)) * ss(0.10, 0.30, v) * ss(0.80, 0.50, v) * 0.22)
    _write(cs, p)
    return p
