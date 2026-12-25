from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

from char.lib import face, facedraw, toon
from char.lib.facedraw import Place
from char.lib.rig import smooth_path
from char.modules import lashes
from common.bl import fill, find, layer, mesh, put, setup, tree
from common.kinds import F64, Bools

import bpy
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from char.lib.rig import Ctx

E: Final[float] = facedraw.EYE_Z
SOCKET: Final[float] = E + facedraw.EYE_DY / 1000 + 0.0005  # the sockets lie where the eyes are drawn
# ---------------------------------------------------------------- curves: (z, value) in metres
# front plane without the nose
YF: Final[list[Place]] = [
    (1.4912, -0.0498),
    (1.4920, -0.0532),
    (1.4940, -0.0556),
    (1.4985, -0.0570),
    (1.505, -0.0580),
    (1.512, -0.0598),
    (1.519, -0.0622),
    (1.526, -0.0642),
    (1.534, -0.0646),
    (1.542, -0.0634),
    (1.550, -0.0610),
    (1.558, -0.0584),
    (1.566, -0.0566),
    (1.574, -0.0560),
    (1.582, -0.0570),
    (1.590, -0.0598),
    (1.600, -0.0642),
    (1.611, -0.0682),
    (1.625, -0.0706),
    (1.640, -0.0692),
    (1.657, -0.0634),
    (1.673, -0.0522),
    (1.688, -0.0342),
    (1.698, -0.0135),
    (1.703, 0.015),
]
# the drawn profile from the chin to the brow
YP: Final[list[Place]] = [
    (1.4912, -0.0498),
    (1.4920, -0.0532),
    (1.4940, -0.0554),
    (1.4985, -0.0567),
    (1.5050, -0.0583),
    (1.5085, -0.0597),
    (1.5115, -0.0615),
    (1.5145, -0.0640),
    (1.5172, -0.0655),
    (1.5198, -0.0659),
    (1.5212, -0.0668),
    (1.5228, -0.0697),
    (1.5255, -0.0707),
    (1.5285, -0.0711),
    (1.5329, -0.0732),
    (1.5383, -0.0774),
    (1.5431, -0.0803),
    (1.5463, -0.0814),
    (1.5480, -0.0805),
    (1.5513, -0.0756),
    (1.5549, -0.0713),
    (1.5583, -0.0685),
    (1.5618, -0.0668),
    (1.5655, -0.0656),
    (1.5700, -0.0649),
    (1.5780, -0.0645),
    (1.5870, -0.0652),
    (1.5970, -0.0673),
    (1.6080, -0.0695),
    (1.6200, -0.0705),
]
# face contour, measured on the untilted front reference
W_: Final[list[Place]] = [
    (1.4912, 0.0012),
    (1.4918, 0.0032),
    (1.4932, 0.0062),
    (1.4952, 0.0098),
    (1.4972, 0.0131),
    (1.4992, 0.0164),
    (1.5012, 0.0195),
    (1.5042, 0.0239),
    (1.5072, 0.0279),
    (1.5112, 0.0338),
    (1.5152, 0.0390),
    (1.5192, 0.0433),
    (1.5232, 0.0467),
    (1.5272, 0.0494),
    (1.5312, 0.0516),
    (1.5352, 0.0535),
    (1.540, 0.0555),
    (1.546, 0.0580),
    (1.553, 0.0608),
    (1.562, 0.0643),
    (1.572, 0.0672),
    (1.584, 0.0699),
    (1.600, 0.0714),
    (1.620, 0.0718),
    (1.640, 0.0700),
    (1.657, 0.0650),
    (1.673, 0.0554),
    (1.688, 0.0402),
    (1.698, 0.0227),
    (1.703, 0.0),
]
YS: Final[list[Place]] = [
    (1.4912, -0.0485),
    (1.4940, -0.0455),
    (1.4985, -0.0395),
    (1.505, -0.0310),
    (1.512, -0.0225),
    (1.519, -0.0145),
    (1.526, -0.0070),
    (1.534, 0.0010),
    (1.543, 0.0085),
    (1.552, 0.0145),
    (1.562, 0.0190),
    (1.572, 0.0220),
    (1.590, 0.0255),
    (1.620, 0.0265),
    (1.650, 0.0245),
    (1.680, 0.0190),
    (1.703, 0.015),
]
YB: Final[list[Place]] = [
    (1.4912, -0.0470),
    (1.4920, -0.0425),
    (1.4940, -0.0330),
    (1.4985, -0.0170),
    (1.505, 0.0030),
    (1.512, 0.0200),
    (1.519, 0.0335),
    (1.526, 0.0445),
    (1.534, 0.0550),
    (1.543, 0.0650),
    (1.556, 0.0775),
    (1.572, 0.0910),
    (1.590, 0.1020),
    (1.610, 0.1075),
    (1.630, 0.1075),
    (1.650, 0.1000),
    (1.668, 0.0850),
    (1.683, 0.0640),
    (1.695, 0.0400),
    (1.703, 0.015),
]
# roundness of the front quarter: 2 ellipse, more = flat front with a quick turn at the temple
MF: Final[list[Place]] = [
    (1.4912, 1.9),
    (1.498, 1.88),
    (1.512, 2.02),
    (1.526, 2.22),
    (1.5345, 2.36),
    (1.542, 2.47),
    (1.550, 2.58),
    (1.558, 2.68),
    (1.566, 2.76),
    (1.574, 2.82),
    (1.590, 2.86),
    (1.610, 2.60),
    (1.640, 2.15),
    (1.703, 2.0),
]
# jaw underside flat, skull round
MB: Final[list[Place]] = [
    (1.4912, 1.8),
    (1.498, 1.55),
    (1.512, 1.45),
    (1.530, 1.55),
    (1.552, 1.8),
    (1.580, 2.0),
    (1.703, 2.0),
]
# lowest and highest ring
Z0: Final[float] = 1.4912
Z1: Final[float] = 1.703

@final
class Curve:
    """a smooth curve through (place, value) that never overshoots them"""

    def __init__(self, keys: Sequence[Place]) -> None:
        p: F64 = np.array(keys, float)
        self.f: PchipInterpolator = PchipInterpolator(p[:, 0], p[:, 1])

    def __call__(self, x: float | F64) -> F64:
        return self.f(x)

FRONT: Final[Curve] = Curve(YF)
PROFILE: Final[Curve] = Curve(YP)
WIDTH: Final[Curve] = Curve(W_)
SIDE: Final[Curve] = Curve(YS)
BACK: Final[Curve] = Curve(YB)
FRONT_FORM: Final[Curve] = Curve(MF)
BACK_FORM: Final[Curve] = Curve(MB)

def levels(n: int) -> F64:
    """heights of the rings: dense where the form turns quickly (chin, jaw underside, crown)"""
    z = np.linspace(Z0, Z1, 4000)
    c = np.stack([FRONT(z), WIDTH(z), 0.55 * BACK(z)], 1)
    d: F64 = np.r_[0, np.cumsum(np.sqrt((np.diff(c, axis=0) ** 2).sum(1) + np.diff(z) ** 2))]
    return np.interp(np.linspace(0, float(d[-1]), n), d, z)

def ring(z: float, ph: F64, ins: float = 0.0) -> tuple[F64, F64]:
    """points of one horizontal section. ph 0 front .. pi back"""
    yf, w, ys, yb, mf, mb = (c(z) for c in (FRONT, WIDTH, SIDE, BACK, FRONT_FORM, BACK_FORM))
    w: F64 = np.maximum(w - ins, 0)
    yf = yf + ins * 1.2
    yb = yb - ins
    ys = np.clip(ys, yf + 1e-4, yb - 1e-4) if ins else ys
    sn: F64 = np.sin(ph)
    cs: F64 = np.cos(ph)
    fr = cs >= 0
    m: F64 = np.where(fr, mf, mb)
    a_: F64 = np.abs(sn)
    x: F64 = np.where(fr, w * a_, w * a_ ** (2 / m))
    c: F64 = np.where(fr, np.maximum(1 - a_**m, 0) ** (1 / m), np.abs(cs) ** (2 / m))
    return x, np.where(fr, ys - (ys - yf) * c, ys + (yb - ys) * c)

def g2(x: F64, c: float, s: float) -> F64:
    return np.exp(-(((x - c) / s) ** 2))

def ss(a: float, b: float, x: float | F64) -> F64:
    t: F64 = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

NOSE_W: Final[Curve] = Curve(
    [
        (1.5250, 0.0060),
        (1.5350, 0.0068),
        (1.5420, 0.0076),
        (1.5480, 0.0070),
        (1.5550, 0.0062),
        (1.5640, 0.0066),
        (1.5740, 0.0082),
        (1.5860, 0.0120),
        (1.6000, 0.0180),
        (1.6200, 0.0260),
    ]
)
# the eye plane: turned 11 degrees at the inner corner, 14 at the iris, 25 at the outer corner
PLATE: Final[PchipInterpolator] = PchipInterpolator(
    x=np.array([0, 14, 17, 20, 25, 30, 35, 40, 45, 50, 55, 60, 66, 75]) / 1000,
    y=np.array([-52.6, -51.2, -50.3, -49.5, -48.45, -47.5, -46.5, -45.3, -43.6, -40.6, -35.0, -27.0, -15.0, 0.0])
    / 1000,
)

def relief(x: F64, z: F64) -> tuple[F64, F64]:
    """displacement towards the viewer (metres) on the front of the face: (middle line: nose, lips, chin; soft forms)"""
    ax: F64 = np.abs(x)
    top: F64 = np.maximum(FRONT(np.clip(z, 1.4912, 1.6200)) - PROFILE(np.clip(z, 1.4912, 1.6200)), 0) * np.where(
        z > 1.6200, 0, 1
    )
    r: F64 = ax / NOSE_W(np.clip(z, 1.5250, 1.6200))
    fn: F64 = np.exp(-(r ** np.interp(z, [1.535, 1.547, 1.565, 1.60], [1.9, 1.6, 1.7, 2.0])))
    fm: F64 = np.exp(
        -((ax / np.interp(z, [1.508, 1.516, 1.5215, 1.527, 1.533], [0.0120, 0.0115, 0.0130, 0.0145, 0.0130])) ** 2.1)
    )
    k = ss(1.5385, 1.5295, z)
    nose = top * (fn * (1 - k) + fm * k)
    soft: F64 = -0.0072 * np.where(ax < 0.032, g2(ax, 0.032, 0.0135), g2(ax, 0.032, 0.0170)) * np.where(
        z < SOCKET, g2(z, SOCKET, 0.0135), g2(z, SOCKET, 0.0165)
    ) + 0.0014 * g2(ax, 0.034, 0.016) * g2(z, 1.545, 0.012)
    return nose, soft

def plate(x: F64, z: F64) -> tuple[F64, F64]:
    """share of the eye plane at a place, and its depth: a calm, nearly flat field under the drawn eye, so that the
    far eye keeps its width in three-quarter view"""
    ax: F64 = np.abs(x)
    ez = (z - SOCKET) * 1000
    q: F64 = np.hypot((ax - 0.0315) / np.where(ax < 0.0315, 0.0200, 0.0245), ez / np.where(ez > 0, 25.0, 23.0))
    w = ss(1.06, 0.36, q) * ss(0.0085, 0.0165, ax)  # an oval field without corners
    return w, PLATE(np.minimum(ax, 0.075)) - 0.0009 * (1 - np.clip(ez / 10.0, -1, 1) ** 2) + 0.00006 * ez

def uv_u(x: F64, y: F64) -> F64:
    """planar from the front, gently unrolled towards the sides: u = x + UNROLL (arc length - x). x,y (rings, points)
    from the front middle"""
    s: F64 = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), 1)], 1)
    x_: F64 = np.maximum.accumulate(x, axis=1)
    return x_ + UNROLL * (s - x_)

UNROLL: Final[float] = 0.25

@final
class Skull(NamedTuple):
    """Half rings (front to back) for x>=0. levels: height of the rings; around: angle of their points, 0 front .. pi
    back; x, y, z: places (ring, point); base: y without relief"""

    levels: F64
    around: F64
    x: F64
    y: F64
    z: F64
    base: F64

def skull(nz: int = 190, na: int = 84, ins: float = 0.0, feat: bool = True) -> Skull:
    z = levels(nz)
    u: F64 = np.linspace(0, 1, na)
    ph: F64 = np.pi * (u - 0.10 * np.sin(2 * np.pi * u) / (2 * np.pi) * 1.0)
    rings = [ring(a, ph, ins) for a in z]
    xs: F64 = np.array([x for x, _ in rings])
    ys: F64 = np.array([y for _, y in rings])
    xs[:, 0] = xs[:, -1] = 0
    zs: F64 = np.repeat(z[:, None], na, 1)
    yb0 = ys.copy()
    if feat:
        fr = ss(np.pi * 0.56, np.pi * 0.40, ph)[None]
        n, o = relief(xs, zs)
        w, p = plate(xs, zs)
        w = w * fr
        ys = (ys - o * fr) * (1 - w) + p * w - n * fr * (1 - w)
    # the crown is lowered to fit under the hair dome; nothing below the hairline moves
    zs = zs - 0.0095 * ss(1.628, 1.703, zs)
    return Skull(levels=z, around=ph, x=xs, y=ys, z=zs, base=yb0)

def mirror(x: F64, y: F64, z: F64) -> F64:
    """half rings -> closed rings, vertex order: front middle, her left side, back, her right side"""

    def f(a: F64, s: int = 1) -> F64:
        return np.concatenate([a, s * a[:, -2:0:-1]], 1)

    return np.stack([f(x, -1), f(y), f(z)], -1)

def tube(rings: F64) -> tuple[F64, list[tuple[int, ...]]]:
    """rings (ring, point, xyz) as a skin that is closed at both ends"""
    n, m, _ = rings.shape
    vs: F64 = rings.reshape(-1, 3)
    fs: list[tuple[int, ...]] = [
        (i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k)
        for i in range(n - 1)
        for k in range(m)
    ]
    c0, c1 = len(vs), len(vs) + 1
    vs = np.concatenate([vs, rings[0].mean(0)[None], rings[-1].mean(0)[None]])
    fs += [(c0, (k + 1) % m, k) for k in range(m)] + [
        (c1, (n - 1) * m + k, (n - 1) * m + (k + 1) % m) for k in range(m)
    ]
    return vs, fs

# hollow of the cheek: where the shadow edge swings in (+) or out (-) while the light travels around the face;
# elevation of the shading normal in degrees
HOLLOW: Final[Curve] = Curve(
    [
        (1.4912, -0.40),
        (1.498, -0.36),
        (1.507, -0.18),
        (1.518, 0.06),
        (1.530, 0.09),
        (1.545, -0.09),
        (1.556, -0.13),
        (1.570, -0.05),
        (1.590, 0.04),
        (1.620, 0.04),
        (1.703, 0),
    ]
)
ELEV: Final[Curve] = Curve(
    [
        (1.4912, -16),
        (1.500, -11),
        (1.515, -8),
        (1.535, -5),
        (1.560, -1),
        (1.585, 3),
        (1.610, 9),
        (1.635, 19),
        (1.655, 32),
        (1.675, 50),
        (1.692, 72),
        (1.703, 90),
    ]
)

def clean_normals(rings: F64, ph: F64, z: F64) -> F64:
    """simplified shading normals. The azimuth follows the face contour (so a shadow edge runs parallel to the cheek
    and jaw with one soft swing), the elevation is almost
    level on the face and points down under the jaw. Eyes, nose and lips do not exist for the light (the planes of
    light on the nose and the cheek: face.PLANES, in the material)."""
    x: F64 = rings[..., 0]
    q: F64 = np.concatenate([ph, ph[-2:0:-1]])[None]
    s: F64 = np.clip(np.abs(x) / np.maximum(WIDTH(z), 1e-5)[:, None], 0, 1)
    a: F64 = np.arcsin(s)
    a = a * (1 + HOLLOW(z)[:, None] * np.sin(2 * a))
    a = np.where(q <= np.pi / 2 + 1e-9, a, np.pi - np.arcsin(s))
    psi: F64 = np.where(x < 0, -1, 1) * a
    el: F64 = np.radians(ELEV(z))[:, None] * np.ones_like(x)
    under = ss(np.pi * 0.505, np.pi * 0.60, q) * ss(1.556, 1.532, z)[:, None]
    el = el * (1 - under) + np.radians(-68) * under
    return np.stack([np.sin(psi) * np.cos(el), -np.cos(psi) * np.cos(el), np.sin(el)], -1)

def set_normals(o: bpy.types.Object, normals: F64) -> None:
    n: F64 = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    mesh(o).normals_split_custom_set_from_vertices(n.tolist())

def canvas(o: bpy.types.Object, ps: F64) -> None:
    """where the points lie while she is drawn: rig.drawn_normals moves them there for every render, so the drawing
    keeps the calm surface it was made for and the solid view shows the polished form"""
    fill(layer(mesh(o), "flat", "FLOAT_VECTOR", "POINT").data, "vector", np.asarray(ps, np.float32).ravel())

def polish(ps: F64) -> F64:
    """the face for the solid view, ps rings x points: no crease across the forehead, a rounded bridge and tip of the
    nose, no fold beside the mouth. Eyes and mouth are only drawn: the field under the eyes stays as it is, the lashes
    lie on it"""
    x: F64 = np.abs(ps[..., 0]) * 1000
    z: F64 = (ps[..., 2] - E) * 1000
    front = ss(0.0, -0.030, ps[..., 1])
    eye = ss(1.0, 1.35, np.hypot((x - 38) / 31, z / 11.0))
    # how far (mm) a place is smoothed
    fore = 7.0 * ss(20, 34, z) * ss(110, 70, z)
    brow = 4.0 * ss(9, 16, z) * ss(40, 26, z) * ss(6, 14, x)
    nose = (1.3 + 1.5 * ss(2.0, 7.0, x)) * ss(22, 14, x) * ss(-40, -34, z) * ss(26, 8, z)
    mouth = (2.4 + 1.2 * ss(3, 9, x)) * ss(-66, -58, z) * ss(-36, -41, z) * ss(34, 22, x)
    cheek = 4.0 * ss(-11, -17, z) * ss(-44, -34, z) * ss(9, 18, x) * ss(62, 52, x)
    r: F64 = np.maximum.reduce([fore, brow, nose, mouth, cheek]) * front * eye
    ahead, behind = (np.linalg.norm(np.roll(ps, way, 1) - ps, axis=2) for way in (-1, 1))
    h = 0.5 * (ahead + behind) * 1000
    v = np.gradient(z, axis=0)
    y: F64 = ps[..., 1].copy()
    n = 240
    a = np.minimum(r**2 / n / np.maximum(h, 0.15) ** 2, 0.24)
    b = np.minimum(r**2 / n / np.maximum(v, 0.15) ** 2, 0.24)
    for _ in range(n):
        d = a * (np.roll(y, 1, 1) + np.roll(y, -1, 1) - 2 * y)
        d[1:-1] += b[1:-1] * (y[2:] + y[:-2] - 2 * y[1:-1])
        y += d
    q = ps.copy()
    q[..., 1] = y
    # under the hair the skull steps back, so that it does not look out between two sheets
    back = 0.0035 * ss(1.585, 1.622, ps[..., 2]) * ss(-0.056, -0.022, ps[..., 1])
    out = q - np.array([0, 0.020, 1.605])
    return q - out / np.linalg.norm(out, axis=2, keepdims=True) * back[..., None]

def ghost(o: bpy.types.Object, v: float = 1.0) -> None:
    """_shell 1: shadow rays pass through this mesh (it still receives shadows). .3: solid for everybody except the
    face"""
    g = find(o.vertex_groups, "_shell") or o.vertex_groups.new(name="_shell")
    g.add(list(range(len(mesh(o).vertices))), v, "REPLACE")

@final
class Head(NamedTuple):
    """The mesh of the head. thick: share of the ink line per point; rings: its points (ring, round, xyz)"""

    points: F64
    faces: list[tuple[int, ...]]
    uv: F64
    thick: F64
    normals: F64
    rings: F64
    around: F64
    levels: F64

def head_data(nz: int = 300, na: int = 176) -> Head:
    """everything the head mesh needs, without Blender"""
    z, ph, xs, ys, zs, y0s = skull(nz, na)
    p = mirror(xs, ys, zs)
    v, f = tube(p)
    n, m = p.shape[:2]
    us = uv_u(xs, y0s)
    us = np.concatenate([us, -us[:, -2:0:-1]], 1)
    zz: F64 = np.linspace(Z0, Z1, 3000)
    vv: F64 = np.interp(z, zz, zz)
    vvs: F64 = np.repeat(vv[:, None], m, 1)
    x0, y0, x1, y1 = facedraw.FULL
    uv: F64 = np.stack([(us * 1000 - x0) / (x1 - x0), ((vvs - E) * 1000 - y0) / (y1 - y0)], -1).reshape(-1, 2)
    uv = np.concatenate([uv, uv[:m].mean(0)[None], uv[-m:].mean(0)[None]])
    uv[-1] = (0.5, 3)
    q: F64 = np.concatenate([ph, ph[-2:0:-1]])
    x: F64 = p[..., 0]
    y: F64 = p[..., 1]
    tw: F64 = np.ones((n, m))
    zzs: F64 = np.repeat(z[:, None], m, 1)
    fr = y < 0
    mid: F64 = np.exp(-((x / 0.019) ** 4)) * fr
    tw *= 1 - mid * np.interp(
        zzs,
        [1.505, 1.516, 1.536, 1.5445, 1.5495, 1.554, 1.561, 1.60, 1.62],
        [0, 0.40, 0.40, 0.34, 0.34, 0.42, 0.48, 0.48, 0],
    )
    tw *= ss(0.034, 0.006, y)
    tw *= 1 - ss(1.600, 1.640, z)[:, None]
    tw *= 1 - 0.9 * ss(-0.030, 0.004, y) * (np.minimum(q, 2 * np.pi - q) > np.pi * 0.5)
    ns = clean_normals(p, ph, z).reshape(-1, 3)
    return Head(
        points=v,
        faces=f,
        uv=uv,
        thick=np.r_[tw.ravel(), 0.8, 0.0],
        normals=np.concatenate([ns, np.array([[0, -0.3, -1]]), np.array([[0, 0, 1]])]),
        rings=p,
        around=ph,
        levels=z,
    )

def build(ctx: Ctx) -> None:
    tex = face.default_texture()
    m = face.face_material(*tex)
    skin = toon.toon("skin", "skin", tones=toon.Tones(term=toon.SKIN_EDGE))
    # ---- head
    h = head_data()
    v = h.points
    front = lashes.Skin(uv=h.uv, normals=h.normals, rings=h.rings, around=h.around, heights=h.levels)
    form = polish(h.rings)
    form = np.concatenate([form.reshape(-1, 3), form[0].mean(0)[None], form[-1].mean(0)[None]])
    o = ctx.mesh("head", form, h.faces, m, "head", h.uv, fine=0, outline=0.0026, thick_w=h.thick, normals="auto")
    ghost(o)
    set_normals(o, h.normals)
    canvas(o, v)
    o["face"] = 1
    layer(mesh(o), "inl", "FLOAT", "POINT").data.foreach_set(
        "value",
        (
            ss(0.0085, 0.0055, np.abs(v[:, 0]))
            * ss(1.5405, 1.5425, v[:, 2])
            * ss(1.5496, 1.5474, v[:, 2])
            * (v[:, 1] < -0.05)
        ).astype(np.float32),
    )
    _ = face.face_ink()
    g = o.vertex_groups.new(name="_face")
    g.add([int(i) for i in np.nonzero((v[:, 1] < 0.03) & (v[:, 2] > 1.52))[0]], 1.0, "REPLACE")
    # ---- hidden caster
    inner = skull(40, 30, ins=0.007, feat=False)
    v2, f2 = tube(mirror(inner.x, inner.y, inner.z)[2:-1])
    c = ctx.mesh("head_caster", v2, f2, skin, "head", fine=0, outline=0)
    ghost(c, 0.3)
    _ = setup(
        node=c,
        visible_camera=False,
        visible_diffuse=False,
        visible_glossy=False,
        visible_transmission=False,
        visible_volume_scatter=False,
        visible_shadow=False,
    )
    neck(ctx)
    ears(ctx)
    lashes.build(ctx, front)

def neck_mat() -> bpy.types.Material:
    """skin whose upper part always rests in the soft shade of the jaw (vertex group _lit), as on the sheet"""
    m = toon.toon("skin_neck", "skin", "#DCA79C", tones=toon.Tones(term=toon.SKIN_EDGE))
    nt = tree(m)
    if not find(nt.nodes, "LIT"):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.name = "LIT"
        _ = setup(a, attribute_name="_lit")
        _ = nt.links.new(a.outputs["Fac"], nt.nodes["TOON"].inputs["Mask"])
    return m

def neck(ctx: Ctx) -> None:
    """tube from inside the skull into the collar; its rings lean up at the back so that the nape disappears under the
    occiput"""
    ks = np.array(
        [
            (1.520, 0.0235, -0.0100, 0.0500),
            (1.505, 0.0250, -0.0090, 0.0480),
            (1.490, 0.0258, -0.0065, 0.0470),
            (1.475, 0.0262, -0.0035, 0.0475),
            (1.460, 0.0268, -0.0010, 0.0490),
            (1.445, 0.0282, 0.0005, 0.0515),
            (1.430, 0.0310, 0.0000, 0.0555),
            (1.415, 0.0365, -0.0035, 0.0605),
            (1.400, 0.0450, -0.0100, 0.0655),
            (1.385, 0.0540, -0.0180, 0.0690),
        ]
    )
    f = [CubicSpline(ks[::-1, 0], ks[::-1, i]) for i in (1, 2, 3)]
    zs: F64 = np.linspace(1.520, 1.385, 36)
    a: F64 = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    bk: F64 = (1 - np.cos(a)) / 2
    ps: list[F64] = []
    for z in zs:
        w, y0, y1 = (float(g(z)) for g in f)
        up = float(ss(1.440, 1.520, np.array(z)))
        ps.append(
            np.stack(
                [
                    w * np.sin(a),
                    (y0 + y1) / 2 - (y1 - y0) / 2 * np.cos(a) + 0.006 * up * bk**2,
                    z + 0.052 * up * bk**1.5,
                ],
                1,
            )
        )
    vs, fs = tube(np.array(ps))
    i = np.arange(len(vs))
    q: F64 = np.r_[np.repeat(zs, len(a)), zs[0], zs[-1]]
    h = ss(1.472, 1.512, q)
    c = ss(1.445, 1.405, q)
    o = ctx.mesh(
        name="neck",
        v=vs,
        fs=fs,
        mats=neck_mat(),
        weights=[("head", i, h), ("neck", i, (1 - h) * (1 - c)), ("chest", i, c)],
        uv=None,
        outline=0.0028,
        thick_w=ss(1.514, 1.500, q) * ss(1.40, 1.42, q),
    )
    vg = o.vertex_groups.new(name="_lit")
    for k, v in enumerate(ss(1.468, 1.448, q)):
        vg.add([int(k)], float(v), "REPLACE")

# ---------------------------------------------------------------- ears
def curve(p: Sequence[Place], n: int = 400) -> F64:
    """points on a smooth curve through p, evenly spaced"""
    ps = np.asarray(p, float)
    t = _arc(ps)
    way: F64 = CubicSpline(t, ps)(np.linspace(0, float(t[-1]), n * 4))
    s = _arc(way)
    q = np.linspace(0, float(s[-1]), n)
    return np.stack([np.interp(q, s, way[:, k]) for k in range(ps.shape[1])], 1)

def _arc(ps: F64) -> F64:
    """how far along a line its points lie"""
    return np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))])

@final
class Fold:
    """a line on the ear, millimetres in its plane"""

    def __init__(self, p: Sequence[Place], n: int = 500) -> None:
        self.line: F64 = curve(p, n)
        self.tree: cKDTree = cKDTree(self.line)

    def __call__(self, p: F64) -> tuple[F64, F64]:
        """how far places are from the line, and how far along it (0..1) the nearest point of it lies"""
        d, i = self.tree.query(p)
        return d, i / (len(self.line) - 1)

# inner fold
FOLD: Final[Fold] = Fold(
    [
        (8.2, 6.6),
        (11.6, 8.6),
        (15.4, 8.8),
        (18.4, 6.2),
        (19.6, 2.0),
        (19.0, -2.8),
        (16.4, -7.6),
        (12.6, -10.8),
        (9.2, -12.2),
    ]
)
FORK: Final[Fold] = Fold([(16.6, 8.6), (15.6, 12.0), (13.2, 15.2), (10.6, 16.6)])
RIM_ROOT: Final[Fold] = Fold([(-1.0, 5.0), (2.6, 2.6), (6.4, 1.6), (10.4, 2.0)])  # the rim runs into the bowl
BOWL: Final[list[Place]] = [
    (6.0, 4.6),
    (10.0, 5.8),
    (14.2, 5.0),
    (17.0, 1.4),
    (17.2, -3.2),
    (14.2, -8.0),
    (9.6, -10.8),
    (6.0, -11.6),
    (4.6, -9.0),
    (5.2, -4.0),
    (5.0, 0.0),
]

def within(c: F64, p: F64) -> Bools:
    """inside the closed curve c?"""
    a, b = c, np.roll(c, -1, 0)
    y = p[..., 1:2]
    cut = (a[:, 1] > y) != (b[:, 1] > y)
    x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1, b[:, 1] - a[:, 1])
    return (cut & (p[..., 0:1] < x)).sum(-1) % 2 == 1

def ear_form(p: F64, d: F64) -> F64:
    """the form of the ear after the drawn one (facedraw.draw_ear): height (mm) over the ear plane. p: places, d:
    distance from the outline"""
    x: F64 = p[..., 0]
    y: F64 = p[..., 1]

    def hump(q: F64, w: float) -> F64:
        return np.exp(-((q / w) ** 2))

    lobe = ss(-11.5, -17.0, y)  # no rim at the lobe, a soft cushion
    front = ss(1.5, -1.0, x) * ss(4.0, -4.0, y)
    rim = 2.7 * hump(d - 2.0, 1.55) * (1 - lobe) * (1 - 0.75 * front)
    groove = -1.5 * hump(d - 5.0, 1.5) * ss(-13.0, -3.0, y) * (1 - front)
    h = rim + groove + 1.6 * lobe * hump(d - 5.2, 3.6)
    f, t = FOLD(p)
    h = h + 2.3 * hump(f, 1.9) * ss(0.0, 0.10, t) * ss(1.0, 0.62, t)
    f, t = FORK(p)
    h = h + 1.5 * hump(f, 1.8) * ss(1.0, 0.45, t)
    c = curve(BOWL + BOWL[:1], 300)
    q: F64 = cKDTree(c).query(p)[0] * np.where(within(c, p), 1, -1)
    h = h - 5.2 * ss(-0.6, 4.6, q) - 2.2 * hump(np.hypot((x - 6.6) / 1.2, (y + 4.8) / 1.3), 2.0)
    f, t = RIM_ROOT(p)
    h = h + 2.4 * hump(f, 1.5) * ss(1.0, 0.35, t) * ss(0, 0.2, t)
    h = h + 3.0 * hump(np.hypot((x - 2.6) / 1.0, (y + 4.6) / 1.35), 2.3)  # the little flap before the canal
    return h + 0.9 * hump(np.hypot(x - 9.0, y + 12.4), 3.0)

# outline in the ear plane: (backwards, up)
EAR: Final[list[Place]] = [
    (-0.0030, 0.0050),
    (-0.0022, 0.0105),
    (0.0004, 0.0158),
    (0.0048, 0.0200),
    (0.0100, 0.0226),
    (0.0150, 0.0230),
    (0.0198, 0.0210),
    (0.0234, 0.0166),
    (0.0252, 0.0105),
    (0.0254, 0.0040),
    (0.0240, -0.0025),
    (0.0212, -0.0085),
    (0.0174, -0.0140),
    (0.0130, -0.0188),
    (0.0088, -0.0222),
    (0.0052, -0.0236),
    (0.0018, -0.0228),
    (-0.0006, -0.0196),
    (-0.0022, -0.0140),
    (-0.0031, -0.0070),
    (-0.0034, -0.0010),
]
EAR_INK: Final[str] = "#5E2C22"
# the dish the ear is painted on: size of a ring, height over the ear plane
DISH: Final[list[Place]] = [
    (1, 0),
    (0.985, 0.0011),
    (0.955, 0.0020),
    (0.91, 0.0024),
    (0.86, 0.0019),
    (0.80, 0.0006),
    (0.73, -0.0010),
    (0.65, -0.0024),
    (0.56, -0.0033),
    (0.46, -0.0038),
    (0.35, -0.0040),
    (0.23, -0.0040),
    (0.11, -0.0040),
    (0.03, -0.0040),
]

def ears(ctx: Ctx) -> None:
    # one dark brown line; brightened by the light it looks like a zip
    _ = face.calm_ink(toon.line_mat("LINE_" + EAR_INK, EAR_INK))
    img = face.ear_texture()
    m = toon.toon("ear", "skin", image=img, tones=toon.Tones(term=toon.SKIN_EDGE))
    _ = setup(tree(m).nodes["TOON"], node_tree=face.face_group())
    face.face_finish(tree(m).nodes["TOON"])
    mu = next(n for n in tree(m).nodes if n.type == "MIX")
    put(mu.inputs[7], (*facedraw.RATIO, 1))
    face.live_normal(tree(m))
    n = 168
    q: F64 = smooth_path([(a, b, 0) for a, b in EAR], n + 1, closed=True)[:-1, :2]
    c = np.array([0.0112, 0.0010])
    # rings from the rim to the middle in front, and behind it (size, height over the ear plane)
    tt: F64 = np.concatenate([[1, 0.992, 0.98, 0.965], np.linspace(0.945, 0.03, 40)])
    bk = [
        (0.996, -0.0006),
        (0.985, -0.0014),
        (0.96, -0.0022),
        (0.92, -0.0030),
        (0.84, -0.0040),
        (0.72, -0.0050),
        (0.62, -0.0056),
        (0.10, -0.0064),
    ]
    front: F64 = c + (q - c) * tt[:, None, None]
    rim = cKDTree(np.concatenate([q + (np.roll(q, -1, 0) - q) * t for t in (0, 0.25, 0.5, 0.75)]) * 1000)
    d: F64 = rim.query(front * 1000)[0]
    form = ear_form(front * 1000, d) * ss(0, 1.6, d) / 1000 + 0.0007 * ss(0, 0.5, d)
    # below the hair only the lower third shows: there the forms run out softly into the lobe
    calm = 0.24 * ss(-0.002, -0.010, front[1:-1, :, 1])
    for _ in range(70):
        beside = np.roll(form, 1, 1)[1:-1]
        form[1:-1] += calm * (form[2:] + form[:-2] + beside + np.roll(form, -1, 1)[1:-1] - 4 * form[1:-1])
    dish: F64 = np.interp(-tt, -np.array([t for t, _ in DISH]), [h for _, h in DISH])
    r, last = len(tt), (len(tt) + len(bk)) * n  # rings in front, points without the two middles
    middles = (r - 1, r + len(bk) - 1)

    def whole(rings: list[F64]) -> F64:
        """rings one after the other, and behind them the middle of the innermost ring in front and at the back"""
        return np.concatenate([*rings, *(rings[k].mean(0)[None] for k in middles)])

    us = whole([*front, *(np.full((n, 2), [-0.0065, -0.027]) for _ in bk)])
    behind: Bools = np.zeros(len(us), bool)
    behind[r * n : last] = behind[-1] = True
    ahead: F64 = np.minimum(us[:, 0] + 0.0034, 0.006) / 0.006
    tw: F64 = np.clip(ahead, 0, 1) * 0.85 + 0.15
    # behind the rim as thick as on the rim: another width there cut the line into beads
    tw[r * n : last] = np.tile(tw[:n], len(bk))
    tw[: r * n] *= ss(0.0034, 0.0012, d.ravel() / 1000)  # only the rim is inked, the forms inside are painted
    uv = np.stack([(us[:, 0] + 0.008) / 0.040, (us[:, 1] + 0.030) / 0.060], 1)
    fs = _ear_faces(n, r, len(bk))
    for s, sd in ((1, "L"), (-1, "R")):
        back = [_on_head(c + (q - c) * t, h, s) for t, h in bk]
        vs = whole([_on_head(p, h, s) for p, h in zip(front, form, strict=True)] + back)
        ds = whole([_on_head(p, h, s) for p, h in zip(front, dish, strict=True)] + back)
        o = ctx.mesh("ear." + sd, vs, fs, m, "head", uv, outline=0.0026, thick_w=tw, line=EAR_INK)
        ghost(o)
        # tells the material of the face what is ear
        layer(mesh(o), "ear", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(vs), np.float32))
        ns: F64 = ds - ds.mean(0)
        ns = ns / np.linalg.norm(ns, axis=1, keepdims=True) * 0.40 + np.array([s * 0.80, -0.58, 0.10])
        ns[behind] = np.array([-s * 0.2, 0.9, -0.2]) + ns[behind] * 0.2
        set_normals(o, ns)
        canvas(o, ds)

def _ear_faces(n: int, front: int, back: int) -> list[tuple[int, ...]]:
    """front, back: number of rings of n points; the two middles are the last points of all"""
    fs: list[tuple[int, ...]] = [
        (k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i)
        for k in range(front - 1)
        for i in range(n)
    ]
    rings = [0, *(front + j for j in range(back))]
    fs += [
        (a * n + (i + 1) % n, a * n + i, b * n + i, b * n + (i + 1) % n) for a, b in pairwise(rings) for i in range(n)
    ]
    a, b, middle = (front - 1) * n, rings[-1] * n, (front + back) * n
    fs += [(a + i, a + (i + 1) % n, middle) for i in range(n)]
    fs += [(b + (i + 1) % n, b + i, middle + 1) for i in range(n)]
    return fs

def _on_head(p: F64, h: float | F64, side: int) -> F64:
    """ear plane -> head: hinged at the front edge, opened by 33 degrees, leaning back a little"""
    op, ti = math.radians(33), math.radians(-8)
    a, b = p[:, 0], p[:, 1]
    a2 = a * math.cos(ti) - b * math.sin(ti)
    b2 = a * math.sin(ti) + b * math.cos(ti)
    return np.stack(
        [
            side * (0.0690 + a2 * math.sin(op) + h * math.cos(op)),
            0.0215 + a2 * math.cos(op) - h * math.sin(op),
            1.5680 + b2,
        ],
        1,
    )
