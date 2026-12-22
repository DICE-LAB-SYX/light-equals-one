from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

from char.lib import face, facedraw, toon
from char.lib.facedraw import Place
from char.lib.rig import smooth_path
from char.modules import lashes
from common.bl import find, layer, mesh, put, setup, tree
from common.kinds import F64

import bpy
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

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
    o = ctx.mesh("head", v, h.faces, m, "head", h.uv, fine=0, outline=0.0026, thick_w=h.thick, normals="auto")
    ghost(o)
    set_normals(o, h.normals)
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

def ears(ctx: Ctx) -> None:
    # one dark brown line; brightened by the light it looks like a zip
    _ = face.calm_ink(toon.line_mat("LINE_" + EAR_INK, EAR_INK))
    img = face.ear_texture()
    m = toon.toon("ear", "skin", image=img, tones=toon.Tones(term=toon.SKIN_EDGE))
    _ = setup(tree(m).nodes["TOON"], node_tree=face.face_group())
    face.face_finish(tree(m).nodes["TOON"])
    mu = next(n for n in tree(m).nodes if n.type == "MIX")
    put(mu.inputs[7], (*facedraw.RATIO, 1))
    n = 112
    q: F64 = smooth_path([(a, b, 0) for a, b in EAR], n + 1, closed=True)[:-1, :2]
    c = np.array([0.0112, 0.0010])
    op, ti = math.radians(33), math.radians(-8)
    tt = [1, 0.985, 0.955, 0.91, 0.86, 0.80, 0.73, 0.65, 0.56, 0.46, 0.35, 0.23, 0.11, 0.03]
    hh = [
        0,
        0.0011,
        0.0020,
        0.0024,
        0.0019,
        0.0006,
        -0.0010,
        -0.0024,
        -0.0033,
        -0.0038,
        -0.0040,
        -0.0040,
        -0.0040,
        -0.0040,
    ]
    bk = [(0.985, -0.0012), (0.94, -0.0024), (0.84, -0.0036), (0.62, -0.0050), (0.10, -0.0060)]
    for s, sd in ((1, "L"), (-1, "R")):

        def place(p: F64, h: float) -> F64:
            """ear plane -> head: hinged at the front edge, opened by 33 degrees, leaning back a little"""
            a, b = p[:, 0], p[:, 1]
            a2 = a * math.cos(ti) - b * math.sin(ti)
            b2 = a * math.sin(ti) + b * math.cos(ti)
            return np.stack(
                [
                    s * (0.0690 + a2 * math.sin(op) + h * math.cos(op)),
                    0.0215 + a2 * math.cos(op) - h * math.sin(op),
                    1.5680 + b2,
                ],
                1,
            )

        front = [c + (q - c) * t_ for t_ in tt]
        back = [c + (q - c) * t_ for t_, _ in bk]
        vs: F64 = np.concatenate(
            [place(p, h) for p, h in zip(front, hh)] + [place(p, h) for p, (_, h) in zip(back, bk)]
        )
        us: F64 = np.concatenate([*front, *(np.full((n, 2), [-0.0065, -0.027]) for _ in bk)])
        r = len(tt)
        f: list[tuple[int, ...]] = [
            (k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i)
            for k in range(r - 1)
            for i in range(n)
        ] + [tuple((r - 1) * n + i for i in range(n))]
        b0 = [0, *(r + j for j in range(len(bk)))]
        f += [
            (b0[k] * n + (i + 1) % n, b0[k] * n + i, b0[k + 1] * n + i, b0[k + 1] * n + (i + 1) % n)
            for k in range(len(bk))
            for i in range(n)
        ] + [tuple(b0[-1] * n + i for i in range(n))[::-1]]
        ahead: F64 = np.minimum(us[:, 0] + 0.0034, 0.006) / 0.006
        tw: F64 = np.clip(ahead, 0, 1) * 0.85 + 0.15
        # behind the rim as thick as on the rim: another width there cut the line into beads
        tw[r * n :] = np.tile(tw[:n], len(bk))
        uv = np.stack([(us[:, 0] + 0.008) / 0.040, (us[:, 1] + 0.030) / 0.060], 1)
        o = ctx.mesh("ear." + sd, vs, f, m, "head", uv, outline=0.0026, thick_w=tw, line=EAR_INK)
        ghost(o)
        # tells the material of the face what is ear
        layer(mesh(o), "ear", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(vs), np.float32))
        nn = np.array([s * 0.80, -0.58, 0.10])
        ns: F64 = vs - vs.mean(0)
        ns = ns / np.linalg.norm(ns, axis=1, keepdims=True) * 0.40 + nn
        ns[r * n :] = np.array([-s * 0.2, 0.9, -0.2]) + ns[r * n :] * 0.2
        set_normals(o, ns)
