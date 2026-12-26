from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

from char.lib import facedraw
from char.lib.facedraw import Line, Place
from common import bl
from common.bl import driver, fill, layer, plug, setup, tree
from common.drawing import skia
from common.kinds import F64

import numpy as np

if TYPE_CHECKING:
    from char.lib.rig import Ctx
    from char.lib.toon import Socket

    import bpy

type Quad = tuple[int, int, int, int]
# place in a wash 0..1 and colour
type Wash = Sequence[tuple[float, str]]

KEYS: Final[tuple[float, ...]] = (-1.0, -0.5, -0.25, 0.0, 0.08, 0.16, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)
# closures with a shape key, 0 is the basis. Close enough that the straight way between two keys never leaves the
# painted lid by more than 0.15 mm
C0: Final[int] = KEYS.index(0.0)
# cosine between the camera and the outward side of the eye: from .. to where the far eye takes its shape
FAR: Final[tuple[float, float]] = (-0.10, -0.52)
# sine of the angle between camera and face: where single lashes change from the picture to their own dark brown
TURN: Final[tuple[float, float]] = (0.12, 0.36)
UP: Final[tuple[float, float]] = (0.05, 0.22)  # and where the lashes, flat on the skin from the front, get their height
# so far round, the far eye is drawn a second time: the wing as a slender spur that ends 7 mm outside the contour
ROUND: Final[float] = math.radians(61)
NAMES: Final[tuple[tuple[str, float], tuple[str, float]]] = (("lash_L", 1.0), ("lash_R", -1.0))

# ------------------------------------------------------------------ traces of the reference (her LEFT eye; the right one is the mirror image)
# yaw, elevation, roll, pixels per mm, x, y of the iris line: the solved poses of the two reference pictures, kept
# here so that the build needs no reference
@final
class View(NamedTuple):
    """yaw, elevation and roll in degrees, pixels per mm, x and y of the iris line. mirrored: it sees her right eye"""

    yaw: float
    elevation: float
    roll: float
    scale: float
    x: float
    y: float
    mirrored: bool = False

COVER: Final[View] = View(-33.208647, -1.141854, 2.976384, 6.186537, 1327.7806, 438.55206)
PROF: Final[View] = View(-88.0, -5.42962, 13.905286, 1.5840498, 452.57, 182.768106, mirrored=True)
# closure of the eyes in these two pictures
LID_COVER: Final[float] = -0.9
LID_PROF: Final[float] = 0.3
# far eye, pixels of the camera COVER
# upper edge of the band where it narrows and of the wing, one line to the tip
WING_UP: Final[list[Place]] = [
    (1716, 401.0),
    (1723, 405.8),
    (1730, 411.2),
    (1738, 417.6),
    (1744.5, 423.4),
    (1750.5, 431.5),
    (1757, 440),
    (1765.5, 446.3),
    (1776, 450),
    (1785, 452),
    (1792, 453.4),
]
# lower edge, from the lid to the tip
WING_LO: Final[list[Place]] = [
    (1705, 437),
    (1712, 442.5),
    (1717, 447.5),
    (1721, 453.5),
    (1727, 459),
    (1736, 463),
    (1746, 464),
    (1757, 463.2),
    (1768, 461),
    (1779, 457.3),
    (1792, 453.9),
]
WING_CALM_UP: Final[list[Place]] = [
    (1719, 413.5),
    (1728, 416.5),
    (1736, 420),
    (1744, 425),
    (1752, 431.8),
    (1761, 438),
    (1772, 443),
    (1783, 446.5),
    (1793, 448.7),
]
# the calm eye: level and slender
WING_CALM_LO: Final[list[Place]] = [
    (1716, 447),
    (1724, 452.5),
    (1732, 457.5),
    (1741, 460.3),
    (1751, 460.3),
    (1763, 457.6),
    (1777, 453.3),
    (1793, 449.1),
]
WING_SHUT_UP: Final[list[Place]] = [
    (1712, 505),
    (1722, 505.3),
    (1732, 506.8),
    (1743, 510),
    (1755, 514.8),
    (1768, 520.2),
    (1782, 525.6),
]
# the shut eye runs out level: drawn after key 1
WING_SHUT_LO: Final[list[Place]] = [
    (1706, 536),
    (1716, 535.5),
    (1727, 534.5),
    (1739, 533),
    (1752, 531),
    (1766, 528.6),
    (1782, 526),
]
PRONG: Final[list[Place]] = [
    (1723, 408.5),
    (1731, 413.5),
    (1739, 418.8),
    (1748, 424.6),
    (1757.4, 427),
    (1766, 427),
    (1775, 425.4),
]
PRONG_CALM: Final[list[Place]] = [
    (1722, 419),
    (1730, 421.3),
    (1739, 424),
    (1748, 427.6),
    (1757, 430),
    (1765, 430.4),
    (1773, 428.8),
]
# the thin second point above the wing; when the eye is shut it lies inside
PRONG_SHUT: Final[list[Place]] = [
    (1722, 512),
    (1733, 514),
    (1744, 516),
    (1755, 518.5),
    (1765, 521),
    (1774, 523.5),
]
# the brown corner that runs down along the contour: edge towards the white
CORNER_IN: Final[list[Place]] = [
    (1727, 432),
    (1722.5, 448),
    (1720.4, 464),
    (1717.6, 478),
    (1713.6, 492),
    (1708.5, 505),
    (1702, 517.5),
]
# and towards the cheek
CORNER_OUT: Final[list[Place]] = [
    (1741, 436),
    (1741, 456),
    (1737.6, 471),
    (1732.4, 482),
    (1725.4, 495),
    (1716, 508),
    (1702.5, 519),
]
CORNER_CALM_IN: Final[list[Place]] = [
    (1729, 437),
    (1726.5, 449),
    (1724.5, 461),
    (1721.5, 473),
    (1717, 484.5),
    (1710.5, 495.5),
]
CORNER_CALM_OUT: Final[list[Place]] = [
    (1741, 440),
    (1740, 455),
    (1736, 468),
    (1730.5, 479),
    (1722.5, 489),
    (1711, 497),
]
# lower edge of the band at its outer end
LID_EDGE: Final[list[Place]] = [
    (1683, 424.0),
    (1695, 430.0),
    (1705, 437),
    (1712, 442.5),
    (1717, 447.5),
    (1720.5, 453),
]
LASH_2: Final[list[Place]] = [
    (1706, 413.5),
    (1713, 408.0),
    (1720.5, 402.8),
    (1729, 395.6),
    (1737.5, 386.5),
]
# the second thick lash on the outer half
LASH_2_CALM: Final[list[Place]] = [
    (1705, 429.5),
    (1712, 424),
    (1720.5, 418),
    (1728.5, 410.5),
    (1736, 401),
]

@final
class Tuft(NamedTuple):
    """One hair of the brush in profile. root: share of the height of the band it grows from (from, to); tip: its tip
    along the band; far: distance of the tip from the middle of the face (mm); low, high: lower and upper edge, and
    when the eye is shut (y, z in mm; drawn by me)"""

    root: Place
    tip: float
    far: float
    low: list[Place]
    high: list[Place]
    shut_low: list[Place]
    shut_high: list[Place]

# profile, pixels of the camera `prof`. The dark body ends half way, there it splits into single hairs
BRUSH: Final[dict[str, Tuft]] = {
    "front_a": Tuft(
        (0.80, 0.97),
        0.34,
        31.0,
        [(527, 192.5), (531, 194.2), (535, 195.8), (538, 196.3), (540, 196.3), (541.8, 196.25)],
        [(527, 190.1), (531, 191.7), (535, 193.6), (538, 194.7), (540, 195.2), (541.8, 196.1)],
        [(-49.5, -11.0), (-52.5, -10.9), (-55, -10.3), (-57, -9.95), (-58.4, -9.7)],
        [(-49.5, -9.5), (-52.5, -9.1), (-55, -8.9), (-57, -9.1), (-58.4, -9.6)],
    ),
    "front_b": Tuft(
        (0.60, 0.92),
        0.24,
        28.0,
        [
            (527, 194.5),
            (531, 196.2),
            (535, 197.7),
            (538, 198.8),
            (540, 199.2),
            (542, 199.45),
            (544, 200.3),
            (546.4, 201.45),
        ],
        [
            (527, 191.5),
            (531, 193.2),
            (535, 195.0),
            (538, 195.8),
            (540, 196.6),
            (542, 198.0),
            (544, 199.5),
            (546.4, 201.3),
        ],
        [(-50, -12.0), (-53, -11.8), (-55.5, -11.6), (-57.5, -11.8), (-60, -12.3)],
        [(-50, -10.4), (-53, -10.4), (-55.5, -10.7), (-57.5, -11.2), (-60, -12.2)],
    ),
    "front_c": Tuft(
        (0.42, 0.70),
        0.36,
        27.0,
        [(527, 196.4), (531, 198.4), (535, 200.0), (538, 201.0), (539.5, 201.7), (540.9, 202.2), (542.3, 202.65)],
        [(527, 193.6), (531, 195.7), (535, 197.4), (537.6, 198.2), (539.3, 199.2), (540.8, 200.8), (542.3, 202.5)],
        [(-50, -12.7), (-53, -12.9), (-55.2, -13.0), (-57.3, -13.3)],
        [(-50, -11.3), (-53, -11.6), (-55.2, -12.2), (-57.3, -13.2)],
    ),
    "front_d": Tuft(
        (0.20, 0.52),
        0.15,
        22.0,
        [
            (527, 198.9),
            (531, 200.5),
            (535, 202.2),
            (538, 203.5),
            (540, 204.5),
            (541.9, 205.1),
            (543.8, 205.9),
            (545.8, 206.8),
            (548, 207.55),
        ],
        [
            (527, 195.8),
            (531, 198.0),
            (535, 199.7),
            (538, 200.5),
            (540, 201.4),
            (541.7, 202.9),
            (543.6, 204.5),
            (545.6, 205.9),
            (548, 207.4),
        ],
        [(-50, -13.6), (-53, -14.2), (-55.5, -14.8), (-58, -15.5), (-60.6, -16.4)],
        [(-50, -12.0), (-53, -12.6), (-55.5, -13.5), (-58, -14.7), (-60.6, -16.3)],
    ),
    "front_e": Tuft(
        (0.03, 0.28),
        0.20,
        24.0,
        [
            (527, 199.6),
            (530, 200.8),
            (533, 201.9),
            (536, 203.2),
            (538, 204.6),
            (540, 205.9),
            (541.6, 207.0),
            (543.3, 207.95),
            (545.2, 208.6),
            (547.4, 208.85),
        ],
        [
            (527, 198.0),
            (531, 199.9),
            (535, 201.8),
            (538, 203.2),
            (540, 204.6),
            (541.7, 206.2),
            (543.3, 207.4),
            (545.2, 208.2),
            (547.4, 208.7),
        ],
        [(-49.5, -13.9), (-52.3, -15.1), (-54.5, -16.4), (-56.5, -17.8), (-58, -19.0)],
        [(-49.5, -12.9), (-52.3, -14.2), (-54.5, -15.8), (-56.5, -17.4), (-58, -18.9)],
    ),
}
# rising lashes: foot and tip along the band (they fan out to both sides), length in mm
SPIKES: Final[tuple[tuple[float, float, float], ...]] = (
    (0.37, 0.33, 5.0),
    (0.46, 0.45, 6.0),
    (0.545, 0.56, 6.8),
    (0.62, 0.665, 6.2),
    (0.70, 0.765, 7.0),
    (0.775, 0.85, 6.2),
    (0.85, 0.94, 6.2),
)
# colours seen from the side, as they are in full light. BAND is the wash of the painted band (facedraw.draw_lids)
BAND: Final[Wash] = [
    (0, "#B4613F"),
    (0.07, "#8C442C"),
    (0.17, "#51261C"),
    (0.30, "#271614"),
    (0.46, "#1B1012"),
    (0.70, "#1D1113"),
    (0.84, "#2E1815"),
    (0.94, "#4C241A"),
    (1, "#5E2E20"),
]
WING: Final[Wash] = [
    (0, "#1A1011"),
    (0.40, "#1D1112"),
    (0.70, "#291613"),
    (0.88, "#442019"),
    (1, "#6A3322"),
]
SECOND: Final[Wash] = [(0, "#24130F"), (1, "#5A2A1C")]
CORNER: Final[Wash] = [(0, "#231313"), (0.30, "#3C1E1B"), (0.7, "#5A2E28"), (1, "#7E463A")]
SINGLE: Final[Wash] = [(0, "#1B1112"), (1, "#2E1A17")]
POINT: Final[Wash] = [(0, "#1D1213"), (0.6, "#211413"), (1, "#3A221D")]
TUFT: Final[Wash] = [
    (0, "#1B1112"),
    (0.38, "#201413"),
    (0.56, "#33201A"),
    (0.78, "#4F3024"),
    (1, "#674130"),
]

# ------------------------------------------------------------------ small tools
def ss(a: float, b: float, x: float | F64) -> F64:
    """smooth step from 0 at a to 1 at b (a may be larger than b)"""
    t: F64 = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def lerp(a: float | F64, b: float | F64, t: float | F64) -> F64:
    return np.asarray(a * (1 - t) + b * t, float)

def wash(stops: Wash, t: F64) -> F64:
    """linear colour of a wash of hex colours at t"""
    c = np.array([[int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)] for _, h in stops])
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.stack([np.interp(np.asarray(t, float), [p for p, _ in stops], c[:, j]) for j in range(3)], -1)

def dense(line: Line, n: int = 600) -> F64:
    return facedraw.sample(np.asarray(line, float), n)

def along(line: F64, t: float | F64) -> F64:
    """places at the share t of a polyline with even steps"""
    at: F64 = np.clip(np.asarray(t, float), 0, 1) * (len(line) - 1)
    return np.stack([np.interp(at, np.arange(len(line)), line[:, k]) for k in (0, 1)], -1)

def curve(line: Line, t: F64) -> F64:
    return along(dense(line, 400), t)

def nearest(places: F64, p: F64) -> int:
    return int(np.argmin(np.hypot(*(places - np.asarray(p, float)).T)))

def grid(na: int, nb: int) -> tuple[F64, F64, F64, F64]:
    a, b = np.meshgrid(np.linspace(0, 1, na), np.linspace(0, 1, nb), indexing="ij")
    return a, b, a.ravel(), b.ravel()

def grid_faces(a: int, b: int) -> list[Quad]:
    return [
        (i * b + j, (i + 1) * b + j, (i + 1) * b + j + 1, i * b + j + 1) for i in range(a - 1) for j in range(b - 1)
    ]

def tube_faces(a: int, b: int) -> list[Quad]:
    return [
        (i * b + j, i * b + (j + 1) % b, (i + 1) * b + (j + 1) % b, (i + 1) * b + j)
        for i in range(a - 1)
        for j in range(b)
    ]

def outline(path: skia.Path, step: float = 0.12) -> list[F64]:
    """outline(s) of a skia path as closed polygons"""
    m = skia.PathMeasure(path, False)

    def at(way: float) -> Place:
        if (found := m.getPosTan(way)) is None:
            raise ValueError("a place beyond the end of the outline")
        return found[0].x(), found[0].y()

    out: list[F64] = []
    while True:
        ls = m.getLength()
        n = max(8, int(ls / step))
        if ls > 1:
            out.append(np.array([at(ls * k / n) for k in range(n)]))
        if not m.nextContour():
            return out

def camera(v: View) -> tuple[F64, F64, F64]:
    """directions to the right, up and into the picture"""
    y, e, r = map(math.radians, (v.yaw, v.elevation, v.roll))
    d = np.array([math.sin(y) * math.cos(e), -math.cos(y) * math.cos(e), math.sin(e)])
    ri = np.array([math.cos(y), math.sin(y), 0.0])
    u: F64 = np.cross(d, ri)
    c, s = math.cos(r), math.sin(r)
    return ri * c + u * s, u * c - ri * s, d

def ray(v: View, px: F64, x: F64) -> F64:
    """place in head space (mm; x outwards, y back, z up from the iris line) where the line of sight through a pixel
    crosses the plane x"""
    r, u, d = camera(v)
    m = -1 if v.mirrored else 1
    x = x * m
    a = r * ((px[..., 0] - v.x) / v.scale)[..., None] + u * ((v.y - px[..., 1]) / v.scale)[..., None]
    return (a + d * ((x - a[..., 0]) / d[0])[..., None]) * np.array([m, 1, 1])

def pixel(v: View, places: F64) -> F64:
    r, u, _ = camera(v)
    x = places * np.array([-1 if v.mirrored else 1, 1, 1])
    return np.stack([v.x + x @ r * v.scale, v.y - x @ u * v.scale], -1)

def to_mm(e: F64) -> tuple[F64, F64]:
    # eye space of the drawing -> mm of the drawing (U outwards from the middle of the face, V up from the iris line)
    return facedraw.EYE_X + facedraw.EYE_S * e[..., 0], facedraw.EYE_DY + facedraw.EYE_S * e[..., 1]

def leaned(u: F64) -> F64:
    """where the drawing of the eye lies on the skin when the camera stands at a right angle (facedraw.SIDE: the eye
    opens sideways, the wing shortens)"""
    c, a, b = facedraw.SIDE[:3]
    return np.where(u < c, c - (c - u) * (1 + a), c + (u - c) * (1 - b))

@final
class Skin:
    """the front of the head as a function of the drawing. uv, normals: per point of the head; rings: its points (ring,
    round, xyz); around: where they lie round the head, 0 in front; heights: of the rings"""

    def __init__(self, uv: F64, normals: F64, rings: F64, around: F64, heights: F64) -> None:
        n, m = rings.shape[:2]
        k = int((around < np.pi * 0.62).sum())
        x0, _, x1, _ = facedraw.FULL
        self.u: F64 = (uv[: n * m, 0] * (x1 - x0) + x0).reshape(n, m)[:, :k]
        self.z: F64 = (heights - facedraw.EYE_Z) * 1e3
        # x, y in mm and the normal
        self.a: F64 = np.concatenate([rings[:, :k, :2] * 1e3, normals[: n * m].reshape(n, m, 3)[:, :k]], -1)

    def __call__(self, u: F64, v: F64) -> tuple[F64, F64]:
        """place on the skin (mm) and its shading normal"""
        i = np.clip(np.searchsorted(self.z, v) - 1, 0, len(self.z) - 2)
        t = (v - self.z[i]) / (self.z[i + 1] - self.z[i])
        o = np.empty((*u.shape, 5))
        for r in np.unique(i):
            q = i == r
            a, b = (np.stack([np.interp(u[q], self.u[j], self.a[j, :, k]) for k in range(5)], -1) for j in (r, r + 1))
            o[q] = lerp(a, b, t[q, None])
        return np.stack([o[..., 0], o[..., 1], v], -1), o[..., 2:]

    def depth(self, at: F64) -> F64:
        """y of the skin where places of head space are seen from the front"""
        i = np.clip(np.searchsorted(self.z, at[:, 2]) - 1, 0, len(self.z) - 1)
        y = np.empty(len(at))
        for r in np.unique(i):
            q = i == r
            y[q] = np.interp(at[q, 0], self.a[r, :, 0], self.a[r, :, 1])
        return y

    def patch(self, px: F64, off: float) -> F64:
        """a patch that the cover camera sees at the pixels px (na,nb,2), about `off` mm in front of the far cheek.
        Its depth is a smooth function over the patch, so that its edges stay clean from every side"""
        q = px.reshape(-1, 2)
        xs = np.arange(40.0, 60.0, 0.1)
        p = ray(COVER, np.repeat(q[:, None], len(xs), 1), np.repeat(xs[None], len(q), 0))
        f = p[..., 1] - (self.depth(p.reshape(-1, 3)).reshape(p.shape[:2]) - off)
        # f > 0: behind the skin; beyond the contour the nearest approach
        x: F64 = xs[np.where((f > 0).any(1), (f > 0).argmax(1), f.argmax(1))]
        na, nb = np.shape(px)[:2]
        a, b = (v.ravel() for v in np.meshgrid(np.linspace(-1, 1, na), np.linspace(-1, 1, nb), indexing="ij"))
        ms = np.stack([a * 0 + 1, a, a * a, b * (1 - a), b * b * (1 - a)], 1)
        x = ms @ np.linalg.lstsq(ms, x, rcond=None)[0]
        # the whole patch comes nearer until no point is too close
        t = ray(COVER, q, x)
        for _ in range(59):
            if (self.depth(t) - t[:, 1]).min() >= off * 0.6:
                break
            x = x - 0.05
            t = ray(COVER, q, x)
        return t

    def clear(self, at: F64, least: float | F64) -> F64:
        """places seen by the cover camera, moved towards it until they lie `least` mm in front of the skin"""
        d = camera(COVER)[2]
        x = np.array(at, float)
        for _ in range(12):
            gap = self.depth(x) - x[:, 1]
            x += np.where(gap < least, (gap - least) / d[1], 0.0)[:, None] * d
        return x

@final
class Pose:
    """the painted lashes at one closure, in eye space"""

    def __init__(self, c: float) -> None:
        self.c: float = c
        self.margin: F64 = facedraw.morph(facedraw.MARGIN, c)
        self.top: F64 = facedraw.morph(facedraw.TOP, c)
        self.wedge: F64 = facedraw.morph(facedraw.WEDGE, c)
        b, fl = facedraw.band(self.margin, self.top, self.wedge, c)
        p = skia.Path(b)
        for f in fl:
            p = skia.Op(p, f, skia.PathOp.kUnion_PathOp) or p
        self.dark: F64 = max(outline(p), key=len)
        self.lo: F64 = dense(self.margin, 301)
        self.up: F64 = dense(self.top[:10], 301)
        self.under: F64 = dense([self.top[-1], *self.wedge[[4, 3, 2, 1]]], 600)
        # dark: outline of everything painted dark; lo, up: edges of the band; under: from the tip of the wing along
        # its lower edge to the tip of the corner, turn: where the corner begins
        self.turn: int = nearest(self.under, self.wedge[3])
        self.t0: F64 = dense(facedraw.TOP[0], 120)
        self.tk: F64 = dense(self.top, 120)
        self.tg: F64 = np.degrees(np.unwrap(np.arctan2(*np.gradient(self.tk, axis=0).T[::-1])))
        self.r: float = float((self.top[5][1] - self.margin[5][1]) / (facedraw.TOP[0][5][1] - facedraw.MARGIN[0][5][1]))

    def at(self, u: F64, v: F64) -> F64:
        """place in the band: u along (0 inner tip, 1 outer corner), v across (0 lid edge, 1 upper edge)"""
        w = v[..., None]
        return along(self.lo, u) * (1 - w) + along(self.up, u) * w

    def wing(self, u: float, a: F64) -> list[F64]:
        """lower and upper edge of the outer band from u on and of the painted wing, a 0 .. 1 tip"""
        lo = self.under[: self.turn + 1][::-1]
        lo = np.concatenate([lerp(self.margin[9], lo[0], np.linspace(0, 1, 40)[:-1, None]), lo])
        n = int(u * 300)
        out: list[F64] = []
        for c in (np.concatenate([self.lo[n:-1], lo]), np.concatenate([self.up[n:-1], dense(self.top[9:], 200)])):
            x = np.asarray(np.maximum.accumulate(c[:, 0]) + np.arange(len(c)) * 1e-6, float)
            q = lerp(x[0], x[-1], a)
            out.append(np.stack([q, np.interp(q, x, c[:, 1])], -1))
        return out

    def corner(self, a: F64) -> tuple[F64, F64]:
        # edge towards the white, edge towards the cheek; a 0 at the lid .. 1 lower tip
        return along(dense([self.wedge[1], self.wedge[0], self.margin[9]], 300)[::-1], a), along(
            line=self.under[self.turn :], t=a
        )

    def inside(self, places: F64, margin: float) -> F64:
        """places moved into the painted dark, at least `margin` mm from its edge"""
        q = np.array(places, float)
        b = self.dark
        a_all: F64 = np.roll(b, -1, 0)
        d = a_all - b
        mid = (a_all + b) / 2
        nr = np.stack([-d[:, 1], d[:, 0]], 1) / (np.hypot(*d.T)[:, None] + 1e-9)
        if (d[:, 0] * (a_all[:, 1] + b[:, 1])).sum() > 0:
            nr = -nr  # the outline runs clockwise: turn the normals inwards
        x, y = q[:, 0, None], q[:, 1, None]
        cross = ((b[None, :, 1] > y) != (a_all[None, :, 1] > y)) & (
            x
            < (a_all[None, :, 0] - b[None, :, 0]) * (y - b[None, :, 1]) / (a_all[None, :, 1] - b[None, :, 1] + 1e-12)
            + b[None, :, 0]
        )
        ds = np.hypot(x - mid[None, :, 0], y - mid[None, :, 1])
        k = ds.argmin(1)
        mv = (cross.sum(1) % 2 == 0) | (ds[np.arange(len(q)), k] < margin)
        q[mv] = mid[k[mv]] + nr[k[mv]] * margin
        return q

    def single(self, k: int, n: int) -> tuple[F64, F64, F64] | None:
        """painted single lash number k of facedraw.LASH, drawn as facedraw.band draws it: (middle line, normals, width),
        None while it is hidden in the band"""
        hair = facedraw.LASH[k]
        i = int(np.argmin(np.abs(self.t0[:, 0] - hair.x)))
        a1, ls = facedraw.morph(hair.keys, self.c)
        if ls <= 1.0:
            return None
        t = math.radians(self.tg[i])
        a = self.tk[i] + np.array([math.sin(t), -math.cos(t)]) * hair.depth * self.r
        a0 = self.tg[i] + (0 if hair.flow > 0 else 180)
        a1 = a0 + (a1 - a0 + 180) % 360 - 180
        a0 = facedraw.flow(a0, a1, self.c)
        w = hair.width * min(1.0, ls / 4.5)
        u: F64 = np.linspace(0, 1, n)
        an: F64 = np.radians(a0 + (a1 - a0) * u**1.15)
        p = a + np.concatenate(
            [np.zeros((1, 2)), np.cumsum(np.stack([np.cos(an[:-1]), np.sin(an[:-1])], 1) * ls / (n - 1), 0)]
        )
        return (
            p,
            np.stack([-np.sin(an), np.cos(an)], 1),
            w * (1 - u) ** 0.80 * (0.55 + 0.45 * np.cos(np.pi * u * 0.5)) * np.clip(u / 0.34, 0, 1) ** 0.7,
        )

# ------------------------------------------------------------------ the mesh of one eye
@final
@dataclass(frozen=True, slots=True)
class Part:
    """One piece of the lashes of her left eye, all in mm; K: one per closure, n: its points.

    e: places in eye space (K,n,2): what a point covers from the front; off: mm in front of the skin (K,n)
    tex: place of the picture it shows, when that is not the place it covers; dim: place it shows when the camera is far
    round on the other side: without the painted sheen
    far: where the point lies at the far eye (K,n,3); prof, profc: where it lies in profile (at the closure of the
    picture; shut). nan: it stays
    lift: mm away from the skin half way to the far shape (the skin is round, the way is straight); rise: mm to the
    front when the camera stands low or far round
    turn: how far the point moves from there (K,n,3) when the camera goes on round the head, instead of following the
    lean of the drawing (facedraw.SIDE)
    ink: colour from the side; share: how much of it as soon as the camera leaves the front, at the far eye, in
    profile"""

    e: F64
    tex: F64
    dim: F64
    off: F64
    ink: F64
    share: F64
    rise: F64
    lift: F64
    turn: F64
    far: F64
    prof: F64
    profc: F64

@final
@dataclass(frozen=True, slots=True)
class Form:
    """The mesh of one eye, her left one, in mm. shapes, uv, far, turn: per closure; far, prof, profc, lean, lift, flat,
    turn are moves from the shape at the closure they were made for"""

    shapes: list[F64]
    uv: list[F64]
    faces: list[Quad]
    normals: F64
    ink: F64
    share: F64
    dim: F64
    rise: F64
    far: list[F64]
    prof: F64
    profc: F64
    lean: F64
    lift: F64
    flat: F64
    turn: list[F64]

# a value for every point and every closure, for every point, or one for all
type Spread = float | F64 | Sequence[F64]
type Share = tuple[float | F64, float | F64, float | F64]

def _spread(x: Spread, shape: tuple[int, ...]) -> F64:
    return np.broadcast_to(np.asarray(x, float), shape)

@final
class Eye:
    """the lashes of one eye; its parts are added one after the other"""

    def __init__(self, skin: Skin) -> None:
        self.skin: Skin = skin
        self.poses: list[Pose] = [Pose(c) for c in KEYS]
        self.parts: list[Part] = []
        self.faces: list[Quad] = []
        self.n: int = 0
        self.names: set[str] = set()
        # the ridge over the band: height across it, from the edge of the lid to the upper edge
        self.tent: tuple[F64, F64] = (
            np.array([0.012, 0.05, 0.15, 0.32, 0.52, 0.70, 0.86, 0.95, 0.99]),
            np.array([-1, 0.42, 0.76, 0.97, 1.0, 0.90, 0.62, 0.34, -1]),
        )
        us, ends = self.band()
        self.wing(us, ends)
        self.corner()
        self.singles()
        self.spikes()
        self.brush()

    def place(self, e: F64, off: F64) -> F64:
        x, _ = self.skin(*to_mm(e))
        x[..., 1] -= off
        return x

    def at_lid(self, shapes: Sequence[F64], c: float) -> F64:
        """shape at a closure between two keys"""
        i = max(j for j in range(len(KEYS) - 1) if KEYS[j] <= c)
        return lerp(shapes[i], shapes[i + 1], (c - KEYS[i]) / (KEYS[i + 1] - KEYS[i]))

    def between(self, c: float, wide: F64, calm: F64, shut: F64) -> F64:
        """what lies between three drawings of the far eye at closure c; from calm to shut it goes with the way the
        lid has come down"""

        def y(c: float) -> float:
            return float(facedraw.morph(facedraw.TOP, c)[8][1])

        return lerp(wide, calm, ss(LID_COVER, 0, c)) if c <= 0 else lerp(calm, shut, (y(0) - y(c)) / (y(0) - y(1)))

    def leaning(self, e: F64, off: F64) -> F64:
        """the drawing as it leans in profile"""
        u, v = to_mm(e)
        x, _ = self.skin(leaned(u), v)
        x[..., 1] -= off
        return x

    def ridge(self, u: float | F64, c: float) -> F64:
        return (2.3 - 0.7 * ss(0.5, 1, c)) * ss(0.13, 0.62, u)

    def add(
        self,
        name: str,
        e: Sequence[F64],
        off: Spread,
        faces: list[Quad],
        ink: F64,
        share: Share = (0.0, 0.0, 0.0),
        tex: Sequence[F64] | None = None,
        dim: Sequence[F64] | None = None,
        lift: float | F64 = 0.0,
        rise: float | F64 = 0.0,
        turn: Spread = math.nan,
        body: F64 | None = None,
        far: Spread = math.nan,
        prof: F64 | None = None,
        profc: F64 | None = None,
    ) -> None:
        """body: thickness in mm: a second sheet behind the first closes the part to a slim body (at the far eye it
        lies behind it as the cover camera sees it)"""
        places: F64 = np.asarray(e, float)
        shown: F64 = places if tex is None else np.asarray(tex, float)
        n = places.shape[1]
        nan: F64 = np.full((n, 3), np.nan)
        self.names.add(name)
        self.faces += [(a + self.n, b + self.n, c + self.n, d + self.n) for a, b, c, d in faces]
        self.n += n
        self.parts.append(
            Part(
                e=places,
                tex=shown,
                dim=shown if dim is None else np.asarray(dim, float),
                off=_spread(off, (len(KEYS), n)),
                ink=_spread(ink, (n, 3)),
                share=np.stack([_spread(x, (n,)) for x in share], 1),
                rise=_spread(rise, (n,)),
                lift=_spread(lift, (n,)),
                turn=_spread(turn, (len(KEYS), n, 3)),
                far=_spread(far, (len(KEYS), n, 3)),
                prof=nan if prof is None else prof,
                profc=nan if profc is None else profc,
            )
        )
        if body is not None:
            back = camera(COVER)[2] * body[:, None]
            self.add(
                name=name + "_back",
                e=e,
                off=np.asarray(off, float) - body,
                faces=[(d, c, b, a) for a, b, c, d in faces],
                ink=ink,
                share=share,
                tex=tex,
                lift=lift,
                rise=rise,
                turn=turn,
                far=np.asarray(far, float) - back,
            )

    def band(self) -> tuple[F64, list[F64]]:
        """a low ridge over the painted band from the inner third to the outer corner; its edges dive under the skin.
        Returns where it stands along the band, and its shapes at the far eye (along, across, xyz)"""
        nu = 48
        us: F64 = np.linspace(0.13, 1, nu)
        vv, high = self.tent
        nv = len(vv)
        u, v = (q.ravel() for q in np.meshgrid(us, vv, indexing="ij"))
        t: F64 = np.tile(high, nu)
        e = [p.at(u, v) for p in self.poses]
        ds: list[F64] = [np.where(t < 0, -0.35, 0.30 + np.maximum(t, 0) * self.ridge(u, p.c)) for p in self.poses]
        x = self.at_lid([self.place(a, b) for a, b in zip(e[:2], ds[:2])], LID_COVER)
        px = pixel(COVER, x).reshape(nu, nv, 2)
        low = px[:, 0]
        u0 = 0.44
        way = curve(
            line=[along(low, (u0 - us[0]) / (1 - us[0])), along(low, (u0 + 0.09 - us[0]) / (1 - us[0])), *LID_EDGE],
            t=(us - u0) / (1 - u0),
        )
        # far eye: the lid edge comes down in the outer half
        mv: F64 = np.repeat((way - low) * ss(u0, u0 + 0.14, us)[:, None], nv, 0) * (1 - np.clip(v / 0.8, 0, 1))[:, None]
        r, up, _ = camera(COVER)
        k = COVER.scale
        moved: F64 = np.minimum(np.hypot(*mv.T) / 6, 1)

        def part(c: float) -> float:
            return float(np.interp(c, [LID_COVER, 0, 0.5, 1], [1, 0.5, 0.25, 0]))

        far = [
            self.skin.clear(
                at=self.place(q, d) + (r * (mv[:, :1] / k) - up * (mv[:, 1:] / k)) * part(p.c),
                least=np.where(moved * part(p.c) > 0.02, 0.35, -9.0),
            )
            for q, d, p in zip(e, ds, self.poses)
        ]
        sheen: F64 = 0.95 * np.clip(t * 1.3, 0, 1) * ss(0.26, 0.34, u) * ss(0.84, 0.75, u)
        self.add(
            name="band",
            e=e,
            off=ds,
            faces=grid_faces(nu, nv),
            ink=wash(BAND, np.clip(0.2 + 0.55 * u, 0.34, 1)),
            share=(0.0, 0.0, sheen),
            dim=[p.at(u, 0.10 + 0.20 * v) for p in self.poses],
            far=far,
            lift=0.45 * moved,
        )
        return us, [y.reshape(nu, nv, 3) for y in far]

    def wing(self, us: F64, ends: list[F64]) -> None:
        """a sheet over the outer part of the band and the wing. At the far eye it begins on the band and runs out
        with it into one point, 9 mm outside the corner"""
        na, nb, u0 = 34, 8, 0.76
        a_all, bs, a, b = grid(na, nb)
        e: list[F64] = []
        ds: list[F64] = []
        far: list[F64] = []
        turn: list[F64] = []
        tent: F64 = np.interp(b, *self.tent)
        j = int(np.argmin(np.abs(us - u0)))
        t: F64 = np.linspace(0, 1, 14)
        w = float(ss(*facedraw.SIDE[3:], math.sin(ROUND)))
        r = np.array([math.cos(ROUND), -math.sin(ROUND), 0])
        up = np.array([0, 0, 1.0])

        def edge(line: F64, start: F64) -> F64:
            return curve([start, *[x for x in line if x[0] > start[0] + 3]], a)

        for p, y in zip(self.poses, ends):
            c = p.c
            lo, hi = p.wing(us[j], a_all[:, 0])
            g = lerp(lo[:, None], hi[:, None], bs[..., None])
            m = g.mean(1, keepdims=True)
            e.append((m + (g - m) * lerp(1.0, 0.97, ss(0.3, 0.5, a_all))[..., None]).reshape(-1, 2))
            at: F64 = np.clip((e[-1][:, 0] - p.lo[0, 0]) / (p.lo[-1, 0] - p.lo[0, 0]), 0, 1.4)
            on: F64 = np.where(tent < 0, -0.35, 0.30 + np.maximum(tent, 0) * self.ridge(np.minimum(at, 1), c)) + 0.12
            ds.append(lerp(on, 0.10 + 0.50 * np.sin(np.pi * b) ** 0.6, ss(0.98, 1.15, at)))
            q = pixel(COVER, y[j])
            lo, hi = (
                self.between(c, *(curve(cs, t) for cs in ws))
                for ws in ((WING_LO, WING_CALM_LO, WING_SHUT_LO), (WING_UP, WING_CALM_UP, WING_SHUT_UP))
            )
            xs = self.skin.clear(
                at=ray(
                    v=COVER,
                    px=lerp(edge(lo, q[1]), edge(hi, q[-2]), b[:, None]),
                    x=lerp(y[j, :, 0].mean() - 1.5, 61.5, a**1.2),
                ),
                least=lerp(self.ridge(u0, c) + 0.7, 0.35, ss(0.10, 0.45, a)),
            )
            far.append(xs)
            x = xs @ r
            z: F64 = xs[:, 2].reshape(na, nb).mean(1).repeat(nb)
            k = abs(self.skin.z - z[0]) < 4
            end = (self.skin.a[k][..., :2] @ r[:2]).max()
            # seen from the angle ROUND: a slender spur, its point 7 mm outside the contour
            turn.append(
                (
                    (lerp(x.reshape(na, nb)[0].mean() - 1.6, end + 7.0, a**0.9) - x)[:, None] * r
                    + (z + (2 * b - 1) * 2.0 * (1 - a) ** 0.8 - xs[:, 2])[:, None] * up
                )
                / w
            )
        # a few lighter hairs along the flow, as in the painted band
        strands = 1 + np.interp(b * 7, np.arange(8), [0, 0.45, -0.1, 0.6, -0.12, 0.35, 0.1, 0]) * ss(1, 0.5, a)
        self.add(
            name="wing",
            e=e,
            off=ds,
            faces=grid_faces(na, nb),
            ink=wash(WING, a) * strands[:, None],
            share=(0.0, ss(0.02, 0.38, a), 0.0),
            far=far,
            turn=turn,
            body=0.9 * np.sin(np.pi * b) ** 0.7 * ss(1.0, 0.7, a),
        )

    def corner(self) -> None:
        """the brown outer corner; at the far eye it closes the white before the contour of the face cuts it"""
        na, nb = 14, 5
        a_all, bs, a, b = grid(na, nb)
        e: list[F64] = []
        for p in self.poses:
            i, o = p.corner(a_all[:, 0])
            g = lerp(i[:, None], o[:, None], bs[..., None])
            m = g.mean(1, keepdims=True)
            e.append((m + (g - m) * 0.94).reshape(-1, 2))
        d: F64 = 0.08 + 0.30 * np.sin(np.pi * b) * np.clip((1 - a) * 4, 0, 1)
        wide, calm = (
            self.skin.patch(lerp(curve(i, a_all[:, 0])[:, None], curve(o, a_all[:, 0])[:, None], bs[..., None]), 0.7)
            for i, o in ((CORNER_IN, CORNER_OUT), (CORNER_CALM_IN, CORNER_CALM_OUT))
        )
        self.add(
            name="corner",
            e=e,
            off=d,
            faces=grid_faces(na, nb),
            ink=wash(CORNER, a),
            share=(0.0, 1.0, 0.0),
            far=self.back(e, [d] * len(KEYS), wide, calm, 0.7),
            turn=np.array([-math.cos(ROUND), math.sin(ROUND), 0]) * 3.0,
            lift=0.5,
            body=0.6 * np.sin(np.pi * b) ** 0.7 * ss(1.0, 0.7, a),
        )

    def back(self, e: Sequence[F64], off: Sequence[F64], wide: F64, calm: F64, c1: float) -> list[F64]:
        """far shapes for a wide and a calm eye; the more the lid shuts (up to closure c1) the more the part goes back
        to its own place"""
        vs = [self.place(q, d) for q, d in zip(e, off)]
        return [
            lerp(wide, calm, ss(LID_COVER, 0, c)) if c <= 0 else v + (calm - vs[C0]) * (1 - ss(0, c1, c))
            for c, v in zip(KEYS, vs)
        ]

    def singles(self) -> None:
        """thin leaves on the painted single lashes of the outer half, or hidden in the ridge while the eye is open
        and the drawing shows none"""
        n = 11
        t: F64 = np.linspace(0, 1, n)
        ts: F64 = np.repeat(t, 3)
        w3 = np.array([-0.5, 0, 0.5])
        ws: F64 = np.tile(w3, n)
        shut = ss(0.3, 1, np.array(KEYS))

        def leaf(line: F64, normals: F64, w: F64) -> F64:
            return (line[:, None] + normals[:, None] * w3[None, :, None] * w[:, None, None]).reshape(-1, 2)

        def hidden(p: Pose, u0: float, u1: float, v0: float, v1: float, w: float) -> tuple[F64, F64, F64]:
            ls = p.at(lerp(u0, u1, t**1.1), lerp(v0, v1, t**1.4))
            return ls, facedraw.normals(ls), w * (1 - t) ** 0.8 * np.clip(t / 0.2, 0, 1) ** 0.5

        def there(line: Line, w: float, x0: float, x1: float, foot: float = 0.7) -> F64:
            ls = curve(line, t)
            return self.skin.clear(
                at=ray(
                    v=COVER,
                    px=leaf(ls, -facedraw.normals(ls), w * (1 - t) ** 0.85 * lerp(foot, 1.0, np.clip(t / 0.3, 0, 1))),
                    x=np.repeat(lerp(x0, x1, t), 3),
                ),
                least=0.6,
            )

        def leaves(lines: list[tuple[F64, F64, F64]], d0: F64, d1: F64) -> tuple[list[F64], list[F64]]:
            """places of a lash per closure and how far they stand off the skin; d0 at its foot, d1 at its tip"""
            e = [leaf(item, ns, w * 0.94) for item, ns, w in lines]
            return e, [lerp(p, q, ts**0.9) + (0.16 - 0.68 * np.abs(ws)) * (1 - ts) for p, q in zip(d0, d1)]

        for q, painted in enumerate(facedraw.LASH):
            if painted.flow < 0 and painted.x < -5:
                continue  # the rusty hairs at the inner end stay a drawing
            hs = [p.single(q, n) for p in self.poses]
            u = float(np.clip((painted.x + 17.9) / 38.5, 0.1, 0.95))
            shown = hs[C0] is not None
            if painted.x > 18:  # the second point of the wing
                e, ds = leaves(
                    lines=[h or hidden(p, 0.90, 0.99, 0.6, 0.9, 1.2) for p, h in zip(self.poses, hs)],
                    d0=shut * 0 + 0.55,
                    d1=shut * 0 + 0.75,
                )
                self.add(
                    name="prong" if "prong" not in self.names else f"prong{q}",
                    e=e,
                    off=ds,
                    faces=grid_faces(n, 3),
                    ink=wash(SECOND, ts),
                    share=(0.0, 1.0, 0.0),
                    far=[
                        there(
                            line=self.between(c, *(curve(cs, t) for cs in (PRONG, PRONG_CALM, PRONG_SHUT))),
                            w=8.0,
                            x0=54.0,
                            x1=59.5,
                            foot=0.1,
                        )
                        for c in KEYS
                    ],
                    turn=0.0,
                    body=(1 - 2 * np.abs(ws)) * 0.7 * (1 - ts) ** 0.5,
                )
                continue
            first = painted.flow > 0 and shown and "lash" not in self.names
            e, ds = leaves(
                lines=[h or hidden(p, u, min(u + 0.07, 0.97), 0.30, 0.84, 1.4) for p, h in zip(self.poses, hs)],
                d0=lerp(0.5 if shown else 0.1, 0.5, shut),
                d1=lerp(0.5 if shown else 0.1, 0.6, shut),
            )
            self.add(
                name="lash" if first else f"hair{q}",
                e=e,
                off=ds,
                faces=grid_faces(n, 3),
                ink=wash(SINGLE, ts),
                far=self.back(e, ds, there(LASH_2, 9.5, 47.0, 50.0), there(LASH_2_CALM, 9.5, 47.0, 50.0), 0.45)
                if first
                else math.nan,
                share=(1.0, 0.0, 0.0),
                rise=3.0 * ts**1.1,
            )

    def spikes(self) -> None:
        """tapering lashes that lie in the ridge and rise when the camera stands below her eyes or far round on the
        other side"""
        n, r = 10, 6
        t: F64 = np.linspace(0, 1, n)
        th: F64 = 2 * np.pi * np.arange(r) / r + np.pi / r
        ct: F64 = np.tile(np.cos(th), n)
        st: F64 = np.tile(np.sin(th), n)
        ts: F64 = np.repeat(t, r)

        def each(x: F64) -> F64:
            return np.repeat(x, r, 0)

        for i, (u0, u1, length) in enumerate(SPIKES):
            e: list[F64] = []
            tex: list[F64] = []
            u = lerp(u0, u1, t**2.0)
            for p in self.poses:
                v1 = float(np.interp(p.c, [-1, 0, 0.5, 1], [0.92, 0.92, 0.55, 0.22]))
                v: F64 = 0.45 + (v1 - 0.45) * t**1.7 - 0.10 * np.sin(np.pi * t) * (1 - t)
                c = p.at(u, v)
                g = p.at(u + 0.01, v) - p.at(u - 0.01, v)
                g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
                h = p.at(u, t * 0 + 1.0) - p.at(u, t * 0)
                e.append(
                    each(c)
                    + each(g) * (each(0.85 * (1 - t) ** 1.05) * ct)[:, None]
                    + each(h) * (each(0.30 * (1 - t) ** 1.2) * st)[:, None]
                )
                # the picture of the dark lower part of the band, without its sheen
                tex.append(
                    lerp(
                        a=e[-1],
                        b=p.at(each(u) + 0.02 * ct, 0.16 + 0.10 * st * (1 - ts) + 0.12 * ts),
                        t=ss(0.25, 0.6, ts)[:, None],
                    )
                )
            self.add(
                name=f"spike{i}",
                e=e,
                off=-0.3 + 0.4 * ts**0.9,
                faces=tube_faces(n, r),
                ink=wash(POINT, ts),
                tex=tex,
                rise=(length - 0.1) * ts**1.1,
            )

    def brush(self) -> None:
        """the front of the band, in profile it frays into single hairs before the eye: they close to one dark body as
        far as half their length and taper to nothing"""
        na, nb = 26, 4
        _, _, a, b = grid(na, nb)
        i = max(j for j, c in enumerate(KEYS) if c <= LID_PROF)
        soft = ss(0, 0.32, a)[:, None]

        def edge(line: list[Place], start: F64, way: int) -> F64:
            return curve([start, *[x for x in line if way * (x[0] - start[0]) > 1]], a)

        for (name, hair), shade in zip(BRUSH.items(), (0.9, 1.15, 0.8, 1.0, 1.25)):
            v0, v1 = hair.root
            v: F64 = (v0 + v1) / 2 + (b - 0.5) * (v1 - v0) * (1 - a**1.6)
            e = [p.at(lerp(0.62, hair.tip, a), v) for p in self.poses]
            tent: F64 = np.interp(v, *self.tent)
            lie = [
                self.leaning(
                    e=e[k], off=0.25 + (0.25 + np.maximum(tent, 0) * self.ridge(0.62, KEYS[k])) * ss(0.6, 0.1, a)
                )
                for k in (i, i + 1, len(KEYS) - 1)
            ]
            own = lerp(lie[0], lie[1], (LID_PROF - KEYS[i]) / (KEYS[i + 1] - KEYS[i]))
            q = pixel(PROF, own).reshape(na, nb, 2)
            shut = lie[2]
            z = shut.reshape(na, nb, 3)  # every edge starts on the band itself and runs over into the trace
            to = ray(
                v=PROF,
                px=lerp(edge(hair.low, q[0, 0], 1), edge(hair.high, q[0, -1], 1), b[:, None]),
                x=lerp(own[:nb, 0].mean(), hair.far, a),
            )
            yz = lerp(edge(hair.shut_low, z[0, 0, 1:], -1), edge(hair.shut_high, z[0, -1, 1:], -1), b[:, None])
            self.add(
                name=name,
                e=e,
                off=0.25,
                faces=[(f3, f2, f1, f0) for f0, f1, f2, f3 in grid_faces(na, nb)],
                ink=wash(TUFT, a) * (shade * (1 + 0.55 * np.sin(np.pi * b) * ss(0.3, 0.6, a)))[:, None],
                share=(0.0, 0.0, lerp(0.95 * np.clip(1.3 * tent, 0, 1), 1.0, ss(0, 0.3, a))),
                prof=lerp(own, to, soft),
                profc=lerp(
                    a=shut, b=np.concatenate([lerp(shut[:nb, 0].mean(), hair.far - 7, a)[:, None], yz], 1), t=soft
                ),
            )

    def form(self) -> Form:
        ps = self.parts

        def points(kept: Sequence[F64]) -> F64:
            return np.concatenate(kept)

        def closures(kept: Sequence[F64]) -> F64:
            return np.concatenate(kept, 1)

        x0, y0, x1, y1 = facedraw.FULL
        covered, off = closures([p.e for p in ps]), closures([p.off for p in ps])
        e = [p.inside(q, 0.06) for p, q in zip(self.poses, covered)]
        vs = [self.place(q, d) for q, d in zip(e, off)]

        def at(p: Pose, q: F64) -> F64:
            u, v = to_mm(p.inside(q, 0.22))
            return np.stack([(u - x0) / (x1 - x0), (v - y0) / (y1 - y0)], 1)

        uv = [at(p, q) for p, q in zip(self.poses, closures([p.tex for p in ps]))]
        lean = self.leaning(e[C0], off[C0]) - vs[C0]

        def still(x: F64) -> F64:
            return np.where(np.isnan(x), 0, x)

        n = self.skin(*to_mm(covered[C0]))[1]
        return Form(
            shapes=vs,
            uv=uv,
            faces=self.faces,
            normals=n,
            ink=points([p.ink for p in ps]),
            share=points([p.share for p in ps]),
            dim=at(self.poses[C0], closures([p.dim for p in ps])[C0]) - uv[C0],
            rise=points([p.rise for p in ps]),
            far=[still(x - v) for x, v in zip(closures([p.far for p in ps]), vs)],
            prof=still(points([p.prof for p in ps]) - self.at_lid(vs, LID_PROF) - lean),
            profc=still(points([p.profc for p in ps]) - vs[-1] - lean),
            lean=lean,
            lift=points([p.lift for p in ps])[:, None] * n,
            flat=np.maximum(off[C0] - 0.3, 0)[:, None] * np.array([0, 0.9, 0]),
            turn=[still(x - lean) for x in closures([p.turn for p in ps])],
        )

# ------------------------------------------------------------------ Blender side: nodes
def node_group() -> bpy.types.GeometryNodeTree:
    """geometry nodes of the modifier `Lash`: works in the rest pose, after the shape keys and before the armature"""
    from char.lib.toon import Builder

    import bpy

    if isinstance(old := bl.find(bpy.data.node_groups, "OpusLash"), bpy.types.GeometryNodeTree):
        return old
    g = bl.geometry_group("OpusLash")
    for n, t in (("Geometry", "Geometry"), ("Lid", "Float"), ("Side", "Float"), ("Rig", "Object")):
        _ = plug(g, n, "NodeSocket" + t)
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    q = Builder(g)
    ls, m, v, step = q.link, q.math, q.vector_math, q.ramp
    gi, go = q.n("NodeGroupInput"), q.n("NodeGroupOutput")
    lid, side = gi.outputs["Lid"], gi.outputs["Side"]

    def attr(name: str) -> Socket:
        n = q.n("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
        bl.put(n.inputs["Name"], name)
        return n.outputs[0]

    def store(geo: Socket, name: str, val: Socket, kind: str, where: str) -> Socket:
        n = q.n("GeometryNodeStoreNamedAttribute", data_type=kind, domain=where)
        ls(geo, n.inputs["Geometry"])
        bl.put(n.inputs["Name"], name)
        ls(val, next(i for i in n.inputs if i.name == "Value"))
        return n.outputs[0]

    def join(a: Socket, b: Socket) -> Socket:
        n = q.n("FunctionNodeMatrixMultiply")
        ls(a, n.inputs[0])
        ls(b, n.inputs[1])
        return n.outputs[0]

    at = [step(lid, KEYS[i], KEYS[i + 1], kind="LINEAR") for i in range(len(KEYS) - 1)]

    def now(name: str) -> Socket:
        """an attribute that has one value per key at the present closure, linear in between like the shape"""
        x = attr(name + "0")
        for i, t in enumerate(at):
            x = q.between(t, x, attr(f"{name}{i + 1}"))
        return x

    # d: direction from the eye to the camera, in the rest pose of the head: (pose of the head bone * inverse rest) ^
    # -1 * camera
    b = q.n("GeometryNodeBoneInfo")
    ls(gi.outputs["Rig"], b.inputs[0])
    bl.put(b.inputs["Bone Name"], "head")

    def inverse(x: Socket) -> Socket:
        n = q.n("FunctionNodeInvertMatrix")
        ls(x, n.inputs[0])
        return n.outputs[0]

    rest = join(b.outputs["Rest Pose"], inverse(b.outputs["Pose"]))
    ac = q.n("GeometryNodeInputActiveCamera")
    oi = q.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    ls(ac.outputs[0], oi.inputs["Object"])
    ci = q.n("GeometryNodeCameraInfo")
    ls(ac.outputs[0], ci.inputs[0])
    cam = join(rest, oi.outputs["Transform"])  # rest: posed head -> rest pose
    tp = q.n("FunctionNodeTransformPoint")
    ls(cam, tp.inputs[1])
    td = q.n("FunctionNodeTransformDirection")
    bl.put(td.inputs[0], (0, 0, 1))
    ls(cam, td.inputs[1])
    eye = q.n("ShaderNodeCombineXYZ")
    ls(m("MULTIPLY", side, 0.050), eye.inputs[0])
    bl.put(eye.inputs[1], -0.040)
    bl.put(eye.inputs[2], facedraw.EYE_Z)
    sw = q.n("GeometryNodeSwitch", input_type="VECTOR")
    ls(ci.outputs["Is Orthographic"], sw.inputs[0])
    ls(v("SUBTRACT", tp.outputs[0], eye.outputs[0]), sw.inputs[1])
    ls(td.outputs[0], sw.inputs[2])
    view = v("NORMALIZE", sw.outputs[0])
    d = q.sep(view)
    x = m("MULTIPLY", d[0], side)  # > 0: this eye is the near one, < 0: the far one

    # how much of every shape. Beyond 65 degrees the bridge of the nose hides the far eye: nothing may peep out behind
    # it
    def behind(x: Socket) -> Socket:
        return m("SUBTRACT", 1.0, step(x, -0.905, -0.945))

    far = m("MULTIPLY", step(x, *FAR), behind(x))
    lean = step(m("ABSOLUTE", x), *facedraw.SIDE[3:])
    prof = m("MULTIPLY", lean, m("GREATER_THAN", x, 0.0))
    half = m("MULTIPLY", m("MULTIPLY", far, m("SUBTRACT", 1.0, far)), 4.0)
    rise = m(
        "MULTIPLY",
        m("MAXIMUM", step(d[2], -0.08, -0.38), m("MULTIPLY", step(x, -0.60, -0.88), behind(x))),
        m("SUBTRACT", 1.0, step(lid, 0.35, 0.8)),
    )
    turn = m("SQRT", m("MAXIMUM", 0.0, m("SUBTRACT", 1.0, m("MULTIPLY", d[1], d[1]))))
    # texture coordinates
    geo = store(
        geo=gi.outputs["Geometry"],
        name="UV",
        val=v("ADD", now("uv"), v("SCALE", attr("dim"), k=m("MULTIPLY", lean, far))),
        kind="FLOAT2",
        where="CORNER",
    )
    dk = q.sep(attr("dk"))
    up = q.n("ShaderNodeCombineXYZ")
    ls(m("MULTIPLY", m("MULTIPLY", q.sep(attr("rise"))[0], rise), -0.001), up.inputs[1])
    move = up.outputs[0]
    for vec, k in (
        (now("far"), far),
        (attr("lift"), half),
        (q.between(step(lid, LID_PROF, 1.0), attr("prof"), attr("profc")), prof),
        (attr("lean"), lean),
        (attr("flat"), m("SUBTRACT", 1.0, step(turn, *UP))),
        (now("round"), m("MULTIPLY", lean, far)),
    ):
        move = v("ADD", move, v("SCALE", vec, k=k))
    s = q.n("GeometryNodeSetPosition")
    ls(geo, s.inputs["Geometry"])
    ls(move, s.inputs["Offset"])
    geo = s.outputs[0]
    # share of the own colour instead of the picture: once the camera leaves the front; with the far shape; and at the
    # near eye before the brush comes out
    fn = q.n("GeometryNodeSetMeshNormal", mode="FREE", domain="POINT")
    tn = q.n("FunctionNodeTransformDirection")
    ls(view, tn.inputs[0])
    ls(inverse(rest), tn.inputs[1])
    ls(geo, fn.inputs[0])
    ls(tn.outputs[0], next(i for i in fn.inputs if i.type == "VECTOR"))
    # the geometry looks at the camera (the armature does not turn free normals): the ray by which hair lets the
    # drawing shine through never grazes it. The light uses the attribute `ln`
    geo = store(
        geo=fn.outputs[0],
        name="side",
        val=m(
            "MAXIMUM",
            m("MULTIPLY", dk[0], step(turn, *TURN)),
            m(
                "MAXIMUM",
                m("MULTIPLY", dk[1], far),
                m("MULTIPLY", dk[2], step(x, facedraw.SIDE[3] - 0.10, facedraw.SIDE[3] + 0.10)),
            ),
        ),
        kind="FLOAT",
        where="POINT",
    )
    ls(geo, go.inputs[0])
    return g

def material() -> bpy.types.Material:
    """the material of the face once more (sequences and insets included): same picture, same light and shadow.
    Without the lean of the drawing, without rim light, glow and coral border, and never lighter than ink"""
    from char.lib import toon

    import bpy

    old = bl.find(bpy.data.materials, "lash")
    m = bl.exact(bpy.data.materials["face"].copy(), bpy.types.Material)
    nt = tree(m)
    q = toon.Builder(nt)
    ls, ms, v = q.link, q.math, q.vector_math
    t = nt.nodes["TOON"]
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")

    def attr(name: str) -> bpy.types.NodeOutputs:
        return q.n("ShaderNodeAttribute", attribute_name=name).outputs

    lean = nt.nodes["FACE_UV"].inputs[1]
    for s in (lean, t.inputs["RimScale"], t.inputs["Term"], t.inputs["SSS"]):
        for item in list(s.links or ()):
            nt.links.remove(item)
    bl.put(lean, (0, 0, 0))
    for k in ("RimScale", "Term", "SSS"):
        bl.put(t.inputs[k], 0.0)
    ls(t.outputs[0], out.inputs["Surface"])
    pic = nt.nodes["FACE_RGB"].outputs[2]
    bw = q.n("ShaderNodeRGBToBW")
    ls(pic, bw.inputs[0])
    bare = ms(
        "MAXIMUM",
        q.ramp(bw.outputs[0], 0.22, 0.34),
        ms("SUBTRACT", 1.0, q.ramp(nt.nodes["FACE_A"].outputs[0], 0.86, 0.97)),
    )
    own = ms("MAXIMUM", bare, attr("side")["Fac"])
    # bare: the picture shows no lash there (the lids move between two keys, the edge of the painting is soft)
    col = q.mix(own, pic, attr("ink")["Color"])
    dim = bl.node_of(bl.fed(t.inputs["Shade"]))
    f = bl.fed(dim.inputs[7])
    ls(q.mix(own, f, (*facedraw.KEEP, 1)), dim.inputs[7])
    ls(col, dim.inputs[6])
    ls(col, t.inputs["Base"])
    h = q.group(toon.head_axes())
    n = q.sep(attr("ln")["Vector"])
    # the simplified normal of the face at the same place, carried by the head bone
    ls(
        v(
            "ADD",
            v("ADD", v("SCALE", h.outputs["X"], k=n[0]), v("SCALE", h.outputs["Front"], k=ms("MULTIPLY", n[1], -1.0))),
            v("SCALE", h.outputs["Up"], k=n[2]),
        ),
        t.inputs["Normal"],
    )
    for part in nt.nodes:
        if part.name in ("FACE", "GLOW"):
            part.name = "LASH_" + part.name  # shots find the head by a node called FACE
    if old:
        for o in bpy.data.objects:
            if o.type == "MESH" and old.name in bl.mesh(o).materials:
                bl.mesh(o).materials[list(bl.mesh(o).materials).index(old)] = m
        bpy.data.materials.remove(old)
    m.name = "lash"
    return m

# ------------------------------------------------------------------ Blender side: objects
def build(ctx: Ctx, skin: Skin) -> None:
    """skin: the front of the head they lie on; the material `face` is already there"""
    g = Eye(skin).form()
    mat = material()
    n = len(g.normals)
    for name, sd in NAMES:

        def flip(a: F64, k: float = 1e-3) -> F64:
            return a * np.array([sd, 1, 1]) * k

        vs = [flip(v) + np.array([0, 0, facedraw.EYE_Z]) for v in g.shapes]
        uv: list[F64] = [np.stack([(q[:, 0] - 0.5) * sd + 0.5, q[:, 1]], 1) for q in g.uv]
        o = ctx.mesh(
            name=name,
            v=vs[C0],
            fs=[f if sd > 0 else (f[3], f[2], f[1], f[0]) for f in g.faces],
            mats=mat,
            weights="head",
            uv=uv[C0],
            outline=0,
            fine=0,
            normals="keep",
        )
        me = bl.mesh(o)
        vec: dict[str, F64] = {
            "prof": flip(g.prof),
            "profc": flip(g.profc),
            "lean": flip(g.lean),
            "lift": flip(g.lift),
            "flat": flip(g.flat),
            "ln": flip(g.normals, 1.0),
            "dk": g.share,
            "dim": np.c_[g.dim * np.array([sd, 1]), np.zeros(n)],
            "rise": np.c_[g.rise, np.zeros((n, 2))],
        }
        for k, q in enumerate(uv):
            vec[f"uv{k}"] = np.c_[q, np.zeros(n)]
        for k, q in enumerate(g.far):
            vec[f"far{k}"] = flip(q)
        for k, q in enumerate(g.turn):
            vec[f"round{k}"] = flip(q)
        for k, a in vec.items():
            layer(me, k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.astype(np.float32).ravel())
        layer(me, "ink", "FLOAT_COLOR", "POINT").data.foreach_set(
            "color", np.c_[g.ink, np.ones(n)].astype(np.float32).ravel()
        )
        for vg in ("_shell", "_face"):
            # _shell: throws no shadow; _face: hair in front lets it shine through like the drawing
            o.vertex_groups.new(name=vg).add(list(range(n)), 1.0, "REPLACE")
        o["lid"] = 0.0
        if ui := o.id_properties_ui("lid"):
            ui.update(min=-1.0, max=1.0, description="closure of the lid: -1 wide open, 0 calm, 1 closed")
        _ = o.shape_key_add(name="Basis", from_mix=False)
        for i, c in enumerate(KEYS):  # every key fades in from its left and out to its right neighbour
            if i == C0:
                continue
            key = o.shape_key_add(name=f"lid {c:+.2f}", from_mix=False)
            fill(key.data, "co", vs[i].astype(np.float32).ravel())
            w = ([f"(c-({KEYS[i - 1]:g}))/{c - KEYS[i - 1]:g}"] if i else []) + (
                [f"({KEYS[i + 1]:g}-c)/{KEYS[i + 1] - c:g}"] if i + 1 < len(KEYS) else []
            )
            drive(key, "value", o, f"max(0,min(1,{','.join(w)}))")
    fin = ctx.finish

    def finish() -> bpy.types.Object:
        rig = fin()
        bind(rig)
        return rig

    ctx.finish = finish

def drive(owner: bl.Struct, prop: str, o: bpy.types.Object, expr: str) -> None:
    _ = owner.driver_remove(prop)
    d = driver(owner, prop)
    v = d.variables.new()
    v.name = "c"
    v.targets[0].id = o
    v.targets[0].data_path = '["lid"]'
    d.expression = expr

def bind(rig: bpy.types.Object) -> None:
    """once the rig exists: the node modifier, at the head of the stack"""
    import bpy

    for name, sd in NAMES:
        o = bpy.data.objects[name]
        g = node_group()
        if (old := bl.find(o.modifiers, "Lash")) is None:
            m = bl.nodes_modifier(o, g, "Lash")
        else:
            m = setup(bl.exact(old, bpy.types.NodesModifier), node_group=g)
        ids = {
            i.name: i.identifier
            for i in g.interface.items_tree
            if isinstance(i, bpy.types.NodeTreeInterfaceSocket) and i.in_out == "INPUT"
        }
        bl.feed(m, ids["Side"], sd)
        bl.feed(m, ids["Rig"], rig)
        drive(bl.slot(m, ids["Lid"]), "value", o, "c")
        o.modifiers.move(list(o.modifiers).index(m), 0)

# ------------------------------------------------------------------ playing
def objects(k: int) -> list[bpy.types.Object]:
    """her left (0) or right (1) lashes; several when she is in the scene more than once"""
    import bpy

    return [o for o in bpy.data.objects if o.type == "MESH" and o.name.split(".")[0] == NAMES[k][0]]

def still(o: bpy.types.Object) -> None:
    if o.animation_data:
        o.animation_data.action = None  # the driver of the node modifier stays

def show(on: bool) -> None:
    """without closures the lashes would stay open over a blinking eye: better none. Only what was hidden here is
    shown again"""
    for o in objects(0) + objects(1):
        if not on and not o.hide_render:
            o.hide_render = True
            o["no_closures"] = 1
        elif on and o.get("no_closures"):
            o.hide_render = False
            del o["no_closures"]

def set_lids(left: float, right: float, frame: int | None = None) -> None:
    """closure of the two eyes, -1 wide open .. 0 calm .. 1 closed. frame: set a key, else it holds for good"""
    show(True)
    for k, v in enumerate((left, right)):
        for o in objects(k):
            if frame is None:
                still(o)
            o["lid"] = float(max(-1.0, min(1.0, v)))
            o.update_tag()
            if frame is not None:
                _ = o.keyframe_insert('["lid"]', frame=frame)

def wear_face() -> None:
    """take over the pictures of the face; called by face.apply_face"""
    import bpy

    if bl.find(bpy.data.materials, "face") and objects(0):
        _ = material()

def play(lid: Mapping[str, Sequence[float]]) -> None:
    """the closures of a baked track (face.bake_face writes them down): frame -> left and right eye"""
    if not objects(0):
        return
    ks = sorted((int(f), (v[0], v[1])) for f, v in lid.items())
    for k in (0, 1):
        for o in objects(k):
            still(o)
    if len({v for _, v in ks}) == 1:
        set_lids(*ks[0][1])
        return
    for i, (f, v) in enumerate(ks):  # a key where something changes; across a gap the last picture holds
        a, z = ks[i - 1] if i else None, ks[i + 1] if i + 1 < len(ks) else None
        if a and z and a[1] == v == z[1] and a[0] == f - 1 and z[0] == f + 1:
            continue
        set_lids(*v, f)
        if z and z[0] > f + 1:
            set_lids(*v, z[0] - 1)
