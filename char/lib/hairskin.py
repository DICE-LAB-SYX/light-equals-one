from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import Final, NamedTuple, final

from char.lib import hairlook
from char.lib.hairlock import (
    C0,
    Bag,
    Build,
    Lock,
    Span,
    Table,
    aim,
    bed,
    read,
    ss,
    ss1,
    strike,
    unit,
    way,
)
from char.lib.hairsheet import Ridge, relief
from char.lib.rig import Faces
from common.kinds import F64, Bools, Ints
from common.say import say

from mathutils.bvhtree import BVHTree
import numpy as np
from scipy.interpolate import PchipInterpolator

NUM: Final[float] = 0.5  # number of the skin (Bag.hair): it is one lock for the material
DRIFT: Final[float] = 6e-4  # the locks drift away from it below, per metre, see hairsheet.DRIFT
ROWS: Final[int] = 44

# ---- The borders between the strips from the parting down, in degrees seen from the middle of the head: azimuth (0 =
# her front, + = her left) and height, read off the map of the finished locks (which one lies outermost where). Where the
# two strips part before the locks leave the skin, each has its own way on: `left` for the one on her left of the border,
# `right` for the one on her right
@final
class Course(NamedTuple):
    way: list[Span]
    down: float  # height at which the locks on both sides leave the skin

@final
class Split(NamedTuple):
    way: list[Span]
    left: Course
    right: Course

LINES: Final[dict[str, Course | Split]] = {
    "L1|R1": Course([(180, 62), (179, 40), (178, 20), (177.5, 0), (177, -20), (177, -40), (177, -60)], -20),
    "L2|L1": Course(
        way=[
            (180, 67),
            (175.5, 54),
            (171, 38),
            (168.5, 20),
            (167.5, 0),
            (166.5, -20),
            (166, -42),
            (165.5, -60),
        ],
        down=-20,
    ),
    "L3|L2": Course(
        way=[
            (180, 75),
            (172, 70),
            (163, 59),
            (157, 43),
            (154.5, 25),
            (153, 0),
            (151.5, -20),
            (151, -42),
            (151, -60),
        ],
        down=-20,
    ),
    "L5|L3": Course(
        way=[
            (180, 84),
            (163, 80),
            (152, 72),
            (146, 61),
            (143.5, 45),
            (143.5, 20),
            (144, 0),
            (143, -20),
            (141.5, -42),
            (141, -60),
        ],
        down=-20,
    ),
    "L6|L5": Course(
        way=[
            (0, 87),
            (70, 85),
            (96, 76),
            (110, 66),
            (118, 55),
            (122.5, 42),
            (125, 25),
            (127.5, 5),
            (130, -14),
            (132.5, -42),
            (134, -60),
        ],
        down=-14,
    ),
    "tT0|L6": Split(
        way=[(0, 74), (30, 72), (54, 68.5), (72, 62.5), (85, 54.5), (94, 45), (100, 36), (103.5, 28)],
        left=Course([(103.5, 15), (105, 0), (108, -20), (112, -42), (117, -60)], -6),
        right=Course([(106, 21)], 22),
    ),
    "L1c|tT0": Split(
        way=[(0, 67), (22, 65), (42, 59.5), (55, 52.5), (62.5, 45)],
        left=Course([(71, 42), (83, 37), (95, 30), (103, 22)], 23),
        right=Course([(67, 37), (70, 27), (71, 15), (70, 0), (66, -14)], 24),
    ),
    "L1a|L1c": Course(
        way=[
            (0, 62.5),
            (10, 61.5),
            (22, 58),
            (33, 51),
            (40.5, 43),
            (46, 33),
            (49.5, 22),
            (52, 8),
            (54, 0),
            (51, -12),
        ],
        down=22,
    ),
    "Lf|L1a": Course([(0, 59.5), (7, 57), (15, 53), (24, 46.5), (31, 37), (34.8, 27), (37, 15), (40, 3), (44, -6)], 21),
    "M|Lf": Split(
        way=[(0, 57.5), (3, 54), (8, 47), (12.3, 39), (15, 30), (16.8, 21.5)],
        left=Course([(21, 15.5), (30, 6), (40, -4), (45, -10)], 20.5),
        right=Course([(16.8, 13), (15.6, 6), (13, -8)], 20.5),
    ),
    "A2|C1": Course([(0, 57), (2.2, 53.5), (6, 46), (9.4, 38), (11.4, 29), (12.0, 19), (11.8, 8), (10.5, -4)], 17),
    "C1|C2": Course([(0, 57), (1.6, 53.5), (4.8, 46), (7.8, 38), (9.6, 29), (10.2, 19), (9.8, 8), (7, -6)], 13),
    "C2|B2": Course([(0, 57), (-1.6, 53.5), (-4.6, 46), (-7.4, 38), (-9.0, 29), (-9.4, 19), (-6.5, 8), (-3, -4)], 15),
    "B2|B1": Course(
        way=[
            (0, 57),
            (-2.0, 53.5),
            (-5.8, 46),
            (-9.4, 38),
            (-11.5, 29),
            (-12.4, 19),
            (-11.6, 8),
            (-9, -6),
        ],
        down=12,
    ),
    "B1|A1": Course(
        way=[
            (0, 57),
            (-2.4, 53.5),
            (-7.0, 46),
            (-11.2, 38),
            (-13.6, 29),
            (-14.6, 19),
            (-14.4, 8),
            (-13, -4),
        ],
        down=14,
    ),
    "Rf|M": Split(
        way=[(0, 57.5), (-3, 54), (-9, 47), (-14, 40), (-17.3, 33), (-19.4, 26), (-20.6, 19)],
        left=Course([(-20.2, 12), (-19, 6), (-15, -10)], 18.5),
        right=Course([(-24, 13.5), (-30, 5), (-37, -5), (-46, -16)], 18.5),
    ),
    "R1a|Rf": Course(
        way=[
            (0, 59.5),
            (-6, 55),
            (-15, 47.5),
            (-23.5, 39.5),
            (-28.5, 30),
            (-32, 18),
            (-37, 7),
            (-41, -2),
            (-47, -14),
        ],
        down=20,
    ),
    "R1c|R1a": Course(
        way=[
            (0, 62.5),
            (-9, 59.5),
            (-20, 53.5),
            (-31.5, 45),
            (-39, 35),
            (-43, 25),
            (-47, 10),
            (-50, -5),
            (-51, -20),
        ],
        down=21,
    ),
    "W11|R1c": Course(
        way=[
            (0, 66),
            (-18, 63),
            (-36, 55),
            (-48, 44),
            (-55, 32),
            (-59, 21),
            (-63, 8),
            (-66, -5),
            (-67, -20),
        ],
        down=20,
    ),
    "W9|W11": Course(
        way=[
            (0, 70),
            (-24, 66.5),
            (-44, 57),
            (-57, 45),
            (-65, 32),
            (-71, 19),
            (-76, 7),
            (-80, -3),
            (-82, -14),
        ],
        down=16,
    ),
    "W8|W9": Course(
        way=[
            (0, 74),
            (-32, 70),
            (-54, 60),
            (-67, 48),
            (-76, 34),
            (-81, 21),
            (-85, 8),
            (-88, -2),
            (-92, -12),
        ],
        down=12,
    ),
    "R6|W8": Course(
        way=[
            (0, 79),
            (-42, 74),
            (-66, 64),
            (-80, 52),
            (-89, 37),
            (-94, 23),
            (-98, 9),
            (-102, -5),
            (-106, -18),
            (-109, -34),
            (-116, -60),
        ],
        down=4,
    ),
    "R5|R6": Course(
        way=[
            (180, 87),
            (-108, 83),
            (-118, 71),
            (-121, 58),
            (-121.5, 40),
            (-122.5, 15),
            (-124.5, -8),
            (-127, -25),
            (-131, -42),
            (-137, -60),
        ],
        down=-14,
    ),
    "R3|R5": Course(
        way=[
            (180, 80),
            (-153, 76),
            (-141, 67),
            (-136, 52),
            (-134.5, 30),
            (-134, 5),
            (-134.5, -20),
            (-135.5, -42),
            (-138, -60),
        ],
        down=-20,
    ),
    "R2|R3": Course(
        way=[
            (180, 72),
            (-170, 66),
            (-160, 50),
            (-155, 30),
            (-153.5, 5),
            (-154, -20),
            (-154.5, -42),
            (-155, -60),
        ],
        down=-20,
    ),
    "R1|R2": Course([(180, 65.5), (-174, 52), (-169, 35), (-167, 10), (-166.5, -20), (-164.5, -42), (-164, -60)], -20),
    "R1|L1": Course([(180, 62), (179, 40), (178, 20), (177.5, 0), (177, -20), (177, -40), (177, -60)], -20),
}

# ---- The strips from the middle of her back over her left side to the front and round again, x = -1 at their border
# towards her left
@final
class Crest(NamedTuple):
    x: Table
    reach: float
    height: float  # millimetres, below 0 for a hollow

@final
class Strip(NamedTuple):
    lock: str | None  # what hangs on it (None: it ends hidden under the flower)
    left: str
    right: str
    long: float  # on how many metres the lock takes over its own form
    crests: tuple[Crest, ...] = ()

STRIPS: Final[list[Strip]] = [
    Strip("hair_bL1", "L1|R1", "L2|L1", 0.135),
    Strip("hair_bL2", "L2|L1", "L3|L2", 0.135, (Crest([(0, 0.2), (0.6, -0.35), (1, -0.1)], 0.7, 1.0),)),
    Strip("hair_bL3", "L3|L2", "L5|L3", 0.135),
    Strip("hair_bL5", "L5|L3", "L6|L5", 0.135, (Crest([(0, -0.2), (0.6, 0.30), (1, 0.35)], 0.6, 0.9),)),
    Strip("hair_bL6", "L6|L5", "tT0|L6", 0.135, (Crest([(0, 0.3), (0.5, -0.30), (1, -0.4)], 0.6, 0.8),)),
    Strip(
        lock=None,
        left="tT0|L6",
        right="L1c|tT0",
        long=0,
        crests=(
            Crest([(0, 0.4), (0.6, 0.35), (1, 0.4)], 0.5, 0.9),
            Crest([(0, -0.3), (1, -0.35)], 0.5, 0.6),
        ),
    ),
    Strip("L1c", "L1c|tT0", "L1a|L1c", 0.035, (Crest([(0, 0.1), (0.6, -0.3), (1, -0.3)], 0.6, 0.9),)),
    Strip("L1a", "L1a|L1c", "Lf|L1a", 0.035),
    Strip("L2", "Lf|L1a", "M|Lf", 0.035, (Crest([(0, 0.0), (0.6, 0.35), (1, 0.4)], 0.6, 0.7),)),
    Strip("A2", "M|Lf", "A2|C1", 0.022),
    Strip("C1", "A2|C1", "C1|C2", 0.022),
    Strip(
        lock="C2",
        left="C1|C2",
        right="C2|B2",
        long=0.026,
        crests=(
            Crest([(0, 0.0), (0.6, -0.35), (1, -0.35)], 0.7, 0.8),
            Crest([(0, 0.0), (0.6, 0.5), (1, 0.55)], 0.45, 0.5),
        ),
    ),
    Strip("B2", "C2|B2", "B2|B1", 0.022),
    Strip("B1", "B2|B1", "B1|A1", 0.022),
    Strip("A1", "B1|A1", "Rf|M", 0.022),
    Strip("R2", "Rf|M", "R1a|Rf", 0.035),
    Strip("R1a", "R1a|Rf", "R1c|R1a", 0.035),
    Strip("R1c", "R1c|R1a", "W11|R1c", 0.040),
    Strip("W11", "W11|R1c", "W9|W11", 0.040),
    Strip("W9", "W9|W11", "W8|W9", 0.040),
    Strip("W8", "W8|W9", "R6|W8", 0.045),
    Strip("hair_bR6", "R6|W8", "R5|R6", 0.135, (Crest([(0, -0.3), (0.5, 0.25), (1, 0.3)], 0.6, 0.9),)),
    Strip("hair_bR5", "R5|R6", "R3|R5", 0.135),
    Strip("hair_bR3", "R3|R5", "R2|R3", 0.135, (Crest([(0, 0.3), (0.6, -0.25), (1, -0.3)], 0.6, 0.9),)),
    Strip("hair_bR2", "R2|R3", "R1|R2", 0.135),
    Strip("hair_bR1", "R1|R2", "R1|L1", 0.135),
]
# the border in the middle of her back and the parting: the roots of both sides are one line
MIDDLE: Final[tuple[str, str]] = ("L1|R1", "R1|L1")
# how deep the furrow at a border is on the skull, millimetres at the rim: a few that lead, the others hardly seen, so
# that broad bodies of different width are read and no ribs
DEEP: Final[dict[str, float]] = {
    "R1|L1": 2.0,
    "L1|R1": 2.0,
    "L2|L1": 0.5,
    "L3|L2": 1.7,
    "L5|L3": 0.8,
    "L6|L5": 1.6,
    "tT0|L6": 0.8,
    "L1c|tT0": 2.2,
    "L1a|L1c": 1.9,
    "Lf|L1a": 0.9,
    "M|Lf": 2.2,
    "A2|C1": 1.1,
    "C1|C2": 0.4,
    "C2|B2": 1.2,
    "B2|B1": 0.4,
    "B1|A1": 0.7,
    "Rf|M": 2.2,
    "R1a|Rf": 1.1,
    "R1c|R1a": 2.0,
    "W11|R1c": 0.7,
    "W9|W11": 1.8,
    "W8|W9": 0.6,
    "R6|W8": 1.8,
    "R5|R6": 0.8,
    "R3|R5": 1.7,
    "R2|R3": 0.8,
    "R1|R2": 1.7,
}

# the locks that the skin takes the place of altogether, and those that come out from under it: 5 degrees over the rim of
# the skin at their place nothing is left of them
GONE: Final[tuple[str, ...]] = ("tT0", "L1e", "S", "T1", "tT1", "HL0", "HL1", "HL2", "HR0", "HR1", "HR2", "FR", "FL")
UNDER: Final[tuple[str, ...]] = (
    "R1d",
    "L1d",
    "W6",
    "W10",
    "W1",
    "W2",
    "W3",
    "W4",
    "W5",
    "W7",
    "W12",
    "W13",
    "RT",
    "R1b",
    "L1b",
    "TL1",
    "TL2",
    "TL3",
    "TR1",
    "TR2",
    "TR3",
)
FINE: Final[tuple[str, ...]] = ("W0", "W3", "W4", "W5", "W7", "W12", "W13", "RT")

# strands of the fringe whose outline is drawn a little smoother than it was traced: rounds
CALM: Final[dict[str, int]] = {
    "A2": 12,
    "C1": 24,
    "C2": 24,
    "B2": 12,
    "B1": 8,
    "A1": 8,
    "L2": 8,
    "R2": 8,
    "R1a": 10,
    "R1c": 14,
    "W11": 14,
    "W9": 14,
    "W8": 10,
}

def ray(a: F64, e: F64) -> F64:
    a, e = np.radians(a), np.radians(e)
    return np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)

@final
class Form:
    """how far out the hair stands in any direction from the middle of the head: the outside of the drawn locks with
    all steps calmed (Gauss over 5 degrees), the bed of the flower and the furrow of the parting put back"""

    def __init__(self, tree: BVHTree) -> None:
        turns, heights = np.meshgrid(np.arange(-180, 180, 2.0), np.arange(86, -58, -2.0))
        a, e = turns.ravel(), heights.ravel()
        ds = ray(a, e)
        hits = [strike(tree, C0 + d * 0.3, -d, 0.3) for d in ds]
        r = np.array([math.nan if h is None else 0.3 - h for h in hits])
        ok = np.isfinite(r) & (r > 0.075) & ~((np.abs(ds[:, 0] * 0.11) < 0.008) & (e > 52))
        self.d: F64 = ds[ok]
        self.r: F64 = (r - bed(a, e))[ok]
        self.w: F64 = np.cos(np.radians(e[ok])) + 0.02
        self.k: float = float(np.radians(5.0))

    def calm(self, ds: F64) -> F64:
        out = np.empty(len(ds))
        for i in range(0, len(ds), 800):
            q = 2 - 2 * np.clip(ds[i : i + 800] @ self.d.T, -1, 1)
            w = np.exp(-q / (2 * self.k**2)) * self.w + 1e-9 * np.exp(-q / 0.08)
            out[i : i + 800] = w @ self.r / w.sum(1)
        return out

    def __call__(self, ds: F64) -> F64:
        d = ds.reshape(-1, 3)
        a, e = np.degrees(np.arctan2(d[:, 0], -d[:, 1])), np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
        r = self.calm(d) + bed(a, e)
        x, y = d[:, 0] * r, d[:, 1] * r + 0.012
        # the furrow of the parting: round, a little deeper at the whorl in front, it runs out behind the crown
        f = 0.0034 * ss(0.080, 0.045, y) + 0.0010 * np.exp(-(((y + 0.047) / 0.010) ** 2))
        r = r - f * np.exp(-(np.sqrt(x * x + 0.0016**2) - 0.0016) / 0.0065) * ss(30, 48, e)
        return r.reshape(ds.shape[:-1])

@final
class Line:
    """one border as a smooth curve of directions; arc length in metres"""

    def __init__(self, course: list[Span]) -> None:
        p = ray(*np.array(course, float).T)
        t = way(p)
        g = np.linspace(0, float(t[-1]), 700)
        # smoothed over about 6 degrees: the corners of the table are not seen
        q = np.stack([PchipInterpolator(t, p[:, k])(g) for k in range(3)], 1)
        w = np.hanning(2 * int(0.10 / (g[1] - g[0])) + 1)
        n = len(w) // 2
        pad = np.concatenate([2 * q[:1] - q[n:0:-1], q, 2 * q[-1:] - q[-2 : -n - 2 : -1]])
        self.d: F64 = unit(np.stack([np.convolve(pad[:, k], w / w.sum(), "valid") for k in range(3)], 1))
        self.g: F64 = way(self.d) * 0.112

    def at(self, q: F64) -> F64:
        return unit(read(q, self.g, self.d))

    def height(self, e: float) -> float:
        """arc length at which it comes down to the height e (degrees)"""
        h = np.degrees(np.arcsin(self.d[:, 2]))
        i = np.where(h <= e)[0]
        return float(self.g[i[0]]) if len(i) else float(self.g[-1])

@final
class Seam:
    """a border between two strips. Its rows 0..ROWS go from the parting to the height where the locks leave the skin"""

    def __init__(self, q: Course | Split) -> None:
        self.shared: bool = isinstance(q, Course)
        left, right = (
            (q, q)
            if isinstance(q, Course)
            else (Course(q.way + q.left.way, q.left.down), Course(q.way + q.right.way, q.right.down))
        )
        self.left: Line = Line(left.way)
        self.right: Line = Line(right.way)
        self.ends: Span = self.left.height(left.down), self.right.height(right.down)
        self.length: float = min(float(Line(q.way).g[-1]), *self.ends)  # as far as both sides go together
        # from this row on each side goes its own way
        self.row: int = ROWS if self.shared else min(max(round(ROWS * self.length / max(self.ends)), 1), ROWS)

    def rows(self, left: bool, beyond: F64 | None = None) -> F64:
        """directions of the rows as the strip on her left or right has them, and at `beyond` metres below the last"""
        line, end = (self.left, self.ends[0]) if left else (self.right, self.ends[1])
        if self.shared:
            q = np.linspace(0, end, ROWS + 1)
        else:
            q = np.r_[np.linspace(0, self.length, self.row + 1), np.linspace(self.length, end, ROWS - self.row + 1)[1:]]
        return line.at(q if beyond is None else np.r_[q, end + beyond])

@final
@dataclass(slots=True)
class Piece:
    """one lock taken out of its bag, or the skin; the arrays are those of Bag"""

    points: F64
    faces: Faces
    weights: dict[str, F64]  # one number for every point
    # per corner, face after face
    strands: F64
    place: F64
    tone: F64
    # per point
    ink: F64
    hair: F64
    thin: F64
    turn: F64
    melt: F64
    start: F64
    light: F64
    # numbers in the faces that stand for a point of another piece: (piece, point)
    lent: dict[int, tuple[int, int]] = field(default_factory=dict)

    def drop(self, dead: Bools) -> None:
        """take away the faces that touch a point marked in `dead`"""
        keep = np.array([not any(dead[j] for j in f) for f in self.faces], bool)
        m = np.repeat(keep, np.array([len(f) for f in self.faces], int))
        self.faces = [f for f, k in zip(self.faces, keep) if k]
        self.strands, self.place, self.tone = self.strands[m], self.place[m], self.tone[m]

    def moved_out(self) -> Piece:
        """what is left in its bag when a piece goes to another one"""
        return Piece(
            points=self.points[:0],
            faces=[],
            weights={},
            strands=self.strands[:0],
            place=self.place[:0],
            tone=self.tone[:0],
            ink=self.ink[:0],
            hair=self.hair[:0],
            thin=self.thin[:0],
            turn=self.turn[:0],
            melt=self.melt[:0],
            start=self.start[:0],
            light=self.light[:0],
        )

def unpack(bag: Bag) -> list[Piece]:
    off = np.cumsum([0, *(len(v) for v in bag.points)])
    faces: list[Faces] = [[] for _ in bag.points]
    owners: list[int] = bag.owners().tolist()
    for f, i in zip(bag.faces, owners):
        faces[i].append(tuple(int(j - off[i]) for j in f))
    weights: list[dict[str, F64]] = [{} for _ in bag.points]
    for bone, s in bag.weights.items():
        ix = np.concatenate([i for i, _ in s])
        w = np.concatenate([w for _, w in s])
        owner = np.searchsorted(off, ix, "right") - 1
        met: list[int] = np.unique(owner).tolist()
        for i in met:
            m = owner == i
            z = weights[i].setdefault(bone, np.zeros(len(bag.points[i])))
            np.add.at(z, ix[m] - off[i], w[m])
    # corner by corner in the order of the faces
    ends = np.cumsum([sum(len(f) for f in q) for q in faces])[:-1]
    corners = [np.split(np.concatenate(q), ends) for q in (bag.strands, bag.place, bag.tone)]
    return [
        Piece(
            points=v,
            faces=faces[i],
            weights=weights[i],
            strands=corners[0][i],
            place=corners[1][i],
            tone=corners[2][i],
            ink=bag.ink[i],
            hair=bag.hair[i],
            thin=bag.thin[i],
            turn=bag.turn[i],
            melt=bag.melt[i],
            start=bag.start[i],
            light=bag.light[i],
        )
        for i, v in enumerate(bag.points)
    ]

def pack(bag: Bag, pieces: list[Piece]) -> None:
    """the pieces back into the bag; points without a face are left out"""
    used = [np.zeros(len(q.points), bool) for q in pieces]
    for i, q in enumerate(pieces):
        for f in q.faces:
            for j in f:
                p, v = q.lent.get(j, (i, j))
                used[p][v] = True
    numbers: list[Ints] = []
    bag.size, bag.faces, bag.weights = 0, [], {}
    for u in used:
        numbers.append(np.where(u, np.cumsum(u) - 1 + bag.size, -1))
        bag.size += int(u.sum())
    for i, (q, u) in enumerate(zip(pieces, used)):
        for f in q.faces:
            at = (q.lent.get(j, (i, j)) for j in f)
            bag.faces.append(tuple(int(numbers[p][v]) for p, v in at))
        for bone, w in q.weights.items():
            m = u & (w > 1e-4)
            if m.any():
                bag.weights.setdefault(bone, []).append((numbers[i][m], w[m]))
    bag.strands = [q.strands for q in pieces]
    bag.place = [q.place for q in pieces]
    bag.tone = [q.tone for q in pieces]
    bag.points = [q.points[u] for q, u in zip(pieces, used)]
    bag.ink = [q.ink[u] for q, u in zip(pieces, used)]
    bag.hair = [q.hair[u] for q, u in zip(pieces, used)]
    bag.thin = [q.thin[u] for q, u in zip(pieces, used)]
    bag.turn = [q.turn[u] for q, u in zip(pieces, used)]
    bag.melt = [q.melt[u] for q, u in zip(pieces, used)]
    bag.start = [q.start[u] for q, u in zip(pieces, used)]
    bag.light = [q.light[u] for q, u in zip(pieces, used)]

def normals(ps: F64) -> F64:
    """outward normals of a grid (rows, columns, 3)"""
    a, b = np.gradient(ps, axis=0), np.gradient(ps, axis=1)
    n = unit(np.cross(b, a))
    return n * np.where((n * (ps - C0)).sum(-1, keepdims=True) < 0, -1, 1)

type Pieces = dict[str, list[Piece]]
# the strips on both sides of one, as far as it hangs together with them
type Beside = tuple[str | None, str | None]

@final
class Hold(NamedTuple):
    """what holds a strip: how much of it each bone has where its lock hangs down, by the height"""

    weights: dict[str, F64]
    heights: F64  # falling
    rim: float  # height where the skin ends

    def at(self, z: float) -> dict[str, float]:
        """how much each bone holds the strip at the height z"""
        # above the last row it belongs to the head as the lock itself did
        f = ss1(self.rim, 1.590, z)
        out: dict[str, float] = {}
        for bone, a in self.weights.items():
            x = float(np.interp(-z, -self.heights, a)) if z < self.rim else float(a[0])
            out[bone] = x + (1 - x) * f if bone == "head" else x * (1 - f)
        return out

@final
class Knot(NamedTuple):
    """what is known of a point of the skin"""

    lock: str | None  # of its strip
    row: int
    down: float  # metres from the parting
    share: float  # of the whole hair
    turn: float  # of the surface
    z: float
    beside: Beside
    x: float  # across its strip, 0 her left .. 1

@final
class Hanging(NamedTuple):
    """a lock that hangs on the skin"""

    lock: str
    piece: Piece
    first: int  # its first point that is left
    columns: int
    x: F64  # places of its columns across the strip, 0..1
    down: F64  # metres below the rim, per ring
    beside: Beside

@final
class Joint(NamedTuple):
    """the ring of a lock where the skin goes over into it, for each column of the skin"""

    points: list[tuple[int, int]]  # (piece, point)
    grain: F64  # place on the strand maps across
    down: float  # and along
    share: float  # of the whole hair

def _leaning(beside: Beside, x: float, k: float) -> Span:
    """how much a place x across goes with the strips on both sides"""
    left, right = beside
    return (
        0.5 * ss1(0.45, 0.0, x) * k if left else 0.0,
        0.5 * ss1(0.45, 0.0, 1 - x) * k if right else 0.0,
    )

@final
class _Skin:
    """the net while it grows, strip by strip"""

    def __init__(self, b: Build, home: list[Piece]) -> None:
        self.b: Build = b
        self.form: Form = Form(_outside(b))
        self.home: list[Piece] = home
        self.moved: dict[str, F64] = {}  # points of the locks around it, as they lie at last
        self.seams: dict[str, Seam] = {k: Seam(q) for k, q in LINES.items()}
        self.points: list[F64] = []
        self.knots: list[Knot] = []
        self.faces: Faces = []
        # (across, along) on the strand maps, (across, along) on the strip, tone
        self.corners: list[tuple[float, float, float, float, float]] = []
        # a border is one row of points for both strips: (border, row, side where they are apart) -> its number
        self.known: dict[tuple[str, int, str], int] = {}
        self.lent: dict[int, tuple[int, int]] = {}
        self.holds: dict[str | None, Hold] = {}
        self.hanging: list[Hanging] = []

    def rim(self) -> Callable[[F64], F64]:
        """azimuth -> height of the rim (degrees)"""
        turns: list[float] = []
        heights: list[float] = []
        for strip in STRIPS:
            for d in (self.seams[strip.left].rows(left=False)[-1], self.seams[strip.right].rows(left=True)[-1]):
                turns.append(float(np.degrees(np.arctan2(d[0], -d[1]))))
                heights.append(float(np.degrees(np.arcsin(d[2]))))
        o = np.argsort(turns)
        x, y = np.array(turns)[o], np.array(heights)[o]
        return lambda a: np.interp(a, x, y, period=360)

    def _add(self, p: F64, knot: Knot) -> int:
        self.points.append(p.copy())
        self.knots.append(knot)
        return len(self.points) - 1

    def _border(self, strip: Strip, i: int, j: int, last: int) -> tuple[str, int, str] | None:
        """what a point on the border of a strip is known by to the one beside it"""
        if 0 < j < last:
            return None
        name = strip.right if j else strip.left
        if name in MIDDLE:
            return "mid", i, ""
        return name, i, "" if i <= self.seams[name].row else "l" if j else "r"

    def lay(self, number: int) -> None:
        """one strip of the skin, and the lock that hangs on it"""
        strip = STRIPS[number]
        left, right = self.seams[strip.left], self.seams[strip.right]
        e = self.b.named[strip.lock] if strip.lock else None
        if strip.lock and e:
            _smoothed(strip.lock, e, self.home[e.index])
        xs = np.clip(e.sec.x[: e.sec.upper], -1, 1) if e else np.linspace(-1, 1, 21)
        nt = len(xs)
        beyond = np.linspace(0, min(strip.long + 0.012, 0.090), 40) if strip.long else np.zeros(0)
        # columns run from her left to her right, so its left border is column 0
        d0, d1 = left.rows(left=False, beyond=beyond), right.rows(left=True, beyond=beyond)
        t = (xs + 1) / 2
        ds = unit(d0[:, None] * (1 - t)[None, :, None] + d1[:, None] * t[None, :, None])
        rs = self.form(ds)
        g: F64 = np.r_[np.linspace(0, 1, ROWS + 1), 1 + beyond / 0.10]
        wide = np.linalg.norm((d1 - d0) * rs[:, :1], axis=1)
        amp = np.interp(g, [0, 0.06, 0.25, 0.6, 1.0], [0, 0.05, 0.34, 0.80, 0.72])
        y = _relief(strip, xs, g, wide)
        rs = rs + 0.001 * amp[:, None] * y
        # a border that lies free (before the flower, beside the windows) goes down to what is under it
        apart = {j: q.row for j, q in ((0, left), (nt - 1, right)) if q.row < ROWS - 2}
        for j, row in apart.items():
            f = ss(row - 1, row + 9, np.arange(len(g), dtype=float))
            deep = 0.0045 if e is None and j else 0.0016
            rs = rs - deep * f[:, None] * np.maximum(xs if j else -xs, 0)[None] ** 4
        ps = C0 + ds * rs[..., None]
        net: F64 = ps[: ROWS + 1]
        down = way(net[:, nt // 2])
        turn = np.zeros((ROWS + 1, nt))
        for i in range(ROWS + 1):
            slope = -np.gradient(0.001 * amp[i] * y[i])
            turn[i] = np.arctan2(slope, np.maximum(np.gradient(way(net[i])), 1e-5))
        beside: Beside = (
            STRIPS[number - 1].lock if left.shared else None,
            STRIPS[(number + 1) % len(STRIPS)].lock if right.shared else None,
        )
        if strip.lock and e:
            joint = self._join(number, strip.lock, e, net, ps[ROWS + 1 :], xs, beside)
        else:
            x = way(net[-1])
            self.holds[None] = Hold({"head": np.ones(2)}, np.array([1.7, 1.5]), 1.6)
            joint = Joint([], 0.4 + (x - x.mean()) * 1000 / hairlook.WMM, 0.3, 0.3)
        share = joint.share * down / down[-1]
        # ---- points
        idx = np.empty((ROWS + 1, nt), int)
        for i in range(ROWS + 1):
            for j in range(nt):
                if i == ROWS and joint.points:
                    idx[i, j] = -1 - len(self.lent)
                    self.lent[-1 - len(self.lent)] = joint.points[j]
                    continue
                key = self._border(strip, i, j, nt - 1)
                if key and (k := self.known.get(key)) is not None:
                    idx[i, j] = k
                    self.points[k] = (self.points[k] + ps[i, j]) / 2
                    continue
                knot = Knot(strip.lock, i, down[i], share[i], turn[i, j], ps[i, j, 2], beside, t[j])
                idx[i, j] = self._add(ps[i, j], knot)
                if key:
                    self.known[key] = int(idx[i, j])
        shrink = (0.55 + 0.45 * wide[: ROWS + 1] / wide[ROWS])[:, None]
        middle = joint.grain.mean()
        us = middle + (joint.grain - middle)[None] * shrink
        vs = joint.down - (down[-1] - down) * 1000 / hairlook.HMM
        low = (y.max(1, keepdims=True) - y)[: ROWS + 1] * np.minimum(amp[: ROWS + 1], 1)[:, None]
        tone = 0.05 * np.exp(-down / 0.012)[:, None] + 0.10 * np.clip(low, 0, 1.2) * ss(0.02, 0.06, down)[:, None]
        for i in range(ROWS):
            for j in range(nt - 1):
                c = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
                f = tuple(int(idx[k]) for k in c)
                if len(set(f)) > 2:
                    self.faces.append(f)
                    self.corners += [(us[k], vs[k[0]], t[k[1]], share[k[0]], tone[k]) for k in c]
        if not apart:
            return
        # ---- where a border lies free one can look at the inner side: there the strip has one
        inner = net - normals(net) * 0.0014
        i0 = min(apart.values()) - 6
        for i in range(i0, ROWS + 1):
            for j in range(nt):
                # the free border itself stays one row
                if i <= apart.get(j, ROWS) or (i == ROWS and joint.points):
                    p: F64 = inner[i, j]
                    # it is held by its own strip alone and has the ink of a border
                    knot = Knot(strip.lock, i, down[i], share[i], -turn[i, j], p[2], (None, None), 0.0)
                    idx[i, j] = self._add(p, knot)
        for i in range(i0, ROWS):
            for j in range(nt - 1):
                c = ((i, j + 1), (i, j), (i + 1, j), (i + 1, j + 1))
                f = tuple(int(idx[k]) for k in c)
                if len(set(f)) == 4:
                    self.faces.append(f)
                    self.corners += [(us[k], vs[k[0]], 2 - t[k[1]], share[k[0]], 0.45) for k in c]

    def _join(self, number: int, name: str, e: Lock, net: F64, beyond: F64, xs: F64, beside: Beside) -> Joint:
        """the lock takes over from the skin: right below the rim it goes on as the skin would (`beyond`), then it finds
        to the form that it was drawn in"""
        long = STRIPS[number].long
        q = self.home[e.index]
        n, m = e.rows()
        nt = e.sec.upper
        ring: F64 = q.points[: n * m].reshape(n, m, 3)
        rim: F64 = net[-1]
        middle: F64 = rim[nt // 2]
        # the ring of the lock where the skin ends
        c = ring[:, :nt].mean(1)
        k0 = int(np.argmin(np.abs(c[:, 2] - middle[2]) + 0.3 * np.linalg.norm(c - middle, axis=1)))
        first = k0 * m
        turned = (ring[k0, nt - 1] - ring[k0, 0]).dot(rim[nt - 1] - rim[0]) < 0
        col = np.arange(nt)[::-1] if turned else np.arange(nt)
        heights: F64 = c[k0:, 2]
        down = way(c[k0:])
        w = ss(0.045 if long > 0.1 else 0.0, long, down)[:, None, None]
        old: F64 = ring[k0:, :nt].copy()
        # every column of the skin at the height that the ring has reached by then
        skin = np.concatenate([net[-1:], beyond[1:]])
        go = np.empty_like(old)
        for j in range(nt):
            # rising numbers, so that every height has one place
            falling = (
                np.asarray(np.maximum.accumulate(-skin[:, j, 2]), float) + np.arange(len(skin), dtype=float) * 1e-9
            )
            go[:, j] = read(-(skin[0, j, 2] + (heights - heights[0])), falling, skin[:, j])
        new = go * (1 - w) + old[:, col] * w
        d = np.empty_like(old)
        d[:, col] = new - old[:, col]
        # the underside goes along, wherever its columns lie
        j = np.interp(e.sec.x[nt:], e.sec.x[:nt], np.arange(nt))
        j0 = np.minimum(j.astype(int), nt - 2)
        under = d[:, j0] * (1 - (j - j0))[None, :, None] + d[:, j0 + 1] * (j - j0)[None, :, None]
        # near the skin it stays well below the furrows
        out = normals(new)
        out = (out[:, ::-1] if turned else out)[:, np.clip(np.round(j).astype(int), 0, nt - 1)]
        under = under - out * (0.0042 * ss(min(long, 0.06) + 0.012, 0.0, down))[:, None, None]
        q.points = q.points.copy()
        q.points[first : n * m] += np.concatenate([d, under], 1).reshape(-1, 3)
        dead = np.arange(len(q.points)) < first
        if name == "C2":  # what is left of its point under the strip beside it
            dead |= q.points[:, 2] < 1.5738
        q.drop(dead)
        # numbers of the material go on without a step
        q.hair = q.hair.copy()
        apart = np.minimum(np.linalg.norm(q.points - middle, axis=1), 1.0)
        q.hair[first:, 1] = (NUM + (DRIFT if number % 2 else -DRIFT) * apart)[first:]
        self.moved[name] = q.points.copy()
        # where a lock parts from its neighbour the ink begins as a hair line and not as a block
        q.ink = q.ink.copy()
        q.ink[first : n * m] *= (1 - ss(0.034, 0.004, down)[:, None] * ss(0.45, 0.85, np.abs(e.sec.x))[None]).ravel()
        # place of the ring on the strand maps, read off the faces of the upper side
        u, v = np.full(nt, math.nan), math.nan
        a = 0
        for f in q.faces:
            if all(i % m < nt for i in f if i < n * m):
                for k, i in enumerate(f):
                    if first <= i < first + nt:
                        u[i - first], v = q.strands[a + k].tolist()
            a += len(f)
        ok = np.isfinite(u)
        u = np.interp(np.arange(nt), np.where(ok)[0], u[ok])[col]
        t = (xs + 1) / 2
        self.holds[name] = Hold(
            # views: what hang() changes on one lock counts for the ones beside it
            weights={bone: w_[first : n * m : m] for bone, w_ in q.weights.items()},
            heights=heights,
            rim=float(middle[2]),
        )
        self.hanging.append(
            Hanging(
                lock=name,
                piece=q,
                first=first,
                columns=m,
                x=np.interp(e.sec.x, xs, t[::-1] if turned else t),
                down=down,
                beside=beside,
            )
        )
        return Joint([(e.index, first + int(i)) for i in col], u, v, float(q.hair[first, 0]))

    def held(self) -> dict[str, F64]:
        """how much every bone holds each point of the skin: borders go with both strips"""
        ws: dict[str, F64] = {}
        for i, k in enumerate(self.knots):
            a, b = _leaning(k.beside, k.x, 1.0)
            out: dict[str, float] = {}
            for name, f in ((k.lock, 1 - (a + b)), (k.beside[0], a), (k.beside[1], b)):
                if f > 1e-4:
                    for bone, x in self.holds[name].at(k.z).items():
                        out[bone] = out.get(bone, 0.0) + f * x
            for bone, x in out.items():
                if x > 1e-4:
                    ws.setdefault(bone, np.zeros(len(self.points)))[i] = x
        tot = np.zeros(len(self.points))
        for w in ws.values():
            tot += w
        return {bone: w / tot for bone, w in ws.items()}

    def hang(self) -> None:
        """below the rim the locks still go together with those beside them for a while"""
        for h in self.hanging:
            if not any(h.beside):
                continue
            ws = h.piece.weights
            for i, d in enumerate(h.down.tolist()):
                k = 1 - ss1(0.0, 0.060, d)
                if k <= 0:
                    break
                for j in range(h.columns):
                    v = h.first + i * h.columns + j
                    f = _leaning(h.beside, float(h.x[j]), k)
                    if f[0] + f[1] < 1e-3:
                        continue
                    now: dict[str, float] = {bone: w[v] for bone, w in ws.items() if w[v] > 1e-4}
                    mix = {bone: x * (1 - (f[0] + f[1])) for bone, x in now.items()}
                    for name, a in zip(h.beside, f):
                        if a > 1e-4:
                            for bone, x in self.holds[name].at(float(h.piece.points[v, 2])).items():
                                mix[bone] = mix.get(bone, 0.0) + a * x
                    # the order of this set is the order of the vertex groups
                    for bone in set(mix) | set(now):
                        ws.setdefault(bone, np.zeros(len(h.piece.points)))[v] = mix[bone]

    def piece(self) -> Piece:
        n = len(self.points)
        corners = np.array(self.corners, float)
        down = np.array([k.down for k in self.knots])
        row = np.array([k.row for k in self.knots], float)
        border = ss(0.45, 0.85, np.abs(2 * np.array([k.x for k in self.knots]) - 1))
        return Piece(
            points=np.array(self.points),
            faces=self.faces,
            weights=self.held(),
            strands=corners[:, :2],
            place=corners[:, 2:4],
            tone=corners[:, 4],
            ink=ss(0.014, 0.030, down) * (1 - ss(ROWS - 18, ROWS - 3, row) * border),
            hair=np.stack([np.array([k.share for k in self.knots]), np.full(n, NUM), np.full(n, 0.3)], 1),
            thin=np.zeros(n),
            turn=np.array([k.turn for k in self.knots]),
            melt=np.zeros(n),
            start=np.minimum(down, 0.1),
            light=np.zeros(n),
            lent=self.lent,
        )

def _smoothed(name: str, e: Lock, q: Piece) -> None:
    """the traced outline of a front lock has corners; its tip stays where it is"""
    n, m = e.rows()
    ring: F64 = q.points[: n * m].reshape(n, m, 3)
    for _ in range(CALM.get(name, 0)):
        ring[1:-1] += 0.25 * (ring[2:] + ring[:-2] - 2 * ring[1:-1])
    if name == "C2":  # its point goes on under the strip beside it
        q.points[:, 1] += 0.0004 * ss(1.586, 1.575, q.points[:, 2])
        # it narrows towards the border that lies under there, so no slit opens between the two
        c = ring.mean(1, keepdims=True)
        k = ss(1.5735, 1.5885, c[..., 2:])
        side = np.take_along_axis(ring, ring[..., :1].argmin(1)[:, None], 1)
        ring[:] = side + (ring - side) * (0.02 + 0.98 * k**0.8)

def _relief(strip: Strip, xs: F64, g: F64, wide: F64) -> F64:
    """millimetres: a strip is one soft body with a furrow at each border; broad ones have a second crest. g: rows, 1 at
    the rim; wide: metres across"""
    reach = np.clip(0.010 / np.maximum(wide, 1e-4), 0.30, 0.62)[:, None]  # half a furrow, share of the strip
    u = ((xs + 1) / 2)[None]
    y = -DEEP[strip.left] * np.where(u < reach, (1 - np.minimum(u / reach, 1) ** 2) ** 2, 0)
    y = y - DEEP[strip.right] * np.where(1 - u < reach, (1 - np.minimum((1 - u) / reach, 1) ** 2) ** 2, 0)
    for q in strip.crests:
        k = relief([Ridge(q.x, 1.0, (q.reach, q.reach))], np.minimum(g, 1)[:, None], xs[None])
        y = y + 0.8 * q.height * (k - 0.3) * np.clip(wide / 0.03, 0, 1)[:, None]
    return y

def _outside(b: Build) -> BVHTree:
    """the upper sides of all locks as they were drawn"""
    vs: list[F64] = []
    fs: Faces = []
    n = 0
    for e in b.named.values():
        if e.bag not in ("back", "fringe", "tight"):
            continue
        r, m = e.rows()
        c = e.sec.upper
        vs.append(b.points(e)[: r * m].reshape(r, m, 3)[:, :c].reshape(-1, 3))
        fs += [
            (n + i * c + j, n + i * c + j + 1, n + (i + 1) * c + j + 1, n + (i + 1) * c + j)
            for i in range(r - 1)
            for j in range(c - 1)
        ]
        n += r * c
    return BVHTree.FromPolygons(np.concatenate(vs).tolist(), fs)

def _make_way(b: Build, pieces: Pieces, skin: _Skin) -> None:
    """the other locks of the head give way to the skin"""
    rim = skin.rim()
    for name in GONE:
        q = pieces[b.named[name].bag][b.named[name].index]
        q.drop(np.ones(len(q.points), bool))
    for name in UNDER:
        q = pieces[b.named[name].bag][b.named[name].index]
        r, a, h = aim(q.points)
        z = h - rim(a)
        q.points = q.points - (q.points - C0) / r[:, None] * (0.0030 * ss(-22, -4, z))[:, None]
        if name == "L1d":  # its upper corner stays behind the edge of the panel
            q.points[:, 1] -= 0.0035 * ss(1.595, 1.632, q.points[:, 2]) * ss(-0.030, -0.014, q.points[:, 1])
        skin.moved[name] = q.points.copy()
        q.drop(z > 5.0)
    # the loose strands on it begin as a point
    for name in FINE:
        e = b.named[name]
        q = pieces["fringe"][e.index]
        n, m = e.rows()
        ring: F64 = q.points[: n * m].reshape(n, m, 3)
        c = ring.mean(1, keepdims=True)
        _, a, h = aim(c[:, 0])
        top = np.minimum(rim(a), 14.0) if name == "W0" else rim(a) - 2.0
        k = ss(0, 16, top - h)[:, None, None]
        q.points = q.points.copy()
        q.points[: n * m] = (c + (ring - c) * k).reshape(-1, 3)
        dead = np.zeros(len(q.points), bool)
        dead[: n * m] = np.repeat(k[:, 0, 0] <= 0, m)
        q.drop(dead)

def one(b: Build) -> dict[str, F64]:
    """put the skin in place of all that lies on the skull -> the points of the locks that hang on it or come out from
    under it, as they lie now"""
    pieces = {k: unpack(b.bags[k]) for k in ("back", "fringe", "tight")}
    home = pieces["back"]
    skin = _Skin(b, home)
    _make_way(b, pieces, skin)
    for strip in STRIPS:  # the locks of the front move over to the object of the back hair
        if strip.lock and (e := b.named[strip.lock]).bag != "back":
            home.append(pieces[e.bag][e.index])
            pieces[e.bag][e.index] = home[-1].moved_out()
            e.bag, e.index = "back", len(home) - 1
    for i in range(len(STRIPS)):
        skin.lay(i)
    # first the skin: it hangs on the locks as they were
    whole = skin.piece()
    skin.hang()
    home.append(whole)
    for k, q in pieces.items():
        pack(b.bags[k], q)
    say("HAIR one skin:", len(skin.faces), "faces")
    return skin.moved
