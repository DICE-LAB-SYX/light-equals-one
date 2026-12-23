from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import count, pairwise
import math
from typing import Final, Literal, NamedTuple, final

from blender.lib.kit import SUN_N, cursor_sun, pose_sun
from blender.lib.opus_lib import add_node, connect, emit, empty, fog, lin, new_mat, obj, sun as sun_light
from blender.shots import cathedral_tex, nave_geo, nave_mat, nx, water_fx, window2d
from blender.shots.banner_cloth import BLS, NXB, NXS, NZB, NZS, SNAP, banner_cache, snap_cache
from blender.shots.nave_geo import Cut, Mesh, Profile
from blender.shots.ndsl import G, X
from blender.shots.nx import NX, V, gn, use
from common import bl
from common.bl import driver, lamp, material_cycles, picked, put, scene, setup
from common.kinds import F32, F64, Floats, Ints, Row, Vec

import bpy
from mathutils import Matrix, Vector
import numpy as np

# points and faces of a piece
type Solid = tuple[F64, list[tuple[int, ...]]]
type Object = bpy.types.Object
# poses an object as it is so many frames after its kick
type Pose = Callable[[Object, float], None]
# a film of simulated water: folder, first and last frame
type Water = tuple[str, int, int]

W: Final[float] = 26.0
BAY: Final[float] = 15.0
NB: Final[int] = 13
H: Final[float] = 44.0
RISE: Final[float] = 17.0
NP: Final[int] = SUN_N  # petals, ribs, blades: 24, long and short in turn (never 16, see the end of FILM_BIBLE.md)
AX: Final[float] = 28.0
SPR: Final[float] = 26.35
PX: Final[float] = 46.0
ROD: Final[float] = 34.9
Z0_: Final[float] = -0.30
# aisle column line, springing of arcades and aisles, line of the outer strokes
BW: Final[float] = 4.6
BL: Final[float] = 20.0

def row(k: int) -> float:
    return 26.0 + BAY * k

def spring(t: float, resp: float, z: float) -> float:
    if t <= 0:
        return 0.0
    w = 2 * math.pi / resp
    wd = w * math.sqrt(1 - z * z)
    return 1 - math.exp(-z * w * t) * (math.cos(wd * t) + z * w / wd * math.sin(wd * t))

def rise(t: float) -> float:
    return spring(
        t=(t + 2.6) / 24, resp=0.55, z=0.70
    )  # a column: frame offset from its kick -> 0 under water .. 1 standing, 3 % too high in between

def slam(t: float, n: float = 7.0, p: float = 2.6) -> float:  # an arch: accelerates INTO its frame, stops dead, shivers
    return 0.0 if t <= -n else ((t + n) / n) ** p if t < 0 else 1 - 0.020 * math.exp(-t / 2.2) * math.sin(t * 1.9)

def prof(u: float | F64) -> F64:  # pointed arch, 0 at the crown .. 1 at the springing -> 1..0
    a = W / 2
    q = (a * a + RISE * RISE) / (2 * a)
    return np.sqrt(np.maximum(0, q * q - (a * np.abs(np.asarray(u, float)) - a + q) ** 2)) / RISE

def crown(u: float | F64, v: float | F64) -> F64:
    return H + RISE * prof(np.minimum(np.abs(np.asarray(u, float)), np.abs(np.asarray(v, float))))

# ---------------------------------------------------------------- mesh builder
@final
class MB:
    def __init__(self, h0: float = 0.0) -> None:
        self.verts: list[F64] = []
        self.faces: list[tuple[int, ...]] = []
        self.mats: list[int] = []
        self.uvs: list[F64] = []
        self.n: int = 0
        self.marks_a: list[F64] = []
        self.stones: list[F64] = []
        self.h0: float = h0
        self.r: np.random.Generator = np.random.default_rng(5)

    def add(
        self,
        v: F64 | Sequence[Row],
        fs: Sequence[Sequence[int]],
        m: int | Sequence[int] = 0,
        uv: Sequence[tuple[float, float]] | None = None,
        g: float | F64 = 0.0,
    ) -> MB:
        vs = np.asarray(v, float).reshape(-1, 3)
        self.verts.append(vs)
        self.marks_a.append(np.broadcast_to(np.asarray(g, float), (len(vs),)).copy())
        base = self.n
        self.stones.append(np.full(len(fs), self.r.random()))
        u = None if uv is None else np.asarray(uv, float)
        for i, f in enumerate(fs):
            self.faces.append(tuple(int(q) + base for q in f))
            self.mats.append(m if isinstance(m, int) else m[i])
            self.uvs.append(nave_geo.corner_uv(vs, np.asarray(f)[None]) if u is None else u[list(f)])
        self.n += len(vs)
        return self

    def solid(self, q: Solid, m: int) -> None:
        _ = self.add(q[0], q[1], m)

    def mesh(
        self, name: str, mats: Sequence[bpy.types.Material], angle: int = 32, attr: str | None = None
    ) -> bpy.types.Mesh:
        me = bpy.data.meshes.new(name)
        vs = np.concatenate(self.verts)
        me.from_pydata(vs.tolist(), [], self.faces)
        me.update()
        for m in mats:
            me.materials.append(m)
        bl.fill(me.polygons, "material_index", np.asarray(self.mats, np.int32))
        bl.fill(bl.uv(me, "UV"), "uv", np.concatenate(self.uvs).astype(np.float32).ravel())
        bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
        me.set_sharp_from_angle(angle=math.radians(angle))
        if attr:
            bl.fill(bl.layer(me, attr, "FLOAT", "POINT").data, "value", np.concatenate(self.marks_a).astype(np.float32))
        near = np.tile((9.0, 0.0, 0.25), (len(vs), 1))
        bl.fill(bl.layer(me, "A", "FLOAT_VECTOR", "POINT").data, "vector", near.astype("f4").ravel())
        high = np.stack([np.full(len(vs), 3.0), vs[:, 2] + self.h0, np.zeros(len(vs))], 1)
        bl.fill(bl.layer(me, "B", "FLOAT_VECTOR", "POINT").data, "vector", high.astype("f4").ravel())
        # see nave_geo.py
        bl.fill(bl.layer(me, "bid", "FLOAT", "FACE").data, "value", np.concatenate(self.stones).astype("f4"))
        return me

def spun(v: F64, rotz: float) -> F64:
    c, q = math.cos(rotz), math.sin(rotz)
    return np.stack([v[:, 0] * c - v[:, 1] * q, v[:, 0] * q + v[:, 1] * c, v[:, 2]], 1)

def rings(rs: Sequence[F64], cap: bool = True) -> Solid:
    """rings (list of (n,3)) -> vertices, faces"""
    n = len(rs[0])
    vs = np.concatenate([np.asarray(r, float) for r in rs])
    fs: list[tuple[int, ...]] = [
        (i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
        for i in range(len(rs) - 1)
        for k in range(n)
    ]
    if cap:
        fs += [tuple(range(n))[::-1], tuple((len(rs) - 1) * n + k for k in range(n))]
    return vs, fs

def torus(z0: float, z1: float, r: float, b: float, n: int = 8) -> list[tuple[float, float]]:
    return [
        (z0 + (z1 - z0) * (0.5 - 0.5 * math.cos(math.pi * i / n)), r + b * math.sin(math.pi * i / n))
        for i in range(n + 1)
    ]  # rounded moulding

def lathe(p: Profile, n: int = 48) -> Solid:
    a = np.arange(n) * 2 * math.pi / n
    return rings([np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1) for z, r in p])

def slab(
    z0: float, z1: float, hx: float, hy: float | None = None, b: float = 0.06, cx: float = 0.0, cy: float = 0.0
) -> Solid:
    """block with chamfered edges"""
    half = hy or hx
    q = [(1, 1, 0), (1, 1, 1), (-1, 1, 1), (-1, 1, 0), (-1, -1, 0), (-1, -1, 1), (1, -1, 1), (1, -1, 0)]

    def r(z: float, e: float) -> F64:
        return np.array(
            [(cx + sx * (hx - e - (b if k else 0)), cy + sy * (half - e - (0 if k else b)), z) for sx, sy, k in q]
        )

    return rings([r(z0, b), r(z0 + b, 0), r(z1 - b, 0), r(z1, b)])

def fluted(
    z0: float, z1: float, r0: float, r1: float, n: int = 16, depth: float = 0.105, end: float = 0.55, m: int = 9
) -> Solid:
    s_ = np.array([0, 0.13, 0.15, 0.22, 0.33, 0.5, 0.67, 0.78, 0.85, 0.87])
    a = ((np.arange(n)[:, None] + s_[None] - 0.5) * 2 * math.pi / n).ravel()
    x = np.clip((s_ - 0.5) / 0.36, -1, 1)
    d = np.where((s_ > 0.14) & (s_ < 0.86), np.sqrt(np.maximum(0, 1 - x * x)), 0)
    d = np.tile(d, n)
    rss: list[F64] = []
    zs: F64 = np.r_[
        z0,
        z0 + end * np.array([0.02, 0.25, 0.6, 1]),
        np.linspace(z0 + end, z1 - end, m)[1:-1],
        z1 - end * np.array([1, 0.6, 0.25, 0.02]),
        z1,
    ]
    for z in zs:
        e = min(1, min(z - z0, z1 - z) / end)
        e = math.sqrt(max(0, 1 - (1 - e) ** 2))
        rs = r0 + (r1 - r0) * (z - z0) / (z1 - z0)
        r = rs * (1 - depth * d * e)
        rss.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(len(a), z)], 1))
    return rings(rss, cap=False)

def corolla(
    p: Profile,
    fill: Sequence[float],
    n: int = NP,
    off: float = 0.0,
    nu: int = 9,
    edge: float = 0.20,
    alt: float = 0.80,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]], list[int]]:
    """n pointed petals along the profile p [(r,z)..], fill = part of the circumference per point; every other petal
    ends at `alt` of the length. returns vertices, faces, materials (gold rim = 1)"""
    ps = np.asarray(p, float)
    u = np.linspace(0, 1, len(ps))
    us = np.linspace(0, 1, nu)
    vs: list[tuple[float, float, float]] = []
    fs: list[tuple[int, int, int, int]] = []
    ms: list[int] = []
    line = [(np.interp(us * q, u, ps[:, 0]), np.interp(us * q, u, ps[:, 1])) for q in (1.0, alt)]
    sh = [(r, z, np.interp(us, u, fill) * math.pi * r / n) for r, z in line]
    s_ = np.array([-1, -1 + edge, -0.4, 0, 0.4, 1 - edge, 1])
    cup = 0.22
    for i in range(n):
        a = 2 * math.pi * (i + off) / n
        c, q = math.cos(a), math.sin(a)
        b = len(vs)
        r, z, w = sh[i % 2]
        for k in range(nu):
            for s in s_:
                rr = r[k] + cup * w[k] * s * s - 0.10 * w[k] * (abs(s) < 0.05)
                vs.append((rr * c - w[k] * s * q, rr * q + w[k] * s * c, z[k]))
        m = len(s_)
        for k in range(nu - 1):
            for j in range(m - 1):
                fs.append((b + k * m + j, b + k * m + j + 1, b + (k + 1) * m + j + 1, b + (k + 1) * m + j))
                ms.append(1 if j in (0, m - 2) else 0)
    return vs, fs, ms

def flower(r_: float, thick: float = 0.12, n: int = NP) -> Solid:
    """flat emblem facing +Z at the origin: slender pointed petals, long and short in turn, one long petal along +Y"""
    vs: list[tuple[float, float, float]] = []
    fs: list[tuple[int, ...]] = []
    for i in range(n):
        a = 2 * math.pi * i / n + math.pi / 2
        c, q = math.cos(a), math.sin(a)
        b = len(vs)
        l_ = 1.0 if i % 2 == 0 else 0.78
        z0 = 0.30 if i % 2 == 0 else 0.0
        for along, w, h in (
            (0.27, 0.020, 0.3),
            (0.45, 0.043, 0.9),
            (0.64, 0.052, 1.0),
            (0.82, 0.034, 0.8),
            (1.0, 0.002, 0.25),
        ):
            u = 0.27 + (along - 0.27) * (l_ - 0.27) / 0.73
            for s, k in ((-1, 0), (0, 1), (1, 0)):
                x = u * r_
                y = s * w * r_
                vs.append((x * c - y * q, x * q + y * c, thick * ((h if k else 0.12) + z0)))
        for k in range(4):
            for j in range(2):
                fs.append((b + k * 3 + j, b + (k + 1) * 3 + j, b + (k + 1) * 3 + j + 1, b + k * 3 + j + 1))
    v, f = lathe(
        p=[
            (0, 0.25 * r_),
            (thick * 0.9, 0.25 * r_),
            (thick * 1.6, 0.20 * r_),
            (thick * 2.1, 0.10 * r_),
            (thick * 2.2, 0.01 * r_),
        ],
        n=32,
    )
    b = len(vs)
    return np.concatenate([np.array(vs), v]), [*fs, *(tuple(k + b for k in g) for g in f)]

def turn(vs: F64, axis: Literal["X", "Y", "Z"], ang: float) -> F64:
    ms = np.array(Matrix.Rotation(ang, 3, axis))
    return vs @ ms.T

def sweep(ps: F64, ns: F64, prof2: Profile, side: Row = (0, 1, 0), cut: Cut | None = None) -> Solid:
    """profile [(w,d)] along ps: p + side*w + n*d ; cut=(point,normal) projects the last ring on a plane. returns
    vertices, faces"""
    ss = np.asarray(side, float)
    pr = np.asarray(prof2, float)
    rs: list[F64] = [p + pr[:, :1] * ss + pr[:, 1:] * n for p, n in zip(ps, ns)]
    if cut is not None:
        t: F64 = ps[-1] - ps[-2]
        t /= np.linalg.norm(t)
        c, n = np.asarray(cut[0], float), np.asarray(cut[1], float)
        rs[-1] = np.array([q + t * ((c - q).dot(n) / t.dot(n)) for q in rs[-1]])
    return rings(rs)

# moulded section: (across, height above the intrados), material per edge. 0 stone 1 black 2 gold
SEC: Final[list[tuple[float, float]]] = [
    (-0.36, 0),
    (-0.36, 0.22),
    (-0.50, 0.30),
    (-0.50, 0.42),
    (-0.58, 0.42),
    (-0.58, 0.52),
    (-0.74, 0.62),
    (-0.74, 1.16),
    (-0.62, 1.24),
    (0.62, 1.24),
    (0.74, 1.16),
    (0.74, 0.62),
    (0.58, 0.52),
    (0.58, 0.42),
    (0.50, 0.42),
    (0.50, 0.30),
    (0.36, 0.22),
    (0.36, 0),
]
SECM: Final[list[int]] = [0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0]

def plain_arch_half(
    span: float,
    rs: float,
    n: int = 16,
    k: float = 1.0,
    name: str = "arch_half",
    mats: Sequence[bpy.types.Material] = (),
) -> bpy.types.Mesh:
    """from the hinge (0,0,0) up to the crown (span/2,0,rs) in the XZ plane"""
    a = span / 2
    q = (a * a + rs * rs) / (2 * a)
    t1 = math.asin(rs / q) if q >= rs else math.pi / 2
    t = np.linspace(0, t1, n)
    x = q - q * np.cos(t)
    z = q * np.sin(t)
    ps = np.stack([x, 0 * x, z], 1)
    ns = np.stack([-np.cos(t), 0 * t, np.sin(t)], 1)
    s = [(w * k, d * k) for w, d in SEC]
    v, f = sweep(ps, ns, s, cut=((a, 0, 0), (1, 0, 0)))
    m = [*SECM * (n - 1), 0, 0]
    b = MB()
    _ = b.add(v, f, m)
    return b.mesh(name, mats)

# ---------------------------------------------------------------- materials
@dataclass(slots=True, frozen=True)
class Materials:
    stone: bpy.types.Material
    cell: bpy.types.Material
    black: bpy.types.Material
    gold: bpy.types.Material
    text: bpy.types.Material
    lamp: bpy.types.Material
    ban_black: bpy.types.Material
    ban_orange: bpy.types.Material
    ban_ivory: bpy.types.Material

    def masonry(self) -> list[bpy.types.Material]:
        """what the pieces are made of: 0 stone, 1 black, 2 gold"""
        return [self.stone, self.black, self.gold]

    def banners(self) -> list[bpy.types.Material]:
        """the banners of one row, from the west on"""
        return [self.ban_black, self.ban_orange, self.ban_black, self.ban_ivory, self.ban_orange]

_made: Final[list[Materials]] = []

def _glowing() -> bpy.types.Material:
    m, nt, o = new_mat("C_lamp")
    x = NX(nt)
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    connect(nt, b.outputs[0], o.inputs["Surface"])
    put(b.inputs["Base Color"], lin("#F3E7DA"))
    put(b.inputs["Roughness"], 0.5)
    connect(nt, x.attr("glow", "OBJECT").s, b.inputs["Emission Strength"])
    put(b.inputs["Emission Color"], lin("#FFE6C4"))
    material_cycles(m).emission_sampling = "NONE"
    return m

def materials() -> Materials:
    """names stay (S16 looks for them); what they are made of: nave_mat.py"""
    if _made and "C_stone" in bpy.data.materials:
        return _made[0]
    d = cathedral_tex.ensure()
    _made.clear()
    _made.append(
        Materials(
            stone=nave_mat.limestone("C_stone"),
            cell=nave_mat.limestone(
                name="C_cell",
                cols=("#CDB99E", "#E6D8C2", "#C2B7A6", "#D6B892"),
                cell=True,
                wet=False,
                damp=0.0,
                streak=0.45,
                soot=(43.0, 62.0, 0.75),
            ),
            black=nave_mat.black("C_black"),
            gold=nave_mat.gold("C_gold"),
            text=nave_mat.engraved("C_text", f"{d}/insc.png"),
            lamp=_glowing(),
            ban_black=nave_mat.velvet("C_ban_black", "#1B1211", "#D65A24", 0.16),
            ban_orange=nave_mat.velvet("C_ban_orange", "#A83A16", "#EBD9C6", 0.42),
            ban_ivory=nave_mat.velvet("C_ban_ivory", "#D9C7AE", "#B8431B", 0.46),
        )
    )
    return _made[0]

# ---------------------------------------------------------------- the pieces
def text_quad(b: MB, p0: F64, ex: F64, ez: F64, r: int, half: bool = False, m: int = 3) -> None:
    """inscription row r of the atlas on the quad p0, p0+ex, +ez"""
    v0, v1 = 1 - (r + 1) / 16 + 0.004, 1 - r / 16 - 0.004
    u0, u1 = (0.25, 0.75) if half else (0, 1)
    _ = b.add([p0, p0 + ex, p0 + ex + ez, p0 + ez], [(0, 1, 2, 3)], m, uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

def plain_column(name: str = "C_column") -> bpy.types.Mesh:
    """pier of 44 m, foot at the origin: black plinth with inscription, fluted, one long gold stroke on each face,
    flower capital with long and short petals"""
    b = MB()
    b.solid(slab(-1.2, 0.98, 2.36, b=0.07), 1)
    b.solid(slab(0.98, 1.07, 2.22, b=0.02), 2)
    b.solid(slab(1.07, 1.42, 2.10, b=0.05), 0)
    for i in range(4):
        a = i * math.pi / 2

        def e(x: float, y: float, z: float) -> F64:
            return np.array([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z])

        text_quad(b, e(-2.20, -2.364, 0.47), e(4.40, 0, 0), e(0, 0, 0.1375 * 2), 12 + i, half=True)
        for z in (0.40, 0.79):
            line = slab(z, z + 0.022, 2.24, 0.006, b=0.002, cy=-2.366)
            b.solid((spun(line[0], a), line[1]), 2)
    b.solid(lathe(torus(1.42, 1.92, 1.86, 0.26, 10), 64), 0)
    b.solid(lathe([(1.90, 1.80), (1.98, 1.82), (1.98, 1.72)]), 2)
    b.solid(
        q=lathe(
            p=[
                (1.98, 1.74),
                (2.02, 1.68),
                (2.10, 1.63),
                (2.20, 1.62),
                (2.28, 1.66),
                (2.32, 1.72),
                *torus(2.32, 2.62, 1.66, 0.17, 8),
            ],
            n=64,
        ),
        m=0,
    )
    b.solid(lathe([(2.62, 1.60), (2.70, 1.62), (2.72, 1.52)]), 2)
    b.solid(lathe([(2.72, 1.50), (2.9, 1.44), (3.2, 1.42)]), 0)

    def shaft(z0: float, z1: float, r0: float, r1: float, strokes: bool = True) -> None:
        b.solid(fluted(z0, z1, r0, r1), 0)
        if strokes:
            for i in range(4):
                a = i * math.pi / 2
                q = slab(z0 + 1.0, z1 - 1.0, 0.03, 0.055, b=0.008)
                v_all = q[0].copy()
                k = (v_all[:, 2] - z0) / (z1 - z0)
                v_all[:, 0] += (r0 + (r1 - r0) * k) * (1 - 0.105) + 0.005
                _ = b.add(spun(v_all, a), q[1], 2)

    shaft(3.2, 13.4, 1.42, 1.36)
    b.solid(lathe([(13.4, 1.40), (13.46, 1.52), (13.6, 1.55), (13.74, 1.52), (13.8, 1.40)]), 1)
    b.solid(lathe([(13.36, 1.38), (13.36, 1.46), (13.42, 1.46), (13.42, 1.38)]), 2)
    b.solid(lathe([(13.78, 1.38), (13.78, 1.46), (13.84, 1.46), (13.84, 1.38)]), 2)
    shaft(13.84, 24.6, 1.36, 1.30)
    # the lower flower: springing of arcades and aisles
    b.solid(lathe([(24.6, 1.32), (24.66, 1.44), (24.78, 1.44), (24.84, 1.32)]), 2)
    b.solid(lathe([(24.84, 1.28), (25.4, 1.34), (25.9, 1.5)]), 0)
    vs, fs, ms = corolla(
        p=[(1.30, 24.86), (1.42, 25.3), (1.72, 25.72), (2.10, 25.92), (2.24, 25.80)], fill=[1.0, 0.98, 0.86, 0.55, 0.02]
    )
    _ = b.add(vs, fs, [2 if q else 0 for q in ms])
    b.solid(lathe([(25.88, 1.62), (25.92, 1.80), (26.28, 1.80), (26.32, 1.70)], 16), 1)
    b.solid(lathe([(26.28, 1.68), (26.28, 1.84), (26.35, 1.84), (26.35, 1.3)], 16), 2)
    shaft(26.35, 37.5, 1.24, 1.14)
    # the great capital: two crowns of twenty-four petals
    b.solid(lathe([(37.5, 1.16), (37.56, 1.30), (37.74, 1.30), (37.8, 1.16)]), 2)
    b.solid(lathe([(37.8, 1.12), (39.6, 1.22), (41.2, 1.7), (42.2, 2.3)]), 0)
    vs, fs, ms = corolla(
        p=[(1.16, 37.85), (1.32, 38.7), (1.66, 39.5), (2.12, 39.95), (2.34, 39.80)],
        fill=[1.0, 0.98, 0.9, 0.55, 0.02],
        off=0.5,
    )
    _ = b.add(vs, fs, [2 if q else 0 for q in ms])
    vs, fs, ms = corolla(
        p=[(1.18, 37.9), (1.36, 39.4), (1.78, 40.8), (2.50, 41.85), (3.05, 42.05), (3.22, 41.78)],
        fill=[1.0, 1.0, 0.98, 0.82, 0.42, 0.02],
        nu=11,
    )
    _ = b.add(vs, fs, [2 if q else 0 for q in ms])
    b.solid(slab(42.15, 42.25, 2.42, b=0.02), 2)
    b.solid(slab(42.25, 43.02, 2.50, b=0.07), 1)
    b.solid(slab(43.02, 43.12, 2.42, b=0.02), 2)
    b.solid(slab(43.12, 44.0, 2.06, b=0.08), 0)
    v, f = lathe([(0, 0.075), (6.15, 0.06), (6.2, 0.12), (6.35, 0.14), (6.5, 0.10), (6.62, 0.01)], 12)
    v = turn(v, "Y", -math.pi / 2) + np.array([-1.0, 0, ROD])
    _ = b.add(v, f, 2)
    b.solid(lathe([(ROD - 0.32, 1.17), (ROD - 0.28, 1.34), (ROD + 0.28, 1.34), (ROD + 0.32, 1.17)], 24), 2)
    fv, ff = flower(0.36, 0.05)
    for i in range(4):
        q = turn(turn(fv, "X", math.pi / 2), "Z", i * math.pi / 2)
        q = q + np.array([math.sin(i * math.pi / 2) * 2.5, -math.cos(i * math.pi / 2) * 2.5, 42.63])
        _ = b.add(q, ff, 2)
    m_ = materials()
    return b.mesh(name, [*m_.masonry(), m_.text])

def plain_aisle_column(name: str = "C_aisle") -> bpy.types.Mesh:
    b = MB()
    b.solid(slab(-1.2, 0.70, 1.55, b=0.06), 1)
    b.solid(slab(0.70, 0.76, 1.46, b=0.015), 2)
    b.solid(
        q=lathe(
            [
                (0.76, 1.40),
                (0.80, 1.43),
                *torus(0.80, 1.14, 1.24, 0.20, 8)[4:],
                (1.18, 1.16),
                (1.28, 1.10),
                (1.36, 1.12),
                *torus(1.38, 1.62, 1.08, 0.12, 6),
                (1.66, 1.0),
            ]
        ),
        m=0,
    )
    b.solid(fluted(1.66, 12.6, 0.95, 0.90), 0)
    b.solid(lathe([(12.6, 0.92), (12.66, 1.02), (12.9, 1.02), (12.96, 0.92)]), 1)
    b.solid(fluted(12.96, 23.3, 0.90, 0.84), 0)
    b.solid(lathe([(23.3, 0.86), (23.35, 0.96), (23.5, 0.96), (23.55, 0.86)]), 2)
    b.solid(lathe([(23.5, 0.82), (24.6, 0.95), (25.6, 1.4)]), 0)
    v, f, ms = corolla(
        p=[(0.86, 23.6), (1.0, 24.5), (1.35, 25.25), (1.85, 25.55), (2.0, 25.38)], fill=[1.0, 0.99, 0.9, 0.5, 0.02]
    )
    _ = b.add(v, f, [2 if q else 0 for q in ms])
    b.solid(slab(25.55, 26.1, 1.62, b=0.05), 1)
    b.solid(slab(26.1, 26.17, 1.55, b=0.015), 2)
    b.solid(slab(26.17, 26.35, 1.40, b=0.04), 0)
    for i in range(4):
        q = slab(3.0, 22.0, 0.022, 0.045, b=0.006)
        v = q[0].copy()
        v[:, 0] += 0.80
        _ = b.add(spun(v, i * math.pi / 2), q[1], 2)
    return b.mesh(name, materials().masonry())

def plain_pylon(name: str = "C_pylon") -> bpy.types.Mesh:
    """the pure stroke: 62 m, slightly tapered, a line of gold on each face"""
    b = MB()

    def r(z: int, h: float) -> F64:
        return np.array([(h, h, z), (-h, h, z), (-h, -h, z), (h, -h, z)])

    v, f = rings([r(-1, 0.95), r(61, 0.62), r(62, 0.40)])
    _ = b.add(v, f, 0)
    b.solid(slab(-1.2, 1.0, 1.5, b=0.08), 1)
    for i in range(4):
        v, f = rings(
            [
                np.array([(-0.07, -y - 0.015, z), (0.07, -y - 0.015, z), (0.07, -y + 0.03, z), (-0.07, -y + 0.03, z)])
                for z, y in ((3, 0.95 - 0.33 * 4 / 62), (59, 0.95 - 0.33 * 60 / 62))
            ]
        )
        _ = b.add(spun(v, i * math.pi / 2), f, 2)
    return b.mesh(name, materials().masonry())

# arcade arch between two piers
ASPAN: Final[float] = BAY - 2 * 1.42
ARISE: Final[float] = 7.6

def plain_gallery(name: str = "C_gallery") -> bpy.types.Mesh:
    """above one arcade arch: harp strings in the spandrels, black string course with inscription, a row of upright
    strokes. origin on the arcade line at z=0, Y along the nave, nave side = -X"""
    b = MB()
    a = ASPAN / 2
    q = (a * a + ARISE * ARISE) / (2 * a)
    for y in np.arange(-5.9, 5.95, 0.59):
        z = SPR + math.sqrt(max(0, (q + 1.22) ** 2 - (abs(y) - a + q) ** 2))
        if z < 34.55:
            b.solid(slab(z - 0.12, 35.0, 0.05, 0.05, b=0.012, cy=y), 0 if round(y / 0.59) % 2 else 2)
    b.solid(slab(34.95, 35.02, 0.80, 6.3, b=0.012), 2)
    b.solid(slab(35.02, 35.62, 0.74, 6.3, b=0.03), 1)
    b.solid(slab(35.62, 35.70, 0.84, 6.3, b=0.012), 2)
    text_quad(b, np.array([-0.745, 6.2, 35.12]), np.array([0, -12.4, 0]), np.array([0, 0, 0.39]), 5)
    text_quad(b, np.array([0.745, -6.2, 35.12]), np.array([0, 12.4, 0]), np.array([0, 0, 0.39]), 7)
    for y in np.arange(-6.15, 6.2, 0.41):
        b.solid(slab(35.70, 36.62, 0.028, 0.028, b=0.006, cx=-0.62, cy=y), 0)
    b.solid(slab(36.60, 36.72, 0.09, 6.3, b=0.02, cx=-0.62), 2)
    n = 15
    ys = np.linspace(-5.85, 5.85, n)
    sp = ys[1] - ys[0]
    for y in ys:
        v, f = lathe([(35.7, 0.17), (35.95, 0.17), (36.0, 0.105), (41.25, 0.095), (41.3, 0.15), (41.55, 0.17)], 10)
        v = v + np.array([0, y, 0])
        _ = b.add(v, f, 0)
    aa = sp / 2
    rr = 0.95
    qq = (aa * aa + rr * rr) / (2 * aa)
    t = np.linspace(0, math.asin(min(1, rr / qq)), 7)
    for y in ys[:-1]:
        for s in (0, 1):
            x = qq - qq * np.cos(t)
            zs = 41.5 + qq * np.sin(t)
            y_ = (y + x) if s == 0 else (y + sp - x)
            ps = np.stack([0 * t, y_, zs], 1)
            ns = np.stack([0 * t, -np.cos(t) * (1 if s == 0 else -1), np.sin(t)], 1)
            vs, fs = sweep(
                ps=ps,
                ns=ns,
                prof2=[(-0.13, 0), (-0.13, 0.16), (0.13, 0.16), (0.13, 0)],
                side=(1, 0, 0),
                cut=((0, y + sp / 2, 0), (0, 1, 0)),
            )
            _ = b.add(vs, fs, 0)
    b.solid(slab(42.55, 42.63, 0.52, 6.3, b=0.012), 2)
    b.solid(slab(42.63, 43.45, 0.46, 6.3, b=0.05), 0)
    b.solid(slab(43.45, 43.55, 0.60, 6.3, b=0.012), 2)
    m_ = materials()
    return b.mesh(name, [*m_.masonry(), m_.text])

def plain_keystone(name: str = "C_key") -> bpy.types.Mesh:
    b = MB()
    v, f = rings(
        [
            np.array([(sx * 0.80, sy * w, z) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
            for z, w in ((-0.35, 0.34), (1.62, 0.62))
        ]
    )
    _ = b.add(v, f, 1)
    fv, ff = flower(0.50, 0.09)
    for i in (0, 1):
        q = turn(turn(fv, "X", math.pi / 2), "Z", math.pi / 2 if i == 0 else -math.pi / 2) + np.array(
            [0.80 if i == 0 else -0.80, 0, 0.75]
        )
        _ = b.add(q, ff, 2)
    return b.mesh(name, materials().masonry())

RSEC: Final[list[tuple[float, float]]] = [
    (-0.30, -0.95),
    (-0.30, -0.80),
    (-0.44, -0.72),
    (-0.44, -0.62),
    (-0.62, -0.50),
    (-0.62, 0.0),
    (0.62, 0.0),
    (0.62, -0.50),
    (0.44, -0.62),
    (0.44, -0.72),
    (0.30, -0.80),
    (0.30, -0.95),
]
RSECM: Final[list[int]] = [0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2]

def plain_rib_half(name: str = "C_rib", n: int = 22) -> bpy.types.Mesh:
    """transverse rib: hinge = springing (0,0,0), crown at (13,0,17)"""
    u = np.sin(np.linspace(0, 1, n) * math.pi / 2)
    u = 1 - u
    x = (1 - u) * W / 2
    z = RISE * prof(u)
    ps = np.stack([x, 0 * x, z], 1)
    ts = _along(ps)
    ns = np.stack([-ts[:, 2], 0 * x, ts[:, 0]], 1)
    v, f = sweep(ps, ns, RSEC, cut=((W / 2, 0, 0), (1, 0, 0)))
    b = MB()
    _ = b.add(v, f, [*RSECM * (n - 1), 0, 0])
    return b.mesh(name, materials().masonry())

def plain_star(name: str = "C_star") -> bpy.types.Mesh:
    """twenty-four ribs of one bay leaving the boss like rays; origin = centre of the bay on the floor; attribute g = 0
    at the boss .. 1 at the end"""
    b = MB()
    es = [
        (math.cos(q) / max(abs(math.cos(q)), abs(math.sin(q))), math.sin(q) / max(abs(math.cos(q)), abs(math.sin(q))))
        for q in (2 * math.pi * j / NP for j in range(NP))
    ]
    for j, (eu, ev) in enumerate(es):
        s = np.linspace(0.075, 1, 15)
        u, v = eu * s, ev * s
        ps = np.stack([u * W / 2, v * BAY / 2, crown(u, v) - 0.02], 1)
        d = np.array([eu * W / 2, ev * BAY / 2, 0])
        d /= np.linalg.norm(d)
        side = np.array([-d[1], d[0], 0])
        ts = _along(ps)
        ns = np.cross(ts, side)
        ns *= np.sign(ns[:, 2:] + 1e-9)
        k = 1.0 if j % 6 == 3 else 0.60 if j % 3 == 0 else 0.40
        sec = [
            (-0.10 * k, -0.62 * k),
            (-0.16 * k, -0.50 * k),
            (-0.30 * k, -0.36 * k),
            (-0.30 * k, 0),
            (0.30 * k, 0),
            (0.30 * k, -0.36 * k),
            (0.16 * k, -0.50 * k),
            (0.10 * k, -0.62 * k),
        ]
        vs, fs = sweep(ps, ns, sec, side=side)
        mm = [2, 0, 0, 0, 0, 0, 2, 2]
        _ = b.add(vs, fs, [*mm * 14, 0, 0], g=np.repeat(s, 8))
    z = float(crown(0, 0)) - 0.55
    v, f = lathe([(0, 0.3), (0.12, 1.18), (0.45, 1.25), (0.5, 1.0)], 32)
    _ = b.add(v + np.array([0, 0, z]), f, 1)
    fv, ff = flower(1.12, 0.14)
    q = turn(fv, "X", math.pi) + np.array([0, 0, z + 0.10])
    _ = b.add(q, ff, 2)
    return b.mesh(name, materials().masonry(), attr="g")

def plain_cells(name: str = "C_cells", ns: int = 14, nv: int = 9) -> bpy.types.Mesh:
    """webs of one bay as separate stones; attribute g = order of laying: 0 at the walls .. 1 at the boss"""
    b = MB()
    vs = np.linspace(0.05, 1, nv + 1) ** 0.9
    ss = np.linspace(-1, 1, ns + 1)
    for web in range(4):
        for i in range(nv):
            for j in range(ns):
                qs: list[tuple[float, float, float]] = []
                for s, v in ((ss[j], vs[i]), (ss[j + 1], vs[i]), (ss[j + 1], vs[i + 1]), (ss[j], vs[i + 1])):
                    m, sd = v, s * v
                    u_, v_ = ((sd, m), (sd, -m), (m, sd), (-m, sd))[web]
                    qs.append((u_ * W / 2, v_ * BAY / 2, float(crown(u_, v_))))
                f = (0, 1, 2, 3) if web in (1, 2) else (3, 2, 1, 0)
                _ = b.add(
                    v=qs,
                    fs=[f],
                    m=0,
                    uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
                    g=1 - (vs[i] + vs[i + 1]) / 2 + 0.02 * ((i * 7 + j * 13 + web * 5) % 5 - 2),
                )
    return b.mesh(name, [materials().cell], attr="g")

def lance(name: str = "C_lance") -> bpy.types.Mesh:
    b = MB()
    b.solid(lathe([(-0.4, 0.24), (0.06, 0.24), (0.09, 0.18)], 20), 1)
    b.solid(lathe([(0.09, 0.16), (0.12, 0.16), (0.14, 0.03)], 20), 2)
    b.solid(slab(0.12, 2.7, 0.028, b=0.006), 2)
    b.solid(slab(2.7, 2.76, 0.075, b=0.01), 2)
    b.solid(slab(2.76, 5.2, 0.045, b=0.008), 3)
    b.solid(slab(5.2, 5.26, 0.075, b=0.01), 2)
    m_ = materials()
    return b.mesh(name, [*m_.masonry(), m_.lamp])

# R = tip of the long petals. Seen from the last camera of S07 (0,74,11.5) the sun stands exactly in it. Outlines
# shared with the glass of the window: window2d.petal_edge
ROSE_R: Final[float] = 11.0
ROSE_Y: Final[float] = row(NB - 1) + 2.4
ROSE_Z: Final[float] = 34.0

def plain_rose_ring(name: str = "C_rose_ring") -> bpy.types.Mesh:
    b = MB()

    def ring(r0: float, r1: float, d: float, m: int) -> None:
        n = 144
        a = np.arange(n) * 2 * math.pi / n
        q = [(r0, -d), (r0, d), (r1, d), (r1, -d)]
        vs = np.concatenate([np.stack([r * np.cos(a), np.full(n, y), r * np.sin(a)], 1) for r, y in q])
        fs = [
            (k * n + i, k * n + (i + 1) % n, ((k + 1) % 4) * n + (i + 1) % n, ((k + 1) % 4) * n + i)
            for k in range(4)
            for i in range(n)
        ]
        _ = b.add(vs, fs, m)

    ring(11.09, 11.21, 0.56, 2)
    ring(11.21, 11.78, 0.48, 1)
    ring(11.78, 11.92, 0.76, 2)
    ring(11.92, 12.6, 0.68, 0)
    return b.mesh(name, materials().masonry())

def _bars(kind: str, bar: Callable[[F64, float, float, int], None]) -> None:
    """the bars of one petal: line, half width, half depth, material (0 stone, 2 gold)"""
    r0_ = 11.12
    e = window2d.petal_edge(kind) * ROSE_R
    q: F64 = np.r_[0, np.cumsum(np.hypot(*np.diff(e, axis=0).T))]
    u = np.linspace(0, float(q[-1]), 17)
    e = np.stack([np.interp(u, q, e[:, 0]), np.interp(u, q, e[:, 1])], 1)
    for sg in (1, -1):
        ps = np.stack([e[:, 1] - r0_, 0 * e[:, 0], sg * (e[:, 0] + 0.085)], 1)
        ps[-1, 2] = 0
        bar(ps, 0.165, 0.38, 0)
        bar(ps, 0.055, 0.47, 2)
    if kind == "S":  # a short upright stroke holds it on the rim
        tip = window2d.KIND["S"].tip * ROSE_R
        stroke = np.array([(0, 0, 0), ((tip - r0_) * 0.5, 0, 0), (tip - r0_, 0, 0)], float)
        bar(stroke, 0.130, 0.36, 0)
        bar(stroke, 0.045, 0.46, 2)
    a = np.linspace(-math.pi / NP, math.pi / NP, 6)
    rh = (window2d.RH + window2d.R0) / 2 * ROSE_R
    bar(np.stack([rh * np.cos(a) - r0_, 0 * a, rh * np.sin(a)], 1), (window2d.R0 - window2d.RH) / 2 * ROSE_R, 0.42, 0)
    r1 = window2d.RH * ROSE_R + 0.05
    bar(np.stack([r1 * np.cos(a) - r0_, 0 * a, r1 * np.sin(a)], 1), 0.05, 0.50, 2)

def _along(ps: F64) -> F64:
    """direction of a line at each of its points"""
    ts: F64 = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    return ts

def plain_rose_blade(kind: str = "L", name: str = "C_rose_blade") -> bpy.types.Mesh:
    """one of the 24 petals of the tracery ('L' long, 'S' short), hinged on the rim: origin on the rim, pointing to the
    centre along -X"""
    b = MB()

    def bar(ps: F64, w: float, d: float, m: int) -> None:
        ts = _along(ps)
        ns = np.stack([-ts[:, 2], 0 * ts[:, 0], ts[:, 0]], 1)
        b.solid(sweep(ps, ns, [(-d, -w), (-d, w), (d, w), (d, -w)]), m)

    _bars(kind, bar)
    return b.mesh(name + "_" + kind, materials().masonry())

# ----------------------------------------------------------------
# the same pieces as a mason would leave them (nave_geo.py). me['lines'] = the plain piece, whose edges are what S16,
# S18 and S20 draw
FINE: Final[bool] = True

def _plain(name: str, make: Callable[[str], bpy.types.Mesh]) -> bpy.types.Mesh:
    """plain twin, built when it is needed"""
    return bl.find(bpy.data.meshes, name) or make(name)

@final
class plain_lines:
    """with plain_lines(objects): their meshes are the plain ones, so that peel.scene_edges sees clean edges"""

    def __init__(self, objs: Sequence[Object]) -> None:
        self.o: list[Object] = [o for o in objs if o.type == "MESH" and bl.mesh(o).get("lines")]
        self.k: list[bpy.types.Mesh] = []

    def __enter__(self) -> None:
        self.k = [bl.mesh(o) for o in self.o]
        for o, m in zip(self.o, self.k):
            o.data = LINES[m["lines"]]()
        bl.refresh()

    def __exit__(self, *_a: object) -> None:
        for o, m in zip(self.o, self.k):
            o.data = m
        bl.refresh()

LINES: Final[dict[str, Callable[[], bpy.types.Mesh]]] = {
    "C_column_l": lambda: _plain("C_column_l", plain_column),
    "C_aisle_l": lambda: _plain("C_aisle_l", plain_aisle_column),
    "C_pylon_l": lambda: _plain("C_pylon_l", plain_pylon),
    "C_arc_l": lambda: _plain("C_arc_l", lambda n: plain_arch_half(ASPAN, ARISE, name=n, mats=materials().masonry())),
    "C_rib_l": lambda: _plain("C_rib_l", plain_rib_half),
    "C_star_l": lambda: _plain("C_star_l", plain_star),
    "C_key_l": lambda: _plain("C_key_l", plain_keystone),
    "C_cells_l": lambda: _plain("C_cells_l", plain_cells),
    "C_gallery_l": lambda: _plain("C_gallery_l", plain_gallery),
}

def ring_(ms: Mesh, p: Profile, m: int = 2, seed: int = 0) -> Mesh:
    return nave_geo.turned(ms, p, m, n=96, chip=0.35 if m == 2 else 1.0, rough=0.0012, seed=seed)

def column(name: str = "C_column", v: int = 0) -> bpy.types.Mesh:
    """pier of 44 m, foot at the origin: black plinth with the inscription, drums of four stones, a gilt reed in the
    middle of each face, collars of black stone, flower capital with long and short petals. v 0-2: three different
    piers"""
    n0 = f"{name}_{v}" if v else name
    if n0 in bpy.data.meshes:
        return bpy.data.meshes[n0]
    ms = nave_geo.Mesh(100 + v)
    s = v * 977

    _ = nave_geo.block(ms, -1.2, 0.98, 2.36, b=0.07, m=1, seed=s + 1)
    _ = nave_geo.block(ms, 0.98, 1.07, 2.22, b=0.02, m=2, seed=s + 2, chip=0.25)
    _ = nave_geo.block(ms, 1.07, 1.42, 2.10, b=0.05, m=0, seed=s + 3, seg=2)
    for i in range(4):
        a = i * math.pi / 2

        def e(x: float, y: float, z: float) -> F64:
            return np.array([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z])

        r = 12 + i
        p0, ex, ez = e(-2.20, -2.366, 0.47), e(4.40, 0, 0), e(0, 0, 0.1375 * 2)
        v0, v1 = 1 - (r + 1) / 16 + 0.004, 1 - r / 16 - 0.004
        _ = ms.add(
            v=[p0, p0 + ex, p0 + ex + ez, p0 + ez],
            fs=[(0, 1, 2, 3)],
            m=3,
            uv=[(0.25, v0), (0.75, v0), (0.75, v1), (0.25, v1)],
        )
        for z in (0.40, 0.79):
            vs, fs = slab(z, z + 0.022, 2.24, 0.006, b=0.002, cy=-2.366)
            _ = ms.add(spun(vs, a), fs, 2, ed=0.2)
    _ = nave_geo.turned(ms, nave_geo.torus(1.42, 1.92, 1.86, 0.26, 10), 0, seed=s + 4, seg=4)
    _ = ring_(ms, [(1.90, 1.80), (1.98, 1.82), (1.98, 1.72)], seed=s + 5)
    _ = nave_geo.turned(
        ms=ms,
        p=[
            (1.98, 1.74),
            (2.02, 1.68),
            (2.10, 1.63),
            (2.20, 1.62),
            (2.28, 1.66),
            (2.32, 1.72),
            *nave_geo.torus(2.32, 2.62, 1.66, 0.17, 8),
        ],
        m=0,
        seed=s + 6,
        seg=4,
    )
    _ = ring_(ms, [(2.62, 1.60), (2.70, 1.62), (2.72, 1.52)], seed=s + 7)
    _ = nave_geo.turned(ms, [(2.72, 1.50), (2.9, 1.44), (3.2, 1.42)], 0, seed=s + 8)

    def shaft(z0: float, z1: float, r0: float, r1: float, k: int) -> None:
        j = nave_geo.shaft(ms, z0, z1, r0, r1, seed=s + 20 + k)

        def x(z: F64) -> F64:
            return (r0 + (r1 - r0) * (z - z0) / (z1 - z0)) * (1 - 0.105) - 0.006

        for i in range(4):
            nave_geo.bead(ms, z0 + 1.0, z1 - 1.0, 0.060, x, i * math.pi / 2, seed=s + 30 + k * 4 + i, joints=j)

    shaft(3.2, 13.4, 1.42, 1.36, 0)
    _ = nave_geo.turned(ms, [(13.4, 1.40), (13.46, 1.52), (13.6, 1.55), (13.74, 1.52), (13.8, 1.40)], 1, seed=s + 9)
    _ = ring_(ms, [(13.36, 1.38), (13.36, 1.46), (13.42, 1.46), (13.42, 1.38)])
    _ = ring_(ms, [(13.78, 1.38), (13.78, 1.46), (13.84, 1.46), (13.84, 1.38)])
    shaft(13.84, 24.6, 1.36, 1.30, 1)
    _ = ring_(ms, [(24.6, 1.32), (24.66, 1.44), (24.78, 1.44), (24.84, 1.32)])
    _ = nave_geo.turned(ms, [(24.84, 1.28), (25.4, 1.34), (25.9, 1.5)], 0, seed=s + 10)
    nave_geo.petals(
        ms=ms,
        p=[(1.30, 24.86), (1.42, 25.3), (1.72, 25.72), (2.10, 25.92), (2.24, 25.80)],
        fill=[1.0, 0.98, 0.86, 0.55, 0.02],
        nu=9,
        seed=s + 11,
    )
    _ = nave_geo.turned(ms, [(25.88, 1.62), (25.92, 1.80), (26.28, 1.80), (26.32, 1.70)], 1, seed=s + 12, n=64)
    _ = ring_(ms, [(26.28, 1.68), (26.28, 1.84), (26.35, 1.84), (26.35, 1.3)])
    shaft(26.35, 37.5, 1.24, 1.14, 2)
    _ = ring_(ms, [(37.5, 1.16), (37.56, 1.30), (37.74, 1.30), (37.8, 1.16)])
    _ = nave_geo.turned(ms, [(37.8, 1.12), (39.6, 1.22), (41.2, 1.7), (42.2, 2.3)], 0, seed=s + 13)
    nave_geo.petals(
        ms=ms,
        p=[(1.16, 37.85), (1.32, 38.7), (1.66, 39.5), (2.12, 39.95), (2.34, 39.80)],
        fill=[1.0, 0.98, 0.9, 0.55, 0.02],
        off=0.5,
        nu=9,
        seed=s + 14,
    )
    nave_geo.petals(
        ms=ms,
        p=[(1.18, 37.9), (1.36, 39.4), (1.78, 40.8), (2.50, 41.85), (3.05, 42.05), (3.22, 41.78)],
        fill=[1.0, 1.0, 0.98, 0.82, 0.42, 0.02],
        nu=12,
        seed=s + 15,
    )
    _ = nave_geo.block(ms, 42.15, 42.25, 2.42, b=0.02, m=2, seed=s + 16, chip=0.25)
    _ = nave_geo.block(ms, 42.25, 43.02, 2.50, b=0.07, m=1, seed=s + 17)
    _ = nave_geo.block(ms, 43.02, 43.12, 2.42, b=0.02, m=2, seed=s + 18, chip=0.25)
    _ = nave_geo.block(ms, 43.12, 44.0, 2.06, b=0.08, m=0, seed=s + 19, seg=2)
    v_, f = lathe([(0, 0.075), (6.15, 0.06), (6.2, 0.12), (6.35, 0.14), (6.5, 0.10), (6.62, 0.01)], 12)
    v_ = turn(v_, "Y", -math.pi / 2) + np.array([-1.0, 0, ROD])
    _ = ms.add(v_, f, 2)
    _ = ring_(ms, [(ROD - 0.32, 1.17), (ROD - 0.28, 1.34), (ROD + 0.28, 1.34), (ROD + 0.32, 1.17)])
    fv, ff = flower(0.36, 0.05)
    for i in range(4):
        q = turn(turn(fv, "X", math.pi / 2), "Z", i * math.pi / 2)
        q = q + np.array([math.sin(i * math.pi / 2) * 2.5, -math.cos(i * math.pi / 2) * 2.5, 42.63])
        _ = ms.add(q, ff, 2, ed=0.3)
    m_ = materials()
    return ms.mesh(n0, [*m_.masonry(), m_.text], lines="C_column_l")

def aisle_column(name: str = "C_aisle", v: int = 0) -> bpy.types.Mesh:
    n0 = f"{name}_{v}" if v else name
    if n0 in bpy.data.meshes:
        return bpy.data.meshes[n0]
    m = nave_geo.Mesh(200 + v)
    s = v * 811 + 300
    _ = nave_geo.block(m, -1.2, 0.70, 1.55, b=0.06, m=1, seed=s + 1)
    _ = nave_geo.block(m, 0.70, 0.76, 1.46, b=0.015, m=2, seed=s + 2, chip=0.25)
    _ = nave_geo.turned(
        ms=m,
        p=[
            (0.76, 1.40),
            (0.80, 1.43),
            *nave_geo.torus(0.80, 1.14, 1.24, 0.20, 8)[4:],
            (1.18, 1.16),
            (1.28, 1.10),
            (1.36, 1.12),
            *nave_geo.torus(1.38, 1.62, 1.08, 0.12, 6),
            (1.66, 1.0),
        ],
        m=0,
        n=80,
        seed=s + 3,
        seg=4,
    )
    j = nave_geo.shaft(m, 1.66, 12.6, 0.95, 0.90, seed=s + 4, h=1.8)
    _ = nave_geo.turned(m, [(12.6, 0.92), (12.66, 1.02), (12.9, 1.02), (12.96, 0.92)], 1, n=64, seed=s + 5)
    j2 = nave_geo.shaft(m, 12.96, 23.3, 0.90, 0.84, seed=s + 6, h=1.8)
    _ = ring_(m, [(23.3, 0.86), (23.35, 0.96), (23.5, 0.96), (23.55, 0.86)])
    _ = nave_geo.turned(m, [(23.5, 0.82), (24.6, 0.95), (25.6, 1.4)], 0, n=64, seed=s + 7)
    nave_geo.petals(
        ms=m,
        p=[(0.86, 23.6), (1.0, 24.5), (1.35, 25.25), (1.85, 25.55), (2.0, 25.38)],
        fill=[1.0, 0.99, 0.9, 0.5, 0.02],
        nu=9,
        seed=s + 8,
    )
    _ = nave_geo.block(m, 25.55, 26.1, 1.62, b=0.05, m=1, seed=s + 9)
    _ = nave_geo.block(m, 26.1, 26.17, 1.55, b=0.015, m=2, seed=s + 10, chip=0.25)
    _ = nave_geo.block(m, 26.17, 26.35, 1.40, b=0.04, m=0, seed=s + 11)
    for i in range(4):
        nave_geo.bead(
            ms=m,
            z0=3.0,
            z1=12.2,
            r=0.038,
            x=lambda z: 0.95 * (1 - 0.105) + (z - 1.66) / 21.6 * -0.10 - 0.005,
            ang=i * math.pi / 2,
            seed=s + 12 + i,
            joints=j,
        )
        nave_geo.bead(
            ms=m,
            z0=13.4,
            z1=22.4,
            r=0.038,
            x=lambda z: 0.90 * (1 - 0.105) + (z - 12.96) / 10.3 * -0.054 - 0.005,
            ang=i * math.pi / 2,
            seed=s + 20 + i,
            joints=j2,
        )
    return m.mesh(n0, materials().masonry(), lines="C_aisle_l")

def pylon(name: str = "C_pylon") -> bpy.types.Mesh:
    """the pure stroke: 62 m, slightly tapered, one stone on the other, a line of gold on each face"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    m = nave_geo.Mesh(300)
    r = np.random.default_rng(3)
    j = nave_geo.courses(r, 1.0, 61.0, 2.2)

    def hw[T: (float, F64)](z: T) -> T:
        return 0.95 - 0.33 * (z + 1) / 62

    _ = nave_geo.block(m, -1.2, 1.0, 1.5, b=0.08, m=1, seed=1)
    for i, (a, b) in enumerate(pairwise(j)):
        _ = nave_geo.block(
            ms=m,
            z0=a,
            z1=b,
            hx=hw((a + b) / 2) + r.normal(0, 0.006),
            b=0.03,
            m=0,
            seed=10 + i,
            cell=0.16,
            cap=i == len(j) - 2,
            cx=r.normal(0, 0.006),
            cy=r.normal(0, 0.006),
        )
    v, f = rings([np.array([(h, h, z), (-h, h, z), (-h, -h, z), (h, -h, z)]) for z, h in ((61.0, 0.62), (62.0, 0.40))])
    _ = m.add(v, f, 0)
    for i in range(4):
        nave_geo.bead(m, 3.0, 59.0, 0.055, lambda z: hw(z) - 0.012, i * math.pi / 2, seed=60 + i, joints=j)
    return m.mesh(name, materials().masonry(), lines="C_pylon_l")

_CV: Final[list[float]] = [0.0, 0.15, 0.3, 0.5, 0.7, 0.6, 0.2, 0, 0, 0, 0, 0.2, 0.6, 0.7, 0.5, 0.3, 0.15, 0.0]

def arch_half(span: float, rs: float, n: int = 48, k: float = 1.0, name: str = "arch_half") -> bpy.types.Mesh:
    """from the hinge (0,0,0) up to the crown (span/2,0,rs) in the XZ plane, voussoir by voussoir"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    a = span / 2
    q = (a * a + rs * rs) / (2 * a)
    t1 = math.asin(rs / q) if q >= rs else math.pi / 2
    t = np.linspace(0, t1, n)
    x = q - q * np.cos(t)
    z = q * np.sin(t)
    m = nave_geo.Mesh(400)
    _ = nave_geo.swept(
        ms=m,
        p=np.stack([x, 0 * x, z], 1),
        ns=np.stack([-np.cos(t), 0 * t, np.sin(t)], 1),
        prof=[(w * k, d * k) for w, d in SEC],
        mats=SECM,
        cut=((a, 0, 0), (1, 0, 0)),
        seed=5,
        h0=SPR,
        cvp=_CV,
    )
    return m.mesh(name, materials().masonry(), lines="C_arc_l" if (span, rs) == (ASPAN, ARISE) else None)

def rib_half(name: str = "C_rib", n: int = 60) -> bpy.types.Mesh:
    """transverse rib: hinge = springing (0,0,0), crown at (13,0,17)"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    u = np.sin(np.linspace(0, 1, n) * math.pi / 2)
    u = 1 - u
    x = (1 - u) * W / 2
    z = RISE * prof(u)
    ps = np.stack([x, 0 * x, z], 1)
    ts = _along(ps)
    ns = np.stack([-ts[:, 2], 0 * x, ts[:, 0]], 1)
    m = nave_geo.Mesh(500)
    _ = nave_geo.swept(
        ms=m,
        p=ps,
        ns=ns,
        prof=RSEC,
        mats=RSECM,
        cut=((W / 2, 0, 0), (1, 0, 0)),
        seed=6,
        h0=H,
        vl=0.95,
        cvp=[0, 0.2, 0.6, 0.4, 0.1, 0, 0, 0.1, 0.4, 0.6, 0.2, 0],
    )
    return m.mesh(name, materials().masonry(), lines="C_rib_l")

def star(name: str = "C_star") -> bpy.types.Mesh:
    """twenty-four ribs of one bay leaving the boss like rays; origin = centre of the bay on the floor; attribute g = 0
    at the boss .. 1 at the end"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    m = nave_geo.Mesh(600)
    es = [
        (math.cos(q) / max(abs(math.cos(q)), abs(math.sin(q))), math.sin(q) / max(abs(math.cos(q)), abs(math.sin(q))))
        for q in (2 * math.pi * j / NP for j in range(NP))
    ]
    for j, (eu, ev) in enumerate(es):
        s = np.linspace(0.075, 1, 40)
        u, v = eu * s, ev * s
        ps = np.stack([u * W / 2, v * BAY / 2, crown(u, v) - 0.02], 1)
        d = np.array([eu * W / 2, ev * BAY / 2, 0])
        d /= np.linalg.norm(d)
        side = np.array([-d[1], d[0], 0])
        ts = _along(ps)
        ns = np.cross(ts, side)
        ns *= np.sign(ns[:, 2:] + 1e-9)
        k = 1.0 if j % 6 == 3 else 0.60 if j % 3 == 0 else 0.40
        sec = [
            (-0.10 * k, -0.62 * k),
            (-0.16 * k, -0.50 * k),
            (-0.30 * k, -0.36 * k),
            (-0.30 * k, 0),
            (0.30 * k, 0),
            (0.30 * k, -0.36 * k),
            (0.16 * k, -0.50 * k),
            (0.10 * k, -0.62 * k),
        ]
        _ = nave_geo.swept(
            ms=m,
            p=ps,
            ns=ns,
            prof=sec,
            mats=[2, 0, 0, 0, 0, 0, 2, 2],
            side=side,
            seed=70 + j,
            g=s,
            vl=1.1,
            dense=False,
            groove=0.010 * k,
        )
    z = float(crown(0, 0)) - 0.55
    _ = nave_geo.turned(m, [(z + 0, 0.3), (z + 0.12, 1.18), (z + 0.45, 1.25), (z + 0.5, 1.0)], 1, seed=8, n=64)
    fv, ff = flower(1.12, 0.14)
    q = turn(fv, "X", math.pi) + np.array([0, 0, z + 0.10])
    _ = m.add(q, ff, 2, ed=0.2)
    return m.mesh(name, materials().masonry(), g="g", lines="C_star_l")

def cells(name: str = "C_cells", ns: int = 14, nv: int = 9) -> bpy.types.Mesh:
    """webs of one bay as separate stones, none quite in the plane of its neighbours; attribute g = order of laying: 0
    at the walls .. 1 at the boss"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    me = plain_cells(name, ns, nv)
    n = len(me.vertices)
    co: F32 = np.empty(n * 3, np.float32)
    bl.read(me.vertices, "co", co)
    q = co.reshape(-1, 4, 3).copy()
    r = np.random.default_rng(9)
    a: Floats = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    b: Floats = np.linalg.norm(q[:, 3] - q[:, 0], axis=1)
    nn = np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0])
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
    nn *= np.sign(nn[:, 2:] + 1e-9)
    moved = q + nn[:, None] * (r.normal(0, 0.010, (len(q), 1, 1)) + r.normal(0, 0.007, (len(q), 4, 1)))
    bl.fill(me.vertices, "co", moved.astype("f4").ravel())
    m = len(me.loops)
    u: F32 = np.empty(m * 2, np.float32)
    bl.read(bl.uv_of(me, "UV"), "uv", u)
    li: Ints = np.empty(m, np.int32)
    bl.read(me.loops, "vertex_index", li)
    u = u.reshape(-1, 2)
    bl.fill(bl.uv(me, "cell"), "uv", u.ravel())
    bl.fill(bl.uv_of(me, "UV"), "uv", (u * np.stack([a, b], 1)[li // 4]).astype("f4").ravel())
    sizes = np.repeat(np.stack([a, b, 0 * a], 1), 4, 0)
    bl.fill(bl.layer(me, "sz", "FLOAT_VECTOR", "POINT").data, "vector", sizes.astype("f4").ravel())
    bl.fill(bl.layer_of(me, "bid").data, "value", r.random(len(q)).astype("f4"))
    me["lines"] = "C_cells_l"
    me.update()
    return me

def keystone(name: str = "C_key") -> bpy.types.Mesh:
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    m = nave_geo.Mesh(700)
    _ = nave_geo.block(m, -0.35, 1.62, 0.80, 0.62, b=0.045, m=1, seed=4, cell=0.05)
    m.verts[0][:, 1] *= (0.34 + 0.28 * np.clip((m.verts[0][:, 2] + 0.35) / 1.97, 0, 1)) / 0.62
    for q in m.verts[1:]:
        q[:, 1] *= (0.34 + 0.28 * np.clip((q[:, 2] + 0.35) / 1.97, 0, 1)) / 0.62
    fv, ff = flower(0.50, 0.09)
    for i in (0, 1):
        _ = m.add(
            v=turn(turn(fv, "X", math.pi / 2), "Z", math.pi / 2 if i == 0 else -math.pi / 2)
            + np.array([0.80 if i == 0 else -0.80, 0, 0.75]),
            fs=ff,
            m=2,
            ed=0.3,
        )
    for q in m.marks_b:
        q[:, 1] += SPR + ARISE
    return m.mesh(name, materials().masonry(), lines="C_key_l")

def gallery(name: str = "C_gallery") -> bpy.types.Mesh:
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    me = plain_gallery(name)
    me["lines"] = "C_gallery_l"
    return me

def rose_ring(name: str = "C_rose_ring") -> bpy.types.Mesh:
    """the round frame: gold, black, gold, and outside it twenty-four stones"""
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    ms = nave_geo.Mesh(800)
    a = np.linspace(0, 2 * math.pi, 289)
    ns = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    for r0, r1, d, m, vl, sd in (
        (11.09, 11.21, 0.56, 2, 3.0, 1),
        (11.21, 11.78, 0.48, 1, 3.0, 2),
        (11.78, 11.92, 0.76, 2, 3.0, 3),
        (11.92, 12.6, 0.68, 0, 2 * math.pi * 12.2 / 24, 4),
    ):
        q = (r0 + r1) / 2
        w = (r1 - r0) / 2
        b = min(0.05, w * 0.35)
        pr = [(-d, -w + b), (-d + b, -w), (d - b, -w), (d, -w + b), (d, w - b), (d - b, w), (-d + b, w), (-d, w - b)]
        _ = nave_geo.swept(ms, ns * q, ns, pr, [m] * 8, seed=sd, vl=vl, cap=False, h0=ROSE_Z)
    return ms.mesh(name, materials().masonry())

def rose_blade(kind: str = "L", name: str = "C_rose_blade") -> bpy.types.Mesh:
    """one of the 24 petals of the tracery ('L' long, 'S' short), hinged on the rim: origin on the rim, pointing to the
    centre along -X"""
    n0 = name + "_" + kind
    if n0 in bpy.data.meshes:
        return bpy.data.meshes[n0]
    ms = nave_geo.Mesh(900)
    seeds = count(1)

    def bar(line: F64, w: float, d: float, m: int) -> None:
        l_: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        q = np.linspace(0, float(l_[-1]), max(len(line), int(l_[-1] / 0.25)))
        ps = np.stack([np.interp(q, l_, line[:, c]) for c in range(3)], 1)
        ts = _along(ps)
        ns = np.stack([-ts[:, 2], 0 * ts[:, 0], ts[:, 0]], 1)
        b = min(0.03, w * 0.4)
        _ = nave_geo.swept(
            ms=ms,
            p=ps,
            ns=ns,
            prof=[
                (-d, -w + b),
                (-d + b, -w),
                (d - b, -w),
                (d, -w + b),
                (d, w - b),
                (d - b, w),
                (-d + b, w),
                (-d, w - b),
            ],
            mats=[m] * 8,
            seed=next(seeds),
            vl=1.0 if m == 0 else 4.0,
            dense=False,
            h0=ROSE_Z,
        )

    _bars(kind, bar)
    return ms.mesh(n0, materials().masonry())

# ---------------------------------------------------------------- cloth
def banner_mesh(name: str, mat: bpy.types.Material) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    vs = [((i / (NXB - 1) - 0.5) * BW, 0, -j * BL / (NZB - 1)) for j in range(NZB) for i in range(NXB)]
    fs = [
        (j * NXB + i, (j + 1) * NXB + i, (j + 1) * NXB + i + 1, j * NXB + i + 1)
        for j in range(NZB - 1)
        for i in range(NXB - 1)
    ]
    me.from_pydata(vs, [], fs)
    ls = bl.uv(me, "UV")
    li: Ints = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "vertex_index", li)
    uv = np.stack([(li % NXB) / (NXB - 1), 1 - (li // NXB) / (NZB - 1)], 1)
    bl.fill(ls, "uv", uv.astype(np.float32).ravel())
    bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(mat)
    return me

def tail_group(name: str) -> bpy.types.GeometryNodeTree:
    """swallow tail: pulls the lower edge up in the middle after the simulation"""
    g, x, i, out, geo = gn(name, [("cut", 2.3)])
    p = x(g.nodes.new("GeometryNodeInputPosition").outputs[0])
    idx = x(g.nodes.new("GeometryNodeInputIndex").outputs[0], False)
    u = (idx % float(NXB)) / float(NXB - 1)
    v = x.floor(idx / float(NXB)) / float(NZB - 1)
    hung = x.smooth(0.55, 1.0, x.xyz(p)[2] * -1.0 / (v * 20.0 + 0.01))
    k = x.smooth(0.80, 1.0, v) * (1.0 - x.abs(u * 2.0 - 1.0)) * i["cut"] * hung
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    x.put(n.inputs["Offset"], x.vec(0.0, 0.0, k))
    _ = g.links.new(n.outputs[0], out)
    return g

def banner_obj(
    name: str,
    mat: bpy.types.Material,
    t0: float,
    seed: int,
    parent: Object,
    loc: Vec,
    rot: float = 0.0,
) -> Object:
    """t0 = frame of the crack"""
    me = bl.find(bpy.data.meshes, "C_banner_" + mat.name) or banner_mesh("C_banner_" + mat.name, mat)
    o = obj(name, me, loc=loc, rot=(0, 0, rot), parent=parent)
    _ = setup(
        node=bl.modifier(o, "cloth", "MESH_CACHE"),
        cache_format="PC2",
        filepath=banner_cache(seed),
        frame_start=t0 - 15,
        interpolation="LINEAR",
    )
    _ = use(o, nx.group("C_tail", tail_group))
    return o  # 5000 points each: no subdivision, twenty-six moving banners would eat a gigabyte of the card

def thrown_banner(name: str, mat: bpy.types.Material, loc: Vec, taut: float, punch: float = 1.0) -> Object:
    """a finer piece of a black banner, thrown open: taut at this frame (banner_cloth.snap)"""
    me = bpy.data.meshes.new("snap")
    me.from_pydata(
        vertices=[((i / (NXS - 1) - 0.5) * BW, 0, -j * BLS / (NZS - 1)) for j in range(NZS) for i in range(NXS)],
        edges=[],
        faces=[
            (j * NXS + i, (j + 1) * NXS + i, (j + 1) * NXS + i + 1, j * NXS + i + 1)
            for j in range(NZS - 1)
            for i in range(NXS - 1)
        ],
    )
    ls = bl.uv(me, "UV")
    li: Ints = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "vertex_index", li)
    uv = np.stack([(li % NXS) / (NXS - 1), 1 - (2.55 + (li // NXS) * BLS / (NZS - 1)) / 20.0], 1)
    bl.fill(ls, "uv", uv.astype(np.float32).ravel())
    bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(mat)
    o = obj(name, me, loc=loc)
    cloth = bl.modifier(o, "cloth", "MESH_CACHE")
    _ = setup(cloth, cache_format="PC2", filepath=snap_cache(punch), frame_start=taut - SNAP)
    _ = setup(bl.modifier(o, "sub", "SUBSURF"), render_levels=2, levels=2)
    _ = setup(bl.modifier(o, "thick", "SOLIDIFY"), thickness=0.012)
    return o

# ----------------------------------------------------------------
# growth by geometry nodes (only used while something is being built)
def g_front(name: str) -> bpy.types.GeometryNodeTree:
    """everything above the rising front is folded into it: strings and strokes shoot up carrying the cornice"""
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("dur", 9.0), ("z0", 34.0), ("z1", 43.7)])
    t = (nx.frame(x) - i["t0"]) / i["dur"]
    q = x.sat(t) - 1.0
    e = 1.0 + q * q * q * 2.3 + q * q * 1.3
    zf = i["z0"] + (i["z1"] - i["z0"]) * e + (t > 1.0) * 5.0
    p = x(g.nodes.new("GeometryNodeInputPosition").outputs[0])
    a, b, c = x.xyz(p)
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    x.put(n.inputs["Position"], x.vec(a, b, x.min(c, zf)))
    d = x.node("GeometryNodeDeleteGeometry")
    _ = g.links.new(n.outputs[0], d.inputs[0])
    x.put(d.inputs[1], t < 0.02)
    _ = g.links.new(d.outputs[0], out)
    return g

def g_trim(name: str) -> bpy.types.GeometryNodeTree:
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("dur", 6.0)])
    t = (nx.frame(x) - i["t0"]) / i["dur"]
    d = x.node("GeometryNodeDeleteGeometry")
    _ = setup(d, domain="FACE")
    _ = g.links.new(geo, d.inputs[0])
    x.put(d.inputs[1], x.named("g") > (1.0 - (1.0 - x.sat(t)) ** 2.0) * 1.01 - (t < 0.0) * 2.0)
    _ = g.links.new(d.outputs[0], out)
    return g

def g_stones(name: str) -> bpy.types.GeometryNodeTree:
    """stones fly up from below into the web, one course after the other"""
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("dur", 11.0)])
    t = (nx.frame(x) - i["t0"] - x.named("g") * i["dur"] * 0.78) / (i["dur"] * 0.34)
    e = x.smooth(0.0, 1.0, t)
    p = x(g.nodes.new("GeometryNodeInputPosition").outputs[0])
    c = x.named("c", "FLOAT_VECTOR")
    r = 1.0 - e
    q = c + (p - c) * (0.15 + 0.85 * e) + x.vec(0.0, 0.0, r * r * 3.2)
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    x.put(n.inputs["Position"], q)
    d = x.node("GeometryNodeDeleteGeometry")
    _ = g.links.new(n.outputs[0], d.inputs[0])
    x.put(d.inputs[1], t < 0.01)
    _ = g.links.new(d.outputs[0], out)
    return g

# ----------------------------------------------------------------
# when everything lands (S07). Frames are kicks (+0 +11 +22 +34), claps are +11 and +34
@dataclass(slots=True, frozen=True)
class Timeline:
    """frame at which each piece locks, counted along the nave from the west. A banner hangs on both sides, or on one:
    (side, number); the runs are frames from one lance to the next"""

    col: dict[int, float]
    aisle: dict[int, float]
    pylon: dict[int, float]
    arc: dict[int, float]
    aarc: dict[int, float]
    gal: dict[int, float]
    rib: dict[int, float]
    ban: dict[int | tuple[int, int], float]
    lance: float
    lance_run: float
    light: float
    light_run: float
    floor: float
    ring: float
    rose: float

    @classmethod
    def standing(cls, since: float) -> Timeline:
        """everything has come down long ago, all of it on one frame"""
        t = TIMELINE
        return cls(
            col=dict.fromkeys(t.col, since),
            aisle=dict.fromkeys(t.aisle, since),
            pylon=dict.fromkeys(t.pylon, since),
            arc=dict.fromkeys(t.arc, since),
            aarc=dict.fromkeys(t.aarc, since),
            gal=dict.fromkeys(t.gal, since),
            rib=dict.fromkeys(t.rib, since),
            ban=dict.fromkeys(t.ban, since),
            lance=since,
            lance_run=0.0,
            light=since,
            light_run=0.0,
            floor=since,
            ring=since,
            rose=since,
        )

TIMELINE: Final[Timeline] = Timeline(
    col={7: 474, 8: 485, 9: 496, 10: 499, 11: 508, 12: 510, 6: 564, 5: 586, 4: 598, 3: 599.5, 2: 601, 1: 602.5, 0: 604},
    aisle={7: 519, 8: 521, 9: 523, 10: 541, 11: 543, 12: 545, 6: 541, 5: 575, 4: 577, 3: 598, 2: 600, 1: 602, 0: 604},
    pylon={7: 530, 8: 531, 9: 532.5, 10: 541, 11: 549, 12: 551, 6: 541, 5: 578, 4: 589, 3: 600, 2: 602, 1: 604, 0: 606},
    arc={7: 530, 8: 530, 9: 553, 10: 554.5, 11: 556, 6: 575, 5: 598, 4: 620, 3: 621.5, 2: 623, 1: 624.5, 0: 626},
    aarc={7: 541, 8: 541, 9: 553, 10: 554, 11: 556, 12: 558, 6: 586, 5: 598, 4: 609, 3: 620, 2: 621, 1: 622, 0: 623},
    gal={7: 535, 8: 536, 9: 558, 10: 559, 11: 560, 6: 581, 5: 604, 4: 625, 3: 626, 2: 627, 1: 628, 0: 629},
    rib={0: 609, 1: 609, 2: 610.5, 3: 620, 4: 631, 5: 631, 6: 643, 7: 643, 8: 654, 9: 665, 10: 676, 11: 688, 12: 688},
    ban={
        (-1, 8): 521,
        (-1, 9): 519,
        10: 519,
        3: 609,
        2: 611,
        1: 613,
        0: 615,
        4: 699,
        5: 701,
        6: 703,
        7: 705,
        (1, 8): 707,
        (1, 9): 709,
        11: 711,
        12: 713,
    },
    lance=654,
    lance_run=0.62,
    light=710,
    light_run=0.42,
    floor=654,
    ring=721,
    rose=733,
)

@final
@dataclass(slots=True)
class Cathedral:
    """what stands in the scene. Keys: (side, number), arches (side, number, half), ribs (number, half)"""

    root: Object
    all: list[Object] = field(default_factory=list)
    col: dict[tuple[int, int], Object] = field(default_factory=dict)
    aisle: dict[tuple[int, int], Object] = field(default_factory=dict)
    pylon: dict[tuple[int, int], Object] = field(default_factory=dict)
    arc: dict[tuple[int, int, int], Object] = field(default_factory=dict)
    key: dict[tuple[int, int], Object] = field(default_factory=dict)
    gal: dict[tuple[int, int], Object] = field(default_factory=dict)
    rib: dict[tuple[int, int], Object] = field(default_factory=dict)
    star: dict[int, Object] = field(default_factory=dict)
    ban: dict[tuple[int, int], Object] = field(default_factory=dict)
    lance: dict[tuple[int, int], Object] = field(default_factory=dict)
    floor: list[Object] = field(default_factory=list)
    water: Object | None = None

    @property
    def sea(self) -> Object:
        if self.water is None:
            raise ValueError("this cathedral was built without the sea")
        return self.water

@dataclass(slots=True, frozen=True)
class Pieces:
    col: list[bpy.types.Mesh]
    aisle: list[bpy.types.Mesh]
    pylon: bpy.types.Mesh
    arc: bpy.types.Mesh
    gal: bpy.types.Mesh
    key: bpy.types.Mesh
    rib: bpy.types.Mesh
    star: bpy.types.Mesh
    cell: bpy.types.Mesh
    lance: bpy.types.Mesh
    ring: bpy.types.Mesh
    blades: tuple[bpy.types.Mesh, bpy.types.Mesh]

    @classmethod
    def fine(cls) -> Pieces:
        """stones with joints and chips"""
        return cls(
            col=[column(v=v) for v in range(3)],
            aisle=[aisle_column(v=v) for v in range(2)],
            pylon=pylon(),
            arc=arch_half(ASPAN, ARISE, name="C_arc"),
            gal=gallery(),
            key=keystone(),
            rib=rib_half(),
            star=star(),
            cell=cells(),
            lance=lance(),
            ring=rose_ring(),
            blades=(rose_blade("L"), rose_blade("S")),
        )

    @classmethod
    def plain(cls) -> Pieces:
        """the plain pieces for a drawing"""
        return cls(
            col=[LINES["C_column_l"]()] * 3,
            aisle=[LINES["C_aisle_l"]()] * 2,
            pylon=LINES["C_pylon_l"](),
            arc=LINES["C_arc_l"](),
            gal=LINES["C_gallery_l"](),
            key=LINES["C_key_l"](),
            rib=LINES["C_rib_l"](),
            star=LINES["C_star_l"](),
            cell=LINES["C_cells_l"](),
            lance=lance(),
            ring=plain_rose_ring(),
            blades=(plain_rose_blade("L"), plain_rose_blade("S")),
        )

def _run(t: float) -> float:
    """how far (m) the gold has run from the point of ignition"""
    return float(-5 if t < 0 else 1.0 + 2.2 * t + 0.115 * t * t)

def _build(
    ts: Timeline,
    still: float | None,
    sea: bool = True,
    water: Water | None = None,
    floor: bool = True,
    sun: bool = True,
    rose: bool = True,
    banners: bool = True,
    lances: bool = True,
    wind_from: int | None = None,
) -> Cathedral:
    """ts timeline; still = frame at which to freeze the building, or None to animate it. S18 asks for neither sea nor
    floor and gets the plain pieces for its drawing"""
    m_ = materials()
    root = empty("CATHEDRAL")
    c = Cathedral(root)
    pieces = Pieces.fine() if FINE and (sea or floor) else Pieces.plain()
    if "c" not in pieces.cell.attributes:
        middle = bl.layer(pieces.cell, "c", "FLOAT_VECTOR", "POINT")
        co: F32 = np.empty(len(pieces.cell.vertices) * 3, np.float32)
        bl.read(pieces.cell.vertices, "co", co)
        q = co.reshape(-1, 4, 3).mean(1, keepdims=True).repeat(4, 1)
        bl.fill(middle.data, "vector", q.astype(np.float32).ravel())

    def new(name: str, me: bpy.types.Mesh, loc: Vec = (0, 0, 0), rot: tuple[float, float, float] = (0, 0, 0)) -> Object:
        o = obj(name, me, loc=loc, rot=rot, parent=root)
        o["glow"] = 0.0
        o["wet"] = 0.0
        c.all.append(o)
        return o

    def play(o: Object, f0: float, a: int, b: int, fn: Pose, paths: Sequence[str]) -> None:
        """fn(o,t) poses o at t frames from its kick"""
        if still is not None:
            fn(o, still - f0)
            return
        for t in range(a, b + 1):
            fn(o, t)
            for p in paths:
                _ = o.keyframe_insert(p, frame=f0 + t)

    def glowing(o: Object, f0: float, peak: float = 2.2, rest: float = 0.0, tau: float = 9.0) -> None:
        def fn(o: Object, t: float) -> None:
            o["glow"] = rest + peak * math.exp(-max(0, t) / tau) if t >= 0 else 0.0

        play(o, f0, -1, 40, fn, ['["glow"]'])

    def drying(o: Object, f0: float) -> None:
        def fn(o: Object, t: float) -> None:
            o["wet"] = math.exp(-max(0, t - 12) / 150.0) if still is None or t < 400 else 0.0

        play(o, f0, -3, 180, fn, ['["wet"]'])

    def erupt(o: Object, f0: float, depth: float) -> None:
        def fn(o: Object, t: float) -> None:
            o.location = (o.location.x, o.location.y, Z0_ - depth * (1 - rise(t)))

        play(o, f0, -4, 30, fn, ["location"])

    for k, f in ts.col.items():
        for s in (-1, 1):
            o = new(
                name=f"col{s:+d}_{k}",
                me=pieces.col[(k * 2 + (s > 0)) % 3],
                loc=(s * W / 2, row(k), 0),
                rot=(0, 0, 0 if s > 0 else math.pi),
            )
            erupt(o, f, 47.5)
            glowing(o, f + 3, 0.45, 0.0, 7.0)
            drying(o, f)
            c.col[(s, k)] = o
    for k, f in ts.aisle.items():
        for s in (-1, 1):
            o = new(f"aisle{s:+d}_{k}", pieces.aisle[(k + (s > 0)) % 2], loc=(s * AX, row(k), 0))
            erupt(o, f + (1 if s < 0 else 0), 30.0)
            drying(o, f)
            c.aisle[(s, k)] = o
    for k, f in ts.pylon.items():
        for s in (-1, 1):
            o = new(f"pylon{s:+d}_{k}", pieces.pylon, loc=(s * PX, row(k), 0))
            erupt(o, f, 66.0)
            drying(o, f)
            c.pylon[(s, k)] = o

    def swing(o: Object, f0: float, base: float) -> None:
        """rotate about the hinge (local Y) from the folded arch to the lock"""
        o.rotation_mode = "XYZ"
        n = 8

        def fn(o: Object, t: float) -> None:
            z = max(0.001, min(1.0, (t + n + 4) / (n * 0.72)))
            z = 1 - (1 - z) ** 2.4
            o.scale = (z, z, z)
            o.rotation_euler = (0, math.radians(141) * (1 - slam(t, n)), base)

        play(o, f0, -n - 5, 9, fn, ["rotation_euler", "scale"])

    def pair(
        k: tuple[int | str, ...], f: float, p0: tuple[Object, Vector], p1: tuple[Object, Vector], base: float
    ) -> list[Object]:
        """two half arches hinged at p0 and p1 (world, on parents) that meet in the middle"""
        halves: list[Object] = []
        for h, ((par, p), b_) in enumerate(((p0, base), (p1, base + math.pi))):
            o = new(f"arc_{k}_{h}", pieces.arc, loc=p)
            o.parent = par
            o["h"] = h
            swing(o, f, b_ - par.rotation_euler.z)
            glowing(o, f, 1.6, 0.0, 5.0)
            drying(o, f - 20)
            halves.append(o)
        return halves

    for k, f in ts.arc.items():
        for s in (-1, 1):
            d = 1 if s > 0 else -1
            left = (c.col[(s, k)], Vector((0, 1.42 * d, SPR)))
            right = (c.col[(s, k + 1)], Vector((0, -1.42 * d, SPR)))
            for h, o in enumerate(pair((s, k), f, left, right, math.pi / 2)):
                c.arc[(s, k, h)] = o
            o = new(f"key{s:+d}_{k}", pieces.key, loc=(s * W / 2, row(k) + BAY / 2, SPR + ARISE + Z0_))
            play(o, f, -3, 12, _pop, ["scale"])
            glowing(o, f, 6.0, 0.0, 8.0)
            c.key[(s, k)] = o
    for k, f in ts.aarc.items():
        for s in (-1, 1):
            pier, post = c.col[(s, k)], c.aisle[(s, k)]
            d = 1 if s > 0 else -1
            _ = pair(
                k=(s, k, "t"),
                f=f,
                p0=(pier, Vector((1.42, 0, SPR))),
                p1=(post, Vector((-1.42 * d, 0, SPR))),
                base=0 if s > 0 else math.pi,
            )
            if k < NB - 1:
                _ = pair(
                    k=(s, k, "l"),
                    f=f + 2,
                    p0=(post, Vector((0, 1.42, SPR))),
                    p1=(c.aisle[(s, k + 1)], Vector((0, -1.42, SPR))),
                    base=math.pi / 2,
                )

    def grower(o: Object, name: str, make: Callable[[str], bpy.types.GeometryNodeTree], f0: float, dur: float) -> None:
        if still is None:
            _ = use(o, nx.group(name, make), t0=float(f0), dur=dur)
        elif still < f0 + dur:
            o.hide_render = still < f0

    for k, f in ts.gal.items():
        for s in (-1, 1):
            o = new(
                name=f"gal{s:+d}_{k}",
                me=pieces.gal,
                loc=(s * W / 2, row(k) + BAY / 2, Z0_),
                rot=(0, 0, 0 if s > 0 else math.pi),
            )
            grower(o, "C_front", g_front, f, 9.0)
            glowing(o, f + 4, 0.6, 0.0, 8.0)
            c.gal[(s, k)] = o
    for k, f in ts.rib.items():
        for h, s in ((0, -1), (1, 1)):
            b_ = 0.0 if s < 0 else math.pi
            o = new(f"rib_{k}_{h}", pieces.rib, loc=(s * W / 2, row(k), H + Z0_), rot=(0, 0, b_))
            o.rotation_mode = "XYZ"

            def fold(o: Object, t: float, b_: float = b_) -> None:
                z = max(0.001, min(1.0, (t + 15) / 9.0))
                z = 1 - (1 - z) ** 3
                o.scale = (z, z, z)
                o.rotation_euler = (0, math.radians(-66) * (1 - slam(t, 10, 2.4)), b_)

            play(o, f, -16, 10, fold, ["rotation_euler", "scale"])
            glowing(o, f, 3.0, 0.0, 8.0)
            c.rib[(k, h)] = o
        if k < NB - 1:
            f1 = max(f, ts.rib.get(k + 1, f))
            o = new(f"star_{k}", pieces.star, loc=(0, row(k) + BAY / 2, Z0_))
            grower(o, "C_trim", g_trim, f1, 7.0)
            glowing(o, f1, 4.5, 0.0, 12.0)
            c.star[k] = o
            o = new(f"cell_{k}", pieces.cell, loc=(0, row(k) + BAY / 2, Z0_))
            grower(o, "C_stones", g_stones, f1 + 2, 12.0)
    if banners:
        cloths = m_.banners()
        hung = [((q[1], q[0]), f) for q, f in ts.ban.items() if isinstance(q, tuple)]
        hung += [((q, s), f) for q, f in ts.ban.items() if isinstance(q, int) for s in (-1, 1)]
        for (k, s), f in sorted(hung):
            fly = (scene().frame_start if wind_from is None else wind_from) - 60 - 11 * ((k * 3 + (s > 0) * 5) % 9)
            fresh = wind_from is None if still is None else still - f < 200
            t0 = f if fresh else fly
            o = banner_obj(
                name=f"ban{s:+d}_{k}",
                mat=cloths[k % len(cloths)],
                t0=t0 + (1 if s < 0 else 0),
                seed=(k * 2 + (s > 0)) % 4,
                parent=c.col[(s, k)],
                loc=(-3.95, 0, ROD - 0.08),
                rot=0 if s > 0 else math.pi,
            )
            o.scale = (1, 1 if s > 0 else -1, 1)
            c.ban[(s, k)] = o
            c.all.append(o)
            if still is None and wind_from is None:
                for fr, v in ((0, True), (round(t0) - 15, False)):
                    o.hide_render = v
                    _ = o.keyframe_insert("hide_render", frame=fr)
    if lances:

        def shoot(o: Object, t: float) -> None:
            o.location = (o.location.x, o.location.y, -6.2 * (1 - spring((t + 2) / 24, 0.36, 0.62)))

        def burn(o: Object, t: float) -> None:
            o["glow"] = 0.0 if t < 0 else 9.0 + 16 * math.exp(-t / 5.0)

        for i in range((NB - 1) * 4):
            y = row(0) + BAY / 8 + i * BAY / 4
            f = ts.lance + i * ts.lance_run
            f2 = ts.light + i * ts.light_run
            for s in (-1, 1):
                o = new(f"lance{s:+d}_{i}", pieces.lance, loc=(s * 5.2, y, 0))
                play(o, round(f), -3, 14, shoot, ["location"])
                play(o, round(f2), -1, 24, burn, ['["glow"]'])
                c.lance[(s, i)] = o
    if rose:
        rose_ = empty("ROSE", (0, ROSE_Y, ROSE_Z))
        rose_.parent = root
        o = new("rose_ring", pieces.ring)
        o.parent = rose_

        def lift(o: Object, t: float) -> None:
            o.location = (0, 0, -(ROSE_Z + 15) * (1 - spring((t + 2.6) / 24, 0.62, 0.74)))

        def lock(o: Object, t: float) -> None:
            o.rotation_euler = (0, math.radians(-88) * (1 - slam(t, 11, 2.2)), 0)

        def stay(o: Object, _t: float) -> None:
            o.location = (11.12, 0, 0)

        play(o, ts.ring, -5, 28, lift, ["location"])
        glowing(o, ts.rose, 3.0, 0.0, 14.0)
        for i in range(NP):
            p = empty(f"blade_p{i}")
            p.parent = rose_
            p.rotation_euler = (0, -(math.pi / 2 - 2 * math.pi * i / NP), 0)
            o = new(f"blade{i}", pieces.blades[i % 2], loc=(11.12, 0, 0))
            o.parent = p
            o.rotation_mode = "XYZ"
            play(o, ts.rose, -12, 9, lock, ["rotation_euler"])
            play(o, ts.rose, -45, 0, stay, ["location"])
            glowing(o, ts.rose, 5.0, 0.0, 14.0)
            if still is None:
                for fr, v in ((0, True), (ts.rose - 12, False)):
                    o.hide_render = v
                    _ = o.keyframe_insert("hide_render", frame=fr)
            else:
                o.hide_render = still < ts.rose - 12
    if floor:
        c.floor = floor_obj(ts.floor, still)
        c.all += c.floor
    if sea:
        o = c.water = sea_obj(water=water)
        o["front"] = 400.0 if still is not None else -5.0
        o["film"] = 0.0 if still is None else 1.0
        if still is None:
            for t in range(-1, 60):
                o["front"] = _run(t)
                _ = o.keyframe_insert('["front"]', frame=ts.floor + t)
    if sun:
        m = emit("C_sun", "#FFEBD0", 9)
        material_cycles(m).emission_sampling = "NONE"
        _, bars, core = cursor_sun(mat=m)
        pose_sun(bars, core, 1.0)
        for o in [*bars, core]:
            o.visible_diffuse = False
            o.visible_volume_scatter = False
            o.visible_shadow = False
    return c

def _pop(o: Object, t: float) -> None:
    z = 0.0 if t < -1 else (1.35 if t < 1 else 1 + 0.35 * math.exp(-(t - 1) / 2.0))
    o.scale = (z, z, z)

def floor_obj(f0: float, still: float | None) -> list[Object]:
    """black stone with a map of brass = plan of the star vault, 5 cm under the level of the sea (nave_mat.floor).
    property 'front' = how far (m) the gold has run from the point of ignition, 'hot' = heat of its edge"""
    m = nave_mat.floor("C_floor", FLOOR_C)
    out: list[Object] = []

    def burn(o: Object, t: float) -> None:
        o["front"] = _run(t)
        o["hot"] = float(0 if t < 0 else 0.25 + 1.0 * math.exp(-t / 26.0))
        # white hot when the line runs by, then it cools to brass that needs light
        o["glow"] = float(0 if t < 0 else 0.24 + 0.34 * math.exp(-t / 11.0))

    for name, x0, x1 in (("floor_nave", -13, 13), ("floor_L", -AX, -13), ("floor_R", 13, AX)):
        y0, y1 = row(0) - BAY, row(NB - 1) + BAY
        me = bpy.data.meshes.new(name)
        me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
        n = (y1 - y0) / BAY
        bl.fill(bl.uv(me, "UV"), "uv", [0, 0, 1, 0, 1, n, 0, n])
        o = obj(name, me, m, loc=(0, 0, -0.05))
        out.append(o)
        if still is None:
            for t in range(-1, 60):
                burn(o, t)
                for p in ('["front"]', '["hot"]', '["glow"]'):
                    _ = o.keyframe_insert(p, frame=f0 + t)
        else:
            burn(o, min(400, still - f0))
            if still - f0 > 90:
                o["hot"] = 0.0
            o["glow"] = 0.42
    return out

FLOOR_C: Final[float] = row(6) + BAY / 2  # 123.5: the sun under her boot at f654

def sea_obj(water: Water | None = None) -> Object:
    """black mirror water, one sheet for everything. below it the floor shows through where one looks down steeply"""
    me = bpy.data.meshes.new("C_sea")
    s = 7000 / 2
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    m, nt, o = new_mat("C_sea")
    x = NX(nt)
    p = x(nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"])
    v = nt.nodes.new("ShaderNodeValue")
    v.label = "time"
    d = driver(v.outputs[0], "default_value")
    d.expression = "frame"
    t = x(v.outputs[0])
    n1 = x.noise(p * (0.16, 0.42, 0.3), 1.0, 4, 0.55, w=t * 0.010)
    n2 = x.noise(p * (0.9, 2.0, 1.0), 1.0, 3, 0.5, w=t * 0.022)
    h = (n1 * 0.75 + n2 * 0.10) * x.attr("swell", "OBJECT")
    spray: tuple[V, V] | None = None
    if water:
        hs, fo, _mi = water_fx.water_tex(x, p, *water)
        h = h + hs * 6.5 * x.attr("swell", "OBJECT")
        fn = x.noise(p * (1.0, 1.0, 1.0) + x.vec(0.0, 0.0, t * 0.02), 1.15, 6, 0.62, dist=0.9)
        fn2 = x.abs(x.noise(p, 3.1, 3, 0.6, dist=0.6) - 0.5) * 2.0
        spray = x.smooth(0.0, 0.30, fo * 1.15 - fn * 0.95 - fn2 * 0.55 + 0.10), fn
    g_ = G(nt)
    fr_, fh_, fk_, fd_ = nave_mat.film(g_, X(g_, p.s), FLOOR_C)

    def wr(q: X) -> V:
        return x(q.s)  # skin of water on the slabs

    bu = add_node(nt, "ShaderNodeBump")
    put(bu.inputs["Strength"], 0.20)
    put(bu.inputs["Distance"], 0.55)
    bu.label = "swell"
    connect(nt, (h * (1.0 - wr(fk_) * 0.55 * wr(fd_)) + wr(fh_) * wr(fk_) * (1.0 / 0.11)).s, bu.inputs["Height"])
    g1 = add_node(nt, "ShaderNodeBsdfGlossy")
    connect(nt, (0.035 * (1.0 - wr(fk_))).s, g1.inputs["Roughness"])
    connect(nt, bu.outputs[0], g1.inputs["Normal"])
    g2 = add_node(nt, "ShaderNodeBsdfGlossy")
    connect(nt, fr_.s, g2.inputs["Roughness"])
    connect(nt, bu.outputs[0], g2.inputs["Normal"])
    g = add_node(nt, "ShaderNodeMixShader")
    connect(nt, (wr(fk_) * wr(fd_)).s, g.inputs[0])
    connect(nt, g1.outputs[0], g.inputs[1])
    connect(nt, g2.outputs[0], g.inputs[2])
    fr = add_node(nt, "ShaderNodeFresnel")
    put(fr.inputs["IOR"], 1.40)
    connect(nt, bu.outputs[0], fr.inputs["Normal"])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    put(tr.inputs[0], (0.80, 0.76, 0.72, 1))
    ms = add_node(nt, "ShaderNodeMixShader")
    connect(nt, fr.outputs[0], ms.inputs[0])
    connect(nt, tr.outputs[0], ms.inputs[1])
    connect(nt, g.outputs[0], ms.inputs[2])
    last = ms.outputs[0]
    if spray:
        foam, fn = spray
        c_, k_ = water_fx.spray_light(x, 0.34, 1.25)
        df = add_node(nt, "ShaderNodeEmission")
        connect(nt, c_.s, df.inputs[0])
        connect(nt, (k_ * (0.55 + fn * 0.8)).s, df.inputs[1])
        material_cycles(m).emission_sampling = "NONE"
        tl = add_node(nt, "ShaderNodeBsdfDiffuse")
        put(tl.inputs[0], (0.7, 0.66, 0.60, 1))
        fm = add_node(nt, "ShaderNodeMixShader")
        put(fm.inputs[0], 0.35)
        connect(nt, df.outputs[0], fm.inputs[1])
        connect(nt, tl.outputs[0], fm.inputs[2])
        q = add_node(nt, "ShaderNodeMixShader")
        connect(nt, (foam * 0.92).s, q.inputs[0])
        connect(nt, last, q.inputs[1])
        connect(nt, fm.outputs[0], q.inputs[2])
        last = q.outputs[0]
    connect(nt, last, o.inputs["Surface"])
    w = obj("SEA", me, m)
    w["swell"] = 1.0
    w["front"] = -5.0
    w["film"] = 0.0
    bed = bpy.data.meshes.new("C_bed")
    bed.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    bm_, nt2, o2 = new_mat("C_bed")
    df = add_node(nt2, "ShaderNodeBsdfDiffuse")
    put(df.inputs[0], (0.0015, 0.0013, 0.0013, 1))
    connect(nt2, df.outputs[0], o2.inputs["Surface"])
    _ = obj("SEABED", bed, bm_, loc=(0, 0, -0.10))
    return w

# ---------------------------------------------------------------- light and air of the first drop
def ray(d: tuple[float, float, float], power: float, col: str, angle: float = 0.02, vol: bool = True) -> Object:
    ls = sun_light((0, 0, 0), power, col, angle)
    ls.rotation_mode = "QUATERNION"
    ls.rotation_quaternion = Vector(d).normalized().to_track_quat("-Z", "Y")
    ls.visible_volume_scatter = vol
    ls.visible_glossy = vol or power > 3
    return ls

class Lights(NamedTuple):
    key: list[Object]
    air: Object
    fill: Object
    bounce: Object

def light_drop1(key: float = 14.0, air: float = 5.0, fill: float = 1.6, bounce: float = 1.2) -> Lights:
    """key: the sun on the stone; air: the same sun in the haze (separate, so that both can be graded); fill: a cool
    breath from behind the camera; bounce: warm light thrown up by the water"""
    # the sun is 20 degrees wide: its two edges reach round the rows of columns
    k = [ray((q * 0.30, -0.93, -0.20), key, "#FFEBD2", 0.03, False) for q in (1, -1)]
    a = ray((0, -0.985, -0.17), air, "#FFDFB8", 0.012)
    lamp(a).diffuse_factor = 0
    f = ray((0.30, 0.90, -0.32), fill, "#A6AEC8", 0.35, False)
    b = ray((0.05, -0.16, 0.98), bounce, "#FFC288", 0.6, False)
    air_only(a)
    if flat := [o for o in bpy.data.objects if o.name.startswith(("SEA", "floor_"))]:
        dry = bpy.data.collections.new("NO_SEA")
        for o in flat:
            dry.objects.link(o)
        for q in dry.collection_objects:
            q.light_linking.link_state = "EXCLUDE"
        for item in k:
            item.light_linking.receiver_collection = dry
    for o in bpy.data.objects:
        if o.name.startswith(("SEA", "floor_")):
            o.visible_shadow = False  # the bounce comes from below
    return Lights(k, a, f, b)

def air_only(light: Object) -> None:
    """light seen by the haze only"""
    light.visible_diffuse = False
    light.visible_glossy = False
    light.visible_transmission = False

def haze_drop1(
    low: float = 0.0040,
    high: float = 0.0008,
    top: int = 240,
    g: float = 0.72,
    col: str = "#FFD8AE",
    far: float = 0.0011,
    water: Water | None = None,
    mist: float = 0.030,
    amb: float = 0.13,
) -> tuple[Object, Object]:
    """amber haze: thick on the water round the cathedral, thin above it, a thin veil out to the sun.
    water=(folder,f0,f1): the mist on the sea is simulated and gets pushed away by the eruptions"""
    if not water:
        v = fog((1500, 440, top), (0, 90, top / 2 - 0.02), aniso=g, color=col, ground=(low, high))
    else:
        _ = bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 90, top / 2 - 0.02))
        v = picked()
        v.scale = (1500, 440, top)
        m, nt, o = new_mat("haze")
        x = NX(nt)
        q = add_node(nt, "ShaderNodeVolumePrincipled")
        put(q.inputs["Anisotropy"], g)
        put(q.inputs["Color"], lin(col))
        p = x(nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"])
        z = x.xyz(p)[2]
        base = x.map(z, 0.0, top * 0.8, low, high, "SMOOTHERSTEP")
        mi = water_fx.water_tex(x, p, *water)[2]
        low_ = x.exp(z * -0.16) * (mi - 0.35) * mist
        dens = (base + low_) * x.attr("clear", "OBJECT")
        connect(nt, dens.s, q.inputs["Density"])
        put(q.inputs["Emission Color"], lin("#574A52"))
        connect(nt, (dens * amb).s, q.inputs["Emission Strength"])
        connect(nt, q.outputs[0], o.inputs["Volume"])
        _ = bl.mesh(v).materials.append(m)
    v["clear"] = 1.0
    v.name = "HAZE"
    w = fog((3000, 1200, 700), (0, 310.02 + 600, 349.98), aniso=g, color=col, density=far)
    w.name = "HAZE_far"
    return v, w  # amb: the air glows a little by itself, so there is depth away from the sun too

def water_events(t: Timeline) -> tuple[list[list[float]], list[list[float]]]:
    """what hits the sea, for water_fx.simulate -> events, solids"""
    ev: list[list[float]] = []
    so: list[list[float]] = []
    for tab, x_, r, st in ((t.col, W / 2, 2.36, 1.0), (t.aisle, AX, 1.55, 0.55), (t.pylon, PX, 1.5, 0.6)):
        for k, f in tab.items():
            for s in (-1, 1):
                ev.append([float(f), s * x_, row(k), r, st])
                so.append([s * x_, row(k), r, float(f) + 6])
    return ev, so

# ---------------------------------------------------------------- public
def cathedral(
    built: float = 1.0,
    sea: bool = True,
    floor: bool = True,
    sun: bool = True,
    rose: bool = True,
    banners: bool = True,
    lances: bool = True,
) -> Cathedral:
    return _build(
        ts=TIMELINE,
        still=474 + 270 * built if built < 1 else 99999,
        sea=sea,
        floor=floor,
        sun=sun,
        rose=rose,
        banners=banners,
        lances=lances,
    )

def raise_cathedral(t: Timeline = TIMELINE, water: Water | None = None, wind_from: int | None = None) -> Cathedral:
    return _build(t, None, water=water, wind_from=wind_from)
