from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

from common.bl import layer, layer_of, mesh
from common.kinds import F64, Ints, Row

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, CubicSpline

if TYPE_CHECKING:
    from char.lib.rig import Ctx

    import bpy

type Faces = Ints | Sequence[Sequence[int]]
# a profile or a path in the plane
type Points = Sequence[tuple[float, float]]

TAU: Final[float] = 2 * math.pi

def ss(a: float, b: float, x: float | F64) -> F64:
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def unit(v: F64) -> F64:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def columns(p: F64) -> list[F64]:
    """the values along the last axis, each as an array of its own"""
    return list(np.moveaxis(p, -1, 0))

def gnorm(ps: F64, cu: bool = False) -> F64:
    """unit dP/du x dP/dv of a (nv,nu,3) grid"""
    if cu:
        du = np.roll(ps, -1, 1) - np.roll(ps, 1, 1)
    else:
        du = np.gradient(ps, axis=1)
    return unit(np.cross(du, np.gradient(ps, axis=0)))

def lengths(ps: F64) -> F64:
    """way along a polyline to each of its points"""
    return np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))])

def resample(ps: F64, n: int, closed: bool = False) -> F64:
    """uniform arc length through a cubic spline"""
    p = np.concatenate([ps, ps[:1]]) if closed else ps
    d = lengths(p)
    c = CubicSpline(d, p, bc_type="periodic" if closed else "not-a-knot" if len(p) > 3 else "natural")
    u = np.linspace(0, float(d[-1]), 2000)
    e = lengths(c(u))
    end = float(e[-1])
    return c(np.interp(np.linspace(0, end, n + 1)[:-1] if closed else np.linspace(0, end, n), e, u))

@final
class Fr:
    """rotation minimising frames of a path"""

    def __init__(self, ps: F64, up: Row) -> None:
        t = unit(np.gradient(ps, axis=0))
        n: F64 = np.asarray(up, float)
        n = unit(n - t[0] * n.dot(t[0]))
        ns = [n]
        for i in range(1, len(ps)):
            n = ns[-1] - t[i] * ns[-1].dot(t[i])
            ns.append(n / (np.linalg.norm(n) + 1e-12))
        self.points: F64 = ps
        self.tangents: F64 = t
        self.normals: F64 = np.array(ns)
        self.sides: F64 = np.cross(t, self.normals)

def dark(o: bpy.types.Object, k: F64) -> None:
    """contact shade painted into the mesh (vertex attribute `dk`, 0 open .. 1 deep): between the links of a chain, in
    the grooves of a button, on the cloth under a chain"""
    shade = np.asarray(k, np.float32)
    if shade.max(initial=0) <= 0.01:
        return
    me = mesh(o)
    a = layer_of(me, "dk") if "dk" in me.attributes else layer(me, "dk", "FLOAT", "POINT")
    a.data.foreach_set("value", shade)

# ------------------------------------------------------------------ mesh builder
@final
class Mesh:
    """collects parts: vertices, faces (lists of index tuples or (m,4) arrays), per-loop uv, material index, dense
    weights {bone: array}, line taper"""

    def __init__(self) -> None:
        self.verts: list[F64] = []
        self.faces: list[Sequence[int]] = []
        self.uvs: list[F64] = []
        self.mats: list[Ints] = []
        self.weights: list[dict[str, F64]] = []
        self.tones: list[F64] = []
        self.keeps: list[F64] = []
        self.n: int = 0

    def add(
        self,
        vs: F64,
        f_all: Faces,
        w_all: dict[str, F64] | str,
        u: F64 | None = None,
        ms: int | Ints = 0,
        ts: F64 | None = None,
        mirror: bool = False,
        dk: F64 | None = None,
    ) -> Mesh:
        """w_all: weights per bone, or the one bone that carries the part"""
        n = len(vs)
        fs = [tuple(int(i) for i in f) for f in f_all]
        us = np.zeros((sum(len(f) for f in fs), 2)) if u is None else u
        ws = {w_all: np.ones(n)} if isinstance(w_all, str) else w_all
        if mirror:
            ws = {flip(b): w for b, w in ws.items()}
            us = us.copy()
            o = 0
            for f in fs:
                us[o : o + len(f)] = us[o : o + len(f)][::-1]
                o += len(f)
            fs = [f[::-1] for f in fs]
        self.verts.append(vs * np.array([-1, 1, 1]) if mirror else vs)
        self.faces.extend(tuple(i + self.n for i in f) for f in fs)
        self.uvs.append(us)
        self.mats.append(np.broadcast_to(np.asarray(ms), (len(fs),)))
        self.weights.append(ws)
        self.tones.append(np.ones(n) if ts is None else np.broadcast_to(ts, (n,)))
        self.keeps.append(np.zeros(n) if dk is None else np.broadcast_to(dk, (n,)))
        self.n += n
        return self

    def out(
        self,
        ctx: Ctx,
        name: str,
        mats: bpy.types.Material | list[bpy.types.Material],
        outline: float = 0.002,
        sharp: int | None = None,
        taper: bool = False,
        line: str = "line",
    ) -> bpy.types.Object:
        vs = np.concatenate(self.verts)
        ws: dict[str, F64] = {}
        o = 0
        for v, w in zip(self.verts, self.weights):
            for b, x in w.items():
                ws.setdefault(b, np.zeros(len(vs)))[o : o + len(v)] = x
            o += len(v)
        tot = np.zeros(len(vs))
        for x in ws.values():
            tot += x
        assert tot.min() > 1e-3, (name, "unweighted vertices", int((tot < 1e-3).sum()))
        ls: list[tuple[str, Ints, F64]] = []
        for b, w in ws.items():
            share = w / tot
            if len(i := np.where(share > 2e-3)[0]):
                ls.append((b, i, share[i]))
        made = ctx.mesh(
            name=name,
            v=vs,
            fs=self.faces,
            mats=mats,
            weights=ls,
            uv=np.concatenate(self.uvs),
            outline=outline,
            mat_idx=np.concatenate(self.mats),
            sharp=sharp,
            normals="keep",
            thick_w=np.concatenate(self.tones) if taper else None,
            line=line,
        )
        dark(made, np.concatenate(self.keeps))
        return made

def flip(b: str) -> str:
    """the bone of the other side"""
    if b.endswith(".L"):
        return b[:-2] + ".R"
    if b.endswith(".R"):
        return b[:-2] + ".L"
    return b

def sheet_faces(nv: int, nu: int, cu: bool = False, flip: bool = False) -> tuple[Ints, Ints]:
    j, i = np.meshgrid(np.arange(nv - 1), np.arange(nu if cu else nu - 1), indexing="ij")
    j, i = j.ravel(), i.ravel()
    k = (i + 1) % nu
    fs = np.stack([j * nu + i, j * nu + k, (j + 1) * nu + k, (j + 1) * nu + i], 1)
    i_all = np.stack(
        [np.stack([j, i], 1), np.stack([j, i + 1], 1), np.stack([j + 1, i + 1], 1), np.stack([j + 1, i], 1)], 1
    )
    return (fs[:, ::-1], i_all[:, ::-1]) if flip else (fs, i_all)

class Slab(NamedTuple):
    """vertices, faces, uv per loop, face material (0 outer, 1 inner, 2 rim) and rep(x) which lifts a (nv,nu) grid to
    the vertices"""

    v: F64
    f: Ints
    u: F64
    m: Ints
    rep: Callable[[F64], F64]

    @property
    def lining(self) -> Ints:
        """material per face: 1 inside, 0 outside and on the rim"""
        return np.minimum(self.m, 1) * (self.m == 1)

def _twice(x: F64) -> F64:
    return np.concatenate([x.reshape(-1)] * 2)

def slab(ps: F64, th: float | F64, out: int = 1, cu: bool = False, uv: F64 | None = None) -> Slab:
    """Closed cloth slab. ps (nv,nu,3) is the OUTER face, th thickness (scalar or grid), out=+1 when du x dv points
    outwards. uv (nv,nu+cu,2)."""
    nv: int = ps.shape[0]
    nu: int = ps.shape[1]
    i_all = ps - gnorm(ps, cu) * out * np.broadcast_to(np.asarray(th, float), (nv, nu))[..., None]
    n = nv * nu
    vs = np.concatenate([ps.reshape(-1, 3), i_all.reshape(-1, 3)])
    if uv is None:
        a, b = np.meshgrid(np.linspace(0, 1, nu + cu), np.linspace(0, 1, nv))
        uv = np.stack([a, b], -1)
    fo, io = sheet_faces(nv, nu, cu, out < 0)
    fi, ii = sheet_faces(nv, nu, cu, out > 0)
    fs = [fo, fi + n]
    qs = [io, ii]
    ms: list[Ints] = [np.zeros(len(fo), int), np.ones(len(fi), int)]

    def rim(a: Ints, b: Ints, ia: Ints, ib: Ints, fl: bool) -> None:  # strip between outer edge a and inner edge a+n
        f = np.stack([a, b, b + n, a + n], 1)
        i = np.stack([ia, ib, ib, ia], 1)
        if fl:
            f = f[:, ::-1]
            i = i[:, ::-1]
        fs.append(f)
        qs.append(i)
        ms.append(np.full(len(f), 2))

    i = np.arange(nu if cu else nu - 1)
    k = (i + 1) % nu
    z = np.zeros_like(i)
    e = z + nv - 1
    o = out > 0
    rim(i, k, np.stack([z, i], 1), np.stack([z, i + 1], 1), o)
    rim(e * nu + i, e * nu + k, np.stack([e, i], 1), np.stack([e, i + 1], 1), not o)
    if not cu:
        j = np.arange(nv - 1)
        z = np.zeros_like(j)
        e = z + nu - 1
        rim(j * nu, (j + 1) * nu, np.stack([j, z], 1), np.stack([j + 1, z], 1), not o)
        rim(j * nu + nu - 1, (j + 1) * nu + nu - 1, np.stack([j, e], 1), np.stack([j + 1, e], 1), o)
    q = np.concatenate(qs)
    u = uv[q[..., 0], q[..., 1]].reshape(-1, 2)
    return Slab(vs, np.concatenate(fs), u, np.concatenate(ms), _twice)

def tube(
    ps: F64,
    sec: Points,
    rx: float | Row,
    ry: float | Row | None = None,
    up: Row = (0, -1, 0),
    closed: bool = False,
    cap: bool = True,
    frame: tuple[F64, F64] | None = None,
) -> tuple[F64, list[tuple[int, ...]], F64]:
    """sweep a closed 2D section (counter clockwise) along ps. Returns vertices, faces, uv"""
    n = len(ps)
    section = np.asarray(sec, float)
    m = len(section)
    wide = np.broadcast_to(np.asarray(rx, float), (n,))
    high = wide if ry is None else np.broadcast_to(np.asarray(ry, float), (n,))
    if frame is None:
        f = Fr(np.concatenate([ps[-1:], ps, ps[:1]]) if closed else ps, up)
        s_all, n_ = f.sides, f.normals
        if closed:  # spread the frame's closing error
            e = math.atan2(float(np.dot(f.normals[-1], f.sides[1])), float(np.dot(f.normals[-1], f.normals[1])))
            a = -np.linspace(0, 1, n, endpoint=False) * e
            c, s_ = np.cos(a)[:, None], np.sin(a)[:, None]
            s_all, n_ = f.sides[1:-1] * c + f.normals[1:-1] * s_, f.normals[1:-1] * c - f.sides[1:-1] * s_
    else:
        s_all, n_ = frame
    v = (
        ps[:, None]
        + s_all[:, None] * (section[None, :, :1] * wide[:, None, None])
        + n_[:, None] * (section[None, :, 1:] * high[:, None, None])
    ).reshape(-1, 3)
    r = n if closed else n - 1
    i, k = np.meshgrid(np.arange(r), np.arange(m), indexing="ij")
    i, k = i.ravel(), k.ravel()
    i2 = (i + 1) % n
    k2 = (k + 1) % m
    fs = [tuple(int(j) for j in x) for x in np.stack([i * m + k, i * m + k2, i2 * m + k2, i2 * m + k], 1)]
    us = np.stack(
        [
            np.stack([k / m, i / r], 1),
            np.stack([(k + 1) / m, i / r], 1),
            np.stack([(k + 1) / m, (i + 1) / r], 1),
            np.stack([k / m, (i + 1) / r], 1),
        ],
        1,
    ).reshape(-1, 2)
    if cap and not closed:
        fs += [tuple(range(m))[::-1], tuple((n - 1) * m + q for q in range(m))]
        us = np.concatenate([us, np.full((2 * m, 2), 0.5)])
    return v, fs, us

def ngon(n: int, ph: float = 0.0) -> list[tuple[float, float]]:
    return [(math.cos(TAU * k / n + ph), math.sin(TAU * k / n + ph)) for k in range(n)]

def _seat(n: Row, up: Row) -> tuple[F64, F64, F64]:
    """axis n of a button and two directions square to it"""
    axis = unit(np.asarray(n, float))
    u: F64 = np.asarray(up, float)
    u = unit(u - axis * u.dot(axis))
    return axis, u, np.cross(u, axis)

def _lathe(nu: int, m: int) -> tuple[list[tuple[int, ...]], F64]:
    """faces and uv of m rings of nu points under one pole, closed at the bottom"""
    fs: list[tuple[int, ...]] = []
    us: list[tuple[float, float]] = []
    for j in range(m - 1):
        for i in range(nu):
            fs.append((j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i))
            us += [(i / nu, j / m), ((i + 1) / nu, j / m), ((i + 1) / nu, (j + 1) / m), (i / nu, (j + 1) / m)]
    for i in range(nu):
        fs.append(((m - 1) * nu + i, (m - 1) * nu + (i + 1) % nu, m * nu))
        us += [(i / nu, 1 - 1 / m), ((i + 1) / nu, 1 - 1 / m), (i / nu, 1)]
    fs.append(tuple(range(nu))[::-1])
    us += [(0, 0)] * nu
    return fs, np.array(us)

def dome(
    c: Row, n: Row, r: float, h: float, up: Row = (0, 0, 1), nu: int = 16, nv: int = 5
) -> tuple[F64, list[tuple[int, ...]], F64]:
    """button: lathe a profile [(radius, height)...] (outer rim first, pole last) around the axis n at c"""
    axis, u, s = _seat(n, up)
    prof = [(1.0, -0.35), (1.0, 0.0), *((math.cos(a), math.sin(a)) for a in np.linspace(0.12, math.pi / 2, nv)[:-1])]
    a = np.arange(nu) * TAU / nu
    vs: list[F64] = [
        np.asarray(c) + (np.cos(a)[:, None] * s + np.sin(a)[:, None] * u) * (q * r) + axis * (z * h) for q, z in prof
    ]
    vs.append((np.asarray(c) + axis * h)[None])
    fs, us = _lathe(nu, len(prof))
    return np.concatenate(vs), fs, us

def sunbutton(
    c: F64, n: Row, r: float, h: float, up: Row = (0, 0, 1), nu: int = 96
) -> tuple[F64, list[tuple[int, ...]], F64, F64]:
    """gold button: a dome in a ring of 24 petals inside a milled rim. Returns vertices, faces, uv and the shade in
    its grooves"""
    axis, u, s = _seat(n, up)
    a = np.arange(nu) * TAU / nu
    pe = np.abs(np.cos(12 * a)) ** 0.8
    # radius, height and shade of every ring from the outside to the dome
    rings: list[tuple[float | F64, float | F64, float | F64]] = [
        (1.0, -0.35, 0.0),
        (1.03, 0.18, 0.0),
        (1.0, 0.46, 0.0),
        (0.93, 0.62, 0.0),
        (0.86, 0.52, 0.15),
        (0.815, 0.26, 0.85),  # rim
        (0.72 + 0.075 * pe, 0.27 + 0.10 * pe, 0.75 - 0.55 * pe),
        (0.63, 0.32 + 0.34 * pe, 0.55 * (1 - pe)),
        (0.52, 0.36 + 0.44 * pe, 0.60 * (1 - pe)),
        (0.41, 0.36 + 0.42 * pe, 0.60 * (1 - pe)),
        (0.325, 0.33 + 0.20 * pe, 0.70),  # petals
        (0.285, 0.40, 0.80),
        (0.262, 0.66, 0.10),
        (0.20, 0.92, 0.0),
        (0.11, 1.06, 0.0),  # dome
    ]

    def full(x: float | F64) -> F64:
        return np.broadcast_to(np.asarray(x, float), (nu,))

    vs = [
        c + (np.cos(a)[:, None] * s + np.sin(a)[:, None] * u) * (full(q) * r)[:, None] + axis * (full(z) * h)[:, None]
        for q, z, _k in rings
    ]
    vs.append((c + axis * (1.11 * h))[None])
    fs, us = _lathe(nu, len(rings))
    return np.concatenate(vs), fs, us, np.concatenate([*(full(k) for _q, _z, k in rings), np.zeros(1)])

def ringlet(c: F64, n: F64, rs: float, r: float, seg: int = 14, sec: int = 6) -> tuple[F64, list[tuple[int, ...]], F64]:
    """small metal ring at c that lies on the surface with normal n. Returns vertices, faces, uv"""
    n = unit(n)
    a = unit(np.cross(n, [0, 0, 1.0]))
    q = np.arange(seg) * TAU / seg
    return tube(
        ps=c + rs * (np.cos(q)[:, None] * a + np.sin(q)[:, None] * np.cross(n, a)),
        sec=ngon(sec),
        rx=r,
        up=n,
        closed=True,
    )

def rolled(ps: F64, out: int = 1, closed: bool = False, b: float = 0.00035) -> tuple[F64, F64]:
    """the hem of a frill grid (rows x columns x 3, last row = hem) becomes a narrow roll that stands out by b metres.
    Returns the grid with three more rows and the height 0..1 of every row"""
    nv = len(ps)
    n = (gnorm(ps, closed) * out)[-1]
    a, z = ps[-2], ps[-1]
    rs = ((0.45, 0.0), (0.72, 0.9), (0.90, 1.0))
    v = np.linspace(0, 1, nv)
    grid = [ps[:-1], *((a + (z - a) * f + n * (b * g))[None] for f, g in rs), (z - n * b * 0.15)[None]]
    return np.concatenate(grid), np.array([*v[:-1], *(v[-2] + (1 - v[-2]) * f for f, _ in rs), 1.0])

# ------------------------------------------------------------------ folds
@dataclass(slots=True, frozen=True)
class Groove:
    """one groove: it lies at u, w wide and d deep, starts at its free tip v0 and is deepest at the gather v1; with v2
    it dies away again between v1 and v2. sl: how far u moves per v, cr: height of the crest beside it. big tells the
    kinds of folds of a balloon sleeve apart (see top.puff_folds)"""

    u: float
    w: float
    d: float
    v0: float
    v1: float
    v2: float | None = None
    sl: float = 0.0
    cr: float = 0.40
    big: int = 0

    def at(self, v: float) -> float:
        """u of the groove at v"""
        return self.u + self.sl * (v - self.v1)

    def amp(self, v: F64) -> F64:
        a = np.clip((v - self.v0) / (self.v1 - self.v0), 0, 1) ** 0.75
        return a if self.v2 is None else a * (1 - ss(0, 1, (v - self.v1) / (self.v2 - self.v1)))

@final
class Folds:
    """list of grooves on a (u,v) domain. u is cyclic when period is given (all lengths of u in metres of arc)."""

    def __init__(self, items: list[Groove], period: float | None = None) -> None:
        self.it: list[Groove] = items
        self.p: float | None = period

    def du(self, u: F64, f: Groove, v: F64) -> F64:
        d = u - (f.u + f.sl * (v - f.v1))
        return d if self.p is None else (d + self.p / 2) % self.p - self.p / 2

    def disp(self, u: F64, v: F64) -> F64:
        ds = np.zeros(np.broadcast(u, v).shape)
        for f in self.it:
            a = f.amp(v)
            w = f.w * (1 - 0.35 * a)
            x = np.abs(self.du(u, f, v)) / w
            ds = ds + a * f.d * (-np.exp(-(x**1.7)) + f.cr * np.exp(-(((x - 1.75) / 0.75) ** 2)))
        return ds

# ------------------------------------------------------------------ torso
#        a      ys     zs      yf     zf      yb     zb      n    p      (outer cloth of the blouse body, neck -> waist)
RINGS: Final[F64] = np.array(
    [
        (0.0405, 0.0190, 1.4530, -0.0180, 1.4400, 0.0560, 1.4520, 2.00, 2.0),
        (0.0570, 0.0240, 1.4458, -0.0265, 1.4245, 0.0655, 1.4370, 2.00, 2.5),
        (0.0780, 0.0290, 1.4395, -0.0385, 1.4020, 0.0745, 1.4140, 2.05, 3.5),
        (0.1030, 0.0320, 1.4332, -0.0515, 1.3770, 0.0800, 1.3860, 2.15, 5.0),
        (0.1215, 0.0330, 1.4262, -0.0635, 1.3520, 0.0825, 1.3580, 2.25, 6.0),
        (0.1300, 0.0320, 1.4080, -0.0740, 1.3290, 0.0820, 1.3310, 2.35, 6.0),
        (0.1275, 0.0270, 1.3740, -0.0820, 1.3080, 0.0785, 1.3050, 2.35, 5.0),
        (0.1140, 0.0180, 1.3370, -0.0868, 1.2890, 0.0725, 1.2810, 2.30, 3.5),
        (0.1005, 0.0080, 1.3030, -0.0885, 1.2720, 0.0650, 1.2590, 2.25, 2.5),
        (0.0945, 0.0000, 1.2740, -0.0880, 1.2575, 0.0565, 1.2480, 2.20, 2.0),
        (0.0885, -0.0070, 1.2500, -0.0868, 1.2440, 0.0480, 1.2330, 2.20, 2.0),
        (0.0770, -0.0150, 1.2290, -0.0850, 1.2300, 0.0395, 1.2190, 2.15, 2.0),
        (0.0670, -0.0240, 1.2000, -0.0850, 1.2050, 0.0350, 1.1960, 2.15, 2.0),
        (0.0655, -0.0270, 1.1700, -0.0855, 1.1700, 0.0345, 1.1650, 2.15, 2.0),
    ]
)

@final
class Torso:
    def __init__(self) -> None:
        r = RINGS
        ps = np.stack(
            [
                np.stack([r[:, 0], r[:, 1], r[:, 2]], 1),
                np.stack([0 * r[:, 0], r[:, 3], r[:, 4]], 1),
                np.stack([0 * r[:, 0], r[:, 5], r[:, 6]], 1),
            ]
        )
        d = np.linalg.norm(np.diff(ps, axis=1), axis=2).mean(0)
        way = np.concatenate([np.zeros(1), np.cumsum(d)])
        self.length: float = way[-1]
        self.t: F64 = way / self.length
        self.sp: CubicSpline = CubicSpline(self.t, r)
        # dense table for inverse look-ups
        self.th: F64 = np.linspace(-math.pi, math.pi, 721)
        self.tt: F64 = np.linspace(0, 1, 601)
        a, b = np.meshgrid(self.th, self.tt)
        self.tab: F64 = self.point(a, b)

    def point(self, th: float | F64, t: float | F64, bust: bool = True) -> F64:
        th, t = np.broadcast_arrays(np.asarray(th, float), np.asarray(t, float))
        q = self.sp(np.clip(t, 0, 1))
        a, ys, zs, yf, zf, yb, zb, n, p = columns(q)
        c, k = np.cos(th), np.sin(th)
        e = 2 / n
        cy = np.abs(c) ** e
        f = c > 0
        w = 1 - np.abs(k) ** p
        x = a * np.sign(k) * np.abs(k) ** e
        y = np.where(f, ys - (ys - yf) * cy, ys + (yb - ys) * cy)
        z = np.where(f, zs + (zf - zs) * w, zs + (zb - zs) * w)
        if bust:
            g = (
                0.0105
                * (
                    np.exp(-(((x - 0.046) / 0.034) ** 2) - ((z - 1.288) / 0.036) ** 2)
                    + np.exp(-(((x + 0.046) / 0.034) ** 2) - ((z - 1.288) / 0.036) ** 2)
                )
                * f
            )
            y = y - g
            z = z + 0.12 * g
        return np.stack([x, y, z], -1)

    def normal(self, th: F64, t: F64) -> F64:
        e = 2e-3
        t = np.clip(t, e, 1 - e)
        return unit(
            -np.cross(self.point(th + e, t) - self.point(th - e, t), self.point(th, t + e) - self.point(th, t - e))
        )

    def off(self, th: F64, t: F64, o: float | F64) -> F64:
        return self.point(th, t) + self.normal(th, t) * np.asarray(o, float)[..., None]

    def find(self, x: float, z: float, back: bool = False) -> tuple[float, float]:
        """(theta,t) of the surface point seen at (x,z) from the front or the back"""
        t_ = self.tab
        m = (np.abs(self.th) > math.pi / 2) if back else (np.abs(self.th) <= math.pi / 2)
        d = np.hypot(t_[..., 0] - x, t_[..., 2] - z) + (~m)[None] * 9
        j, i = np.unravel_index(d.argmin(), d.shape)
        th, t = float(self.th[i]), float(self.tt[j])
        for _ in range(8):  # Newton in (theta,t)
            p = self.point(th, t)
            e = 1e-4
            a = (self.point(th + e, t) - p) / e
            b = (self.point(th, min(t + e, 1)) - p) / e
            ms = np.array([[a[0], b[0]], [a[2], b[2]]])
            r = np.array([x - p[0], z - p[2]])
            if abs(np.linalg.det(ms)) < 1e-7:
                break
            dl = np.linalg.solve(ms, r)
            th += float(np.clip(dl[0], -0.05, 0.05))
            t = float(np.clip(t + np.clip(dl[1], -0.03, 0.03), 0, 1))
        return th, t

    def front_y(self) -> CloughTocher2DInterpolator:
        """interpolator (x,z) -> y of the front face, for things that hang on the chest"""
        a, b = np.meshgrid(np.linspace(-1.45, 1.45, 90), np.linspace(0.0, 1, 90))
        q = self.point(a, b).reshape(-1, 3)
        return CloughTocher2DInterpolator(q[:, [0, 2]], q[:, 1])

def arc_param(ps: F64) -> F64:
    d = lengths(ps)
    return d / d[-1]
