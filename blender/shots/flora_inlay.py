from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import ClassVar, Final, final

from blender.shots import empire_base, flora
from blender.shots.ndsl import Finish, G, X, shader
from common import bl
from common.bl import put, scene, setup
from common.kinds import F64, Ints, Point, Vec, xyz

import bpy
import numpy as np
from scipy.interpolate import PchipInterpolator

# place along the axis of a petal and across it -> x, y
type Lay = Callable[[F64, F64], tuple[F64, F64]]
# size of a detail in metres -> how well it can be seen, 0..1
type Fade = Callable[[float], X]
# tree, its end, place, how fine details fade, clock of the city, size of a pixel there
type Slab = tuple[G, Finish, X, Fade, X, X]

LONG: Final[Sequence[tuple[float, float]]] = [
    (2.2, 0),
    (3.0, 0.24),
    (4.6, 0.62),
    (6.2, 0.76),
    (7.6, 0.60),
    (8.8, 0.26),
    (9.6, 0),
]
# half widths over the radius: the outlines of the long and the short petals
SHORT: Final[Sequence[tuple[float, float]]] = [
    (2.2, 0),
    (3.0, 0.26),
    (4.2, 0.56),
    (5.2, 0.60),
    (6.2, 0.42),
    (7.0, 0.18),
    (7.5, 0),
]
# half widths of the gold in metres: rim, spine at its root, side veins
WIRE: Final[float] = 0.0165
SPINE: Final[float] = 0.0150
SIDE: Final[float] = 0.0070
# heights of the bed and of the polished faces, width of the rounded rim
BED: Final[float] = 0.0055
TOP: Final[float] = 0.0230
ROUND: Final[float] = 0.021
POD: Final[float] = 1.02  # height of the podium (empire_city.POD)
HEART: Final[tuple[float, float, float]] = (2.56, 4.22, 0.0755)  # seed head: from, to, spacing (r = c sqrt n)

def outline(us: Sequence[tuple[float, float]], n: int = 97) -> tuple[F64, F64]:
    u = np.linspace(us[0][0], us[-1][0], 25)
    f = np.array(us)
    w = np.interp(u, f[:, 0], f[:, 1])
    w = np.convolve(np.pad(w, 2, "reflect", reflect_type="odd"), np.array([1, 2, 3, 2, 1.0]) / 9, "valid")
    w[0] = w[-1] = 0
    t = np.linspace(us[0][0], us[-1][0], n)
    return t, np.maximum(PchipInterpolator(u, w)(t), 0)

@final
class Mesh:
    """grids of points with ten numbers each: al, ac place along and across the petal (metres of the drawing) | ed
    distance to the wire | cid number of the stone 0..1 | pid number of the petal | su -1..1 from the shaded to the
    sunny side of the stone | fx,fy axis of the petal | tone 0..1 seeds from the inside out"""

    K: ClassVar[tuple[str, ...]] = ("al", "ac", "ed", "cid", "pid", "su", "fx", "fy", "tone")

    def __init__(self) -> None:
        self.verts: list[F64] = []
        self.faces: list[Ints] = []
        self.mats: list[Ints] = []
        self.marks: list[F64] = []
        self.n: int = 0

    def grid(self, ps: F64, arr: F64, mat: int, flip: bool = False) -> None:
        a: int = ps.shape[0]
        b: int = ps.shape[1]
        j, i = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
        o = (self.n + j * b + i).ravel()
        q = np.stack([o, o + 1, o + b + 1, o + b], 1)
        self.verts.append(ps.reshape(-1, 3))
        self.marks.append(arr.reshape(-1, len(self.K)))
        self.faces.append(q[:, ::-1] if flip else q)
        self.mats.append(np.full(len(o), mat))
        self.n += a * b

def attrs(shape: tuple[int, ...], **kw: float | F64) -> F64:
    return np.stack([np.broadcast_to(np.asarray(kw.get(k, 0.0), float), shape) for k in Mesh.K], -1)

def _near(ps: F64, qs: F64) -> F64:
    """distance of the points ps (n,2) from the polyline qs (m,2)"""
    a = qs[:-1]
    d = np.diff(qs, axis=0)
    ls = (d * d).sum(1) + 1e-12
    t = np.clip(((ps[:, None] - a[None]) * d[None]).sum(-1) / ls, 0, 1)
    return np.linalg.norm(ps[:, None] - a[None] - t[..., None] * d[None], axis=-1).min(1)

def _spread(length: float, k: float = 1.0) -> F64:
    """parameters 0..1 along a side of the given length, close together where the rim is round"""
    d = np.array([0, 0.004, 0.009, 0.015, 0.023, 0.035, 0.060, 0.110, 0.20, 0.33, 0.50]) * k
    d = d[d < max(length * 0.45, 1e-9)] / max(length, 1e-6)
    far = float(d[-1])
    m = np.linspace(far, 1 - far, 3)[1:-1]
    return np.r_[d, m, 1 - d[::-1]]

def sunward() -> F64:
    h = np.array(empire_base.SUN[:2], float)
    return h / np.linalg.norm(h)

def wire(
    ms: Mesh,
    cs: F64,
    h: F64,
    at: Lay,
    z: float,
    hs: float,
    pid: int,
    mat: int = 2,
    m: int = 7,
) -> None:
    """half-round gold wire along the points cs (n,2) in petal space, half widths h, from height z up by hs"""
    t = np.gradient(cs, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    u = np.linspace(-1, 1, m)
    s = cs[:, None] + n[:, None] * (h[:, None] * u[None])[..., None]
    x, y = at(s[..., 0], s[..., 1])
    zs = z + hs * np.sqrt(np.clip(1 - u**2, 0, 1)) ** 0.8
    qs = np.stack([x, y, np.broadcast_to(zs, x.shape)], -1)
    cr = np.cross(qs[1, m // 2] - qs[0, m // 2], qs[0, -1] - qs[0, 0])[2]
    ms.grid(qs, attrs(x.shape, al=s[..., 0], ac=s[..., 1], pid=pid), mat, flip=cr > 0)

def petal(
    m: Mesh,
    us: Sequence[tuple[float, float]],
    at: Lay,
    pid: int,
    mat: int,
    p0: float | None = None,
    side: int = 6,
    k: float = 1.0,
    z: float = 0.0,
    wk: float = 1.0,
) -> None:
    """one petal: at(p,q) -> x,y of the point p metres along the axis and q across; p0: where its stones begin; k:
    size of the drawing (the balcony has it at half size); wk: how thick the wires are"""
    t, w = outline(us)
    wr, sr, vr = WIRE * wk, SPINE * wk, SIDE * wk
    e = us[-1][0]
    start = us[0][0] + 0.05 if p0 is None else p0

    def width_at(p: F64) -> F64:
        return np.interp(p, t, w)

    def rim(p: F64) -> F64:
        return np.maximum(width_at(p) - wr / k, 0.0)

    def sp(p: F64) -> F64:
        return (sr / k) * np.clip((e - p) / (e - start), 0, 1) ** 0.7 + 0.0016 / k

    r = np.random.default_rng(700 + pid)
    s2 = sunward()
    hs = TOP - BED + 0.0012
    js = np.linspace(start + (0.55 if side > 4 else 0.5), e - 1.05, side) + r.normal(size=side) * 0.035
    ds = 0.34 + 0.62 * width_at(js)

    # side veins leave the spine steeply and bend towards the tip
    def vein(j: int, h: F64) -> F64:
        return js[j] + ds[j] * (0.52 * h + 0.48 * h * h)

    for j in range(side + 1):

        def lo(h: F64, j: int = j) -> F64:
            return vein(j - 1, h) if j else np.full_like(h, start)

        def hi(h: F64, j: int = j) -> F64:
            return vein(j, h) if j < side else np.full_like(h, e - 0.002)

        h_ = np.linspace(0, 1, 33)
        c0, c1 = lo(h_), hi(h_)

        def pt(p: F64, h: F64) -> F64:
            return np.stack([p, h * rim(p)], -1)

        f = np.linspace(0, 1, 33)
        es = [
            pt(lo(f * 0) + (hi(f * 0) - lo(f * 0)) * f, f * 0),
            pt(lo(f * 0 + 1) + (hi(f * 0 + 1) - lo(f * 0 + 1)) * f, f * 0 + 1),
            pt(c0, h_),
            pt(c1, h_),
        ]
        l1 = np.linalg.norm(np.diff(pt((c0 + c1) / 2, h_), axis=0), axis=1).sum()
        l2 = float(np.mean(c1 - c0))
        a, b = _spread(l1, 1 / k), _spread(l2, 1 / k)
        h, s = np.meshgrid(a, b, indexing="ij")
        p = lo(h) + (hi(h) - lo(h)) * s
        q = h * rim(p)
        ps = np.stack([p, q], -1).reshape(-1, 2)
        d = np.stack(
            [
                _near(ps, es[0]) - sp(ps[:, 0]),
                _near(ps, es[1]) - wr / k,
                _near(ps, es[2]) - (vr / k if j else 0),
                _near(ps, es[3]) - (vr / k if j < side else 0),
            ]
        )
        d = np.clip(d, 0, None) * k
        g = 0.009
        ed = np.clip(-g * np.log(np.exp(-d / g).sum(0) + 1e-30), 0, None).reshape(h.shape)
        cid = r.random()
        tl = r.normal(size=(2, 2)) * 0.0035
        for sg in (-1, 1):
            x, y = at(p, sg * q)
            x_ = np.clip(1 - ed / ROUND, 0, 1)
            zs = z + TOP - 0.0095 * x_**2 + 0.0030 * (1 - np.exp(-ed / 0.11))
            cx, cy = x.mean(), y.mean()
            i = int(sg > 0)
            zs = zs + np.clip(ed / 0.05, 0, 1) * ((x - cx) * tl[i, 0] + (y - cy) * tl[i, 1])
            u = (x - cx) * s2[0] + (y - cy) * s2[1]
            su = u / (np.abs(u).max() + 1e-9)
            _dx, _dy = np.gradient(x, axis=1), np.gradient(y, axis=1)
            eps = 1e-3
            x2, y2 = at(p + eps, sg * q)
            fx, fy = (x2 - x) / eps, (y2 - y) / eps
            m2 = fx * fx + fy * fy
            m.grid(
                ps=np.stack([x, y, zs], -1),
                arr=attrs(x.shape, al=p, ac=sg * q, ed=ed, cid=cid, pid=pid, su=su, fx=fx / m2, fy=fy / m2),
                mat=mat,
                flip=(
                    np.cross(
                        np.r_[x[-1, 1] - x[0, 1], y[-1, 1] - y[0, 1], 0],
                        np.r_[x[1, -1] - x[1, 0], y[1, -1] - y[1, 0], 0],
                    )[2]
                    > 0
                ),
            )
    tt = np.linspace(start, e, 121)
    for sg in (-1, 1):
        wire(m, np.stack([tt, sg * rim(tt)], 1), np.full(len(tt), wr / k), at, z + BED - 0.002, hs + 0.002, pid)
    ts = np.linspace(start, e - 0.03, 61)
    wire(m, np.stack([ts, ts * 0], 1), sp(ts), at, z + TOP - 0.011, 0.0125, pid)
    for j in range(side):
        h = np.linspace(0, 1, 21)
        p = vein(j, h)
        for sg in (-1, 1):
            wire(m, np.stack([p, sg * h * rim(p)], 1), vr / k * (1.12 - 0.35 * h), at, z + TOP - 0.0105, 0.0115, pid)

def heart(ms: Mesh, z: float = 0.0, mat: int = 4, seed: int = 24) -> None:
    """the seed head: cabochons at r = c sqrt(n), 137.508 degrees apart"""
    r0, r1, c = HEART
    n = np.arange(int((r0 / c) ** 2), int((r1 / c) ** 2))
    g = np.random.default_rng(seed)
    r = c * np.sqrt(n)
    t = n * math.radians(137.50776)
    u = (r - r0) / (r1 - r0)
    m = len(n)
    l_ = 0.158 * (1 + 0.05 * g.normal(size=m)) * (1 - 0.16 * np.clip(u - 0.80, 0, 1) / 0.20)
    w_ = 0.122 * (1 + 0.05 * g.normal(size=m))
    h = 0.030 * (1 + 0.16 * g.normal(size=m))
    s2 = sunward()
    a = np.linspace(0, 2 * np.pi, 15)
    rad = np.array([1.0, 0.95, 0.80, 0.54, 0.0])
    ht = np.array([0.0, 0.36, 0.72, 0.93, 1.0])
    ca, sa = np.cos(a), np.sin(a)
    q = (np.abs(ca) ** 1.35 + np.abs(sa) ** 1.35) ** (-1 / 1.35)
    ex, ey = ca * q, sa * q  # a rounded lozenge
    xs = rad[:, None] * ex[None]
    y = rad[:, None] * ey[None]
    e = np.stack([np.cos(t), np.sin(t)], 1)
    o = np.stack([-np.sin(t), np.cos(t)], 1)
    p = (
        (e * r[:, None])[:, None, None]
        + xs[None, ..., None] * (l_ / 2)[:, None, None, None] * e[:, None, None]
        + y[None, ..., None] * (w_ / 2)[:, None, None, None] * o[:, None, None]
    )
    zs = z + 0.012 + ht[None, :, None] * h[:, None, None] + 0 * xs[None]
    su = (
        (xs[None] * (l_ / 2)[:, None, None]) * (e @ s2)[:, None, None]
        + (y[None] * (w_ / 2)[:, None, None]) * (o @ s2)[:, None, None]
    ) / 0.070
    cid = g.random(m)
    b = len(rad) * len(a)
    vs = np.concatenate([p, zs[..., None]], -1).reshape(-1, 3)
    j, i = np.meshgrid(np.arange(len(rad) - 1), np.arange(len(a) - 1), indexing="ij")
    k = (j * len(a) + i).ravel()
    fs = np.stack([k, k + 1, k + len(a) + 1, k + len(a)], 1)
    fs = (fs[None] + np.arange(m)[:, None, None] * b).reshape(-1, 4)
    sh = (m, len(rad), len(a))
    a_all = attrs(
        shape=sh,
        al=r[:, None, None],
        ed=(1 - rad)[None, :, None],
        cid=cid[:, None, None],
        pid=99,
        su=su,
        tone=u[:, None, None],
    )
    ms.verts.append(vs)
    ms.marks.append(a_all.reshape(-1, len(ms.K)))
    ms.faces.append(fs + ms.n)
    ms.mats.append(np.full(len(fs), mat))
    ms.n += len(vs)

    def ring(ra: F64, zz: F64, mt: int, num: int) -> None:
        return ms.grid(
            ps=np.stack(
                [
                    np.outer(ra, np.cos(np.linspace(0, 2 * np.pi, 193))),
                    np.outer(ra, np.sin(np.linspace(0, 2 * np.pi, 193))),
                    np.outer(zz, np.ones(193)),
                ],
                -1,
            ),
            arr=attrs((len(ra), 193), al=np.asarray(ra)[:, None], pid=num),
            mat=mt,
        )

    ring(np.linspace(r0 - 0.06, r1 + 0.02, 9), np.full(9, z + 0.0135), 5, 99)
    x = np.linspace(-1, 1, 7)
    # the ground they are set in, and the gold band round them
    ring(r1 + 0.035 + x * 0.030, z + BED - 0.002 + 0.030 * np.sqrt(1 - x * x), 2, 99)

def marks(m: Mesh, z: float, mat: int = 4, seed: int = 7) -> None:
    """twenty-four small stones round her feet, long and short in turn, each cut to a kite and set in a gold edge"""
    g = np.random.default_rng(seed)
    s2 = sunward()
    rho = np.array([1.0, 0.93, 0.80, 0.52, 0.0])
    ht = np.array([0.0, 0.42, 0.78, 0.96, 1.0]) * 0.0085
    for k in range(24):
        e = 1.33 if k % 2 == 0 else 1.24
        at = polar(2 * math.pi * k / 24 - math.pi / 2)
        ks = np.array([(1.05, 0), (1.14, 0.034), (e, 0), (1.14, -0.034), (1.05, 0)])
        cs = np.concatenate(
            [ks[i] + (ks[i + 1] - ks[i]) * np.linspace(0, 1, 7)[:-1, None] for i in range(4)] + [ks[:1]]
        )
        c = np.array([1.155, 0.0])
        q = c + (cs - c)[None] * rho[:, None, None]
        x, y = at(q[..., 0], q[..., 1])
        u = (x - x.mean()) * s2[0] + (y - y.mean()) * s2[1]
        m.grid(
            ps=np.stack([x, y, np.broadcast_to((z + 0.002 + ht)[:, None], x.shape)], -1),
            arr=attrs(
                shape=x.shape,
                al=q[..., 0],
                ac=q[..., 1],
                ed=(1 - rho)[:, None],
                cid=g.random(),
                pid=98,
                su=u / 0.10,
                tone=1.30 if k % 2 == 0 else 1.18,
            ),
            mat=mat,
        )
        for i in range(4):
            wire(m, ks[i] + (ks[i + 1] - ks[i]) * np.linspace(0, 1, 5)[:, None], np.full(5, 0.0038), at, z, 0.0065, 98)

def build(
    ms: Mesh,
    name: str,
    parent: bpy.types.Object | None = None,
    coll: bpy.types.Collection | None = None,
    loc: Vec = (0, 0, 0),
    dry: bool = False,
) -> bpy.types.Object:
    vs = np.concatenate(ms.verts).astype("f4")
    fs = np.concatenate(ms.faces).astype("i4")
    a_all = np.concatenate(ms.marks).astype("f4")
    mi = np.concatenate(ms.mats).astype("i4")
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vs))
    bl.fill(me.vertices, "co", vs.ravel())
    me.loops.add(len(fs) * 4)
    bl.fill(me.loops, "vertex_index", fs.ravel())
    me.polygons.add(len(fs))
    bl.fill(me.polygons, "loop_start", np.arange(0, len(fs) * 4, 4, dtype="i4"))
    for m in mats(dry):
        me.materials.append(m)
    bl.fill(me.polygons, "material_index", mi)
    bl.fill(me.polygons, "use_smooth", np.ones(len(fs), bool))
    me.update(calc_edges=True)
    _ = me.validate()
    for i, k in enumerate(ms.K):
        bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", a_all[:, i].copy())
    o = bpy.data.objects.new(name, me)
    _ = (coll or scene().collection).objects.link(o)
    o.location = xyz(loc)
    if parent:
        o.parent = parent
    return o

def polar(a: float) -> Lay:
    c, s = math.cos(a), math.sin(a)
    return lambda p, q: (c * p - s * q, s * p + c * q)

def pool(
    parent: bpy.types.Object | None = None,
    coll: bpy.types.Collection | None = None,
    loc: Point = (0, 0, 0),
    rs: float = 9.9,
) -> bpy.types.Object:
    """the flower of the terrace: long petals (amber) every 30 degrees from the south, short ones (honey onyx) between
    them, the seed head round the podium"""
    m = Mesh()
    r = np.array([1.2, 3.2, 4.6, 6.2, 8.0, 9.0, rs])
    a = np.linspace(0, 2 * np.pi, 193)
    x = r[:, None] * np.cos(a)[None]
    y = r[:, None] * np.sin(a)[None]
    m.grid(np.stack([x, y, np.full(x.shape, BED)], -1), attrs(x.shape, al=r[:, None], pid=-1.0), 3)
    for k in range(12):
        petal(m, LONG, polar(2 * math.pi * k / 12 - math.pi / 2), k, 0, p0=HEART[1] - 0.10, side=5)
    for k in range(12):
        petal(m, SHORT, polar(2 * math.pi * (k + 0.5) / 12 - math.pi / 2), k + 40, 1, p0=HEART[1] - 0.10, side=3)
    heart(m)
    marks(m, POD + 0.004)
    return build(m, "TERRACE_FLOWER", parent, coll, loc)

def balcony(
    loc: Vec, ell: Callable[[float, float, float], tuple[float, float]], k: float = 0.474, rs: float = 4.75
) -> bpy.types.Object:
    """half the flower on the balcony of S27d: ell(angle, radius, across) -> x, y; thirteen petals over half a circle
    are twenty-four over the whole"""
    m = Mesh()
    r = np.linspace(0.05, rs, 9)
    a = np.linspace(0, np.pi, 97)
    xy = np.array([ell(q, p, 0.0) for p in r for q in a])
    xs = xy[:, 0].reshape(9, 97)
    ys = xy[:, 1].reshape(9, 97)
    m.grid(np.stack([xs, ys, np.full(xs.shape, 0.0050)], -1), attrs(xs.shape, al=1.0, pid=-1.0), 3)

    def lay(t: float) -> Lay:
        def at(p: F64, q: F64) -> tuple[F64, F64]:
            s = np.array([ell(t, u, w) for u, w in zip((p * k).ravel(), (q * k).ravel())])
            return s[:, 0].reshape(p.shape), s[:, 1].reshape(p.shape)

        return at

    for i in range(13):
        lg = i % 2 == 0
        petal(
            m=m,
            us=LONG if lg else SHORT,
            at=lay(math.pi * i / 12),
            pid=i + (0 if lg else 40),
            mat=0 if lg else 1,
            side=6 if lg else 5,
            k=k,
            z=-0.006,
            wk=0.55,
        )
    return build(m, "BALCONY_FLOWER", loc=loc, dry=True)

# ================================================================= the stones
def mats(dry: bool = False) -> list[bpy.types.Material]:
    """amber, honey onyx, gold wire, bed, seeds, the ground of the seeds. dry: polished, without the rain water,
    stronger colour (the balcony of S27d is seen flat along the floor and turned into pixels: there the colour of the
    stones has to carry)"""
    names = tuple("inlay_" + n + ("_dry" if dry else "") for n in ("amber", "honey", "gold", "bed", "seed", "cell"))
    if all(n in bpy.data.materials for n in names):
        return [bpy.data.materials[n] for n in names]
    return [
        _stone(names[0], True, dry),
        _stone(names[1], False, dry),
        _gold(names[2], dry),
        _bed(names[3], dry),
        _seed(names[4], dry),
        _cell(names[5], dry),
    ]

def _start(name: str) -> Slab:
    _m, g, done = shader(name)
    p = g.tc("Object")
    v = g.node("ShaderNodeValue")
    empire_base.follow(v.outputs[0], "pix")
    px = g.cam("View Distance") * X(g, v.outputs[0])

    def lod(size: float) -> X:
        return g.step(1.4, 3.0, size / px)

    t = g.node("ShaderNodeValue")
    empire_base.follow(t.outputs[0], "wt")
    return g, done, p, lod, X(g, t.outputs[0]), px

def _water(g: G, p: X, lod: Fade, t: X, nrm: X | None = None) -> tuple[X, X, X]:
    """a finger of rain water: long slow swell and small wind ripples (slopes 1:40), a few places where it has run
    dry; the net of light it throws on the floor.  -> normal of the film, how wet, net"""
    xy = p * (1.0, 1.0, 0.0)
    h = (
        g.noise(xy, 1.15, detail=1, w=t * 0.35) * 0.020
        + g.noise(xy * (1.0, 1.35, 1.0), 4.2, detail=2, rough=0.5, w=t * 0.9) * 0.0060 * lod(0.24)
        + g.noise(xy, 13.0, detail=1, w=t * 1.7) * 0.0010 * lod(0.075)
    )
    n = flora.bump(g, h, 1.0, 1.0, nrm)
    wet = g.step(0.30, 0.46, g.noise(xy, 0.62, detail=3, rough=0.55))
    q = xy + (g.noise(xy, 1.7, detail=1, w=t * 0.5, out=1) - (0.5, 0.5, 0.5)) * 0.42
    d = g.voronoi(q, 2.3, feature="SMOOTH_F1", w=t * 0.55, dims="4D", smooth=0.55)
    net = g.pow(g.sat(d * 1.05), 3.2)
    return n, wet, (net - 0.16) * lod(0.40)

def _finish(
    g: G,
    done: Finish,
    dry: bool,
    col: X,
    rough: X,
    n: X,
    wet: X,
    mean: Point,
    metal: float = 0.0,
    spec: float = 0.45,
    film: float = 1.0,
    base: X | None = None,
    glow: X | None = None,
    wetc: bool = True,
    tint: Point | None = None,
) -> bpy.types.Material:
    """polished stone and the film of water on it. base: normal of the stone itself; glow: light that comes out of its
    depth"""
    if dry:
        film, wet, spec, col = film * 0.10, wet * 0.35, spec * 0.45, col * 1.25
    c = g.mix(col, col * col * 0.42 + col * 0.74, wet * 0.80) if wetc else col
    b = g.node("ShaderNodeBsdfPrincipled")
    i = b.inputs
    g.put(i["Base Color"], c)
    g.put(i["Roughness"], rough)
    g.put(i["Metallic"], metal)
    g.put(i["Specular IOR Level"], spec)
    g.put(i["Coat Weight"], g.mix(film * 0.35, film, wet))
    g.put(i["Coat Roughness"], g.mix(0.16, 0.022, wet))
    put(i["Coat IOR"], 1.33)
    g.put(i["Coat Normal"], n)
    if base is not None:
        g.put(i["Normal"], base)
    if tint:
        put(i["Specular Tint"], (*tint, 1))  # light that comes back from the gilded ground under the stone
    if glow is not None:
        g.put(i["Emission Color"], glow)
        put(i["Emission Strength"], 1.0)
    d = g.call("ShaderNodeBsdfDiffuse", {"Color": (*mean, 1)})
    sh = g.mixsh(g.path("Is Camera Ray"), d, X(g, b.outputs[0]))
    f = g.node("ShaderNodeGroup")
    _ = setup(f, node_tree=empire_base.air())
    _ = g.link(sh.s, f.inputs[0])
    m = done(X(g, f.outputs[0]))
    bl.material_cycles(m).emission_sampling = "NONE"
    return m

def _depth(g: G) -> tuple[X, X]:
    """how far the place seen at depth 1 lies from the place where the look enters the stone (index 1.55), along and
    across the petal"""
    i = g.geo("Incoming")
    kx, ky = i.x * -1.0, i.y * -1.0
    s2 = (kx * kx + ky * ky) / (1.55 * 1.55)
    f = 1.0 / (1.55 * g.sqrt(1.0 - s2))
    fx, fy = g.attr("fx"), g.attr("fy")
    return (kx * fx + ky * fy) * f, (ky * fx - kx * fy) * f

def _stone(name: str, amber: bool, dry: bool) -> bpy.types.Material:
    # (numbers of stones and petals are rounded before they are hashed: read off a mesh they differ in the last digit
    # from pixel to pixel)
    g, done, p, lod, t, px = _start(name)
    al, ac, ed, cid, pid, su = [g.attr(k) for k in ("al", "ac", "ed", "cid", "pid", "su")]
    n, wet, net = _water(g, p, lod, t, g.geo("Normal"))
    sg = g.sign(ac)
    da, dq = _depth(g)
    r = g.white(g.xyz(g.round(pid), 3.7, 1.3), out="Color")
    k = g.white(g.xyz(g.round(pid), g.round(cid * 997.0), 7.1), out="Color")
    o = g.xyz(k.x * 23.0 + r.x * 7.0, k.y * 19.0, k.z * 17.0)

    def at(d: float) -> X:
        return g.xyz(g.abs(ac) + sg * dq * d, al + da * d, 0.0) + o

    p0, p1, p2 = at(0.004), at(0.022), at(0.075)  # surface, clouds, ground
    w = g.noise(p1, 1.55, detail=2, rough=0.5, out=1) - (0.5, 0.5, 0.5)
    body = g.noise(p2 + w * 0.55, 1.15, detail=3, rough=0.55)
    cl = g.noise(p1 + w * 1.05, 2.05, detail=5, rough=0.60)
    th = g.noise(p0 * (1.0, 1.0, 1.0) + w * 0.80 + (5.1, 2.3, 0.0), 4.6, detail=4, rough=0.62)
    milk = g.step(0.52, 0.76, cl + (body - 0.5) * 0.30)
    wisp = g.pow(g.sat(1.0 - g.abs(cl * 2.0 - 1.02) * 2.6), 5.0) * g.step(0.36, 0.62, th)
    # clouds, threads, and the rusty seam that runs along some of their shores
    fringe = g.exp(g.pow((cl + (body - 0.5) * 0.30 - 0.515) * 26.0, 2.0) * -1.0) * g.step(0.44, 0.66, body)
    # thickness of coloured stone the light has to cross, there and back
    lit = g.step(-0.55, 0.95, su)
    rim = g.exp(ed * (-1.0 / 0.030))
    far = g.exp(ed * (-1.0 / 0.085))
    tau = (
        (1.62 if amber else 0.66)
        + (g.step(0.30, 0.70, body) - 0.5) * (2.15 if amber else 1.10)
        + (k.x - 0.5) * (1.10 if amber else 0.70)
        + rim * 0.95 * g.mix(1.0, 0.25, lit)
        + far * 0.45 * g.mix(1.0, 0.0, lit)
        - lit * (0.62 if amber else 0.34)
    )
    tau = g.max(tau, 0.10)
    a = (0.138, 0.590, 2.10) if amber else (0.100, 0.360, 1.12)
    g0 = (0.93, 0.81, 0.56) if amber else (0.93, 0.86, 0.70)
    e = g.xyz(g.exp(tau * -a[0]), g.exp(tau * -a[1]), g.exp(tau * -a[2]))
    ground = 0.84 + 0.42 * g.noise(p2 * (1.0, 1.0, 1.0) + (9.7, 1.1, 0.0), 3.1, detail=2)
    c = e * g0 * ground
    c = g.mix(
        a=c,
        b=g.mix((0.92, 0.660, 0.270) if amber else (0.92, 0.810, 0.590), c, 0.30),
        f=milk * (0.34 if amber else 0.55),
    )
    c = g.mix(c, (0.97, 0.800, 0.470), wisp * (0.34 if amber else 0.44) * lod(0.03))
    c = g.mix(c, c * (0.36, 0.235, 0.17), fringe * (0.55 if amber else 0.40) * lod(0.02))
    # cracks as in ice: a broken net at the surface, its walls seen through the stone below it
    q0 = at(0.0) * (1.0, 1.0, 0.0) + w * (0.34, 0.34, 0.0)
    q1 = at(0.034) * (1.0, 1.0, 0.0) + w * (0.34, 0.34, 0.0)
    d0 = g.voronoi(q0, 2.7, feature="DISTANCE_TO_EDGE", dims="2D") / 2.7
    d1 = g.voronoi(q1, 2.7, feature="DISTANCE_TO_EDGE", dims="2D") / 2.7
    on = g.step(0.42, 0.56, th + (k.y - 0.5) * 0.16)
    ln = g.step(1.0, 0.25, d0 / g.max(px * 0.75, 0.0028)) * g.min(1.0, 0.0056 / px)
    wall = g.step(0.055, 0.0, d1) * g.step(0.0, 0.012, d0)
    c = g.mix(c, (1.0, 0.880, 0.610), ln * on * (0.62 if amber else 0.60))
    c = c * (1.0 + wall * on * 0.60 * lod(0.05))
    c = c * (1.0 + net * 0.55)
    s = g.noise(p, 5.0, detail=3)
    glow = c * g.mix((0.185, 0.118, 0.038), (0.330, 0.215, 0.078), lit) * (1.0 if amber else 0.45)
    return _finish(
        g=g,
        done=done,
        dry=dry,
        col=c,
        rough=0.085 + s * 0.10,
        n=n,
        wet=wet * 0.5,
        mean=(0.52, 0.225, 0.045) if amber else (0.70, 0.53, 0.33),
        film=0.11,
        spec=0.36,
        glow=glow,
        wetc=False,
        tint=(1.0, 0.88, 0.66),
    )

def _seed(name: str, dry: bool) -> bpy.types.Material:
    """cabochons: umber in the middle of the flower, cognac, then honey where the florets stand; the light gathers on
    the side away from the sun, as it does in every round stone"""
    g, done, p, lod, t, _px = _start(name)
    ed, cid, su, u = [g.attr(k) for k in ("ed", "cid", "su", "tone")]
    n, wet, net = _water(g, p, lod, t, g.geo("Normal"))
    k = g.white(g.xyz(g.round(cid * 9973.0), 1.7, 2.9), out="Color")
    nz = g.noise(p * (1.0, 1.0, 2.0), 8.0, detail=3, rough=0.6)
    w = u + (k.x - 0.5) * 0.30
    c = g.ramp(
        x=w,
        stops=[
            (0, (0.040, 0.020, 0.011)),
            (0.34, (0.085, 0.037, 0.014)),
            (0.60, (0.235, 0.098, 0.022)),
            (0.80, (0.520, 0.250, 0.052)),
            (1.0, (0.740, 0.430, 0.120)),
        ],
    )
    gat = g.step(-0.05, -0.85, su) * g.step(0.02, 0.30, ed)
    c = c * (0.62 + 0.75 * nz) * (0.80 + 0.40 * k.y)
    c = c * (1.0 + gat * 1.5) * g.mix(0.55, 1.0, g.step(0.0, 0.18, ed))
    c = c * (1.0 + net * 0.4)
    up = g.geo("Normal")
    flat = g.norm(g.mix(g.xyz(0.0, 0.0, 1.0), up, lod(0.075)))
    return _finish(
        g=g,
        done=done,
        dry=dry,
        col=c,
        rough=g.mix(0.34, 0.12, lod(0.075)),
        n=n,
        wet=wet * 0.4,
        mean=(0.115, 0.050, 0.018),
        film=0.12,
        spec=0.40,
        base=flat,
        glow=c * (0.17, 0.108, 0.042) * (0.5 + gat) * (1.0 + g.step(1.02, 1.12, u) * 3.2),
        wetc=False,
        tint=(1.0, 0.88, 0.70),
    )

def _cell(name: str, dry: bool) -> bpy.types.Material:
    """what the seeds are set in: old bronze, gilded once"""
    g, done, p, lod, t, _px = _start(name)
    s = g.noise(p, 17.0, detail=3, rough=0.6)
    n, wet, _net = _water(g, p, lod, t)
    u = g.step(3.1, 4.9, g.attr("al"))
    c = g.mix(
        a=g.mix((0.040, 0.020, 0.010), (0.21, 0.105, 0.032), u),
        b=g.mix((0.16, 0.082, 0.028), (0.62, 0.355, 0.105), u),
        f=g.step(0.48, 0.70, s),
    )
    return _finish(
        g=g,
        done=done,
        dry=dry,
        col=c,
        rough=0.38 + (s - 0.5) * 0.3,
        n=n,
        wet=wet * 0.3,
        mean=(0.060, 0.030, 0.012),
        metal=0.35,
        film=0.10,
        spec=0.4,
        wetc=False,
    )

def _gold(name: str, dry: bool) -> bpy.types.Material:
    g, done, p, lod, t, _px = _start(name)
    n, wet, _net = _water(g, p, lod, t, g.geo("Normal"))
    s = g.noise(p, 9.0, detail=4, rough=0.65)
    c = g.mix((0.80, 0.485, 0.135), (1.0, 0.720, 0.285), g.step(0.30, 0.60, s))
    c = g.mix(c, (0.30, 0.165, 0.060), g.step(0.66, 0.82, g.noise(p, 23.0, detail=3)) * 0.40 * lod(0.05))
    return _finish(
        g=g,
        done=done,
        dry=dry,
        col=c,
        rough=g.mix(0.22, 0.38, s),
        n=n,
        wet=wet * 0.25,
        mean=(0.60, 0.38, 0.15),
        metal=0.42,
        spec=0.6,
        film=0.25,
        wetc=False,
        glow=c * 0.085,
        tint=(1.0, 0.80, 0.45),
    )

def _bed(name: str, dry: bool) -> bpy.types.Material:
    """dark blue marble: blue black, clouds of a lighter grey, a few white threads"""
    g, done, p, lod, t, _px = _start(name)
    n, wet, net = _water(g, p, lod, t)
    xy = p * (1.0, 1.0, 0.0)
    w = g.noise(xy, 0.9, detail=4, rough=0.6, out=1) - (0.5, 0.5, 0.5)
    p2 = xy + w * 0.75
    c = g.mix(
        a=(0.0085, 0.0115, 0.0230),
        b=(0.0270, 0.0370, 0.0660),
        f=g.step(0.34, 0.72, g.noise(p2, 0.75, detail=5, rough=0.62)),
    )
    a = g.abs(g.noise(p2, 0.62, detail=6, rough=0.60) - 0.5)
    c = g.mix(c, (0.200, 0.205, 0.225), g.step(0.0060, 0.0005, a) * 0.40 * lod(0.03))
    b = g.abs(g.noise(g.bi("ADD", p2, (7.7, 2.1, 0)), 1.7, detail=6, rough=0.62) - 0.5)
    c = g.mix(c, (0.085, 0.092, 0.118), g.step(0.007, 0.001, b) * 0.35 * lod(0.02))
    c = c * (1.0 + net * 1.5)
    return _finish(
        g=g,
        done=done,
        dry=dry,
        col=c,
        rough=g.mix(g.mix(0.14, 0.30, g.noise(p, 5.0, detail=3)), 0.11, wet),
        n=n,
        wet=wet,
        mean=(0.018, 0.024, 0.042),
    )
