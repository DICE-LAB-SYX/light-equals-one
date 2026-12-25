from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
import math
import os
from typing import TYPE_CHECKING, Final

from char.lib import stitch
from char.modules.top_geo import dark
from common.bl import mesh
from common.kinds import F64, Row
from common.paths import ROOT

from PIL import Image
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

if TYPE_CHECKING:
    from char.lib.rig import Ctx, Faces, Weights

    import bpy

# points, faces, uv per corner of every face
type Part = tuple[F64, Faces, F64]
type Stops = Sequence[tuple[float, str]]

TEX: Final[str] = ROOT + "/char/tex/hair"

# ---------------------------------------------------------------- paint
def _hex(h: str) -> F64:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])

def _save(name: str, rgb: F64) -> str:
    """write once, atomically (several builds may run at the same time)"""

    os.makedirs(TEX, exist_ok=True)
    p = f"{TEX}/{name}"
    t = f"{p}.{os.getpid()}.tmp.png"
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(t)
    try:
        os.replace(t, p)
    except OSError:
        try:
            os.remove(t)
        except OSError:
            pass
    return p

def _ss(a: float, b: float, x: F64) -> F64:
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def _mix(arr: F64, bs: F64, m: F64) -> F64:
    return arr * (1 - m[..., None]) + bs * m[..., None]

VER: Final[str] = "m"

def petal_tex() -> str:
    """u: 0..0.75 upper side from left to right edge, 0.75..1 underside; v: 0 root .. 1 tip. Translucent enamel over
    engraved gold, as on a court jewel: burnt root, glowing tip, a groove along the middle, fine engraved lines that
    shimmer through,
    the enamel climbs a little where it meets the gold wire. Writes the relief as well (petal_p_h.png, see
    costume_fx)"""
    p = f"{TEX}/petal_p.png"
    q = p[:-4] + "_h.png"
    if os.path.exists(p) and os.path.exists(q):
        return p
    n = 1024
    v, u = np.meshgrid(1 - (np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    x = (np.clip(u / 0.75, 0, 1) * 2 - 1) / np.maximum(np.interp(v, PT, PW), 0.05)
    top = u < 0.75
    ax = np.abs(x)  # x = -1..1 from edge to edge of the petal

    def ramp(t: F64, st: Stops) -> F64:
        ps = [a for a, _ in st]
        ks = np.array([_hex(c) for _, c in st])
        return np.stack([np.interp(t, ps, ks[:, i]) for i in range(3)], -1)

    cs = ramp(
        t=v,
        st=[
            (0, "#451409"),
            (0.08, "#642212"),
            (0.22, "#98391F"),
            (0.45, "#C45832"),
            (0.70, "#D96E44"),
            (0.90, "#EA9264"),
            (1, "#F4B088"),
        ],
    )
    cs = _mix(cs, _hex("#F2A272"), _ss(0.52, 0.95, ax) * _ss(0.18, 0.75, v) * 0.38)
    # light gathers in the left half, towards the tip and the edges
    glow = np.exp(-(((x + 0.42) / 0.20) ** 2)) * _ss(0.22, 0.60, v) * (1 - _ss(0.82, 1.0, v)) * 0.55
    cs = _mix(cs, _hex("#F09A6A"), glow)
    w = 0.085 * (1 - _ss(0.20, 0.98, v)) + 0.012
    gr = np.exp(-((x / w) ** 2)) * (v < 0.95)
    cs = _mix(cs, _hex("#7E2E1A"), gr * 0.72)
    # groove and the light on its far side
    glow = np.exp(-(((x - w * 1.9) / (w * 0.75)) ** 2)) * _ss(0.08, 0.3, v) * (1 - _ss(0.7, 0.95, v)) * 0.40
    cs = _mix(cs, _hex("#F29E70"), glow)
    li = (
        np.cos(x * np.pi * 9.0 + 0.55 * np.sin(v * 2 * np.pi * 3.0))
        * _ss(0.10, 0.32, v)
        * (1 - _ss(0.80, 0.98, v))
        * (1 - _ss(0.84, 0.97, ax))
    )
    cs = cs * (1 + 0.042 * li[..., None])  # engraved lines under the enamel
    for s_, a, b_, k in (
        (-0.34, 0.14, 0.70, 0.42),
        (0.36, 0.12, 0.66, 0.40),
        (-0.66, 0.26, 0.82, 0.30),
        (0.68, 0.28, 0.84, 0.30),
    ):
        d = np.abs(x - s_ * (0.55 + 0.45 * v) / (0.55 + 0.45 * 0.6))

        vein = np.exp(-((d / 0.030) ** 2)) * _ss(a, a + 0.14, v) * (1 - _ss(b_ - 0.3, b_, v)) * k
        cs = _mix(cs, _hex("#9C4226"), vein)
    ed = _ss(0.80, 0.93, ax)
    cs = _mix(cs, _hex("#FBCFAC"), ed * (1 - _ss(0.94, 1.0, ax)) * _ss(0.12, 0.5, v) * 0.55)
    cs = _mix(cs, _hex("#7E3220"), _ss(0.955, 1.0, ax) * 0.55)
    y = (u - 0.875) / 0.100 / np.maximum(np.interp(v, PT, PW), 0.05)
    ay = np.abs(y)
    b = ramp(v, [(0, "#521E10"), (0.30, "#84351F"), (0.70, "#A64B2D"), (1, "#BE6040")])
    b = (
        b
        * (
            1
            + 0.050
            * np.cos(y * np.pi * 7.0 + 0.5 * np.sin(v * 2 * np.pi * 2.0))
            * _ss(0.10, 0.35, v)
            * (1 - _ss(0.80, 1.0, ay))
        )[..., None]
    )
    b = _mix(b, _hex("#6A2815"), np.exp(-(((ay - 0.24) / 0.11) ** 2)) * (1 - _ss(0.70, 0.98, v)) * 0.50)
    b = _mix(b, _hex("#D07A54"), np.exp(-((y / 0.085) ** 2)) * (v < 0.95) * (1 - 0.6 * v) * 0.75)
    b = _mix(b, _hex("#7A3520"), _ss(0.66, 1.0, ay) * 0.60)  # underside: deeper than the face, with a raised rib
    cs = np.where(top[..., None], cs, b)
    stitch.save_h(q, np.where(top, 0.5 - 0.085 * gr + 0.0050 * li + 0.095 * _ss(0.78, 1.0, ax), 0.5))
    return _save("petal_p.png", cs)

def dome_tex() -> str:
    """the pearl in the middle, polar: v 0 at the pole .. 1 at the back pole, u around (0 = petal-0 direction). Deep
    amber with a light from below and a drawn window"""
    p = f"{TEX}/dome_{VER}.png"
    if os.path.exists(p):
        return p
    n = 512
    v, u = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    v = 1 - v
    r = np.clip(v / 0.5, 0, 1)
    a = 2 * np.pi * u
    x = r * np.sin(a)
    y = r * np.cos(a)
    cs = np.broadcast_to(_hex("#D27544"), (n, n, 3)).copy()
    cs = _mix(cs, _hex("#A94C28"), _ss(-0.35, 0.60, y - 0.35 * x) * 0.85)
    cs = _mix(cs, _hex("#7E3018"), _ss(0.80, 0.97, r))
    cs = _mix(cs, _hex("#F8B988"), (1 - _ss(0.10, 0.40, np.hypot(x - 0.26, (y + 0.52) * 1.25))) * 0.95)
    cs = _mix(cs, _hex("#E8935F"), (1 - _ss(0.40, 0.52, np.hypot((x + 0.18), (y - 0.32) * 1.1))) * 0.55)
    cs = _mix(cs, _hex("#FFF4E8"), 1 - _ss(0.21, 0.26, np.hypot((x + 0.24) * 1.0, (y - 0.38) * 1.32)))
    cs = _mix(cs, _hex("#FFEFE0"), (1 - _ss(0.050, 0.075, np.hypot(x - 0.06, y - 0.58))))
    return _save(f"dome_{VER}.png", cs)

# ---------------------------------------------------------------- geometry
def basis(normal: Row, up: Row = (0, 0, 1)) -> tuple[F64, F64, F64]:
    """right, up, normal (orthonormal, right-handed) of an ornament that looks along `normal`"""
    n: F64 = np.array(normal, float)
    n /= np.linalg.norm(n)
    u: F64 = np.asarray(up, float)
    u = u - n * u.dot(n)
    if np.linalg.norm(u) < 1e-5:
        u = np.array([1.0, 0, 0])
        u = u - n * u.dot(n)
    u /= np.linalg.norm(u)
    return np.cross(u, n), u, n

def const_weights(weights: str | list[tuple[str, float]], vs: F64) -> str | Weights:
    """the same bone, or the same blend [(bone, w), ...], for the whole piece"""
    if isinstance(weights, str):
        return weights
    i = np.arange(len(vs))
    return [(b, i, np.full(len(vs), w)) for b, w in weights]

# outline of a petal: half width along its length
PT: Final[tuple[float, ...]] = (0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1)
PW: Final[tuple[float, ...]] = (0.36, 0.60, 0.90, 1.0, 0.84, 0.50, 0.20, 0.0)
PS: Final[F64] = np.array([-1, -0.72, -0.36, 0, 0.36, 0.72, 1.0])
# section points across the upper side and back along the underside, which has to follow the cup of the petal
PB: Final[F64] = np.array([0.62, 0, -0.62])

def outward(vs: F64, fs: Sequence[Sequence[int]], uv: F64) -> Part:
    """make a closed part's winding point outwards (signed volume) and keep its per-loop uv in step"""
    c = vs.mean(0)
    vol = 0.0
    for f in fs:
        a: F64 = vs[f[0]] - c
        for i in range(1, len(f) - 1):
            b: F64 = vs[f[i]] - c
            d: F64 = vs[f[i + 1]] - c
            vol += a.dot(np.cross(b, d))
    if vol >= 0:
        return vs, [tuple(f) for f in fs], uv
    gs: Faces = []
    ws: list[F64] = []
    n = 0
    for f in fs:
        gs.append(tuple(f[::-1]))
        ws.append(uv[n : n + len(f)][::-1])
        n += len(f)
    return vs, gs, np.concatenate(ws)

def petal(
    l0: float,
    l1: float,
    width: float,
    height: float,
    z: tuple[float, float, float],
    n: int = 9,
    bend: float = 0.0,
    roll: float = 0.0,
    cup: float = 0.24,
    th: float = 0.10,
) -> tuple[Part, F64]:
    """one closed petal along +X (radial), +Z = flower normal. z: (root,mid,tip) heights of the centre line. Thin,
    widest at 55 % of its length, then drawn to a point; the edges stand up (cup), a crease runs down the middle. width:
    half width, height scales cup and thickness. Returns the part (vertices, faces, uv per loop) and its edge as a
    polyline (k,3) for the gold wire"""
    t = np.linspace(0, 1, max(n, 13)) ** 0.92
    n = len(t)
    wn: F64 = PchipInterpolator(PT, PW)(t)
    w = width * wn
    r = l0 + (l1 - l0) * t
    zz = (1 - t) ** 2 * z[0] + 2 * t * (1 - t) * (2 * z[1] - 0.5 * (z[0] + z[2])) + t * t * z[2]
    ss: F64 = np.r_[PS, PB]
    nu = len(PS)
    m = len(ss)
    vs: list[F64] = []
    uv: list[tuple[float, float]] = []
    fs: Faces = []
    c, s = math.cos(roll), math.sin(roll)

    def up(x: F64, q: float) -> F64:
        return (
            height
            * (cup * np.abs(x) ** 1.7 * min(1.0, (1 - q) / 0.22 + 0.10) - 0.09 * np.exp(-((x / 0.14) ** 2)) * (1 - q))
            * (w.max() / max(width, 1e-9))
        )

    left: list[F64] = []
    right: list[F64] = []
    for i in range(n - 1):
        x = ss * w[i]
        y = up(ss, t[i]) - np.r_[np.zeros(nu), np.full(len(PB), th * height * min(1.0, (1 - t[i]) / 0.3 + 0.25))]
        q = np.stack([np.full(m, r[i]), x * c - y * s + bend * t[i] ** 2, zz[i] + x * s + y * c], 1)
        vs.append(q)
        left.append(q[0])
        right.append(q[6])
    vs.append(np.array([[r[-1], bend, zz[-1] + up(np.zeros(1), 1.0)[0]]]))
    tip = (n - 1) * m

    # texture coordinates lie flat on the petal: nothing is squeezed towards the tip
    def pu(i: int, k: int, below: bool) -> float:
        return 0.875 - 0.10 * ss[k] * wn[i] if below else 0.375 * (1 + ss[k] * wn[i])

    for i in range(n - 2):
        for k in range(m):
            k1 = (k + 1) % m
            fs.append((i * m + k, i * m + k1, (i + 1) * m + k1, (i + 1) * m + k))
            b = k >= nu - 1
            uv += [(pu(i, k, b), t[i]), (pu(i, k1, b), t[i])]
            uv += [(pu(i + 1, k1, b), t[i + 1]), (pu(i + 1, k, b), t[i + 1])]
    for k in range(m):
        k1 = (k + 1) % m
        b = k >= nu - 1
        fs.append(((n - 2) * m + k, (n - 2) * m + k1, tip))
        uv += [(pu(n - 2, k, b), t[n - 2]), (pu(n - 2, k1, b), t[n - 2]), (0.875 if b else 0.375, 1.0)]
    fs.append(tuple(range(m))[::-1])
    uv += [(0.9, 0.01)] * m
    out = outward(np.concatenate(vs), fs, np.array(uv))
    from_ = max(1, n // 5)
    return out, np.concatenate([np.array(left)[from_:], vs[-1], np.array(right)[from_:][::-1]])

def wire(ps: F64, r: F64, nm: Row, q: int = 6) -> Part:
    """thin round wire along ps; nm = direction that is up"""
    ts: F64 = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-12
    bs = np.cross(ts, np.asarray(nm, float))
    bs /= np.linalg.norm(bs, axis=1, keepdims=True) + 1e-12
    ns = np.cross(bs, ts)
    a = np.arange(q) * 2 * np.pi / q

    v = (
        ps[:, None]
        + r[:, None, None] * (np.cos(a)[None, :, None] * bs[:, None] + np.sin(a)[None, :, None] * ns[:, None])
    ).reshape(-1, 3)
    m = len(ps)
    fs: Faces = [
        (j * q + k, j * q + (k + 1) % q, (j + 1) * q + (k + 1) % q, (j + 1) * q + k)
        for j in range(m - 1)
        for k in range(q)
    ]
    fs += [tuple(range(q))[::-1], tuple((m - 1) * q + k for k in range(q))]
    k = sum(len(f) for f in fs)
    return outward(v, fs, np.full((k, 2), 0.5))

def sunflower(
    ctx: Ctx,
    name: str,
    center: Row,
    normal: Row,
    radius: float,
    weights: str | list[tuple[str, float]],
    up: Row = (0, 0, 1),
    petals: int = 12,
    outline: float | None = None,
    dome: float = 0.235,
    under: bool = True,
    seg: int = 13,
    seed: int = 0,
    layer: str = "char",
    depth: float = 1.0,
    spin: float = 0.0,
    back: Sequence[int] | None = None,
) -> None:
    """The heroine's orange sun flower: a ring of `petals` thin, cupped, pointed enamel petals over a second ring of
    as many that
    looks out between them: 12 + 12 = 24, never 16. Every petal has a fine gold rim; a glowing pearl in the middle
    inside a ring of gold beads, closed back.

    ctx      rig.Ctx
    name     prefix of the meshes; creates '<name>_petals', '<name>_gold' and '<name>_dome'
    center   (x,y,z) of the flower's back plane (put it on the cloth / hair surface; the flower rises about .30*radius
    along `normal`)
    normal   direction the flower looks to (outwards from the body)
    radius   to the longest petal tips, metres. Sheet: hair flower .040, brooch .036, skirt bows .038
    weights  bone name | [(bone,w),...] one blend for the whole rigid flower
    up       direction of petal 0; spin (radians) turns the flower in its plane
    outline  ink width in metres, default radius*.014 (the gold rim already draws the petals)
    dome     centre radius as a fraction of `radius`; depth scales the height; seg = rings per petal (9 is enough when
    small on screen)
    back     None: closed flat back, for a flower that lies on cloth. A tuple: the flower stands free and one can walk
    round it, so the back is a second, flatter face with petals, beads and a pearl of its own; the numbers are the
    petals left out there (where a ribbon is tied)"""
    from char.lib import costume_fx, toon

    rng = np.random.default_rng(1000 + seed)
    xs, u, ns = basis(normal, up)
    cs: F64 = np.asarray(center, float)
    o = radius * 0.014 if outline is None else outline

    pt_ = petal_tex()
    pet = toon.toon(
        name="flower_petal",
        base="#DB6C44",
        image=pt_,
        mult=(0.70, 0.47, 0.47),
        threshold=-0.02,
        rim=0.4,
        tones=toon.Tones(half=(0.30, 0.60), deep=(0.45, (0.66, 0.52, 0.54)), hug=0.30),
        cast=0.0,
    )
    _ = costume_fx.relief(pet, pt_[:-4] + "_h.png", size=0.0011, gain=1.2, into=0.08, glaze=0.72)
    dm = toon.toon(
        name="flower_dome",
        base="#E48A60",
        image=dome_tex(),
        mult=(0.66, 0.46, 0.42),
        threshold=-0.10,
        rim=0.5,
        cast=0.25,
    )
    gd = gold_mat()
    parts: list[Part] = []
    nrm: list[F64] = []
    gold: list[Part] = []
    dk: list[F64] = []
    rs = radius
    da = 2 * math.pi / petals
    w = rs * 0.128 * 12 / petals
    seg = max(seg, 9)

    def add(a: float, p: Part, e: F64, ns: F64) -> None:
        v_all, f_all, uv = p
        d = xs * math.sin(a) + u * math.cos(a)
        s = np.cross(ns, d)

        def g(qs: F64) -> F64:
            return cs + qs[:, 0:1] * d + qs[:, 1:2] * s + qs[:, 2:3] * ns

        parts.append(outward(g(v_all), f_all, uv))
        rows = (len(v_all) - 1) // 10
        x: F64 = np.r_[np.tile(np.r_[PS, 9.0, 9.0, 9.0], rows), 0.0][:, None]
        tt: F64 = np.r_[np.repeat(np.linspace(0, 1, rows + 1)[:-1], 10), 1.0][:, None]
        q = ns + d * (0.20 + 0.52 * tt) + np.where(x < 5, x * s * 0.36, 0.0)
        nrm.append(np.where(x < 5, q, -ns))
        s_ = np.linspace(-1, 1, len(e))
        thick = 0.80 + 0.42 * np.exp(-(((np.abs(s_) - 0.55) / 0.30) ** 2)) + 0.75 * np.exp(-((s_ / 0.10) ** 2))
        sides = 5 if seg < 10 else 6
        gold.append(wire(g(e), rs * 0.0112 * thick, ns, sides))
        # the wire is drawn thin at the root, swells along the side and closes in a small drop at the tip
        dk.append(np.repeat(0.24 + 0.54 * _ss(0.62, 1.0, np.abs(s_)), sides))

    # the lower ring reaches a little further than the upper one
    lay = (
        ((petals, 0.5, 0.93, (0.02, 0.085, 0.110), 1.0), (petals, 0.0, 1.0, (0.06, 0.185, 0.235), 0.965))
        if under
        else ((petals, 0.0, 1.0, (0.06, 0.185, 0.235), 1.0),)
    )
    for cnt, off, wk, z, lk in lay:
        for k in range(cnt):
            j = rng.normal(0, 1, 4)
            p, e = petal(
                l0=rs * 0.17,
                l1=rs * lk * (1 + 0.012 * j[0]),
                width=w * wk * (1 + 0.03 * j[2]),
                height=rs * 0.21 * depth,
                z=(rs * z[0] * depth, rs * z[1] * depth, rs * z[2] * depth),
                n=seg,
                bend=rs * 0.012 * j[3],
                roll=0.05 * j[1],
            )
            add(spin + (k + off) * da + 0.020 * j[1], p, e, ns)
    if back is not None:  # shorter and flatter than the front: from there it stays hidden
        r2 = np.random.default_rng(2000 + seed)
        for k in range(petals):
            j = r2.normal(0, 1, 4)
            if k not in back:
                p, e = petal(
                    l0=rs * 0.17,
                    l1=rs * 0.87 * (1 + 0.012 * j[0]),
                    width=w * 0.97 * (1 + 0.03 * j[2]),
                    height=rs * 0.19 * depth,
                    z=(rs * 0.030 * depth, rs * 0.105 * depth, rs * 0.115 * depth),
                    n=seg,
                    bend=rs * 0.012 * j[3],
                    roll=0.05 * j[1],
                )
                add(spin + k * da + 0.020 * j[1], p, e, -ns)
    m = 24
    a = np.arange(m) * 2 * math.pi / m

    # closed back plate
    def ring(r: float, z: float) -> F64:
        return cs + r * rs * (np.sin(a)[:, None] * xs + np.cos(a)[:, None] * u) + z * rs * depth * ns

    plate: Faces = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)]
    plate += [tuple(range(m))[::-1], tuple(m + i for i in range(m))]
    vs = np.concatenate([ring(0.42, 0.0), ring(0.36, 0.06)])
    parts.append(outward(vs, plate, np.full((m * 4 + 2 * m, 2), (0.9, 0.02))))
    nrm.append(np.tile(-ns, (2 * m, 1)))
    vs, fs, uvs = joined(parts)
    po = ctx.mesh(
        name=name + "_petals",
        v=vs,
        fs=fs,
        mats=pet,
        weights=const_weights(weights, vs),
        uv=uvs,
        outline=o,
        line="#4A1A0E",
        layer=layer,
        normals="keep",
    )
    nn = np.concatenate(nrm)
    _ = mesh(po).normals_split_custom_set_from_vertices((nn / np.linalg.norm(nn, axis=1, keepdims=True)).tolist())
    nb = 26 if seg >= 9 else 20
    rb = math.pi * dome * 1.10 / nb * 0.97  # a ring of gold beads round the pearl
    if back is not None:
        for i in range(nb):
            b = 2 * math.pi * i / nb
            v, f, uv = bead(rs * rb, 1.0, 10, 6)
            c = cs - ns * (rs * 0.140 * depth) + rs * dome * 1.10 * (math.cos(b) * u - math.sin(b) * xs)
            gold.append((c - v[:, 0:1] * xs + v[:, 1:2] * u - v[:, 2:3] * ns, f, uv))
            dk.append(_bead_shade(v, b, rs * rb))
    for i in range(nb):
        b = 2 * math.pi * i / nb
        v, f, uv = bead(rs * rb, 1.0, 10, 6)
        c = cs + ns * (rs * 0.235 * depth) + rs * dome * 1.10 * (math.sin(b) * xs + math.cos(b) * u)
        gold.append((c + v[:, 0:1] * xs + v[:, 1:2] * u + v[:, 2:3] * ns, f, uv))
        dk.append(_bead_shade(v, b, rs * rb))
    q_ = np.linspace(0, 2 * math.pi, 97)
    r_ = rs * 0.0190 * (0.78 + 0.42 * np.abs(np.cos(12 * q_)))
    p_ = (
        cs
        + ns * (rs * 0.200 * depth)
        + rs * (dome * 1.10 + math.pi * dome * 1.10 / nb + 0.014) * (np.sin(q_)[:, None] * xs + np.cos(q_)[:, None] * u)
    )
    gold.append(wire(p_, r_, ns, 6))
    dk.append(np.repeat(0.75 * (1 - np.abs(np.cos(12 * q_))), 6))  # a milled ring of 24 grains holds the petals
    vs, fs, uvs = joined(gold)
    go_ = ctx.mesh(
        name=name + "_gold",
        v=vs,
        fs=fs,
        mats=gd,
        weights=const_weights(weights, vs),
        uv=uvs,
        outline=rs * 0.0075,
        line="#5A3214",
        layer=layer,
        normals="keep",
    )
    dark(go_, np.concatenate(dk))
    nu, nv = 36, 18
    rd = rs * dome
    points: list[F64] = []
    for j in range(nv + 1):
        t = math.pi * j / nv
        for i in range(nu):
            b = 2 * math.pi * i / nu
            points.append(
                cs
                + (rs * 0.215 * depth + rd * 0.78 * depth * math.cos(t)) * ns
                + rd * math.sin(t) * (math.sin(b) * xs + math.cos(b) * u)
            )
    quads: list[list[int]] = []
    places: list[tuple[float, float]] = []
    for j in range(nv):
        for i in range(nu):
            q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            if j == 0:
                q = [q[0], q[2], q[3]]
            elif j == nv - 1:
                q = [q[0], q[1], q[2]]
            # the points of a pole are one
            quads.append([0 if y == 0 else nv * nu if y == nv else y * nu + x % nu for y, x in q])
            places += [(x / nu, y / nv) for y, x in q]
    keep = np.unique(np.concatenate([np.array(f) for f in quads]))
    mp = np.full(len(points), -1)
    mp[keep] = np.arange(len(keep))
    vs, fs, uvs = outward(np.array(points)[keep], [tuple(int(mp[v]) for v in f) for f in quads], np.array(places))
    if back is not None:
        qs = vs - cs
        z_ = qs @ ns
        vb = (
            cs
            + qs
            - 2 * (qs @ xs)[:, None] * xs
            + (-z_ - (rs * 0.110 * depth + (z_ - rs * 0.215 * depth) * 0.62))[:, None] * ns
        )
        # the pearl of the back: the same one turned round, flatter
        vs, fs, uvs = joined([(vs, fs, uvs), (vb, fs, uvs)])
    _ = ctx.mesh(
        name=name + "_dome",
        v=vs,
        fs=fs,
        mats=dm,
        weights=const_weights(weights, vs),
        uv=uvs,
        outline=o,
        line="#4A1A0E",
        layer=layer,
        normals="keep",
    )

def joined(parts: Sequence[Part]) -> Part:
    n = 0
    fs: Faces = []
    for v, f, _uv in parts:
        fs += [tuple(i + n for i in q) for q in f]
        n += len(v)
    return np.concatenate([v for v, _, _ in parts]), fs, np.concatenate([uv for _, _, uv in parts])

def _bead_shade(vs: F64, b: float, r: float) -> F64:
    """contact shade of a bead in the ring round the pearl, at the angle b: where it touches its neighbours, below"""
    return np.clip(
        0.80 * _ss(0.45, 1.0, np.abs(vs[:, 0] * math.cos(b) - vs[:, 1] * math.sin(b)) / r)
        + 0.35 * _ss(0.1, -0.8, vs[:, 2] / r),
        0,
        0.9,
    )

# ---------------------------------------------------------------- beads and tassels
def gold_mat() -> bpy.types.Material:
    from char.lib import toon

    return toon.gold("orn_gold")

def lathe(prof: Sequence[tuple[float, float]], nu: int = 14, steps: int = 4) -> Part:
    """closed body of revolution round local Z from [(radius,z),...] top to bottom; first and last radius should be
    ~0. Returns vertices, faces, uv (per loop). The outline runs through the points as a curve of `steps` pieces each,
    and it is turned in at least 28 steps: `nu` and the points say what the form is, not how many corners it has"""
    if nu >= 12 or steps > 1:
        nu = nu * 2 if nu > 28 else 28
        p = np.asarray(prof, float)
        u: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)]
        at = [np.linspace(float(a), float(b), steps, endpoint=False) for a, b in pairwise(u)]
        q: F64 = CubicSpline(u, p, bc_type="natural")(np.concatenate([*at, u[-1:]]))
        k = np.repeat(np.arange(len(p) - 1), steps)
        lo, hi = np.minimum(p[:-1, 0], p[1:, 0])[k], np.maximum(p[:-1, 0], p[1:, 0])[k]
        q[:-1, 0] = np.clip(q[:-1, 0], lo * 0.97, hi * 1.03)  # a curve that does not swing out between two near points
        prof = [(x[0], x[1]) for x in q]
    n = len(prof)
    a = np.arange(nu) * 2 * math.pi / nu
    vs = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full(nu, z)], 1) for r, z in prof])
    fs: Faces = []
    uv: list[tuple[float, float]] = []
    for j in range(n - 1):
        for i in range(nu):
            k = (i + 1) % nu
            fs.append((j * nu + i, j * nu + k, (j + 1) * nu + k, (j + 1) * nu + i))
            uv += [
                (i / nu, j / (n - 1)),
                ((i + 1) / nu, j / (n - 1)),
                ((i + 1) / nu, (j + 1) / (n - 1)),
                (i / nu, (j + 1) / (n - 1)),
            ]
    fs += [tuple(range(nu)), tuple((n - 1) * nu + i for i in range(nu))[::-1]]
    uv += [(0.5, 0.0)] * nu + [(0.5, 1.0)] * nu
    return outward(vs, fs, np.array(uv))

def bead(r: float, sq: float = 1.0, nu: int = 14, nv: int = 8) -> Part:
    """round bead; those of a ring of beads (nu below 12) stay simple"""
    t = np.linspace(0, math.pi, (nv if nu < 12 else 16) + 1)
    return lathe([(max(r * math.sin(x), r * 0.02), r * sq * math.cos(x)) for x in t], nu, 1)

def tassel_tex() -> str:
    p = f"{TEX}/tassel_{VER}.png"
    if os.path.exists(p):
        return p
    n = 512
    v, u = np.meshgrid(1 - (np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    cs = np.broadcast_to(_hex("#F0D0AC"), (n, n, 3)).copy()
    rng = np.random.default_rng(3)
    cs = _mix(cs, _hex("#D9A076"), 1 - _ss(0.0, 0.35, v))
    for k in range(26):
        x0 = rng.random()
        w = rng.uniform(0.004, 0.013)
        a = rng.uniform(0, 0.4)
        d = np.abs((u - x0 - 0.02 * (v - 0.5) * rng.normal() + 0.5) % 1 - 0.5)
        strand = (1 - _ss(w * 0.5, w, d)) * _ss(a, a + 0.25, v) * (0.9 if k % 3 else 0.8)
        cs = _mix(cs, _hex("#A0664A" if k % 3 else "#FFF0DE"), strand)
    return _save(f"tassel_{VER}.png", cs)

def tassel_mat() -> bpy.types.Material:
    from char.lib import toon

    return toon.toon("orn_tassel", "#F0D0AC", image=tassel_tex(), mult=(0.66, 0.47, 0.33), threshold=0.05)

def skirted(r0: float, r1: float, length: float, nu: int = 20) -> Part:
    """core of a tassel hanging from local z=0 to -length; the threads() lie round it"""
    prof = [
        (0.02 * r0, 0.0),
        (r0 * 0.80, -0.02 * length),
        (r0, -0.10 * length),
        (r0 * 0.92, -0.20 * length),
        (r0 * 1.05, -0.32 * length),
        (r0 + (r1 - r0) * 0.55, -0.62 * length),
        (r1, -0.93 * length),
        (r1 * 0.86, -0.96 * length),
        (0.02 * r1, -0.90 * length),
    ]
    v, f, uv = lathe(prof, nu)
    v[:, :2] *= 0.86
    return v, f, uv

def threads(
    r0: float, r1: float, length: float, n: int = 48, rr: float = 0.00058, seed: int = 0, q: int = 6, rows: int = 11
) -> Part:
    """`n` twisted silk threads round that core, every one with its own length and a slight wave. local z=0 .. -length
    -> vertices, faces, uv (u = thread number, v = along)"""
    rng = np.random.default_rng(seed)
    parts: list[Part] = []
    t: F64 = np.r_[0, 0.04, 0.08, np.linspace(0.12, 1, rows)]
    for i in range(n):
        a = 2 * math.pi * (i + 0.5 * rng.random()) / n
        ls = length * (1 + rng.uniform(-0.055, 0.035))
        w = (
            np.interp(
                t,
                [0, 0.10, 0.20, 0.32, 0.62, 0.95, 1],
                [0.80, 1.0, 0.93, 1.04, 1.04 + (r1 / r0 - 1.04) * 0.62, r1 / r0, r1 / r0 * 0.97],
            )
            * r0
            * (1 - 0.14 * _ss(0.085, 0.045, t))  # drawn together where the cap holds them
        )
        a_ = a + 0.10 * np.sin(t * 4 + rng.random() * 6) * t + 0.16 * t
        ps = np.stack([w * np.cos(a_), w * np.sin(a_), -ls * t], 1)
        k = rr * rng.uniform(0.85, 1.35)
        v, f, uv = wire(ps, k * np.interp(t, [0, 0.06, 0.9, 1], [0.7, 1, 1.05, 0.55]), (math.cos(a), math.sin(a), 0), q)
        parts.append((v, f, np.full((len(uv), 2), ((i * 0.618) % 1, 0.5))))
    return joined(parts)

def silk_mat() -> bpy.types.Material:
    """silk threads: every thread its own gold, from cream to brown"""
    from char.lib import toon

    p = f"{TEX}/silk_{VER}.png"
    if not os.path.exists(p):
        ks = [_hex(c) for c in ("#F7DCC0", "#EAC29C", "#DBA67C", "#F4D2B0", "#C08460", "#ECC5A2", "#FFEEDC", "#D1986E")]
        r = np.random.default_rng(4)
        cs = np.zeros((8, 256, 3))
        for i in range(64):
            cs[:, i * 4 : i * 4 + 4] = ks[int(r.integers(8))]
        _ = _save(f"silk_{VER}.png", cs)
    return toon.toon(
        name="orn_silk",
        base="#ECC5A2",
        image=p,
        mult=(0.60, 0.44, 0.36),
        threshold=0.04,
        tones=toon.Tones(half=(0.25, 0.50)),
        rim=0.5,
    )

def place(vs: F64, o: Row, axis: Row = (0, 0, -1), x: Row = (1, 0, 0)) -> F64:
    """local (x,y,z) -> world with local -Z along `axis` at origin o"""
    z: F64 = -np.asarray(axis, float)
    z /= np.linalg.norm(z)
    xs: F64 = np.asarray(x, float)
    xs = xs - z * xs.dot(z)
    xs /= np.linalg.norm(xs)
    ys = np.cross(z, xs)
    return np.asarray(o, float) + vs[:, 0:1] * xs + vs[:, 1:2] * ys + vs[:, 2:3] * z
