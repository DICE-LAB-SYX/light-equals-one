from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import inspect
import math
import os
import sys
import time
from typing import TYPE_CHECKING, Final, final

from common import bl
from common.bl import material_cycles, setup
from common.kinds import F32, F64, U8, Floats, Ints, Point
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from blender.shots.ndsl import G, Num, X

    import bpy

type Way = Callable[[F64], F64]
# film frames with the value that is reached there
type Keys = Sequence[tuple[float, float]]
# lays the air of a place over a shader
type Fog = Callable[[G, X], X]

R: Final[str] = ROOT
CACHE: Final[str] = R + "/blender/shots/_cache"
BASE: Final[Point] = (0.98, 0.72, 0.32)
SC: Final[Point] = (0.03, 0.98, 2.55)
SA: Final[Point] = (
    0.50,
    1.05,
    1.25,
)  # bare tissue; what one unit of carotene / anthocyanin takes away (linear r,g,b, natural log)

def colour(c: Floats, a: Floats, k: float | Floats = 1.0) -> F64:
    return np.stack([BASE[i] * np.exp(-(SC[i] * c + SA[i] * a) * k) for i in range(3)], -1)

def ss(a: float, b: float, x: Floats) -> F64:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

# ================================================================= the maps
@final
@dataclass(slots=True, frozen=True)
class Vein:
    """a bundle: where it lies across the petal at a place along it, from where to where it runs"""

    way: Way
    start: float
    end: float
    strength: float
    groove: bool

def _straight(m: float) -> Way:
    return lambda v: np.full_like(v, m)

def veins(
    g: np.random.Generator,
    n0: int = 9,
    forks: tuple[float, float] = (0.95, 0.55),
    wander: float = 0.13,
    strong: tuple[float, float] = (0.30, 0.40),
) -> list[Vein]:
    """the skeleton: n0 bundles leave the root; each owns a strip of the petal and forks where the strip gets too
    wide; the vein swings into the middle of its half"""
    out: list[Vein] = []
    e = np.linspace(-1, 1, n0 + 1)
    e[1:-1] += g.normal(0, 0.10 * 2 / n0, n0 - 1)
    c0 = (e[1:] + e[:-1]) / 2
    gr = [int(np.argmin(np.abs(c0 + strong[0]))), int(np.argmin(np.abs(c0 - strong[1])))]

    def grow(a: float, b: float, v0: float, path: Way, depth: int, st: float, groove: bool) -> None:
        """path(v): where this vein comes from; from v0 on it runs to the middle of its strip a..b"""
        m = (a + b) / 2
        w = b - a
        ph = g.uniform(0, 6.28, 3)
        fr = g.uniform(0.7, 1.3, 3) * np.array([1, 2.1, 4.3])
        ls = g.uniform(0.24, 0.38)
        am = wander * w

        def f(v: F64) -> F64:
            k = ss(v0, v0 + ls, v)
            return (
                path(v) * (1 - k)
                + k * m
                + ss(v0, v0 + 0.2, v)
                * am
                * (
                    0.55 * np.sin(fr[0] * v * 6.28 + ph[0])
                    + 0.30 * np.sin(fr[1] * v * 6.28 + ph[1])
                    + 0.15 * np.sin(fr[2] * v * 6.28 + ph[2])
                )
            )

        fk = depth < len(forks) and g.random() < forks[depth]
        vf = g.uniform(0.05, 0.30) if depth == 0 else g.uniform(0.34, 0.66)
        end = g.uniform(0.90, 0.99) if (groove or st > 0.55) else g.uniform(0.74, 0.965)
        if fk and vf > v0 + 0.05:
            q = a + w * g.uniform(0.40, 0.60)
            s = int(g.random() < 0.5)
            out.append(Vein(f, v0, vf + 0.001, st, groove))
            grow(a, q, vf, f, depth + 1, st * (0.95 if s == 0 or groove else 0.62), groove and s == 0)
            grow(q, b, vf, f, depth + 1, st * (0.95 if s == 1 or groove else 0.62), groove and s == 1)
        else:
            out.append(Vein(f, v0, end, st, groove))

    for i in range(n0):
        grow(
            a=e[i],
            b=e[i + 1],
            v0=0.0,
            path=_straight(c0[i]),
            depth=0,
            st=g.uniform(0.62, 0.90) if i not in gr else 1.0,
            groove=i in gr,
        )
    return out

def cells(width: int, height: int, cw: float, cl: float, g: np.random.Generator) -> tuple[Floats, Floats]:
    """long epidermis cells: distance to the nearest centre (0 at the tip of a cone) and one random number per cell"""
    nx, ny = int(width / cw) + 3, int(height / cl) + 3
    jx, jy, r = g.uniform(0.12, 0.88, (ny, nx)), g.uniform(0.12, 0.88, (ny, nx)), g.random((ny, nx))
    x, y = np.meshgrid((np.arange(width) + 0.5) / cw + 1, (np.arange(height) + 0.5) / cl + 1)
    y = y + 0.5 * (np.floor(x) % 2)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    best = np.full(x.shape, 9.0, "f4")
    rid = np.zeros(x.shape, "f4")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            a, b = np.clip(ix + dx, 0, nx - 1), np.clip(iy + dy, 0, ny - 1)
            d = np.hypot(ix + dx + jx[b, a] - x, iy + dy + jy[b, a] - y)
            k = d < best
            best = np.where(k, d, best)
            rid = np.where(k, r[b, a], rid)
    return best, rid

def vnoise(
    width: int, height: int, nx: float, ny: float, g: np.random.Generator, oct: int = 3, fall: float = 0.55
) -> Floats:
    """smooth noise -1..1 with nx * ny lumps"""
    from scipy.ndimage import zoom

    o = np.zeros((height, width), "f4")
    amp = 1.0
    tot = 0.0
    for k in range(oct):
        a, b = max(3, int(ny * 2**k) + 3), max(3, int(nx * 2**k) + 3)
        q = g.uniform(-1, 1, (a, b))
        z = zoom(q, (height / (a - 3) * 1.0, width / (b - 3) * 1.0), order=3, mode="nearest", grid_mode=False)[
            :height, :width
        ]
        z = np.pad(z, ((0, max(0, height - z.shape[0])), (0, max(0, width - z.shape[1]))), "edge")
        o += amp * z.astype("f4")
        tot += amp
        amp *= fall
    return o / tot * 1.4

@final
@dataclass(slots=True, frozen=True)
class Recipe:
    """what a petal is painted with: size of the picture, number of bundles, how strongly each part of the drawing
    speaks, size of a cell in points, carotene at the root, in the middle and at the tip"""

    seed: int = 1
    width: int = 1024
    height: int = 2048
    n0: int = 9
    fine: float = 1.0
    ink: float = 1.0
    tipw: float = 0.0
    cw: float = 10.0
    cl: float = 27.0
    spots: int = 11
    root: float = 1.0
    tipc: float = 0.62
    mid: float = 1.12
    rootc: float = 1.75
    wine: float = 1.0
    speckle: float = 1.0
    age: float = 0.0

def tissue_maps(p: Recipe) -> F32:
    """-> (H,W,4) float32: carotene, anthocyanin, thickness (0..1), height (0..1, veins are furrows, the tissue swells
    between them). Row 0 is the tip."""
    from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as gf1, zoom

    ws, hs = p.width, p.height
    g = np.random.default_rng(p.seed)
    u = (np.arange(ws) + 0.5) / ws * 2 - 1
    v = 1 - (np.arange(hs) + 0.5) / hs
    us, vs = np.meshgrid(u, v)
    bs = veins(g, p.n0)
    px = ws / 2.0
    fine = np.zeros((hs, ws), "f4")
    big = np.zeros((hs, ws), "f4")
    rows = [list[float]() for _ in range(hs)]
    cen: list[tuple[Ints, F64]] = []
    for b in bs:
        f, v0, v1, st = b.way, b.start, b.end, b.strength
        r = np.where((v >= v0 - 0.002) & (v <= v1))[0]
        if not len(r):
            continue
        c = f(v[r])
        end = ss(v1, v1 - 0.10, v[r]) if v1 < 0.999 and v1 > 0.7 else 1.0
        s = st * end * (0.62 + 0.38 * np.sin(v[r] * g.uniform(7, 15) + g.uniform(0, 6.3)))
        sg = ws * (0.0032 + 0.0058 * st**1.5) * (1.20 - 0.55 * v[r]) * p.fine
        ks = int(np.ceil(3.2 * sg.max())) + 1
        o = np.arange(-ks, ks + 1)
        x = (c + 1) * px - 0.5
        xs = np.round(x).astype(int)[:, None] + o[None]
        w = np.exp(-(((xs - x[:, None]) / sg[:, None]) ** 2)) * np.broadcast_to(s, len(r))[:, None]
        ok = (xs >= 0) & (xs < ws)
        rr = np.broadcast_to(r[:, None], xs.shape)[ok]
        xx = xs[ok]
        fine[rr, xx] = np.maximum(fine[rr, xx], w[ok])
        r1 = np.where(v >= v0 - 0.002)[0] if v1 > 0.7 else r
        cen.append((r1, f(v[r1])))
        if b.groove:
            sg2 = 0.078 * px * (1.15 - 0.6 * v[r])
            ks = int(3 * sg2.max())
            o = np.arange(-ks, ks + 1)
            xs = np.round(x).astype(int)[:, None] + o[None]
            w = np.exp(-(((xs - x[:, None]) / sg2[:, None]) ** 2)) * (ss(1.0, 0.72, v[r]) * 0.75 + 0.25)[:, None]
            ok = (xs >= 0) & (xs < ws)
            rr = np.broadcast_to(r[:, None], xs.shape)[ok]
            xx = xs[ok]
            big[rr, xx] = np.maximum(big[rr, xx], w[ok])
    for r, c in cen:
        for i, x in zip(r, c):
            rows[int(i)].append(float(x))
    sw = np.zeros((hs, ws), "f4")  # tissue swells between two veins, more where they stand far apart
    for i in range(hs):
        q = np.sort(np.r_[-1.02, rows[i], 1.02])
        k = np.clip(np.searchsorted(q, u) - 1, 0, len(q) - 2)
        a, b = q[k], q[k + 1]
        d = np.maximum(b - a, 1e-3)
        t = np.clip((u - a) / d, 0, 1)
        sw[i] = (4 * t * (1 - t)) ** 0.62 * np.clip(d / 0.085, 0, 1) * (1 - 0.65 * float(ss(0.80, 1.0, v[i])))
    sw = gf(sw, (hs / 2048 * 8, ws / 1024 * 2.2))
    fv = gf(fine, (hs / 2048 * 2, 0.6 * ws / 1024))
    dc, rid = cells(ws, hs, p.cw * ws / 1024, p.cl * hs / 2048, g)
    dome = np.clip(1 - dc * 1.25, 0, 1)
    grain = gf(rid - 0.5, (hs / 2048 * 1.6, ws / 1024 * 0.7))
    lon = gf1(gf1(g.normal(size=(hs // 64 + 3, ws)), 2.4 * ws / 1024, axis=1), 1.0, axis=0)
    lon = zoom(lon, (hs / lon.shape[0], 1), order=1)[:hs]
    lon = lon / lon.std()  # silk: streaks along the petal
    m1 = vnoise(ws, hs, 2.2, 3.5, g)
    m2 = vnoise(ws, hs, 7, 9, g)
    es = np.abs(us)
    edge = ss(0.90, 1.0, es)
    root = np.exp(-((vs / 0.13) ** 1.25))
    # carotene: more towards the root, least at the tip; each stripe between two veins a little different
    cv = np.interp(vs, [0, 0.10, 0.34, 0.70, 1.0], [p.rootc, 1.62, p.mid + 0.16, p.mid - 0.22, p.tipc])
    c = cv * (1 + 0.11 * m1 + 0.05 * m2 + 0.035 * lon + 0.10 * grain) * (
        1 - 0.10 * sw + (0.15 * fv + 0.05 * big) * p.ink
    ) + 0.10 * edge * (1 - vs)
    # anthocyanin: wine at the root, runs up the strong veins, a breath in the tip teeth and in the rim, single
    # coloured cells and a few freckles
    a = (
        p.wine * (1.35 * root * p.root + 0.40 * np.exp(-vs / 0.24))
        + p.ink * (0.44 * fv * (0.26 + 0.74 * np.exp(-vs / 0.40)) + 0.20 * big * (0.25 + 0.75 * np.exp(-vs / 0.5)))
        + p.tipw * ss(0.66, 1.0, vs + 0.10 * es**2 + 0.05 * m2 + 0.05 * fv)
        + 0.30 * ss(0.93, 1.0, vs + 0.05 * es**2 - 0.03 * m2) * (0.35 + 0.65 * fv + 0.5 * big)
        + 0.10 * edge
    )
    dens = np.clip(0.035 + 0.34 * np.exp(-vs / 0.20) + 0.09 * es**3 + 0.05 * m1, 0, 0.6) * p.speckle
    a += 0.42 * gf((rid < dens).astype("f4") * dome, (hs / 2048 * 1.0, ws / 1024 * 0.6))
    for k in range(p.spots):
        x, y = g.uniform(-0.8, 0.8), np.clip(g.beta(1.2, 2.4), 0.05, 0.93)
        s = g.uniform(0.010, 0.026) * (1.25 - 0.6 * y)
        q = ((us - x) / s) ** 2 + ((vs - y) / (s * 0.62 * g.uniform(1.0, 2.2) * ws / hs * 1.9)) ** 2
        q = q * (1 + 0.35 * m2)
        a += g.uniform(0.25, 0.85) * np.exp(-(q**1.4))
    if p.age:
        k = p.age
        a += k * (0.9 * ss(0.72, 1.0, vs + 0.06 * m2) + 0.7 * ss(0.80, 1.0, es + 0.05 * m2) + 0.25)
        c += k * 0.35
    # the sheet: fleshy at the root and in the furrows, thin at the rim
    th = (
        np.clip(
            (0.34 + 0.66 * (1 - es**2.4) ** 0.85) * (1.0 - 0.46 * ss(0.05, 1.0, vs))
            + 0.30 * root
            + 0.17 * fv
            + 0.12 * big
            + 0.05 * m1
            + 0.05 * grain,
            0.12,
            1.25,
        )
        / 1.25
    )
    h = (
        0.50
        + 0.17 * (sw - 0.5)
        - 0.10 * fv
        - 0.27 * big
        + 0.050 * (gf(dome, (hs / 2048 * 2.0, ws / 1024 * 1.2)) - 0.4)
        + 0.030 * m2
        + 0.006 * lon
    )
    return np.stack([np.clip(c, 0, 4), np.clip(a, 0, 4), th, h], -1).astype("f4")

KINDS: Final[dict[str, Recipe]] = {
    "hero": Recipe(seed=5, width=2048, height=4096, n0=9, cw=10.0, cl=27.0, spots=13, mid=1.34, tipc=0.60),
    "p0": Recipe(seed=11, n0=7, wine=0.55, fine=1.35, ink=2.0, tipw=0.95),
    "p1": Recipe(seed=12, n0=8, mid=1.0, tipc=0.66, wine=0.5, fine=1.35, ink=1.9, tipw=1.05),
    "p2": Recipe(seed=13, n0=7, mid=1.20, tipc=0.84, wine=0.7, fine=1.4, ink=2.1, tipw=0.85),
    "p3": Recipe(seed=14, n0=8, mid=1.05, tipc=0.80, wine=0.8, fine=1.3, ink=1.9, tipw=0.7, age=0.55, spots=20),
}

def _sig(names: Sequence[str]) -> str:
    made = "".join(inspect.getsource(f) for f in (veins, cells, vnoise, tissue_maps))
    return hashlib.md5((made + repr([(n, KINDS[n]) for n in names])).encode()).hexdigest()[:8]

def write_exr(path: str, a: Floats) -> None:
    import OpenEXR

    t = f"{path}.{os.getpid()}.tmp"
    OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
        {"RGBA": np.ascontiguousarray(a.astype("f2"))},
    ).write(t)
    try:
        os.replace(t, path)
    except OSError:
        pass

def tissue(name: str) -> str:
    """path of the finished maps; several render processes may make them at once"""
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/tissue_{name}_{_sig((name,))}.exr"
    if not os.path.exists(p):
        write_exr(p, tissue_maps(KINDS[name]))
    return p

def atlas(names: tuple[str, str, str, str] = ("p0", "p1", "p2", "p3")) -> str:
    """the petals of the flowers side by side in one picture (u -> (k + u)/n)"""
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/tissue_atlas_{_sig(names)}.exr"
    if not os.path.exists(p):
        write_exr(p, np.concatenate([tissue_maps(KINDS[n]) for n in names], 1))
    return p

# ================================================================= Blender: the material
def image(path: str) -> bpy.types.Image:
    import bpy

    im = bpy.data.images.load(path, check_existing=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    im.alpha_mode = "CHANNEL_PACKED"
    return im

@final
@dataclass(slots=True)
class Tissue:
    """the nodes of a petal: colour that comes back and colour that goes through, thickness, height, pigments"""

    ref: X
    tr: X
    th: X
    h: X

def tissue_nodes(
    g: G,
    path: str,
    uv: X,
    ck: Num = 1.0,
    aa: Num = 0.0,
    ak: Num = 1.0,
    kr: float = 0.86,
    kt: float = 1.12,
    back: bool = True,
    interp: str = "Cubic",
) -> Tissue:
    """g: ndsl.G of a shader tree, uv: X. ck multiplies the carotene, aa adds anthocyanin (numbers or X: every petal
    its own)"""
    from blender.shots.ndsl import X

    t = g.node("ShaderNodeTexImage", image=image(path), interpolation=interp, extension="EXTEND")
    g.put(t.inputs[0], uv)
    m = X(g, t.outputs["Color"])
    h = X(g, t.outputs["Alpha"])
    c = m.x * ck
    a = g.max(m.y * ak + aa, 0.0)
    th = m.z
    if back:
        b = g.geo("Backfacing")
        c = c * (1.0 - b * 0.16)
        a = a * (1.0 - b * 0.22)  # the lower side is paler, the veins stand out on it
    ox = g.xyz(*SC) * c + g.xyz(*SA) * a

    def f(k: Num) -> X:
        return g.xyz(*[g.exp(q * k) * BASE[i] for i, q in enumerate(g.sep(ox))])

    return Tissue(ref=f(-kr), tr=f((th * 1.1 + 0.35) * -kt), th=th, h=h)

def tissue_bsdf(
    g: G,
    t: Tissue,
    nrm: X,
    through: float = 0.46,
    thin: float = 0.24,
    rough: Num = 0.56,
    spec: float = 0.26,
    sheen: float = 0.34,
    tint: Point = (1.0, 0.80, 0.56),
    bright: tuple[float, Num] = (1.0, 1.0),
) -> X:
    """a thin sheet: one half comes back (matt, a breath of velvet from the cone cells, no lacquer), the other half
    goes through"""
    from blender.shots.ndsl import X

    p = g.node("ShaderNodeBsdfPrincipled")
    i = p.inputs
    g.put(i["Base Color"], t.ref * bright[0])
    g.put(i["Roughness"], rough)
    g.put(i["Specular IOR Level"], spec)
    if sheen:
        g.put(i["Sheen Weight"], sheen)
        g.put(i["Sheen Roughness"], 0.34)
        g.put(i["Sheen Tint"], (*tint, 1))
        g.put(i["Diffuse Roughness"], 0.35)
    q = g.call("ShaderNodeBsdfTranslucent", {"Color": t.tr * bright[1]})
    sheet = bl.node_of(q.s)
    sheet.name = "THROUGH"
    g.put(i["Normal"], nrm)
    g.put(sheet.inputs["Normal"], nrm)
    return g.mixsh(g.sat(through + (1.0 - t.th) * thin), X(g, p.outputs[0]), q)

def bump(g: G, h: Num, dist: float, strength: float = 1.0, nrm: X | None = None) -> X:
    from blender.shots.ndsl import X

    b = g.node("ShaderNodeBump")
    g.put(b.inputs["Strength"], strength)
    g.put(b.inputs["Distance"], dist)
    g.put(b.inputs["Height"], h)
    if nrm is not None:
        g.put(b.inputs["Normal"], nrm)
    return X(g, b.outputs[0])

def aov(g: G, name: str, v: Num) -> None:
    n = g.node("ShaderNodeOutputAOV")
    _ = setup(n, aov_name=name)
    g.put(n.inputs["Value"], v)

# ============================================== the sunflower of 24 rays, twelve long and twelve short (never 16)
PETALS: Final[int] = 24
GOLDEN: Final[float] = math.pi * (3 - math.sqrt(5))
TILES: Final[int] = 4
FURROW: Final[tuple[float, float]] = (-0.30, 0.40)

# what grows in one field: two in full bloom, one that has only just opened, one that begins to fade
@final
@dataclass(slots=True, frozen=True)
class Age:
    seed: int
    young: float = 0.0
    old: float = 0.0

VAR: Final[tuple[Age, ...]] = (Age(seed=3), Age(seed=17), Age(seed=29, young=1.0), Age(seed=41, old=1.0))

@final
@dataclass(slots=True, frozen=True)
class Petals:
    """points (24, along, across, 3) with their place along and across the petal and in the atlas, a number for every
    petal, how far each of them is open"""

    co: F64
    u: F64
    v: F64
    uv: F64
    pid: F64
    q: F64

def rays(s: float, seg: int, cols: int, kind: Age, length: float = 0.80, r0: float = 0.17, ws: float = 0.082) -> Petals:
    """the 24 petals at opening stage s (0 closed bud, 1 open, up to 1.12 overshoot). In the bud they lie round the
    lamp like tiles, every one over the next, tips parted; open, every one has its own length, turn, bend and rim"""
    seed, young, old = kind.seed, kind.young, kind.old
    g = np.random.default_rng(seed)
    n = PETALS
    k = np.arange(n)
    sh = (k % 2).astype(float)

    def jitter(a: float) -> F64:
        return a * np.clip(g.normal(size=n), -2, 2)

    def spread_out(x: F64) -> F64:
        return x[:, None, None]

    lag = jitter(0.045)
    q = np.clip(s * 1.18 - 0.16 * (1 - sh) + lag * np.clip(s * 3, 0, 1), 0, 1.14)
    u = np.linspace(0, 1, seg + 1) ** 1.06
    vs = np.linspace(-1, 1, cols)
    vs = np.sign(vs) * np.abs(vs) ** 0.88
    us = np.broadcast_to(u[None, :, None], (n, seg + 1, cols))
    vv = np.broadcast_to(vs[None, None], us.shape)
    qs = spread_out(q)

    def step_between(a: float, b: float, x: F64) -> F64:
        return ss(a, b, x)

    lf = 1 + jitter(0.065)
    wf = 1 + jitter(0.09)
    da = np.radians(jitter(2.6))
    r1 = np.radians(jitter(6.0))
    tw = np.radians(jitter(8.0 + 10 * old))
    bj = jitter(8.0)
    aj = jitter(4.0)
    wa = 0.020 + 0.045 * g.random(n) + 0.05 * old
    wp = g.uniform(0, 6.28, n)
    wq = g.uniform(1.1, 2.6, n)
    cu = g.uniform(-0.25, 0.55, n)
    lo = g.uniform(0.5, 1.0, n)
    # middle line: angle above the ground along the petal
    ac = 76 + 86 * us**1.20 - 36 * step_between(0.82, 1.0, us) * (0.5 + 0.8 * spread_out(lo))
    ao = (
        spread_out(12 + 8 * sh + aj + young * 16 - old * (6 + 10 * lo))
        + spread_out(-22 + 8 * sh + bj + young * 14 - old * (26 + 30 * lo)) * us**1.25
        - old * spread_out(26 * lo) * step_between(0.55, 1.0, us)
    )
    al = np.radians(ac + (ao - ac) * qs)
    grow = 0.42 + 0.58 * np.minimum(1.0, qs * 1.25)
    ln = (
        length
        * grow
        * spread_out(np.where(sh > 0, 0.80, 1.06) * (1 - 0.10 * old))
        * (1 + spread_out(lf - 1) * (0.45 + 0.55 * qs))
    )
    du = np.diff(np.r_[0, u])
    am = np.concatenate([al[:, :1], (al[:, 1:] + al[:, :-1]) / 2], 1)
    r = r0 * (1 + 0.02 * (1 - qs)) + np.cumsum(np.cos(am) * du[None, :, None] * ln, 1)
    z = 0.03 + np.cumsum(np.sin(am) * du[None, :, None] * ln, 1) - 0.014 * spread_out(sh)
    w = (
        ws
        * (0.76 + 0.24 * np.minimum(1, qs * 1.6))
        * spread_out((1 + 0.05 * sh) * (1 - 0.10 * old))
        * (1 + spread_out(wf - 1) * np.minimum(1, qs * 2))
        * (np.sin(np.pi * (0.17 + 0.83 * us) ** 1.02) ** 0.86 * (1 - 0.30 * us**2))
    )
    w = np.maximum(w, ws * (0.055 + 0.035 * (1 - us) * 0) * np.ones_like(us))
    ts = vv * w
    a_all = np.abs(vv)
    wrap = 1 - step_between(0.06, 0.50, qs)
    roll = wrap * np.radians(15.0) + (1 - wrap) * (spread_out(r1) + spread_out(tw) * us)
    pl = np.exp(-(((vv - FURROW[0]) / 0.11) ** 2)) + 0.8 * np.exp(-(((vv - FURROW[1]) / 0.11) ** 2))
    lift = (
        (1 - wrap)
        * w
        * (
            0.40 * a_all**1.7 * (1 - 0.35 * us)
            + spread_out(cu) * step_between(0.70, 1.0, a_all) * (0.30 + 0.9 * us)
            + spread_out(wa)
            * 2.2
            * a_all**3
            * np.sin(6.283 * (spread_out(wq) * us * 1.7 + 0.5 * (vv > 0)) + spread_out(wp))
        )
        - w * pl * (0.13 + 0.06 * wrap) * step_between(0.0, 0.12, us)
        + ts * np.tan(roll)
        - wrap * 0.010 * spread_out(sh)
        + old * w * 0.35 * np.sin(us * 9 + spread_out(wp)) * a_all**2 * us
    )
    # small teeth where the furrows end
    back = (
        ln
        * 0.020
        * step_between(0.88, 1.0, us)
        * (np.exp(-(((vv - FURROW[0]) / 0.16) ** 2)) + np.exp(-(((vv - FURROW[1]) / 0.16) ** 2)) + 0.5 * a_all**3)
    )
    rr = r - np.sin(al) * lift - np.cos(al) * back
    zz = z + np.cos(al) * lift - np.sin(al) * back
    ph = ts / np.maximum(r, 0.03) * np.where(r < 0.10, np.clip(r / 0.10, 0.35, 1), 1)
    xs = wrap * rr * np.cos(ph) + (1 - wrap) * rr
    y = wrap * rr * np.sin(ph) + (1 - wrap) * ts
    an = spread_out(2 * np.pi * k / n + da * (1 - 0.86 * (1 - np.clip(q, 0, 1))))
    c, sn = np.cos(an), np.sin(an)
    co = np.stack([xs * c - y * sn, xs * sn + y * c, zz], -1)
    tile = (k * 7 + seed) % 3 if not old else np.where(g.random(n) < 0.7, 3, k % 3)
    _ = g.random(n)  # the numbers of the petals come after these in the row
    uv = np.stack([(spread_out(tile.astype(float)) + 0.5 + 0.485 * vv) / TILES, us], -1)
    return Petals(co=co, u=us, v=vv, uv=uv, pid=g.random(n), q=q)

def quads(n: int, a: int, b: int, start: int = 0) -> Ints:
    """n grids of a x b points -> quads"""
    j, i, k = np.meshgrid(np.arange(a - 1), np.arange(b - 1), np.arange(n), indexing="ij")
    o = (start + k * a * b + j * b + i).transpose(2, 0, 1).ravel()
    return np.stack([o, o + 1, o + b + 1, o + b], 1)

def np_mesh(
    name: str,
    co: F64,
    fs: Ints | list[Ints],
    attrs: Mapping[str, Floats],
    uv: F64 | None = None,
    mats: Sequence[bpy.types.Material] = (),
    smooth: bool = True,
) -> bpy.types.Mesh:
    """fast mesh; fs: (m,4) or a list of face arrays (triangles and quads apart)"""
    import bpy

    me = bpy.data.meshes.new(name)
    faces = fs if isinstance(fs, list) else [fs]
    ps = np.asarray(co, "f4").reshape(-1, 3)
    ls = np.concatenate([f.ravel() for f in faces]).astype("i4")
    nn = np.concatenate([np.full(len(f), f.shape[1], "i4") for f in faces])
    me.vertices.add(len(ps))
    bl.fill(me.vertices, "co", ps.ravel())
    me.loops.add(len(ls))
    bl.fill(me.loops, "vertex_index", ls)
    me.polygons.add(len(nn))
    bl.fill(me.polygons, "loop_start", np.r_[0, np.cumsum(nn)[:-1]].astype("i4"))
    bl.fill(me.polygons, "use_smooth", np.full(len(nn), smooth))
    me.update(calc_edges=True)
    if uv is not None:
        bl.fill(bl.uv(me, "UV"), "uv", np.asarray(uv, "f4").reshape(-1, 2)[ls].ravel())
    for k, v in attrs.items():
        q = np.asarray(v, "f4")
        if q.ndim == 1:
            bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", q)
        else:
            bl.fill(bl.layer(me, k, "FLOAT_VECTOR", "POINT").data, "vector", q.ravel())
    for m in mats:
        me.materials.append(m)
    return me

# ----------------------------------------------------------------- the light a flower keeps to itself
# from the lamp in its heart, through one petal onto the next (looked up, not traced, for the thousands that are far
# away)
LAMP: Final[Point] = (0.0, 0.0, 0.155)
BG: Final[int] = 9
BC: Final[int] = 5

def _bake(var: int, stages: int, smax: float = 1.12) -> F32:
    """for every stage: li = light of the lamp at the points of a 9 x 5 grid on every petal, signed (+ it falls on the
    upper side, - on the lower one, layers in between take their share), ao = how much of the room above is free.  ->
    (stages,24,9,5,2), cached"""
    key = hashlib.md5(
        (inspect.getsource(rays) + inspect.getsource(_bake) + repr((VAR[var], stages, LAMP))).encode()
    ).hexdigest()[:10]
    p = f"{CACHE}/flower_light_{key}.npy"
    if os.path.exists(p):
        return np.load(p)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    out = np.zeros((stages, PETALS, BG, BC, 2), "f4")
    g = np.random.default_rng(1)
    d_all = g.normal(size=(14, 3))
    d_all /= np.linalg.norm(d_all, axis=1, keepdims=True)
    js = [Vector(np.array(LAMP) + d * 0.035) for d in d_all[:4]]
    for i in range(stages):
        s = smax * i / (stages - 1)
        r_ = rays(s, 14, 7, VAR[var])
        tr = BVHTree.FromPolygons(r_.co.reshape(-1, 3).tolist(), quads(PETALS, 15, 7).tolist())
        co = rays(s, BG - 1, BC, VAR[var]).co
        du = np.gradient(co, axis=1)
        dv = np.gradient(co, axis=2)
        ns = np.cross(du, dv)
        ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
        for a, (c_, n_) in enumerate(zip(co.reshape(-1, 3), ns.reshape(-1, 3))):
            c = Vector(c_.tolist())
            n = Vector(n_.tolist())
            li = 0.0
            for item in js:
                d = item - c
                ds = d.length
                d = d / ds
                cs = n.dot(d)
                w = 1.0
                o = c + d * 0.006
                for _ in range(3):
                    h = tr.ray_cast(o, d, ds - 0.03)
                    if h[0] is None:
                        break
                    w *= 0.34
                    o = h[0] + d * 0.006
                li += w * math.copysign(0.15 + 0.85 * abs(cs), cs) / (ds * ds + 0.02) * 0.25
            ao = 0.0
            for d_ in d_all[4:]:
                d = Vector(d_)
                d = d if d.dot(n) > 0 else -d
                h = tr.ray_cast(c + n * 0.004 + d * 0.004, d, 0.45)
                ao += 1.0 if h[0] is None else 0.25
            out[i].reshape(-1, 2)[a] = (li * 0.06, ao / len(d_all[4:]))
    t = f"{p}.{os.getpid()}.npy"
    np.save(t, out)
    os.replace(t, p)
    return out

def _spread(bs: F32, seg: int, cols: int) -> F64:
    """grid values -> finer grid, same parameters"""
    a = np.linspace(0, BG - 1, seg + 1)
    b = np.linspace(0, BC - 1, cols)
    i = np.minimum(a.astype(int), BG - 2)
    j = np.minimum(b.astype(int), BC - 2)
    x = (a - i)[None, :, None, None]
    y = (b - j)[None, None, :, None]
    return (bs[:, i][:, :, j] * (1 - x) + bs[:, i + 1][:, :, j] * x) * (1 - y) + (
        bs[:, i][:, :, j + 1] * (1 - x) + bs[:, i + 1][:, :, j + 1] * x
    ) * y

LODS: Final[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = ((28, 11), (9, 5), (3, 3))

def flower_mesh(
    name: str, stage: int, stages: int, var: int, mats: Sequence[bpy.types.Material], lod: int = 0
) -> bpy.types.Mesh:
    """lod 0 macro, 1 near, 2 far. The far ones carry their heart with them, the macro ones get heart_mesh() on top"""
    seg, cols = LODS[lod]
    s = 1.12 * stage / (stages - 1)
    r_ = rays(s, seg, cols, VAR[var])
    bs = _bake(var, 24)
    bs = _spread(bs[round(stage * 23 / (stages - 1))], seg, cols)
    n = r_.co.reshape(-1, 3).shape[0]
    co = [r_.co.reshape(-1, 3)]
    fs = [quads(PETALS, seg + 1, cols)]
    at: dict[str, list[Floats]] = {
        "pu": [r_.u.ravel()],
        "pv": [r_.v.ravel()],
        "pid": [np.repeat(r_.pid, (seg + 1) * cols)],
        "li": [bs[..., 0].ravel()],
        "ao": [bs[..., 1].ravel()],
    }
    uv = [r_.uv.reshape(-1, 2)]
    if lod:
        nu, nv = ((12, 4), (6, 2))[lod - 1]
        hr = 0.182
        t = np.linspace(0, 1, nv + 1)
        a = np.arange(nu) * 2 * np.pi / nu
        h = 0.03 + hr * 0.42 * np.sqrt(np.clip(1 - t**2, 0, 1)) * (0.35 + 0.65 * min(1, s))
        hs = np.stack(
            [hr * t[:, None] * np.cos(a), hr * t[:, None] * np.sin(a), np.broadcast_to(h[:, None], (nv + 1, nu))], -1
        ).reshape(-1, 3)
        m = len(hs)
        co.append(hs)
        q = n + np.arange(nv)[:, None] * nu + np.arange(nu)
        q2 = n + np.arange(nv)[:, None] * nu + (np.arange(nu) + 1) % nu
        fs.append(np.stack([q, q + nu, q2 + nu, q2], -1).reshape(-1, 4))
        tt = np.repeat(t, nu)
        for k, x in (
            ("pu", -1 - tt),
            ("pv", np.tile((np.arange(nu) % 2) * 2.0 - 1, nv + 1)),
            ("pid", np.full(m, 0.5)),
            ("li", np.full(m, 0.5)),
            ("ao", np.full(m, 1.0)),
        ):
            at[k].append(x)
        uv.append(np.zeros((m, 2)))
    return np_mesh(
        name=name,
        co=np.concatenate(co),
        fs=fs,
        attrs={k: np.concatenate(x) for k, x in at.items()},
        uv=np.concatenate(uv),
        mats=mats,
    )

# ----------------------------------------------------------------- the heart
# a head of tube flowers on the golden angle. In the middle still shut, then plump buds, outside open: tube, dark
# anthers, pollen in crumbs, curled stigmas
HR: Final[float] = 0.182

def _lin(h: str) -> F64:
    h = h.lstrip("#")
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def disc_z(r: float) -> float:
    return 0.026 + 0.060 * np.clip(1 - (r / HR) ** 2, 0, 1) ** 0.8

def heart_mesh(name: str, mats: Sequence[bpy.types.Material], seed: int = 6, ns: int = 470) -> bpy.types.Mesh:
    g = np.random.default_rng(seed)
    ps: list[F64] = []
    f3: list[Ints] = []
    f4: list[Ints] = []
    cs: list[F64] = []
    es: list[F64] = []
    nv = 0

    def add(co: F64, f: Ints, col: F64, em: float = 0.0) -> None:
        nonlocal nv
        ps.append(co)
        (f3 if f.shape[1] == 3 else f4).append(f + nv)
        cs.append(np.broadcast_to(col, co.shape).copy())
        es.append(np.full(len(co), em))
        nv += len(co)

    def lathe(
        prof: list[tuple[float, float]], n: int, rot: float = 0.0, lobes: int = 0, depth: float = 0.0
    ) -> tuple[F64, Ints]:
        a = np.arange(n) * 2 * np.pi / n + rot
        k = 1 - depth * (0.5 - 0.5 * np.cos(lobes * (a - rot))) if lobes else np.ones(n)
        rs = np.array([[r * q * math.cos(t), r * q * math.sin(t), z] for r, z in prof for t, q in zip(a, k)])
        m = len(prof)
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
        f = np.stack([i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j], -1).reshape(-1, 4)
        return rs, f

    ico = np.array(
        [
            (0, 0, 1),
            (0.894, 0, 0.447),
            (0.276, 0.851, 0.447),
            (-0.724, 0.526, 0.447),
            (-0.724, -0.526, 0.447),
            (0.276, -0.851, 0.447),
            (0.724, 0.526, -0.447),
            (-0.276, 0.851, -0.447),
            (-0.894, 0, -0.447),
            (-0.276, -0.851, -0.447),
            (0.724, -0.526, -0.447),
            (0, 0, -1),
        ]
    )
    icf = np.array(
        [
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 4),
            (0, 4, 5),
            (0, 5, 1),
            (1, 6, 2),
            (2, 7, 3),
            (3, 8, 4),
            (4, 9, 5),
            (5, 10, 1),
            (1, 10, 6),
            (2, 6, 7),
            (3, 7, 8),
            (4, 8, 9),
            (5, 9, 10),
            (11, 7, 6),
            (11, 8, 7),
            (11, 9, 8),
            (11, 10, 9),
            (11, 6, 10),
        ]
    )
    umber, wine, ochre, gold, tube, pol = [
        _lin(h) for h in ("#4A2210", "#36100A", "#B8621A", "#F2A234", "#E8862A", "#FFC63C")
    ]
    rr = np.linspace(0, HR * 0.94, 15)
    co, f = lathe([(max(r, 1e-4), disc_z(r)) for r in rr], 48)
    add(co, f, _lin("#C24A12"), 1.0)  # the bed they stand in: here the light comes from
    for i in range(ns):
        x = math.sqrt((i + 0.5) / ns) * 0.985
        r = HR * x
        th = i * GOLDEN
        t = x + g.normal() * 0.022
        lean = math.radians(max(0, (x - 0.45)) * 62 + g.normal() * 4)
        ca, sa = math.cos(th), math.sin(th)
        base = np.array([r * ca, r * sa, disc_z(r) - 0.002])
        up = np.array([math.sin(lean) * ca, math.sin(lean) * sa, math.cos(lean)])
        e1 = np.array([math.cos(lean) * ca, math.cos(lean) * sa, -math.sin(lean)])
        e2 = np.cross(up, e1)
        ms = np.stack([e1, e2, up], 1)

        def put(q: F64 | list[F64]) -> F64:
            return np.asarray(q) @ ms.T + base

        k = 1 + 0.10 * g.normal()
        v = g.random()
        if t < 0.40:  # shut: a tight low knob, wine and umber, a grain of gold on top
            h = 0.010 + 0.008 * t + 0.002 * g.normal()
            q, f = lathe(
                prof=[(0.0064 * k, 0), (0.0066 * k, h * 0.5), (0.0040 * k, h * 0.92), (0.0008, h)],
                n=6,
                rot=g.random() * 6,
            )
            w = np.repeat([0, 0.25, 0.8, 1.0], 6)[:, None]
            add(put(q), f, (wine * (1 - w) + umber * w * 1.2 + gold * w**3 * 0.35) * (0.8 + 0.4 * v))
        elif t < 0.71:  # plump buds, five seams, ripening outwards
            y = (t - 0.40) / 0.31
            h = 0.015 + 0.014 * y + 0.0024 * g.normal()
            kk = k * (0.90 + 0.10 * g.normal())
            q, f = lathe(
                prof=[
                    (0.0040 * kk, 0),
                    (0.0050 * kk, h * 0.35),
                    (0.0060 * kk, h * 0.66),
                    (0.0050 * kk, h * 0.88),
                    (0.0026 * kk, h * 0.985),
                    (0.0006, h * 0.95),
                ],
                n=15,
                rot=g.random() * 6,
                lobes=5,
                depth=0.30,
            )
            w = np.repeat([0, 0.10, 0.55, 1.0, 1.15, 0.35], 15)[:, None]
            seam = np.tile(1 - 0.34 * (0.5 - 0.5 * np.cos(5 * np.arange(15) * 2 * np.pi / 15)), 6)[:, None]
            add(
                co=put(q),
                f=f,
                col=(umber * 0.8 * (1 - np.minimum(w, 1)) + (ochre * (1 - y) + gold * y) * w)
                * seam
                * (0.66 + 0.55 * v),
            )
        else:  # open
            y = min(1, (t - 0.71) / 0.27)
            h = 0.018 + 0.002 * g.normal()
            hc = h + (0.012 + 0.011 * y) * (1 + 0.15 * g.normal())
            q, f = lathe([(0.0036 * k, 0), (0.0044 * k, h * 0.6), (0.0054 * k, h)], 8, 0)
            add(put(q), f, np.repeat([umber * 0.8, tube * 0.55, tube * 0.95], 8, 0) * (0.8 + 0.4 * v))
            for j in range(5):  # its own five small petals
                a = j * 1.2566 + v * 6
                c_, s_ = math.cos(a), math.sin(a)
                o = 0.0095 * (1 + 0.15 * g.normal())
                leaf = (
                    [(c_ * 0.0050 - s_ * u * 0.0024, s_ * 0.0050 + c_ * u * 0.0024, h - 0.001) for u in (-1, 1)]
                    + [(c_ * 0.0082 - s_ * u * 0.0016, s_ * 0.0082 + c_ * u * 0.0016, h + 0.0030) for u in (-1, 1)]
                    + [(c_ * o, s_ * o, h + 0.0022)]
                )
                add(
                    co=put(np.array(leaf) * [k, k, 1]),
                    f=np.array([(0, 1, 3, 2)]),
                    col=np.repeat([tube * 0.8, tube * 0.8, gold, gold, gold * 1.05], 1, 0) * (0.85 + 0.3 * v),
                )
                f3.append(np.array([(2, 3, 4)]) + nv - 5)
            q, f = lathe([(0.0021, h * 0.7), (0.0025, h + (hc - h) * 0.5), (0.0021, hc)], 7, 0)
            add(put(q), f, np.repeat([wine, wine * 1.3, umber * 1.5], 7, 0))
            for j in range(int(15 + 9 * g.random())):  # pollen, in crumbs, most of it round the top
                d = g.normal(size=3)
                d /= np.linalg.norm(d)
                d[2] = abs(d[2]) * 0.9 - 0.25
                rad = 0.0030 + 0.0016 * g.random()
                c0 = np.array([0, 0, hc + 0.0006]) + d * [rad, rad, rad * 1.15]
                add(
                    co=put(c0 + ico * (0.00085 + 0.00075 * g.random())),
                    f=icf,
                    col=pol * (0.72 + 0.45 * g.random()) * [1, 0.80 + 0.25 * g.random(), 0.8],
                )
            if y > 0.55:  # old ones: two stigmas roll back, dusted
                for sd in (-1, 1):
                    a = v * 6
                    e = np.array([math.cos(a) * sd, math.sin(a) * sd, 0])
                    path = [
                        np.array([0, 0, hc + 0.001])
                        + e * 0.0062 * math.sin(b) * 1.0
                        + np.array([0, 0, 0.0062 * (1 - math.cos(b * 0.8)) * 0.9])
                        for b in np.linspace(0, 3.4, 8)
                    ]
                    n_ = np.array([-e[1], e[0], 0])
                    stem: list[F64] = []
                    for j, p_ in enumerate(path):
                        w = 0.00085 * (1 - 0.05 * j)
                        stem += [p_ + n_ * w, p_ + np.array([0, 0, 1]) * w, p_ - n_ * w, p_ - np.array([0, 0, 1]) * w]
                    j, b = np.meshgrid(np.arange(7), np.arange(4), indexing="ij")
                    add(
                        co=put(stem),
                        f=np.stack(
                            [j * 4 + b, j * 4 + (b + 1) % 4, (j + 1) * 4 + (b + 1) % 4, (j + 1) * 4 + b], -1
                        ).reshape(-1, 4),
                        col=_lin("#8A2A16") * (0.8 + 0.5 * v),
                    )
    return np_mesh(
        name=name,
        co=np.concatenate(ps),
        fs=[np.concatenate(f4), np.concatenate(f3)],
        attrs={"fc": np.concatenate(cs), "fe": np.concatenate(es)},
        uv=None,
        mats=mats,
    )

# ----------------------------------------------------------------- materials of the flowers
@final
@dataclass(slots=True, frozen=True)
class Haze:
    """what far things sink into: its colour, the distance it takes in metres and how suddenly it closes, where it
    begins, its brightness"""

    color: Sequence[float]
    depth: float | Callable[[G], X]
    power: float
    start: float = 0.0
    glow: float | Callable[[G], X] = 1.0

    def depth_in(self, g: G) -> Num:
        return self.depth(g) if callable(self.depth) else self.depth

    def glow_in(self, g: G) -> Num:
        return self.glow(g) if callable(self.glow) else self.glow

AMBER: Final[Haze] = Haze((0.27, 0.080, 0.012, 1), 400, 1.5)

def _fog(g: G, sh: X, haze: Haze | Fog | None) -> X:
    if haze is None:
        return sh
    if not isinstance(haze, Haze):
        return haze(g, sh)
    d = haze.depth_in(g)
    hs = haze.glow_in(g)
    f = 1.0 - g.exp(-((g.max(g.cam("View Distance") - haze.start, 0.0) / d) ** haze.power))
    return g.mixsh(f, sh, g.emission(haze.color, hs))

def flower_mats(
    name: str,
    haze: Haze | Fog | None = None,
    level: float = 1.0,
    live: Keys | None = None,
    matte: float | Keys | None = None,
    amb: float = 0.30,
    far_glow: float = 0.0,
    gain: Keys | None = None,
) -> list[bpy.types.Material]:
    """-> [petals macro, heart macro, far]. gain: keyframes that multiply the light looked up. live: 1 = real lamps
    light the flower, 0 = it shows the light looked up for it (li, ao); a number or [(frame,value),..]. matte:
    keyframes of the matte that keeps the paint filter off.
    Reads the instance attributes glow, hue (0 orange, 1 ivory and apricot, above: foam), age and wilt"""
    from blender.shots.ndsl import X, shader

    path = atlas()
    out: list[bpy.types.Material] = []

    def keyed(g: G, k: float | Keys) -> Num:
        if isinstance(k, (int, float)):
            return float(k)
        x = g.val(k[0][1], "live")
        for f, v in k:
            bl.put(x.s, v)
            _ = x.s.keyframe_insert("default_value", frame=f)
        return x

    def pigments(g: G, uv: X, interp: str, bleach: Num, full: Num) -> Tissue:
        def ins(n: str) -> X:
            return g.attr(n, kind="INSTANCER")

        hue = ins("hue")
        pid = g.attr("pid")
        foam = g.sat(hue - 1.0)
        iv = g.sat(hue * (1.0 + bleach * 0.40))
        bud = 1.0 - g.step(0.0, 0.6, ins("open"))
        pu = g.sat(g.attr("pu"))
        # the bundles of the closed bud: about eight to a petal, wide enough to be seen from the lens as shadows in
        # the glow; its tips are redder
        pv = g.attr("pv")
        rib = g.pow(0.5 + 0.5 * g.sin(pv * 25.0 + pid * 6.3 + g.sin(pu * 4.0 + pid * 17.0) * 0.9), 3.0) * g.step(
            a=1.0, b=0.8, x=g.abs(pv)
        )
        t_all = tissue_nodes(
            g=g,
            path=path,
            uv=uv,
            ck=g.mix(1.0, 0.30, iv)
            * (1.0 - foam * 0.9)
            * (0.80 + pid * 0.42)
            * g.mix(g.mix(0.30, 1.30, iv), full, g.step(0.0, 0.75, ins("open"))),
            aa=ins("wilt") * 0.35
            + ((pid - 0.5) * 0.10 + bud * (rib * 0.62 * (1.0 - pu * 0.45) + 0.50 * g.step(0.45, 1.0, pu) - 0.16))
            * (1.0 - iv),
            ak=g.mix(1.0, 0.26, iv),
            kr=0.95,
            kt=1.10,
            interp=interp,
        )
        w = g.mix((1.0, 1.04, 0.62), g.mix((0.96, 1.10, 2.5), (1.05, 1.55, 5.2), bleach), iv)
        t_all.ref = t_all.ref * w
        t_all.tr = t_all.tr * w
        return t_all

    for lod in (0, 2):
        m, g, done = shader(f"{name}_petal{lod}")
        uv = g.tc("UV")
        gn = keyed(g, gain) if gain else 1.0
        ks = keyed(g, 1.0 if live is None else live) if lod == 0 else 0.0
        ts = pigments(
            g=g,
            uv=uv,
            interp="Cubic" if lod == 0 else "Linear",
            bleach=g.sat((gn - 1.0) * 1.4) if gain else 0.0,
            full=g.mix(1.55, 0.66, ks) if lod == 0 else 1.55,
        )

        def ins(n: str, g: G = g) -> X:
            return g.attr(n, kind="INSTANCER")

        glow = ins("glow")
        u = g.attr("pu")
        v = g.attr("pv")
        li = g.attr("li")
        ao = g.attr("ao")
        back = g.geo("Backfacing")
        sd = 1.0 - back * 2.0
        on = li * sd
        lit = g.max(on, 0.0)
        thr = g.max(on * -1.0, 0.0)
        es = g.abs(v)
        # light looked up: the lamp in the heart, on this side or through the sheet, and the glow that wanders about
        # between the petals (redder with every bounce)
        far = g.sat(g.cam("View Distance") * far_glow)
        base = g.exp(u * -5.0)
        wave = g.mix(ts.tr, (1.0, 0.56, 0.17), base * 0.48) * (
            (0.07 + 2.1 * g.exp(u * -4.4)) * (0.40 + 0.60 * ao) * (1.25 - ts.th * 0.55)
        )
        near = ts.ref * lit * 1.0 + ts.tr * thr * 1.5 * (1.35 - ts.th * 0.75)
        room = ts.ref * ts.ref * (ao * amb * 0.6)
        self = (near + room + wave * 0.80) * glow * level * gn * (1.0 - far * 0.45)
        em = g.emission(self, 1.0)
        if lod:  # hearts of the far ones: dark in the middle, a ring of gold grains
            h = u < -0.5
            x = -u - 1.0
            ring = g.step(0.45, 0.72, x) * g.step(1.06, 0.92, x) * (0.84 + 0.16 * v)
            hc = g.mix(rgba("#EE8E2C"), rgba("#FFCB74"), ring)
            hc = g.mix(hc, rgba("#FFF2DC"), g.sat((gn - 1.0) * 1.4) * 0.45) if gain else hc
            em = g.mixsh(
                f=h,
                a=em,
                b=g.emission(
                    col=hc,
                    strength=(ring * 1.0 + 1.4 + far * 1.5) * (1.0 - 0.5 * g.step(0.84, 1.06, x)) * glow * level * gn,
                ),
            )
            sh = em
        else:
            n = bump(g, ts.h, 0.0035, 0.9)
            line = g.step(0.93, 0.985, es) * g.step(0.0, 0.08, u)
            ts.ref = ts.ref * g.mix((1.0, 1.0, 1.0), (0.60, 0.34, 0.26), line * 0.6)
            sh = tissue_bsdf(
                g=g,
                t=ts,
                nrm=n,
                through=0.50,
                thin=0.22,
                rough=0.50,
                spec=0.26,
                sheen=0.0,
                tint=(1.0, 0.62, 0.30),
                bright=(1.0, 1.25 + 0.60 * g.step(0.0, 0.35, ins("open")) * g.step(1.08, 0.75, ins("open"))),
            )
            sh = g.mixsh(ks, em, sh)
            sh = g.addsh(
                a=sh,
                b=g.emission(
                    col=wave * g.mix(0.52, 0.20, g.step(0.05, 0.6, ins("open")))
                    + g.mix(ts.ref, (1.0, 0.69, 0.23), 0.72)
                    * (g.exp(u * -7.0) * 0.62 * ao * g.step(0.15, 0.9, ins("open")))
                    + ts.tr * ts.ref * (amb * 0.08),
                    strength=ks * glow * level,
                ),
            )
            if matte is not None:
                aov(g, "char", keyed(g, matte))
        out.append(done(_fog(g, sh, haze)))
        material_cycles(m).emission_sampling = "NONE"
        if lod == 0:
            m, g, done = shader(f"{name}_heart")
            glow = g.attr("glow", kind="INSTANCER")
            _ = g.attr("hue", kind="INSTANCER")
            c = g.attr("fc", out="Color")
            e = g.attr("fe")
            ks = keyed(g, 1.0 if live is None else live)
            p = g.node("ShaderNodeBsdfPrincipled")
            g.put(p.inputs["Base Color"], c)
            g.put(p.inputs["Roughness"], 0.62)
            g.put(p.inputs["Specular IOR Level"], 0.30)
            q = g.call("ShaderNodeBsdfTranslucent", {"Color": c})
            body = g.mixsh(0.30, X(g, p.outputs[0]), q)
            up = g.sat(g.geo("Normal").z * 0.6 + 0.5)
            sh = g.mixsh(ks, g.emission(g.mix(c * 1.25, rgba("#F59A30"), 0.34), (1.0 + 1.5 * up) * glow * level), body)
            sh = g.addsh(sh, g.emission(g.mix(rgba("#FF6A14"), rgba("#FFC060"), 0.35), e * glow * level * 0.42))
            sh = g.addsh(sh, g.emission(c, ks * (0.12 + 0.30 * up) * glow * level))
            if matte is not None:
                aov(g, "char", keyed(g, matte))
            out.append(done(_fog(g, sh, haze)))
            material_cycles(m).emission_sampling = "NONE"
    return out

def loose_mat(
    name: str,
    haze: Haze | Fog | None = None,
    glow: bool = False,
    level: float = 1.0,
    sun: Point = (-0.35, 0.62, 0.55),
    char: bool = False,
) -> bpy.types.Material:
    """a petal on the wind where there are no lamps: one side in the light, the other lets it through"""
    from blender.shots.ndsl import shader

    import bpy

    if m := bl.find(bpy.data.materials, name):
        return m
    m, g, done = shader(name)
    ts = tissue_nodes(g, atlas(), g.tc("UV"), ck=1.05, kr=0.95, kt=1.05, interp="Linear")
    k = math.sqrt(sum(q * q for q in sun))
    n = g.dot(bump(g, ts.h, 0.04, 0.6), tuple(q / k for q in sun))
    on = g.max(n, 0.0)
    off = g.max(n * -1.0, 0.0)
    c = ts.ref * (0.16 + on * 1.05) + ts.tr * (off * 1.35 * (1.3 - ts.th * 0.6) + 0.12)
    e = level * g.attr("glow", kind="INSTANCER") if glow else level
    if char:
        aov(g, "char", 1.0)
    material_cycles(m).emission_sampling = "NONE"
    return done(_fog(g, g.emission(c, e), haze))

def petal_card(name: str, haze: Haze | Fog | None = AMBER, glow: bool = True, level: float = 1.25) -> bpy.types.Mesh:
    """takes the place of the flat card in seq.py: same length and width, but a grown petal, rolled and twisted
    (length 1 along y)"""
    nu, nv = 7, 13
    u = np.linspace(0, 1, nv)
    v = np.linspace(-1, 1, nu)
    us, vs = np.meshgrid(u, v, indexing="ij")
    w = 0.36 * np.sin(np.pi * (0.12 + 0.86 * us)) ** 0.75 * (1 - 0.12 * us)
    tw = 0.9 * (us - 0.4)
    x = vs * w
    z = (
        0.20 * np.sin(us * 2.6)
        + 0.30 * w * vs**2
        - 0.10 * w * np.exp(-(((vs + 0.3) / 0.2) ** 2))
        + 0.05 * np.sin(us * 9 + vs * 2) * np.abs(vs)
    )
    x, z = x * np.cos(tw) - z * np.sin(tw) * 0.35, z + x * np.sin(tw)
    co = np.stack([x, us - 0.5, z], -1)
    uv = np.stack([(0.5 + 0.485 * vs) / TILES, us], -1)
    return np_mesh(
        name=name,
        co=co,
        fs=quads(1, nv, nu),
        attrs={"pu": us.ravel(), "pv": vs.ravel()},
        uv=uv,
        mats=[loose_mat("loose_" + name, haze, glow, level)],
    )

# ----------------------------------------------------------------- pollen
def pollen_mat(name: str = "pollen_grain", level: float = 1.0) -> bpy.types.Material:
    """dry powder: matt gold, light goes through the small ones; a little of the glow they were thrown out of stays in
    them and dies away (attribute heat)"""
    from blender.shots.ndsl import shader

    m, g, done = shader(name)
    r = g.attr("rnd", kind="INSTANCER")
    heat = g.attr("heat", kind="INSTANCER")
    sh = g.attr("fe")
    c = g.mix(g.mix(rgba("#E07A18"), rgba("#FFC23C"), g.step(0.0, 0.6, r)), rgba("#FFE9B8"), g.step(0.80, 0.97, r))
    c = c * g.mix(0.42, 1.0, sh)
    fine = g.attr("fine", kind="INSTANCER")
    d = g.call("ShaderNodeBsdfDiffuse", {"Color": c})
    t = g.call("ShaderNodeBsdfTranslucent", {"Color": c})
    material_cycles(m).emission_sampling = "NONE"
    return done(
        g.addsh(
            a=g.mixsh(0.42, d, t),
            b=g.emission(
                col=g.mix(c, (1.0, 0.66, 0.22), g.sat(heat * 0.9 + fine * 0.35)),
                strength=(0.20 + heat * 2.1 + fine * (0.8 + heat * 5.0)) * level * (0.35 + 0.65 * sh),
            ),
        )
    )

def grains(mat: bpy.types.Material, petal_level: float = 1.25) -> list[bpy.types.Mesh]:
    """what a flower throws into the air: 0,1 crumbs of pollen, 2,3 single grains with their spines, 4,5 torn little
    petals, 6 a whole tube flower"""
    g = np.random.default_rng(12)
    ph = (1 + 5**0.5) / 2
    ico: F64 = np.array(
        [
            (-1, ph, 0),
            (1, ph, 0),
            (-1, -ph, 0),
            (1, -ph, 0),
            (0, -1, ph),
            (0, 1, ph),
            (0, -1, -ph),
            (0, 1, -ph),
            (ph, 0, -1),
            (ph, 0, 1),
            (-ph, 0, -1),
            (-ph, 0, 1),
        ],
        float,
    )
    corner: F64 = ico[0]
    ico /= np.linalg.norm(corner)
    fs = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ]
    )

    def sub(vs: F64, fs: Ints) -> tuple[F64, Ints]:
        es: dict[tuple[int, int], int] = {}
        ps: list[F64] = list(vs)
        o: list[tuple[int, int, int]] = []

        def mid(a: int, b: int) -> int:
            k = (min(a, b), max(a, b))
            if k not in es:
                p = ps[a] + ps[b]
                p /= np.linalg.norm(p)
                es[k] = len(ps)
                ps.append(p)
            return es[k]

        for a, b, c in fs:
            x, y, z = mid(a, b), mid(b, c), mid(c, a)
            o += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        return np.array(ps), np.array(o)

    out: list[bpy.types.Mesh] = []
    for k in range(2):  # crumbs
        vs: list[F64] = []
        gs: list[Ints] = []
        s_all: list[F64] = []
        n = 0
        for j in range(9 + 5 * k):
            d = g.normal(size=3)
            d /= np.linalg.norm(d)
            r = g.uniform(0.26, 0.46)
            c = d * g.uniform(0.25, 0.85)
            vs.append(c + ico * r * (1 + 0.10 * g.normal(size=(12, 1))))
            gs.append(fs + n)
            s_all.append(np.clip(0.55 + 0.45 * np.linalg.norm(vs[-1], axis=1) / 1.1, 0, 1))
            n += 12
        out.append(
            np_mesh(
                name=f"crumb{k}",
                co=np.concatenate(vs),
                fs=np.concatenate(gs),
                attrs={"fe": np.concatenate(s_all)},
                mats=[mat],
            )
        )
    for k in range(2):  # spined grains
        v1, g1 = sub(ico, fs)
        v2, g2 = sub(v1, g1)
        c = v2.copy()
        s = np.zeros(len(c))
        s[: len(v1)] = 1.0
        r = np.where(s > 0, 1.18 + 0.08 * g.normal(size=len(c)), 0.80)
        out.append(
            np_mesh(
                name=f"grain{k}",
                co=c * r[:, None] * np.array([1, 1, 0.92 + 0.12 * k]),
                fs=g2,
                attrs={"fe": np.where(s > 0, 1.0, 0.45)},
                mats=[mat],
            )
        )
    for k in range(2):
        out.append(petal_card(f"scrap{k}", haze=None, glow=False, level=petal_level))
    a = np.arange(10) * 2 * np.pi / 10
    ps = [
        (r * math.cos(t), r * math.sin(t), z) for r, z in ((0.16, -0.9), (0.22, 0.1), (0.30, 0.55)) for t in a.tolist()
    ]
    ps += [
        (
            (1.0 if i % 2 == 0 else 0.34) * math.cos(t),
            (1.0 if i % 2 == 0 else 0.34) * math.sin(t),
            0.80 if i % 2 == 0 else 0.62,
        )
        for i, t in enumerate(a.tolist())
    ]
    j, i = np.meshgrid(np.arange(3), np.arange(10), indexing="ij")
    qs = np.stack([j * 10 + i, j * 10 + (i + 1) % 10, (j + 1) * 10 + (i + 1) % 10, (j + 1) * 10 + i], -1).reshape(-1, 4)
    out.append(np_mesh("tube", np.array(ps), qs, {"fe": np.repeat([0.3, 0.6, 0.9, 1.0], 10)}, mats=[mat]))
    return out

def rgba(h: str) -> tuple[float, float, float, float]:
    r, g, b = _lin(h).tolist()
    return r, g, b, 1.0

# ================================================================= a quick look without Blender
def look(m: F32, size_mm: tuple[float, float] = (11.8, 28.5)) -> tuple[U8, U8]:
    """-> (lit from the front, lit from behind) as sRGB pictures: flat sheet, normals from the height map"""
    c, a, th, h = np.moveaxis(m, -1, 0)
    hs, w = h.shape
    sx = size_mm[0] / w
    sy = size_mm[1] / hs
    gy, gx = np.gradient(h * 0.16)
    n = np.stack([-gx / sx, gy / sy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    sun = np.array((-0.45, 0.35, 0.82))
    ls = sun / np.linalg.norm(sun)
    d = np.clip((n * ls).sum(-1), 0, 1)
    hv = ls + np.array([0, 0, 1.0])
    hv /= np.linalg.norm(hv)
    s = np.clip((n * hv).sum(-1), 0, 1)
    ref = colour(c, a) * d[..., None] * 1.15 + (0.020 * s**24 + 0.018 * (1 - n[..., 2]) ** 1.5)[..., None] * np.array(
        [1.0, 0.86, 0.66]
    )
    tr = colour(c, a, 1.15 * (0.35 + 1.1 * th)[..., None][..., 0]) * (1.55 - 0.85 * th)[..., None]

    def f(x: Floats) -> U8:
        return (
            np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055), 0, 1) * 255
        ).astype("u1")

    return f(ref), f(tr)

def main() -> None:
    from PIL import Image

    n = next((a for a in sys.argv[1:] if a in KINDS), "hero")
    t = time.time()
    m = tissue_maps(KINDS[n])
    layers = np.moveaxis(m, -1, 0)
    reach = [(round(float(q.min()), 2), round(float(q.mean()), 2), round(float(q.max()), 2)) for q in layers]
    say(n, m.shape, f"{time.time() - t:.1f}s", reach)
    a, b = look(m)
    g = (np.clip(m[..., 3], 0, 1) * 255).astype("u1")
    Image.fromarray(np.concatenate([a, b, np.repeat(g[..., None], 3, 2)], 1)).save(
        f"{R}/cache/look/flora_tissue_{n}.png"
    )

if __name__ == "__main__":
    main()
