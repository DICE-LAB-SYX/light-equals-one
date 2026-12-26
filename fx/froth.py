from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import final

from common.gpu import wp
from common.kinds import F32, F64, Row, f32
from fx import plan11
from fx.core import DEV, Cam, Drops, Light, Rgb, hg, mat44, tri, vec3, vec4
from fx.crown import Flown, billow, fbm, tri4
from fx.wave import Breaker

import numpy as np

type Pair = tuple[F64, F64]
# how much of the light arrives at places x, y, z
type Lit = Callable[[F64, F64, F64], F64]

@wp.struct
class Vol:
    lo: wp.vec3f = wp.vec3f()
    c: float = 0.0
    nx: int = 0
    ny: int = 0
    nz: int = 0
    u: float = 0.0
    w: float = 0.0
    view: wp.mat44f = wp.mat44f()
    focal: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    width: int = 0
    height: int = 0
    seed: int = 0
    sun: wp.vec3f = wp.vec3f()
    sun_col: wp.vec3f = wp.vec3f()
    sky: wp.vec3f = wp.vec3f()
    low: wp.vec3f = wp.vec3f()
    kh: float = 0.0
    ks: float = 0.0
    teeth: float = 0.0
    edge: float = 0.0
    wind: wp.vec3f = wp.vec3f()

@wp.kernel(module="unique", enable_backward=False)
def _balls(
    cs: wp.array[wp.vec4f],
    ds: wp.array[wp.vec4f],
    b: Vol,
    hard: wp.array3d[float],
    soft: wp.array3d[float],
    off: wp.array3d[wp.vec4f],
):
    i = wp.tid()
    c = cs[i]
    r = c[3]
    d = ds[i]
    dn = d[3]
    if dn == 0.0:
        return
    q = (vec3(c[0], c[1], c[2]) - b.lo) * (1.0 / b.c)
    e = r / b.c + 1.0
    o = vec3(d[0], d[1], d[2])
    if (
        q[0] < -e
        or q[0] > float(b.nx) + e
        or q[1] < -e
        or q[1] > float(b.ny) + e
        or q[2] < -e
        or q[2] > float(b.nz) + e
    ):
        return
    for x in range(wp.max(int(q[0] - e), 0), wp.min(int(q[0] + e) + 1, b.nx)):
        for y in range(wp.max(int(q[1] - e), 0), wp.min(int(q[1] + e) + 1, b.ny)):
            xs = float(x) + 0.5 - q[0]
            ys = float(y) + 0.5 - q[1]
            h = (xs * xs + ys * ys) * b.c * b.c
            if h > r * r:
                continue
            for z in range(wp.max(int(q[2] - e), 0), wp.min(int(q[2] + e) + 1, b.nz)):
                zz = (float(z) + 0.5 - q[2]) * b.c
                far = wp.sqrt(h + zz * zz) / r
                if far >= 1.0:
                    continue
                if dn > 0.0:
                    v = wp.smoothstep(1.0, 0.42, far)
                    _ = wp.atomic_max(hard, x, y, z, v * wp.min(dn, 1.0))
                    w = v * v * dn
                    _v = wp.atomic_add(off, x, y, z, vec4(o[0] * w, o[1] * w, o[2] * w, w))
                else:
                    v = 1.0 - far * far
                    v = v * v
                    _ = wp.atomic_add(soft, x, y, z, -dn * v)
                    w = v * 0.06 * (-dn)
                    _v = wp.atomic_add(off, x, y, z, vec4(o[0] * w, o[1] * w, o[2] * w, w))

@wp.kernel(module="unique", enable_backward=False)
def _join(
    hard: wp.array3d[float],
    soft: wp.array3d[float],
    off: wp.array3d[wp.vec4f],
    ext: wp.array3d[float],
    k: float,
    ks: float,
):
    x, y, z = wp.tid()
    o = off[x, y, z]
    w = wp.max(o[3], 1e-6)
    off[x, y, z] = vec4(o[0] / w, o[1] / w, o[2] / w, hard[x, y, z])
    ext[x, y, z] = wp.max(hard[x, y, z] - 0.38, 0.0) * 1.6 * k + soft[x, y, z] * ks

@wp.kernel(module="unique", enable_backward=False)
def _toward(ext: wp.array3d[float], c: float, ls: wp.vec3f, n: int, h0: float, grow: float, out: wp.array3d[float]):
    """how much white lies between a place and the light"""
    x, y, z = wp.tid()
    q = vec3(float(x) + 0.5, float(y) + 0.5, float(z) + 0.5)
    s = wp.float32(0.0)
    h = float(h0)
    for _k in range(n):
        q = q + ls * h
        if (
            q[0] < 0.0
            or q[1] < 0.0
            or q[2] < 0.0
            or q[0] > float(ext.shape[0])
            or q[1] > float(ext.shape[1])
            or q[2] > float(ext.shape[2])
        ):
            break
        s += tri(ext, q) * h * c
        h *= grow
    out[x, y, z] = s

@wp.func
def heap(off: wp.array3d[wp.vec4f], p: wp.vec3f, b: Vol, oct: int):
    """density of broken water at p: the balls, eaten away by a noise that travels with them"""
    a = tri4(off, (p - b.lo) * (1.0 / b.c))
    r = a[3]
    if r < 0.02:
        return 0.0
    # what has flown far up or down is drawn out along its way
    m = vec3(p[0] - a[0], p[1] - a[1], (p[2] - a[2]) / (1.15 + wp.min(wp.abs(a[2]) / (70.0 * b.u), 2.0))) * (1.0 / b.u)
    e = (
        1.0
        - 0.66 * billow(201, m * (1.0 / 38.0) + vec3(0.0, 0.0, b.w * 0.5), oct)
        - 0.34 * wp.clamp(0.5 + 1.25 * fbm(209, vec3(m[0] / 24.0, m[1] / 24.0, m[2] / 40.0 - b.w * 0.6), oct), 0.0, 1.0)
    )
    return wp.smoothstep(0.0, b.edge, r * 1.06 - 0.05 - b.teeth * e)

@wp.kernel(module="unique", enable_backward=False)
def _see(
    b: Vol,
    off: wp.array3d[wp.vec4f],
    soft: wp.array3d[float],
    tss: wp.array3d[float],
    tus: wp.array3d[float],
    zs: wp.array2d[float],
    out: wp.array2d[wp.vec4f],
    zws: wp.array2d[float],
    step_: float,
):
    y, x = wp.tid()
    rs = wp.rand_init(b.seed, y * b.width + x)
    eye = vec3(b.view[0, 3], b.view[1, 3], b.view[2, 3])
    a = (float(x) + 0.5 - b.cx) / b.focal
    c_ = (b.cy - float(y) - 0.5) / b.focal
    dw = b.view * vec4(a, c_, -1.0, 0.0)
    lg = wp.sqrt(1.0 + a * a + c_ * c_)
    d = vec3(dw[0], dw[1], dw[2]) * (1.0 / lg)
    ls = b.sun
    t0 = wp.float32(0.0)
    t1 = wp.min(zs[y, x], 1e6) * lg  # way into and out of the box, never beyond what stands in the picture
    for k in range(3):
        lo = b.lo[k]
        hi = lo + b.c * float(wp.where(k == 0, b.nx, wp.where(k == 1, b.ny, b.nz)))
        if wp.abs(d[k]) < 1e-6:
            if eye[k] < lo or eye[k] > hi:
                return
        else:
            u = (lo - eye[k]) / d[k]
            v = (hi - eye[k]) / d[k]
            t0 = wp.max(t0, wp.min(u, v))
            t1 = wp.min(t1, wp.max(u, v))
    if t1 <= t0:
        return
    t = t0 + wp.randf(rs) * step_
    tr = wp.float32(1.0)
    col = vec3(0.0, 0.0, 0.0)
    zw = wp.float32(0.0)
    ww = wp.float32(0.0)
    cs = wp.dot(d, ls)
    ph0 = 0.62 * hg(cs, 0.55) + 0.38
    ph1 = 0.62 * hg(cs, 0.25) + 0.38
    for k in range(640):
        if t >= t1 or tr < 0.012:
            break
        p = eye + d * t
        q = (p - b.lo) * (1.0 / b.c)
        sf = tri(soft, q)
        h = heap(off, p, b, 5)
        st_ = step_
        if sf > 0.0006:  # mist: torn into rags that travel with it, drawn out along the wind
            oo = tri4(off, q)
            m = vec3(p[0] - oo[0], p[1] - oo[1], p[2] - oo[2]) * (1.0 / b.u)
            al = wp.dot(m, b.wind)
            mw = m - b.wind * (al * 0.62)
            mw = vec3(
                0.80 * mw[1] + 0.60 * mw[2],
                -0.80 * mw[0] + 0.36 * mw[1] - 0.48 * mw[2],
                -0.60 * mw[0] - 0.48 * mw[1] + 0.64 * mw[2],
            )
            # turned: the cells of the noise lie square to the picture and would show as boxes
            v2 = fbm(207, mw * (1.0 / 64.0) + vec3(0.0, 0.0, b.w * 0.3), 5)
            sf = sf * wp.pow(wp.clamp(0.44 + 2.0 * v2, 0.0, 1.7), 1.7)
        ex = h * b.kh + sf * b.ks
        if ex > 1e-6:
            ts = tri(tss, q)
            tu = tri(tus, q)
            if h > 0.01:
                s1 = 6.0 * b.u
                s2 = 17.0 * b.u
                ts = (
                    ts * 0.85
                    + (heap(off, p + ls * s1, b, 4) * 9.0 + heap(off, p + ls * s2, b, 3) * 18.0) * b.u * b.kh * 1.25
                )
                up = vec3(0.0, 0.0, 1.0)
                tu = (
                    tu * 0.8
                    + (heap(off, p + up * s1, b, 4) * 9.0 + heap(off, p + up * s2, b, 3) * 18.0) * b.u * b.kh * 0.9
                )
            s0 = wp.exp(-ts) * ph0 * 1.08 + 0.33 * wp.exp(-ts * 0.35) * ph1 + 0.10 * wp.exp(-ts * 0.12)
            c = b.sun_col * s0 + b.sky * (0.16 + 0.84 * wp.exp(-tu * 0.55)) + b.low
            ab = 1.0 - wp.exp(-ex * st_)
            w = tr * ab
            col = col + c * w
            zw += t * w
            ww += w
            tr *= 1.0 - ab
        elif h <= 0.0:
            st_ = step_ * 1.3
        t += st_
    if ww > 1e-5:
        out[y, x] = vec4(col[0], col[1], col[2], ww)
        zws[y, x] = zw / ww / lg

@final
class Froth:
    def __init__(
        self, lo: tuple[float, float, float], hi: tuple[float, float, float], cell: float, unit: float
    ) -> None:
        self.lo: F64 = np.array(lo, float)
        self.c: float = float(cell)
        self.u: float = float(unit)
        n = np.ceil((np.array(hi, float) - self.lo) / cell)
        self.n: tuple[int, int, int] = (int(n[0]), int(n[1]), int(n[2]))

        def z() -> wp.array3d[float]:
            return wp.zeros(self.n, dtype=float, device=DEV)

        self.hard: wp.array3d[float] = z()
        self.soft: wp.array3d[float] = z()
        self.off: wp.array3d[wp.vec4f] = wp.zeros(self.n, dtype=vec4, device=DEV)
        self.ext: wp.array3d[float] = z()
        self.ts: wp.array3d[float] = z()
        self.tu: wp.array3d[float] = z()
        b = Vol()
        self.b: Vol = b
        b.lo = vec3(*map(float, self.lo))
        b.c = self.c
        b.nx = self.n[0]
        b.ny = self.n[1]
        b.nz = self.n[2]
        b.u = self.u
        b.kh = 0.055 / self.u
        b.ks = 0.0016 / self.u
        b.teeth = 0.74
        b.edge = 0.22
        b.wind = vec3(1.0, 0.0, 0.0)

    def places(self) -> list[F64]:
        return [self.lo[k] + (np.arange(self.n[k]) + 0.5) * self.c for k in range(3)]

    def fill(self, cs: F64, ds: F64) -> None:
        for a in (self.hard, self.soft, self.off):
            a.zero_()

        def dv(a: F64) -> wp.array[wp.vec4f]:
            return wp.array(np.ascontiguousarray(a.astype("f4")), dtype=vec4, device=DEV)

        _ = wp.launch(_balls, dim=len(cs), inputs=[dv(cs), dv(ds), self.b, self.hard, self.soft, self.off], device=DEV)
        _ = wp.launch(
            _join,
            dim=self.n,
            inputs=[self.hard, self.soft, self.off, self.ext, self.b.kh * 0.75, self.b.ks * 0.8],
            device=DEV,
        )

    def shade(self, sun: Row, lit: Lit | None = None) -> None:
        d = np.array(sun, float)
        d /= np.linalg.norm(d)
        self.b.sun = vec3(*map(float, d))
        _ = wp.launch(_toward, dim=self.n, inputs=[self.ext, self.c, self.b.sun, 22, 1.2, 1.13, self.ts], device=DEV)
        _ = wp.launch(
            _toward, dim=self.n, inputs=[self.ext, self.c, vec3(0.0, 0.0, 1.0), 12, 1.2, 1.25, self.tu], device=DEV
        )
        if lit is not None:
            x, y, z = self.places()
            self.ts.assign(
                (
                    self.ts.numpy()
                    - np.log(np.clip(lit(x[:, None, None], y[None, :, None], z[None, None, :]), 0.004, 1.0))
                ).astype("f4")
            )

    def see(
        self,
        cam: Cam,
        f: int,
        zs: F32,
        sun_col: Rgb,
        sky: Rgb,
        low: Rgb = (0.01, 0.03, 0.04),
        w: float = 0.0,
        seed: int = 5,
        step: float = 0.8,
        kh: float = 1.0,
        ks: float = 1.0,
        teeth: float = 0.74,
        edge: float = 0.22,
        wind: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> tuple[F32, F32]:
        r = cam.raw(f)
        b = self.b
        b.view = mat44(*r[:16].astype("f4").ravel().tolist())
        b.focal = float(cam.fpx(f))
        cx, cy = cam.centre(f)
        b.cx = float(cx)
        b.cy = float(cy)
        b.width = cam.width
        b.height = cam.height
        b.seed = int(seed)
        b.sun_col = vec3(*sun_col)
        b.sky = vec3(*sky)
        b.low = vec3(*low)
        b.w = float(w)
        k0, k1 = b.kh, b.ks
        b.kh = k0 * kh
        b.ks = k1 * ks
        b.teeth = float(teeth)
        b.edge = float(edge)
        q = np.array(wind, float)
        b.wind = vec3(*map(float, q / np.linalg.norm(q)))
        o: wp.array2d[wp.vec4f] = wp.zeros((cam.height, cam.width), dtype=vec4, device=DEV)
        zw: wp.array2d[float] = wp.array2d(np.full((cam.height, cam.width), 1e9, "f4"), dtype=float, device=DEV)
        zz: wp.array2d[float] = wp.array2d(np.nan_to_num(zs, nan=1e9, posinf=1e9).astype("f4"), dtype=float, device=DEV)
        _ = wp.launch(
            _see,
            dim=(cam.height, cam.width),
            inputs=[b, self.off, self.soft, self.ts, self.tu, zz, o, zw, self.c * step],
            device=DEV,
        )
        b.kh = k0
        b.ks = k1
        return o.numpy(), zw.numpy()

def darken(light: Light, lit: Lit) -> None:
    """the drops fly in the same shade as the volume"""
    x, y, z = (light.lo[k] + (np.arange(light.n[k]) + 0.5) * light.cell for k in range(3))
    dim = np.log(np.clip(lit(x[:, None, None], y[None, :, None], z[None, None, :]), 0.004, 1.0))
    light.ts.assign((light.ts.numpy() - dim).astype("f4"))

def lens(a: F32, r: float) -> F32:
    """the open lens: a far layer spread over a disc of r pixels"""
    if r < 0.6:
        return a
    import cv2

    n = math.ceil(r) + 1
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    k = np.clip(r + 0.5 - np.hypot(x, y), 0, 1)
    return f32(cv2.filter2D(a, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE))

def before(z8: wp.array3d[float], z: float) -> F32:
    """share of every pixel in which nothing stands nearer than z (Canvas.coarse: eight depths per pixel, smeared by
    lens and shutter)"""
    return (z8.numpy() > z).mean(-1)[..., None].astype("f4")

def sub(rng: np.random.Generator, n: int, m: int) -> Pair:
    """the m small balls of every heap: where in it, how large"""
    u = rng.normal(size=(n, m, 3))
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    u *= 0.66 * rng.random((n, m, 1)) ** 0.33
    u[:, 0] = 0
    return u, rng.uniform(0.34, 0.56, (n, m))

def heaps(xs: F64, ws: F64, rs: F64, den: F64, sb: Pair, roll: F64, halo: float = 0.11) -> Pair:
    """xs (n,3) centres, ws (n,3) way since birth, rs (n,) radii, den (n,) 0..1.2 -> balls for fill(). Every heap is a
    handful of balls that turn over towards -Y by `roll` radians, with a breath of mist round it; the heart has .72 of
    its radius"""
    on = den > 0.004
    x, way, rad, dn, a = xs[on], ws[on], rs[on], den[on], roll[on]
    o, sr = sb[0][on], sb[1][on]
    cs, sn = np.cos(a)[:, None], np.sin(a)[:, None]
    y, z = o[..., 1] * cs - o[..., 2] * sn, o[..., 2] * cs + o[..., 1] * sn
    ys: F64 = x[:, None] + np.stack([o[..., 0], y, z], -1) * rad[:, None, None]
    rr = rad[:, None] * sr
    rr[:, 0] = rad * 0.72
    m = o.shape[1]
    return np.concatenate([np.c_[ys.reshape(-1, 3), rr.ravel()], np.c_[x, rad * 1.75]]), np.concatenate(
        [np.c_[np.repeat(way, m, 0), np.repeat(dn, m)], np.c_[way, -dn * halo]]
    )

def mist(xs: F64, ws: F64, rs: F64, den: F64) -> Pair:
    on = den > 0.002
    return np.c_[xs[on], rs[on]], np.c_[ws[on], -den[on]]

def drag(t: F64, k: float) -> F64:
    return (1 - np.exp(-k * t)) / k

def clusters(rng: np.random.Generator, n: int, lo: float, hi: float, scale: float, sharp: float = 2.0) -> F64:
    """positions along the crest that gather in plumes"""
    g = np.linspace(lo, hi, 4096)
    a = np.zeros(4096)
    for q, w in ((1.0, 1.0), (2.3, 0.7), (5.1, 0.5), (11.7, 0.35)):
        a += np.sin(g / scale * 2 * np.pi * q + rng.uniform(0, 6.28)) * w
    d = np.exp(sharp * (a - a.max()) / a.std() * 0.55) + 0.03
    c: F64 = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]
    return np.interp(rng.random(n), c / c[-1], g)

@final
@dataclass(slots=True, frozen=True)
class Wall:
    """the wave as the scores tell it (plan11, plan27): stage, height factor and crest line over (X, frame), height (m),
    direction of the sun"""

    sig: Callable[[F64, float], F64]
    hs: Callable[[F64, float], F64]
    yc: Callable[[F64, float], F64]
    height: float
    sun: tuple[float, float, float]

@final
@dataclass(slots=True, frozen=True)
class Swarm:
    """heaps of one kind: place on the crest (X), moment of birth, life (s), random numbers, their balls (none: mist);
    of a plume also its middle and height"""

    x: F64
    tb: F64
    life: F64
    r: F64
    g: F64
    sb: Pair | None
    xp: F64
    hp: F64

@final
class Breaking:
    """The white water of a standing wall as a volume (S27 K, S11 A). roll: what the foot turns over and pushes
    towards us; plumes: what bursts up out of it, lower behind her head; lip and top: what breaks off the crest; veil:
    what the wind takes from there; haze: mist round the foot.
    Every heap is a closed formula of its age, told from the wave: the wall carries its white along. The wave has
    taken the sun from everything below its crest: there the white is blue-grey, only above it blazes"""

    def __init__(
        self,
        a: int,
        b: int,
        w: Wall,
        xs: tuple[float, float] = (-76.0, 106.0),
        lo: tuple[float, float, float] = (-80.0, 24.0, -2.0),
        hi: tuple[float, float, float] = (110.0, 160.0, 76.0),
        cell: float = 0.42,
        her: float = 9.0,
        many: float = 1.0,
        blur: float = 2.75,
        bite: tuple[float, float] = (0.80, 0.15),
        jet: tuple[float, float, float] = (0.95, 1.25, 1.2),
        step: float = 0.8,
        sun_col: Rgb = (0.40, 0.345, 0.265),
        sky: Rgb = (0.255, 0.350, 0.455),
        low: Rgb = (0.012, 0.040, 0.050),
    ) -> None:
        """a,b: frames ; xs: the stretch of the wall ; her: where she stands before it (along X), no plume rises there ;
        many: share of the heaps ; blur: lens blur in pixels at 1920 ; bite: how deep the noise eats into the heaps,
        how sharp their skin is ; jet: radius of the water that bursts up (least, more, growth) ; step: of the march,
        in cells"""
        self.w: Wall = w
        self.her: float = her
        self.blur: float = blur
        self.sun_col: Rgb = sun_col
        self.sky: Rgb = sky
        self.low: Rgb = low
        self.bite: tuple[float, float] = bite
        self.jet: tuple[float, float, float] = jet
        self.step: float = step
        self.now: int = a  # the picture that at() was called for last
        self.froth: Froth = Froth(lo, hi, cell, 0.036)
        self.k: dict[str, Swarm] = {}
        d = np.array(w.sun, float)
        self.sun: F64 = d / np.linalg.norm(d)
        r = np.random.default_rng(61)

        def some(q: int) -> int:
            return int(q * many)

        def k(name: str, m: int, life: float, x: F64, tb: F64, xp: F64 | None = None, hp: F64 | None = None) -> None:
            n = len(x)
            self.k[name] = Swarm(
                x=x,
                tb=tb,
                life=life * r.uniform(0.7, 1.2, n),
                r=r.random((n, 8)),
                g=r.normal(size=(n, 3)),
                sb=sub(r, n, m) if m else None,
                xp=x if xp is None else xp,
                hp=x if hp is None else hp,
            )

        n = some(11500)
        k("roll", 8, 1.3, clusters(r, n, *xs, 37.0, 0.45), r.uniform(a - 38, b, n))
        np_ = some(22)
        xp = np.linspace(*xs, np_) + r.normal(0, 2.2, np_)
        hp = (0.50 + 0.85 * r.random(np_) ** 1.3) * (1 - 0.55 * np.exp(-(((xp - her) / 13.0) ** 2)))
        tp = r.uniform(a - 34, b - 9, np_)
        n = np_ * 100
        j = np.repeat(np.arange(np_), 100)
        k("plumes", 7, 1.55, xp[j] + r.normal(0, 1.15, n), tp[j] + np.abs(r.normal(0, 3.6, n)), xp[j], hp[j])
        n = np_ * 120
        j = np.repeat(np.arange(np_), 120)
        k("spume", 0, 1.7, xp[j] + r.normal(0, 1.5, n), tp[j] + np.abs(r.normal(0, 4.2, n)), xp[j], hp[j])
        n = some(5200)
        k("lip", 7, 0.95, clusters(r, n, *xs, 23.0, 1.7), r.uniform(a - 24, b, n))
        n = some(4400)
        k("top", 7, 1.05, clusters(r, n, *xs, 27.0, 1.5), r.uniform(a - 26, b, n))
        n = some(1700)
        k("veil", 0, 1.7, clusters(r, n, *xs, 19.0, 2.4), r.uniform(a - 42, b, n))
        n = some(1900)
        k("haze", 0, 2.3, clusters(r, n, *xs, 44.0, 1.1), r.uniform(a - 54, b, n))

    def way(self, nm: str, q: Swarm, t: F64, v: F64, sg: F64, on: Callable[[F64, F64], F64]) -> Flown:
        """where the heaps of one kind are. t: age (s), v: the same as a share of the life, sg: stage of the wave there,
        on(x, u): point of the wave"""
        x, r, n = q.x, q.r, q.g
        born = np.clip(t / 0.10, 0, 1)
        flat = np.array([1, 1, 0])
        if nm == "roll":
            x0 = on(x, 16.42 + 0 * x) * flat
            gust = plan11.ss(-0.2, 0.9, np.sin(x / 9.7 + 1.0) * 0.6 + np.sin(x / 4.3) * 0.4 + np.sin(x / 23.0) * 0.5)
            rel = np.stack(
                [
                    1.2 * n[:, 0] * t,
                    11.0 * r[:, 1] - 2.0 - (5.0 + 9.0 * r[:, 2]) * t,
                    (1.4 + 7.6 * r[:, 3] ** 2.4 * (0.35 + 1.3 * gust)) * t - 4.9 * t * t,
                ],
                1,
            )
            rad = (0.62 + 1.65 * r[:, 4] ** 2.2) * (0.8 + 0.7 * v)
            xs = x0 + rel
            xs[:, 2] = np.maximum(xs[:, 2], 0) + rad * 0.34
            return Flown(xs, rad, 1.16 * (1 - v**2.6) * born, t * (3.0 + 3.0 * r[:, 5]))
        if nm == "plumes":
            dx = x - q.xp
            x0 = on(x, 16.38 + 0 * x) * flat
            vz = (8.5 + 12.5 * r[:, 1] ** 0.8) * q.hp * np.exp(-0.10 * dx * dx)
            rel = np.stack(
                [(1.5 * dx + 1.0 * n[:, 0]) * t, 3.0 * r[:, 3] - (1.0 + 5.0 * r[:, 2]) * t, vz * t - 4.6 * t * t], 1
            )
            rad = (self.jet[0] + self.jet[1] * r[:, 4] ** 1.6) * (1 + self.jet[2] * v)
            xs = x0 + rel
            xs[:, 2] = np.maximum(xs[:, 2], -0.5) + rad * 0.3
            return Flown(xs, rad, (0.84 - 1.15 * v).clip(0, 2) * born, t * 2.0 * n[:, 2])
        if nm == "spume":
            dx = x - q.xp
            x0 = on(x, 16.38 + 0 * x) * flat
            vz = (10.0 + 15.0 * r[:, 1] ** 0.8) * q.hp * np.exp(-0.07 * dx * dx)
            rel = np.stack(
                [
                    (1.7 * dx + 1.6 * n[:, 0]) * t + 1.6 * t * t,
                    3.0 * r[:, 3] - (1.0 + 5.0 * r[:, 2]) * t,
                    vz * drag(t, 0.55) - 3.2 * t * t,
                ],
                1,
            )
            rad = (0.75 + 1.7 * r[:, 4]) * (1 + 1.6 * v)
            xs = x0 + rel
            xs[:, 2] = np.maximum(xs[:, 2], -1.0) + rad * 0.3
            return Flown(xs, rad, (1.0 + 3.6 * r[:, 6] ** 2) * (1 - v) ** 1.35 * born, 0 * t)
        if nm == "lip":
            x0 = on(x, 8.75 + 0.12 * n[:, 2])
            rel = np.stack(
                [0.9 * n[:, 0] * t, -(1.0 + 5.0 * r[:, 1]) * t + 0.5 * n[:, 1], -4.4 * t * t - 0.4 * r[:, 3]], 1
            )
            rad = (0.27 + 0.80 * r[:, 4] ** 2) * (1 + 1.2 * v)
            den = (1.18 - 1.12 * v) * born * plan11.ss(0.54, 0.68, sg)
            return Flown(x0 + rel, rad, den, t * (4.0 + 4.0 * r[:, 5]))
        if nm == "top":
            x0 = on(x, 5.4 + 3.0 * r[:, 1])
            rel = np.stack(
                [0.8 * n[:, 0] * t, (3.0 * r[:, 2] - 1.0) * t, 0.2 + (1.0 + 3.6 * r[:, 3]) * t - 3.0 * t * t], 1
            )
            rad = (0.28 + 0.72 * r[:, 4] ** 2) * (1 + 0.9 * v)
            den = (1.12 - 1.04 * v) * born * plan11.ss(0.46, 0.62, sg)
            return Flown(x0 + rel, rad, den, t * 3.0 * n[:, 2])
        if nm == "veil":
            x0 = on(x, 5.2 + 1.6 * r[:, 1])
            e = drag(t, 1.3)[:, None]
            rel = np.stack([2.0 + 5.0 * r[:, 2] + n[:, 0], 4.0 + 7.0 * r[:, 3] + n[:, 1], 3.0 + 9.0 * r[:, 5]], 1) * e
            rad = (1.1 + 2.7 * r[:, 4]) * (1 + 1.9 * v)
            den = (0.20 + 0.75 * r[:, 6] ** 2) * (1 - v) ** 1.3 * born * plan11.ss(0.40, 0.60, sg)
            return Flown(x0 + rel, rad, den, 0 * t)
        x0 = on(x, 16.1 + 0 * x) * flat
        rel = np.stack(
            [
                1.5 * n[:, 0] * t,
                7.0 - 20.0 * r[:, 1] - 3.0 * t,
                0.4 + 9.0 * r[:, 3] ** 1.8 + (0.5 + 2.5 * r[:, 5]) * t,
            ],
            1,
        )
        rad = (2.1 + 4.3 * r[:, 4]) * (0.8 + 1.2 * v)
        den = (
            (0.12 + 0.55 * r[:, 6] ** 2)
            * (1 - v) ** 1.2
            * np.clip(t / 0.3, 0, 1)
            * (1 - 0.5 * np.exp(-(((x - self.her) / 12.0) ** 2)))
        )
        return Flown(x0 + rel, rad, den, 0 * t)

    def at(self, breaker: Breaker, ps: F32, g: int) -> None:
        """ps: points of the wave (nx,nu,3) at picture g -> fills the volume"""

        def on(x: F64, u: F64) -> F64:
            i = np.clip((x - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1), 0, breaker.nx - 1.001)
            j = np.interp(u, breaker.arc, np.arange(breaker.nu)).clip(0, breaker.nu - 1.001)
            a, b = i.astype(int), j.astype(int)
            f, h = (i - a)[:, None], (j - b)[:, None]
            return (ps[a, b] * (1 - f) + ps[a + 1, b] * f) * (1 - h) + (
                ps[a, b + 1] * (1 - f) + ps[a + 1, b + 1] * f
            ) * h

        self.now = g
        cs: list[F64] = []
        ds: list[F64] = []
        for nm, q in self.k.items():
            t = (g - q.tb) / 24.0
            v = t / q.life
            ok = (t > 0) & (v < 1)
            xs, rad, den, roll = self.way(nm, q, np.clip(t, 0, None), np.clip(v, 0, 1), self.w.sig(q.x, g), on)
            den = np.where(ok, den, 0.0)
            w = xs - np.stack([q.x, 9.0 * q.r[:, 1], 0 * q.x], 1)
            c, d = heaps(xs, w, rad, den, q.sb, roll) if q.sb else mist(xs, w, rad, den)
            cs.append(c)
            ds.append(d)
        self.froth.fill(np.concatenate(cs), np.concatenate(ds))
        self.froth.shade(self.sun, self.lit)

    def lit(self, x: F64, y: F64, z: F64) -> F64:
        """the shade of the wave, for the picture that at() was called for"""
        d, g = self.sun, self.now
        q = np.maximum(self.w.yc(x, g) - y, 0) / d[1]
        zc = z + q * d[2]
        h = self.w.height * self.w.hs(x + q * d[0], g)
        return 0.05 + 0.20 * plan11.ss(0.40 * h, 0.97 * h, zc) + 0.75 * plan11.ss(h - 4.0, h + 5.0, zc)

    def draw(self, cam: Cam, g: int, zs: F32, z8: wp.array3d[float], pct: int, front: float = 16.0) -> tuple[F32, F32]:
        a, z = self.froth.see(
            cam=cam,
            f=g,
            zs=zs,
            sun_col=self.sun_col,
            sky=self.sky,
            low=self.low,
            w=g / 24.0 * 1.5,
            seed=g * 7 + 1,
            wind=(3.0, 6.0, 6.0),
            kh=0.62,
            ks=0.62,
            teeth=self.bite[0],
            edge=self.bite[1],
            step=self.step,
        )
        return lens(a, self.blur * pct / 100) * before(z8, front), z

@final
class Threads:
    """water thrown up at the foot of the wall: a few fans, every fan some hundred threads, a thread is what has left
    one place within a third of a second and now lies behind each other on its way through the air.
    Closed formula of (thread, age), any frame alone"""

    def __init__(
        self,
        rng: np.random.Generator,
        a: int,
        b: int,
        xs: tuple[float, float] = (-95.0, 120.0),
        fans: int = 15,
        n: int = 1900,
        m: int = 560,
    ) -> None:
        self.drops: Drops = Drops(n * m, 41)
        f = rng.integers(0, fans, n)
        xc = np.linspace(*xs, fans) + rng.normal(0, 4.0, fans)
        fb = a - 50 + (b - a + 50) * rng.random(fans)
        st: F64 = (0.55 + 0.75 * rng.random(fans))[f]
        x: F64 = xc[f] + rng.normal(0, 2.6, n) * (0.6 + rng.random(n))
        self.x: F64 = x
        self.b: F64 = fb[f] + np.abs(rng.normal(0, 9.0, n)) + 26.0 * rng.integers(0, 3, n)
        self.dur: F64 = 8.0 + 11.0 * rng.random(n)
        d: F64 = (x - xc[f]) / 4.0
        up = (12.0 + 8.0 * rng.random(n)) * st * np.exp(-0.30 * d * d)
        self.v: F64 = np.stack([d * 6.0 + rng.normal(0, 0.55, n), -1.0 - 3.5 * rng.random(n), up], 1)
        th = np.exp(rng.normal(0, 0.55, n)).clip(0.4, 2.8)
        self.u: F64 = rng.random((n, m))
        self.j: F64 = rng.normal(size=(n, m, 3)) * 0.022
        self.r: F64 = (0.0072 * th[:, None] * (0.55 + 0.9 * rng.random((n, m)) ** 3)).ravel()
        self.drops.born.zero_()
        self.drops.life.fill_(1e6)
        self.drops.color.assign(np.tile(np.array([1.0, 1.0, 1.0, 0.0]), (n * m, 1)).astype("f4"))

    def at(self, breaker: Breaker, ps: wp.array2d[wp.vec3f], g: int, opac: float = 0.13) -> None:
        p = ps.numpy()
        i = np.clip(
            ((self.x - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1)).astype(int), 0, breaker.nx - 1
        )
        foot: F32 = p[i, int(np.searchsorted(breaker.arc, 15.3))]
        t = (g - self.b[:, None] - self.u * self.dur[:, None]) / 24.0
        ts = (2.0 * self.v[:, 2] / 9.81)[:, None]
        on = (t > 0) & (t < ts)
        t = np.clip(t, 0, None)
        q = t / np.maximum(ts, 0.1)
        x = foot[:, None] + self.v[:, None] * t[..., None] + self.j * (0.4 + 2.6 * q)[..., None]
        x[..., 2] -= 4.905 * t * t
        x[..., 0] -= 2.6 * t * t
        vs = np.broadcast_to(self.v[:, None], x.shape).copy()
        vs[..., 2] -= 9.81 * t
        _ = self.drops.put(
            at=0,
            ps=x.reshape(-1, 3).astype("f4"),
            vs=vs.reshape(-1, 3).astype("f4"),
            ss=self.r,
            o=(np.where(on, opac, 0.0) * np.clip(t * 9, 0, 1) * np.clip((1 - q) * 2.2, 0, 1)).ravel(),
        )
