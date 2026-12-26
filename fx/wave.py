from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import os
from typing import Final, final

from common.gpu import wp
from common.kinds import F32, F64, Floats, Row
from fx import wave_shape
from fx.core import DEV, vec3, vec4

import numpy as np

vec2 = wp.vec2f
# how close together the points of the section lie, from its back (0) over the tip of the lip (9) to the flat water (19)
DENSE: Final[tuple[tuple[int, float], ...]] = (
    (0, 1.0),
    (2, 2.0),
    (4, 3.5),
    (5, 4.0),
    (7, 6.0),
    (9, 9.0),
    (11, 7.0),
    (13, 6.0),
    (15, 5.0),
    (16, 3.0),
    (17, 2.0),
    (19, 1.0),
)

@wp.func
def fbm3(st: wp.uint32, p: wp.vec3f, n: int):
    s = wp.float32(0.0)
    a = wp.float32(0.5)
    q = p
    for _i in range(n):
        s += a * wp.noise(st, q)
        q = q * 2.03 + vec3(17.3, 5.1, 9.7)
        a *= 0.5
    return s

@wp.func
def ridge(x: float, k: float):
    return wp.pow(wp.max(1.0 - wp.abs(x) * k, 0.0), 2.0)

@wp.func
def cr(ps: wp.array2d[wp.vec2f], row: int, u: float):
    i = wp.clamp(int(wp.floor(u)), 0, 18)
    t = u - float(i)
    a = ps[row, wp.max(i - 1, 0)]
    b = ps[row, i]
    c = ps[row, i + 1]
    d = ps[row, wp.min(i + 2, 19)]
    return (
        b * 2.0 + (c - a) * t + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t) + (b * 3.0 - c * 3.0 + d - a) * (t * t * t)
    ) * 0.5

@wp.struct
class Prm:
    t: float = 0.0
    height: float = 0.0
    flow: float = 0.0
    amp: float = 0.0
    fing: float = 0.0
    warp: float = 0.0
    chop: float = 0.0
    seed: int = 0
    x0: float = 0.0
    d_x: float = 0.0
    gx: float = 0.0
    gw: float = 0.0
    gd: float = 0.0
    gl: float = 0.0

@final
@dataclass(slots=True)
class Skin:
    """what the material knows of every point of a sheet, arrays of its shape"""

    x: Floats  # place along the crest (m)
    s: Floats  # way of the water along the surface (m)
    u: Floats  # place on the section, see DENSE
    up: Floats  # height as a share of the height of the wave
    ridge: Floats
    lip: Floats
    thick: Floats  # water (in wave heights) between this point and the light behind it

@wp.kernel
def _sheet(
    sts: wp.array2d[wp.vec2f],
    sig: wp.array[float],
    hs: wp.array[float],
    yc: wp.array[float],
    us: wp.array[float],
    ab: wp.array2d[float],
    af: wp.array2d[float],
    q: Prm,
    ps: wp.array2d[wp.vec3f],
    ns: wp.array2d[wp.vec3f],
    t0: wp.array2d[wp.vec4f],
    t1: wp.array2d[wp.vec4f],
):
    i, j = wp.tid()
    xa = q.x0 + q.d_x * float(i)
    u = us[j]
    row = wp.clamp(int(sig[i] * 255.0 + 0.5), 0, 255)
    h = q.height * hs[i]
    st = wp.uint32(q.seed)
    a = cr(sts, row, u)
    e = 0.02
    b0 = cr(sts, row, wp.max(u - e, 0.0))
    b1 = cr(sts, row, wp.min(u + e, 19.0))
    tg = wp.normalize(b1 - b0)
    n2 = vec2(-tg[1], tg[0])  # normal of the section, pointing out of the water
    # s: metres the water has come along the surface (up the face and out to the tip, or from the crest back)
    s = wp.lerp(ab[row, j], af[row, j], wp.step(5.0 - u) * 1.0) * h
    s = s - q.flow * q.t
    face = wp.smoothstep(16.6, 14.0, u) * wp.smoothstep(9.0, 11.0, u)
    lipw = wp.smoothstep(5.4, 8.8, u) * wp.smoothstep(11.6, 9.2, u)
    back = wp.smoothstep(6.0, 3.0, u) * wp.smoothstep(0.2, 2.0, u)
    flat = wp.smoothstep(14.5, 17.0, u)
    k = q.height / 50.0
    w1 = wp.noise(st, vec3(xa / (26.0 * k), s / (70.0 * k), q.t * 0.12))
    w2 = wp.noise(st, vec3(xa / (9.0 * k) + 7.0, s / (34.0 * k), q.t * 0.2 + 3.0))
    xw = xa + (w1 * 6.5 + w2 * 2.3) * k * q.warp
    big = (
        wp.noise(st, vec3(xw / (19.0 * k), s / (95.0 * k), 11.0)) * 1.7
        + wp.noise(st, vec3(xw / (8.2 * k), s / (48.0 * k), 23.0)) * 0.85
    )
    r1 = ridge(wp.noise(st, vec3(xw / (3.6 * k), s / (36.0 * k), 31.0)), 2.4)
    r2 = ridge(wp.noise(st, vec3(xw / (1.55 * k), s / (17.0 * k), 41.0)), 2.4)
    r3 = ridge(wp.noise(st, vec3(xw / (0.62 * k), s / (7.0 * k), 47.0)), 2.2)
    rib = (r1 * 0.62 + r2 * 0.26 + r3 * 0.10) * (1.0 + 0.5 * lipw)
    g = fbm3(st, vec3(xa / (9.0 * k), s / (9.0 * k), q.t * 0.5), 5)
    d = (
        q.amp
        * k
        * (
            (face + 0.9 * lipw + 0.55 * back) * (big * 0.9 + rib * 1.15 - 0.35)
            + (back * 0.8 + flat * 0.25 + face * 0.12) * g * 2.6 * q.chop
        )
    )
    # the edge of the lip is torn into fingers that reach ahead
    f1 = wp.noise(st, vec3(xa / (5.2 * k), q.t * 0.35, 61.0))
    f2 = wp.noise(st, vec3(xa / (1.9 * k), q.t * 0.6, 71.0))
    f3 = wp.noise(st, vec3(xa / (0.75 * k), q.t * 0.9, 77.0))
    fg = wp.max(f1 * 1.25 + f2 * 0.65 + f3 * 0.3 + 0.22, -0.25) * q.fing * k * wp.smoothstep(0.45, 0.75, sig[i])
    near = wp.exp(-(u - 9.0) * (u - 9.0) / 1.1)
    tip = wp.normalize(cr(sts, row, 9.0) - cr(sts, row, 7.6))
    lat = (f2 * 1.2 + f3 * 0.5) * k * near * wp.smoothstep(0.45, 0.75, sig[i])
    x = a[0] * h + n2[0] * d + tip[0] * fg * near
    z = a[1] * h + n2[1] * d + tip[1] * fg * near - near * wp.abs(fg) * 0.12
    xo = xa + lat
    ps[i, j] = vec3(xo, yc[i] - x, z)
    ns[i, j] = vec3(0.0, -n2[0], n2[1])
    t0[i, j] = vec4(xa, s, u, sig[i])
    t1[i, j] = vec4(a[1], rib, wp.max(near * wp.smoothstep(0.4, 0.7, sig[i]), 0.0), big)

@final
class Breaker:
    """h height (m); sig, hs, yc: functions (X array, frame) -> stage 0..1, height factor, y of the crest line. flow:
    speed (m/s) of the water along the surface as the camera sees it"""

    def __init__(
        self,
        h: float,
        sig: Callable[[F64, float], F64],
        hs: Callable[[F64, float], F64],
        yc: Callable[[F64, float], F64],
        x: tuple[float, float] = (-220.0, 220.0),
        nx: int = 2400,
        nu: int = 700,
        flow: float = 24.0,
        amp: float = 1.0,
        fing: float = 5.0,
        warp: float = 1.0,
        chop: float = 1.0,
        seed: int = 3,
    ) -> None:
        self.height: float = h
        self.sig: Callable[[F64, float], F64] = sig
        self.hs: Callable[[F64, float], F64] = hs
        self.yc: Callable[[F64, float], F64] = yc
        self.x: tuple[float, float] = x
        self.nx: int = nx
        self.nu: int = nu
        self.flow: float = flow
        self.amp: float = amp
        self.fing: float = fing
        self.warp: float = warp
        self.chop: float = chop
        self.seed: int = seed
        self.st: F64 = np.stack([wave_shape.at_stage(k / 255.0) for k in range(256)])
        g = np.linspace(0, 19, 4000)
        d = np.interp(g, [u for u, _ in DENSE], [w for _, w in DENSE])
        c: F64 = np.append(0, np.cumsum((d[1:] + d[:-1]) / 2))
        self.arc: F64 = np.interp(np.linspace(0, float(c[-1]), nu), c, g)
        q = np.stack([wave_shape.curve(p, self.arc) for p in self.st])
        # how far along the surface every point lies
        seg = np.concatenate([np.zeros((256, 1)), np.cumsum(np.linalg.norm(np.diff(q, axis=1), axis=2), 1)], 1)
        jc = int(np.searchsorted(self.arc, 5.0))
        tot = seg[:, -1:]
        self.af: F64 = np.where(self.arc >= 9.0, tot - seg, seg - seg[:, jc : jc + 1])
        self.ab: F64 = np.maximum(seg[:, jc : jc + 1] - seg, 0)

        def dev(a: F64) -> wp.array2d[float]:
            return wp.array2d(a.astype("f4"), dtype=float, device=DEV)

        # the same on the graphics card
        self.g_st: wp.array2d[wp.vec2f] = wp.array2d(self.st.astype("f4"), dtype=vec2, device=DEV)
        self.g_u: wp.array[float] = wp.array(self.arc.astype("f4"), dtype=float, device=DEV)
        self.g_ab: wp.array2d[float] = dev(self.ab)
        self.g_af: wp.array2d[float] = dev(self.af)
        self.along: F64 = np.linspace(x[0], x[1], nx)
        zb = np.linspace(0, 1.02, 128)
        self.xb: F64 = np.stack(
            [np.interp(zb, np.maximum.accumulate(q[k, : jc + 1, 1]), q[k, : jc + 1, 0]) for k in range(256)]
        )
        self.q: F64 = q  # back of the wave: x at height z, for the thickness seen by the sun

    def fields(self, f: float) -> list[F32]:
        x = self.along
        return [
            np.broadcast_to(np.asarray(fn(x, f), "f4"), x.shape).astype("f4") for fn in (self.sig, self.hs, self.yc)
        ]

    def gpu(
        self, f: float
    ) -> tuple[
        wp.array2d[wp.vec3f], wp.array2d[wp.vec3f], wp.array2d[wp.vec4f], wp.array2d[wp.vec4f], tuple[F32, F32, F32]
    ]:
        a, b, c = self.fields(f)
        q = Prm()
        q.t = f / 24.0
        q.height = self.height
        q.x0 = self.x[0]
        q.d_x = (self.x[1] - self.x[0]) / (self.nx - 1)
        q.flow = self.flow
        q.amp = self.amp
        q.fing = self.fing
        q.warp = self.warp
        q.chop = self.chop
        q.seed = self.seed
        sh = (self.nx, self.nu)

        def z[T](t: type[T]) -> wp.array2d[T]:
            return wp.zeros(sh, dtype=t, device=DEV)

        p, n, t0, t1 = z(vec3), z(vec3), z(vec4), z(vec4)

        def dv(v: F32) -> wp.array[float]:
            return wp.array(v, dtype=float, device=DEV)

        _ = wp.launch(
            kernel=_sheet,
            dim=sh,
            inputs=[
                self.g_st,
                dv(np.clip(a, 0, 1)),
                dv(b),
                dv(c),
                self.g_u,
                self.g_ab,
                self.g_af,
                q,
                p,
                n,
                t0,
                t1,
            ],
            device=DEV,
        )
        return p, n, t0, t1, (a, b, c)

    def sheet(self, f: float) -> tuple[F32, Skin]:
        gp, _n, g0, g1, (a, _b, _c) = self.gpu(f)
        p, t0, t1 = gp.numpy(), g0.numpy(), g1.numpy()
        r = np.clip((a * 255 + 0.5).astype(int), 0, 255)
        z = np.clip(t1[..., 0], 0, 1)
        g = np.linspace(0, 1.02, 128)
        xb = np.stack([np.interp(np.asarray(z[i], "f4"), g, self.xb[r[i]]) for i in range(0, self.nx, 8)])
        idx = np.clip(np.round(np.arange(self.nx) / 8).astype(int), 0, len(xb) - 1)
        xf = self.q[r][:, :, 0]
        th = np.maximum(xf - xb[idx], 0.0)
        u = self.arc[None, :]
        th = np.where(
            (u > 5.2) & (u < 12.2),
            np.minimum(th, 0.02 + 0.16 * np.clip((np.where(u < 9, 9 - u, (u - 9) * 1.25)) / 3.6, 0, 1) ** 1.1),
            th,
        )
        return p, Skin(
            x=t0[..., 0], s=t0[..., 1], u=t0[..., 2], up=t1[..., 0], ridge=t1[..., 1], lip=t1[..., 2], thick=th
        )

def dump(path: str, ps: Floats, at: Skin) -> None:
    """one sheet for blender/lib/stream.py: points and what the material reads, under the names it reads"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        co=ps.reshape(-1, 3).astype("f4"),
        shape=np.array(ps.shape[:2]),
        X=at.x.reshape(-1).astype("f4"),
        S=at.s.reshape(-1).astype("f4"),
        u=at.u.reshape(-1).astype("f2"),
        up=at.up.reshape(-1).astype("f2"),
        ridge=at.ridge.reshape(-1).astype("f2"),
        lip=at.lip.reshape(-1).astype("f2"),
        thick=at.thick.reshape(-1).astype("f2"),
    )

# ---------------------------------------------------------------- the water she stands on
@wp.kernel
def _near(
    r0: wp.array[float],
    a0: wp.array[float],
    cx: float,
    cy: float,
    comp: wp.array2d[float],
    t: float,
    calm: wp.vec4f,
    chop: float,
    pull: float,
    seed: int,
    ps: wp.array2d[wp.vec3f],
    ts: wp.array2d[wp.vec4f],
):
    i, j = wp.tid()
    r = r0[i]
    a = a0[j]
    x0 = cx + r * wp.sin(a)
    y0 = cy + r * wp.cos(a)
    d = wp.sqrt((x0 - calm[0]) * (x0 - calm[0]) + (y0 - calm[1]) * (y0 - calm[1]))
    e = wp.lerp(calm[3], 1.0, wp.smoothstep(calm[2] * 0.35, calm[2] * 2.6, d))
    st = wp.uint32(seed)
    dx = wp.float32(0.0)
    dy = wp.float32(0.0)
    z = wp.float32(0.0)
    jj = wp.float32(0.0)
    for k in range(comp.shape[0]):  # x = x0 - sum amp d sin(phi), z = sum amp cos(phi), omega^2 = g k
        amp = comp[k, 0] * e
        kk = comp[k, 1]
        ux = comp[k, 2]
        uy = comp[k, 3]
        ph = kk * (ux * x0 + uy * y0) - comp[k, 4] * t + comp[k, 5]
        s = wp.sin(ph)
        c = wp.cos(ph)
        dx -= amp * ux * s
        dy -= amp * uy * s
        z += amp * c
        jj += amp * kk * c
    g = vec3(x0 * 0.55, (y0 - pull * t) * 0.38, t * 0.55)
    f1 = wp.float32(0.0)
    a_ = wp.float32(0.5)
    q = g
    lod = wp.clamp(1.6 / wp.max(r * 0.012, 0.05), 1.0, 6.0)
    for o in range(6):
        if float(o) < lod:
            f1 += a_ * (1.0 - 2.0 * wp.abs(wp.noise(st, q)))
            q = q * 2.07 + vec3(9.1, 3.3, 7.7)
            a_ *= 0.48
    z += (f1 - 0.55) * chop * (0.25 + 0.75 * e)
    ps[i, j] = vec3(x0 + dx, y0 + dy, z)
    ts[i, j] = vec4(x0, y0 - pull * t, jj, f1)

@final
class Water:
    """Sea round the camera, fine near the lens: Gerstner waves [(amplitude m, length m, direction in degrees, phase)]
    with calm water where she stands. calm=(x,y,radius,share of the waves left there); pull: m/s with which the water
    is drawn towards the great wave"""

    def __init__(
        self,
        comps: Sequence[tuple[float, float, float, float]],
        calm: tuple[float, float, float, float] = (0, 0, 3.0, 0.12),
        chop: float = 0.22,
        pull: float = 3.0,
        r: tuple[float, float] = (0.25, 120.0),
        nr: int = 1100,
        na: int = 1500,
        fan: tuple[float, float] = (-100, 100),
        seed: int = 5,
        slow: float = 1.0,
    ) -> None:
        c = np.array(comps, float)
        k = 2 * np.pi / c[:, 1]
        d = np.radians(c[:, 2])
        self.c: F64 = np.stack([c[:, 0], k, np.cos(d), np.sin(d), np.sqrt(9.81 * k) * slow, c[:, 3]], 1)
        self.calm: tuple[float, float, float, float] = calm
        self.chop: float = chop
        self.pull: float = pull
        self.r: tuple[float, float] = r
        self.nr: int = nr
        self.na: int = na
        self.fan: tuple[float, float] = fan
        self.seed: int = seed

    def sheet(self, f: float, cam: Row) -> tuple[F32, Skin]:
        """cam: x and y of the lens, round which the net lies"""

        r0 = self.r[0] * (self.r[1] / self.r[0]) ** (np.arange(self.nr) / (self.nr - 1))
        a0 = np.radians(np.linspace(*self.fan, self.na))
        gp = wp.zeros((self.nr, self.na), dtype=vec3, device=DEV)
        gt = wp.zeros((self.nr, self.na), dtype=vec4, device=DEV)
        _ = wp.launch(
            kernel=_near,
            dim=(self.nr, self.na),
            inputs=[
                wp.array(np.asarray(r0, "f4"), dtype=float, device=DEV),
                wp.array(np.asarray(a0, "f4"), dtype=float, device=DEV),
                float(cam[0]),
                float(cam[1]),
                wp.array(np.asarray(self.c, "f4"), dtype=float, device=DEV),
                f / 24.0,
                vec4(*map(float, self.calm)),
                self.chop,
                self.pull,
                self.seed,
                gp,
                gt,
            ],
            device=DEV,
        )
        p, t = gp.numpy(), gt.numpy()
        o = np.zeros(p.shape[:2], "f4")
        return p, Skin(
            x=t[..., 0],
            s=t[..., 1],
            u=o + 18.0,
            up=o,
            ridge=t[..., 3],
            lip=np.clip(t[..., 2] * 1.4 - 0.35, 0, 1),
            thick=o + 9.0,
        )

    def height(self, x: float, y: float, f: float) -> float:
        ph = self.c[:, 1] * (self.c[:, 2] * x + self.c[:, 3] * y) - self.c[:, 4] * f / 24.0 + self.c[:, 5]
        d = math.hypot(x - self.calm[0], y - self.calm[1])
        u = np.clip((d - self.calm[2] * 0.35) / (self.calm[2] * 2.25), 0, 1)
        e = self.calm[3] + (1 - self.calm[3]) * u * u * (3 - 2 * u)
        return float((self.c[:, 0] * e * np.cos(ph)).sum())

def stand(ps: F32, x: float, y: float, r0: float = 0.40, r1: float = 3.4) -> F32:
    """the water under her feet lies exactly at z=0, whatever the swell does round her: feet, reflection and water
    meet"""
    d = np.hypot(ps[..., 0] - x, ps[..., 1] - y)
    w = np.clip((d - r0) / (r1 - r0), 0, 1)
    out = ps.copy()
    out[..., 2] *= w * w * (3 - 2 * w)
    return out

def join(
    breaker: Breaker, pw: Floats, yc: F64, hh: F64, pn: F32, q0: float = 0.42, q1: float = 1.25, seed: int = 4
) -> tuple[F32, F64]:
    """One surface out of two. pw: the wave as sheet() gives it (before its flat front is lowered), pn: the water
    round the lens. Ahead of the face (distance / wave height q0 .. q1) the near water sinks into the trough and runs
    on the wave itself;
    behind a ragged line at q0 it dives under it. So the two meet at the same height, and where the one ends the other
    is already there. -> points, share of the wave (its foam goes on over the line)"""
    ju = np.searchsorted(breaker.arc, 13.2)
    ws = pw[:, ju:]
    d = np.asarray(yc)[:, None] - ws[..., 1]
    g = np.linspace(0, 1, 420) ** 1.4 * float(np.max(hh)) * 3.2
    # height of the wave over (place along the crest, distance ahead of it)
    ts = np.stack([np.interp(g, np.maximum.accumulate(d[i]), ws[i, :, 2]) for i in range(0, breaker.nx, 2)])
    x, y, z = pn[..., 0], pn[..., 1], pn[..., 2]
    x0 = breaker.along[::2]
    ycx = np.interp(x, breaker.along, np.asarray(yc))
    hx = np.interp(x, breaker.along, np.asarray(hh))
    d0 = ycx - y
    q = d0 / hx

    def rag(c: float, sd: float) -> F64:
        return (
            np.sin(x * c + sd) * 0.5
            + np.sin(x * c * 2.31 + sd * 1.7) * 0.3
            + np.sin(x * c * 5.3 + sd * 0.6 + y * c * 2.0) * 0.2
        )

    line = q0 + 0.035 * rag(0.55, seed) + 0.018 * rag(2.1, seed + 2.0)
    ds = np.maximum(d0, (line - 0.04) * hx)
    a = np.clip((x - x0[0]) / (x0[1] - x0[0]), 0, len(x0) - 1.001)
    b = np.clip((np.clip(ds / g[-1], 0, 1)) ** (1 / 1.4) * (len(g) - 1), 0, len(g) - 1.001)
    i, k = a.astype(int), b.astype(int)
    u, v = a - i, b - k
    zw = (ts[i, k] * (1 - u) + ts[i + 1, k] * u) * (1 - v) + (ts[i, k + 1] * (1 - u) + ts[i + 1, k + 1] * u) * v
    w = np.clip((q1 - q) / (q1 - q0 - 0.12), 0, 1)
    w = w * w * (3 - 2 * w)
    out = pn.copy()
    out[..., 2] = z * (1 - w) + (zw + z * 0.30 * np.clip((q - q0) / 0.25, 0, 1) + 0.035) * w
    out[..., 2] -= np.clip((line - q) / 0.030, 0, 1.0) * 0.9
    return out, w
