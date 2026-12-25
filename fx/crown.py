from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import json
import math
import os
import sys
import time
from typing import Final, NamedTuple, final

from common import npz
from common.kinds import F32, F64, Ints
from common.opts import opt
from common.paths import ROOT
from common.say import say
from common.size import PERCENT
from fx import plan25, wave_shape
from fx.core import DEV, Cam, Canvas, Drops, Light, R, Shine, hg, mat44, tri, vec3, vec4, write_exr

import numpy as np
import warp as wp

vec2 = wp.vec2f
WIDE: Final[float] = 1.10  # the plate reaches a tenth further than the picture on every side
_SUN: Final[F64] = np.array((-0.7936, -0.4220, 0.4384))
SUN: Final[F64] = _SUN / np.linalg.norm(_SUN)  # the sun of the city (blender/shots/empire_sky.py)
SKY: Final[str] = ROOT + "/blender/shots/_cache/sky_day_v2f.exr"
EL0: Final[float] = -4.0
NX: Final[int] = 2400
NU: Final[int] = 640
L0: Final[float] = 640.0  # metres of pattern between foot and lip
RIN: Final[float] = 1370.0  # radius at which the sea of the city takes over
L0_: Final[float] = wp.constant(wp.float32(L0))
EL_: Final[float] = wp.constant(wp.float32(EL0))

# ================================================================ 1  the surface
@wp.struct
class Geo:
    s0: float = 0.0
    ds: float = 0.0
    az: float = 0.0
    w: float = 0.0
    t: float = 0.0
    rin: float = 0.0
    climb: float = 0.0
    white: float = 0.0
    bore: float = 0.0
    seed: int = 0
    nl: int = 0
    nx: int = 0
    nu: int = 0
    st: wp.array2d[wp.vec2f] = wp.array2d()
    ar: wp.array2d[float] = wp.array2d()
    ls: wp.array2d[wp.vec4f] = wp.array2d()
    u: wp.array[float] = wp.array()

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

@wp.func
def sect(g: Geo, sg: float, u: float):
    r = wp.clamp(sg, 0.0, 1.0) * 254.99
    i = int(r)
    f = r - float(i)
    return cr(g.st, i, u) * (1.0 - f) + cr(g.st, i + 1, u) * f

@wp.func
def arc(g: Geo, sg: float, u: float):
    """way along the water from the foot (u=16) in units of the way to the tip of the lip (u=9): 0 .. 1, more on the
    back"""
    r = int(wp.clamp(sg, 0.0, 1.0) * 255.0 + 0.5)
    v = wp.clamp(u / 19.0, 0.0, 1.0) * float(g.ar.shape[1] - 1)
    j = wp.min(int(v), g.ar.shape[1] - 2)
    f = v - float(j)
    return g.ar[r, j] * (1.0 - f) + g.ar[r, j + 1] * f

@wp.func
def lateral(g: Geo, xi: float, k: int):
    v = wp.clamp(xi, 0.0, 1.0) * float(g.nl - 1)
    i = wp.min(int(v), g.nl - 2)
    f = v - float(i)
    return g.ls[i, k] * (1.0 - f) + g.ls[i + 1, k] * f

@wp.func
def nz(sd: int, x: float, y: float, z: float):
    return wp.noise(wp.uint32(sd), vec3(x, y, z))

@wp.func
def fbm(sd: int, p: wp.vec3f, n: int):
    s = wp.float32(0.0)
    a = wp.float32(0.5)
    q = p
    for _i in range(n):
        s += a * wp.noise(wp.uint32(sd), q)
        q = q * 2.03 + vec3(17.3, 5.1, 9.7)
        a *= 0.5
    return s

@wp.func
def billow(sd: int, p: wp.vec3f, n: int):
    """round heads with sharp folds between them, 0 .. about 1"""
    s = wp.float32(0.0)
    a = wp.float32(0.55)
    q = p
    for _i in range(n):
        s += a * wp.min(wp.abs(wp.noise(wp.uint32(sd), q)) * 2.2, 1.0)
        q = q * 2.07 + vec3(7.3, 15.1, 3.7)
        a *= 0.5
    return s

@wp.func
def rdg(x: float, k: float):
    return wp.pow(wp.max(1.0 - wp.abs(x) * k, 0.0), 2.0)

@wp.func
def place(th: float, r: float, z: float):
    return vec3(r * wp.cos(th), 2200.0 + r * wp.sin(th), z)

@wp.func
def bent(x: float, sm: float):
    """the lines along which the water runs up the wall: they sway and draw together towards the crest"""
    return x + nz(5, x / 330.0, sm / 520.0, 1.0) * 70.0 + nz(6, x / 120.0, sm / 300.0, 3.0) * 20.0

@wp.func
def skin(gs: Geo, xi: float, u: float, fine: int):
    """one point of the water. -> [position], [X along the ring, way along the water in metres, share of the way 0..1,
    white], [height of the wave, stage, height above the sea / H, out of the surface: how far a fold stands out]"""
    a_all = lateral(gs, xi, 0)
    b = lateral(gs, xi, 1)
    r = a_all[0]
    h = a_all[1]
    sg = a_all[2]
    hf = b[2]
    drop = b[0]
    wh = b[1]
    sd = gs.s0 + gs.ds * xi
    th = gs.az - sd * 0.01745329
    xs = 2100.0 * sd * 0.01745329
    w = 0.42 * hf + 0.58 * h
    uu = wp.min(u, 16.0)
    a = sect(gs, sg, uu)
    e = 0.03
    b0 = sect(gs, sg, wp.max(uu - e, 0.0))
    b1 = sect(gs, sg, wp.min(uu + e, 16.0))
    tg = wp.normalize(vec2((b1[0] - b0[0]) * w, (b1[1] - b0[1]) * h))
    n = vec2(-tg[1], tg[0])
    x = a[0] * w
    z = a[1] * h
    q = wp.clamp((u - 16.0) / 3.0, 0.0, 1.0)
    way = arc(gs, sg, uu)
    g = wp.clamp(h / 650.0, 0.0, 1.0)
    if u > 16.0:
        ds = wp.max(r - x - gs.rin, 50.0)
        go = ds * (0.22 * q + 0.78 * q * q)
        x = x + go
        z = z * (1.0 - wp.smoothstep(0.0, 0.20, q))
        way = -go / L0_
        n = vec2(0.0, 1.0)
    z = z - drop * (1.0 - wp.smoothstep(0.10, 0.92, q)) * (1.0 - wp.smoothstep(0.0, 0.45, a[1]))
    sm = way * L0_ - gs.climb
    xw = bent(xs, sm)
    face = wp.smoothstep(16.6, 14.4, u) * wp.smoothstep(8.8, 10.8, u)
    lip = wp.smoothstep(4.6, 6.2, u) * wp.smoothstep(10.2, 9.0, u)
    back = wp.smoothstep(5.6, 3.0, u)
    k1 = nz(11, xs / 430.0, sm / 560.0, gs.w * 0.10)
    k2 = rdg(nz(12, xw / 135.0, sm / 560.0, 2.0), 2.1)
    k3 = rdg(nz(13, xw / 52.0, sm / 230.0, 5.0), 2.1)
    k4 = rdg(nz(14, xw / 21.0, sm / 90.0, 7.0), 2.0)
    tm = way * hf * 1.45 - gs.climb
    ch = fbm(15, vec3(xs / 70.0, tm / 26.0, gs.w * 0.6), 3)
    k5 = nz(16, xs / 260.0 + tm / 900.0, tm / 125.0, gs.w * 0.3) + 0.45 * nz(
        sd=17, x=xs / 150.0 - tm / 500.0, y=tm / 62.0, z=gs.w * 0.4
    )
    d = g * (
        (face + 0.8 * lip + 0.7 * back) * (k1 * 46.0 + k2 * 12.0 + k3 * 5.0 + k4 * 2.0 - 6.0)
        + (face * 0.9 + back + 0.5 * lip) * (ch * 6.5 + k5 * 11.0)
    )
    # broken water on the lip and below it: heaps
    brk = wh * wp.smoothstep(0.46, 0.74, sg + 0.10 * nz(21, xs / 240.0, 2.0, gs.w * 0.15))
    ton = 0.50 + 0.55 * nz(22, xs / 95.0, gs.w * 0.25, 4.0) + 0.35 * nz(23, xs / 34.0, gs.w * 0.5, 8.0)
    spill = wp.smoothstep(-0.02, 0.05, way - (1.0 - brk * wp.clamp(ton, 0.05, 1.0) * 0.34 * gs.white)) * wp.step(
        9.0 - u
    )
    v = wp.clamp((u - 5.0) / 4.0, 0.0, 1.0)
    sk = 0.5 + 0.62 * nz(25, xw / 44.0, sm / 210.0, gs.w * 0.2) + 0.46 * nz(26, xw / 17.0, sm / 120.0, gs.w * 0.3)
    onlip = wp.smoothstep(4.0, 5.4, u) * (1.0 - wp.step(9.4 - u))
    hem = wp.smoothstep(8.45, 8.95, u) * onlip * wp.smoothstep(0.50, 0.66, sg)
    cur = onlip * wp.max(
        wp.smoothstep(
            -0.22, 0.34, wp.lerp(0.62 + 0.42 * gs.white, 0.06 + 0.62 * gs.white, wp.smoothstep(0.0, 0.75, v)) - sk
        ),
        hem * 0.9,
    )
    wt = wp.max(
        brk * wp.max(spill, cur),
        wh * cur * 0.80 * wp.smoothstep(0.26, 0.50, sg + 0.16 * nz(24, xs / 130.0, u * 0.5, gs.w * 0.2)),
    )
    if fine > 0:
        bl = billow(31, vec3(xs / 74.0, (way * hf * 1.45) / 60.0, gs.w * 0.9), fine)
        d = d + wt * (bl - 0.32) * 20.0 * g
    # the edge of the lip runs out into tongues and fingers
    f1 = nz(41, xs / 150.0, gs.w * 0.30, 61.0)
    f2 = nz(42, xs / 56.0, gs.w * 0.5, 71.0)
    f3 = nz(43, xs / 22.0, gs.w * 0.8, 77.0)
    near = wp.exp(-(u - 9.0) * (u - 9.0) / 1.0) * wp.step(16.0 - u)
    tp = wp.normalize(sect(gs, sg, 9.0) - sect(gs, sg, 7.8))
    on = wp.smoothstep(0.42, 0.70, sg)
    fg = wp.max(f1 * 1.3 + f2 * 0.75 + f3 * 0.38 + 0.18, -0.35) * 58.0 * on * g
    x = x + n[0] * d + tp[0] * fg * near
    z = z + n[1] * d + tp[1] * fg * near - near * wp.abs(fg) * 0.16
    if u > 16.0:
        far = 1.0 - wp.smoothstep(0.55, 1.0, q)
        wx = x + gs.climb * 1.3 + 60.0 * nz(52, xs / 310.0, x / 240.0, 1.0)
        z = z + far * (
            10.0 * rdg(nz(51, xs / 520.0, wx / 120.0, gs.w * 0.2), 1.7)
            + 4.5 * fbm(53, vec3(xs / 130.0, wx / 42.0, gs.w * 0.5), 4)
            - 4.0
        ) * wp.smoothstep(0.0, 0.08, q)
    lat = (f2 * 18.0 + f3 * 7.0) * near * on + b[3] * wp.pow(wp.clamp(a[1], 0.0, 1.1), 2.2) * wp.step(u - 16.0)
    pp = place(th - lat / 2100.0, r - x, z)
    return wp.matrix_from_rows(
        vec4(pp[0], pp[1], pp[2], 0.0), vec4(xs, sm, way, wt), vec4(h, sg, z / wp.max(h, 1.0), k2 * 0.6 + k3 * 0.4)
    )

@wp.kernel(module="unique", enable_backward=False)
def _grid(g: Geo, ps: wp.array[wp.vec3f], arr: wp.array[wp.vec4f], bs: wp.array[wp.vec4f]):
    k = wp.tid()
    i = k // g.nu
    j = k - i * g.nu
    m = skin(g, float(i) / float(g.nx - 1), g.u[j], 3)
    ps[k] = vec3(m[0, 0], m[0, 1], m[0, 2])
    arr[k] = m[1]
    bs[k] = m[2]

@wp.kernel(module="unique", enable_backward=False)
def _norm(ps: wp.array[wp.vec3f], nx: int, nu: int, ns: wp.array[wp.vec3f]):
    k = wp.tid()
    i = k // nu
    j = k - i * nu
    a = ps[wp.max(i - 1, 0) * nu + j]
    b = ps[wp.min(i + 1, nx - 1) * nu + j]
    c = ps[i * nu + wp.max(j - 1, 0)]
    d = ps[i * nu + wp.min(j + 1, nu - 1)]
    ns[k] = wp.normalize(wp.cross(b - a, d - c))

@final
class Wave:
    """the water of one set-up. at(t) builds its mesh for a moment of world time"""

    def __init__(self, name: str, nx: int = NX, nu: int = NU) -> None:
        self.name: str = name
        self.nx: int = nx
        self.nu: int = nu
        st = np.stack([wave_shape.at_stage(k / 255.0) for k in range(256)])
        # how close the points stand along the section
        dense = np.array(
            [
                (0, 0.6),
                (2, 1.0),
                (4, 3.0),
                (5, 4.0),
                (7, 6.0),
                (9, 8.0),
                (11, 6.5),
                (13, 6.0),
                (15, 5.5),
                (16, 6.0),
                (16.6, 8.0),
                (17.5, 6.0),
                (19, 5.0),
            ]
        )
        g = np.linspace(0, 19, 4000)
        d = np.interp(g, dense[:, 0], dense[:, 1])
        c: F64 = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]
        self.u: F64 = np.interp(np.linspace(0, float(c[-1]), nu), c, g)
        u = np.linspace(0, 19, 761)
        q = np.stack([wave_shape.curve(p, u) for p in st])
        seg = np.concatenate([np.zeros((256, 1)), np.cumsum(np.linalg.norm(np.diff(q, axis=1), axis=2), 1)], 1)
        a16, a9 = seg[:, [np.argmin(abs(u - 16))]], seg[:, [np.argmin(abs(u - 9))]]
        ar = (a16 - seg) / (a16 - a9)
        self.g_st: wp.array2d[wp.vec2f] = wp.array(np.ascontiguousarray(st.astype("f4")), dtype=vec2, device=DEV)
        self.g_ar: wp.array2d[float] = wp.array(np.ascontiguousarray(ar.astype("f4")), dtype=float, device=DEV)
        self.g_u: wp.array[float] = wp.array(self.u.astype("f4"), dtype=float, device=DEV)
        i = np.arange((nx - 1) * nu).reshape(nx - 1, nu)[:, :-1].ravel()
        self.index: wp.array[int] = wp.array(
            data=np.stack([i, i + nu, i + nu + 1, i, i + nu + 1, i + 1], 1).astype("i4").ravel(), dtype=int, device=DEV
        )
        self.p: wp.array[wp.vec3f] = wp.zeros(nx * nu, dtype=vec3, device=DEV)
        self.n: wp.array[wp.vec3f] = wp.zeros(nx * nu, dtype=vec3, device=DEV)
        self.a: wp.array[wp.vec4f] = wp.zeros(nx * nu, dtype=vec4, device=DEV)
        self.b: wp.array[wp.vec4f] = wp.zeros(nx * nu, dtype=vec4, device=DEV)
        self.now: Geo = Geo()
        self.flip: float = 0.0  # 1 or -1, see at()
        self.white: White | None = None
        self.flight: Flight | None = None
        self._mesh: wp.Mesh | None = None

    def geo(self, t: float) -> tuple[Geo, plan25.Crest]:
        """the wave at a moment, for the kernels, and its crest line"""
        ls = plan25.state(self.name, t)
        cut = plan25.CUTS[self.name]
        hf = plan25.state(self.name, cut.last).height
        g = Geo()
        g.s0 = float(cut.crest[0][0])
        g.ds = float(cut.crest[-1][0] - cut.crest[0][0])
        g.az = math.radians(cut.az)
        g.w = float(plan25.clock(self.name, t))
        g.t = float(t)
        g.rin = RIN
        a = float(np.mean(ls.a))
        g.climb = 250.0 * a + g.w * 70.0
        g.seed = 1
        g.white = float(plan25.WHITE[self.name][0])
        g.bore = plan25.bore(self.name, t)
        g.nl = len(ls.s)
        g.nx = self.nx
        g.nu = self.nu
        g.st = self.g_st
        g.ar = self.g_ar
        g.u = self.g_u
        q = np.stack(
            [np.stack([ls.radius, ls.height, ls.stage, ls.a], 1), np.stack([ls.drop, ls.white, hf, ls.lean], 1)], 1
        )
        g.ls = wp.array(q.astype("f4"), dtype=vec4, device=DEV)
        return g, ls

    def at(self, t: float) -> wp.Mesh:
        if self.flip == 0.0:
            # which way round the triangles lie: at half height the outside of the face looks towards the city
            self.flip = 1.0
            _ = self.at(float(plan25.CUTS[self.name].last))
            i = self.index.numpy().reshape(-1, 3)
            i = i[((self.nx // 2) * (self.nu - 1) + int(np.searchsorted(self.u, 13.0))) * 2]
            a, b, c = self.p.numpy()[i]
            n = np.cross(b - a, c - a)
            self.flip = 1.0 if n[:2] @ (np.array(plan25.C0) - a[:2]) > 0 else -1.0
        self.now = self.geo(t)[0]
        _ = wp.launch(_grid, dim=self.nx * self.nu, inputs=[self.now, self.p, self.a, self.b], device=DEV)
        _ = wp.launch(_norm, dim=self.nx * self.nu, inputs=[self.p, self.nx, self.nu, self.n], device=DEV)
        if self._mesh is None:
            self._mesh = wp.Mesh(points=wp.clone(self.p), indices=self.index)
        else:
            wp.copy(self._mesh.points, self.p)
            self._mesh.refit()
        return self._mesh

# ================================================================ 2  light on the water
@wp.struct
class Eye:
    view: wp.mat44f = wp.mat44f()
    focal: float = 0.0
    width: int = 0
    height: int = 0
    cx: float = 0.0
    cy: float = 0.0
    sun: wp.vec3f = wp.vec3f()
    fp: float = 0.0
    seed: int = 0
    flip: float = 0.0

@wp.func
def env(t: wp.Texture2D, d: wp.vec3f):
    u = 0.5 + wp.atan2(d[0], d[1]) * 0.15915494
    v = 1.0 - (wp.asin(wp.clamp(d[2], -1.0, 1.0)) * 57.29578 - EL_) / (90.0 - EL_)
    c = wp.texture_sample(t, vec2(u, wp.clamp(v, 0.002, 0.985)), dtype=vec4)
    return vec3(c[0], c[1], c[2])

@wp.func
def air(p: wp.vec3f, eye: wp.vec3f, sun: wp.vec3f, c: wp.vec3f):
    """the air of the city between the water and us: same numbers as empire_base.air()"""
    d = p - eye
    cd = wp.length(d)
    v = d * (1.0 / cd)
    far = cd * (cd * 1.2 / (cd + 550.0))
    z0 = wp.max(p[2], 0.0)
    z1 = wp.max(eye[2], 0.0)
    e0 = wp.exp(-z0 / 38.0)
    e1 = wp.exp(-z1 / 38.0)
    dz = wp.abs(z1 - z0)
    mist = wp.smoothstep(0.5, 3.0, dz)
    av = mist * wp.abs(e0 - e1) * 38.0 / wp.max(dz, 0.5) + (1.0 - mist) * e0
    f = 1.0 - wp.exp(-far * (0.78 / 8200.0 + av / 1500.0))
    s2 = wp.normalize(vec3(sun[0], sun[1], 0.0))
    az = wp.dot(wp.normalize(vec3(v[0], v[1], 0.0)), s2)
    w = 0.16 + 0.55 * wp.smoothstep(-0.4, 1.0, az)
    hz = wp.lerp(vec3(0.72, 0.80, 0.80), vec3(1.10, 0.86, 0.58), w)
    gl = wp.pow(wp.max(wp.dot(v, sun), 0.0), 6.0)
    hz = wp.lerp(hz, vec3(1.5, 1.1, 0.70), gl * 0.35)
    col = wp.lerp(wp.lerp(vec3(0.230, 0.455, 0.780), vec3(1.10, 0.86, 0.58), w * 0.6), hz, wp.smoothstep(0.28, 0.94, f))
    f = wp.min(f, 0.985)
    return vec4(c[0] * (1.0 - f) + col[0] * f, c[1] * (1.0 - f) + col[1] * f, c[2] * (1.0 - f) + col[2] * f, f)

@wp.func
def inside(m: wp.uint64, p: wp.vec3f, ls: wp.vec3f, flip: float):
    """metres of water between p and the sun (flip: the sign that turns the normals of the mesh out of the water)"""
    o = p
    s = wp.float32(0.0)
    t = wp.float32(0.0)
    q = wp.mesh_query_ray(m, o, ls, 2600.0)
    if not q.result:
        return 900.0
    for _k in range(5):
        if wp.dot(q.normal, ls) * flip > 0.0:
            s += q.t
        t += q.t + 0.6
        o = o + ls * (q.t + 0.6)
        q = wp.mesh_query_ray(m, o, ls, wp.max(2600.0 - t, 1.0))
        if not q.result:
            break
    return s

@wp.func
def vein(sd: int, x: float, s: float, c: float, run: float, hw: float, fp: float, many: float):
    """lines of foam that wander up the wall and never close to loops. c: metres between two lines, run: metres in
    which a line sways, hw: half its width, many: share of the lines that are there"""
    v = x / c + 0.42 * nz(sd, x / c * 0.45, s / run, 1.0) + 0.16 * nz(sd + 1, x / c * 0.9, s / (run * 0.36), 2.0)
    k = wp.floor(v)
    r = wp.rand_init(sd, int(k) + 9000)
    a = wp.randf(r)
    b = wp.randf(r)
    e = wp.abs(v - k - 0.5) * c
    q = nz(sd + 2, k * 7.31, s / (run * 0.42), 3.0) * 1.5 + 0.36
    w0 = hw * (0.45 + 1.1 * b) * wp.clamp(q + 0.35, 0.12, 1.3)
    w = wp.max(w0, fp * 0.62)
    return (
        wp.smoothstep(w * 1.25, w * 0.35, e)
        * wp.min(w0 / w, 1.0)
        * wp.smoothstep(many + 0.10, many - 0.10, a)
        * wp.smoothstep(-0.05, 0.35, q)
    )

@wp.kernel(module="unique", enable_backward=False)
def _trace(
    m: wp.uint64,
    e: Eye,
    ns: wp.array[wp.vec3f],
    arr: wp.array[wp.vec4f],
    bs: wp.array[wp.vec4f],
    ps: wp.array[wp.vec3f],
    tri_: wp.array[int],
    gp: wp.array2d[wp.vec4f],
    gn: wp.array2d[wp.vec4f],
    ga: wp.array2d[wp.vec4f],
    gb: wp.array2d[wp.vec4f],
    gl: wp.array2d[wp.vec4f],
):
    """what the ray of every pixel meets: place, normal, coordinates on the water; metres of water towards the sun;
    sun and sky that reach the place"""
    y, x = wp.tid()
    rs = wp.rand_init(e.seed, y * e.width + x)
    eye = vec3(e.view[0, 3], e.view[1, 3], e.view[2, 3])
    gp[y, x] = vec4(0.0, 0.0, 0.0, -1.0)
    px = (float(x) + wp.randf(rs) - e.cx) / e.focal
    py = (e.cy - float(y) - wp.randf(rs)) / e.focal
    dw = e.view * vec4(px, py, -1.0, 0.0)
    d = wp.normalize(vec3(dw[0], dw[1], dw[2]))
    q = wp.mesh_query_ray(m, eye, d, 20000.0)
    if not q.result:
        return
    a = tri_[q.face * 3]
    b = tri_[q.face * 3 + 1]
    c = tri_[q.face * 3 + 2]
    w1 = q.u
    w2 = q.v
    w3 = 1.0 - w1 - w2
    p = ps[a] * w1 + ps[b] * w2 + ps[c] * w3
    n = wp.normalize(ns[a] * w1 + ns[b] * w2 + ns[c] * w3)
    if wp.dot(n, d) > 0.0:
        n = -n
    ex = wp.normalize(wp.cross(vec3(0.0, 0.0, 1.0), n))
    ey = wp.normalize(wp.cross(n, ex))
    items = e.sun
    nl0 = wp.dot(n, items)
    thick = inside(m, p - n * 10.0 + (ex * wp.randn(rs) + ey * wp.randn(rs)) * 13.0, items, e.flip) + 4.0
    lit = wp.float32(0.0)
    wet = wp.float32(0.0)
    if nl0 > -0.15:
        ls = wp.normalize(items + vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)) * 0.022)
        qs = wp.mesh_query_ray(m, p + n * 3.0, ls, 2600.0)
        if not qs.result:
            lit = 1.0
        else:
            wet = 0.30 * wp.exp(-inside(m, p + n * 3.0 + ls * (qs.t + 0.6), ls, e.flip) / 90.0)
    ao = wp.float32(0.0)
    hol = wp.float32(0.0)
    for _k in range(3):
        r1 = wp.randf(rs) * 6.2832
        r2 = wp.sqrt(wp.randf(rs))
        dl = wp.normalize(ex * (r2 * wp.cos(r1)) + ey * (r2 * wp.sin(r1)) + n * wp.sqrt(wp.max(1.0 - r2 * r2, 0.0)))
        qa = wp.mesh_query_ray(m, p + n * 2.5, dl, 520.0)
        if not qa.result:
            ao += 0.3333 * (0.35 + 0.65 * wp.smoothstep(-0.3, 0.6, dl[2]))
            hol += 0.3333
        else:
            hol += 0.3333 * wp.smoothstep(10.0, 220.0, qa.t)
    gp[y, x] = vec4(p[0], p[1], p[2], q.t)
    gn[y, x] = vec4(n[0], n[1], n[2], thick)
    ga[y, x] = arr[a] * w1 + arr[b] * w2 + arr[c] * w3
    gb[y, x] = bs[a] * w1 + bs[b] * w2 + bs[c] * w3
    gl[y, x] = vec4(lit, ao, hol, wet)

@wp.kernel(module="unique", enable_backward=False)
def _shade(
    gs: Geo,
    e: Eye,
    dull: wp.Texture2D,
    gp: wp.array2d[wp.vec4f],
    gn: wp.array2d[wp.vec4f],
    ga: wp.array2d[wp.vec4f],
    gb: wp.array2d[wp.vec4f],
    gls: wp.array2d[wp.vec4f],
    out: wp.array2d[wp.vec4f],
    zs: wp.array2d[float],
    wgt: float,
    view: int,
):
    y, x = wp.tid()
    g0 = gp[y, x]
    if g0[3] < 0.0:
        return
    eye = vec3(e.view[0, 3], e.view[1, 3], e.view[2, 3])
    p = vec3(g0[0], g0[1], g0[2])
    dist = g0[3]
    d = wp.normalize(p - eye)
    g1 = gn[y, x]
    n = vec3(g1[0], g1[1], g1[2])
    thick = g1[3]
    at = ga[y, x]
    bt = gb[y, x]
    gl_ = gls[y, x]
    lit = gl_[0] + gl_[3]
    dry = gl_[0]
    ao = gl_[1]
    hol = gl_[2]
    zs[y, x] = wp.min(zs[y, x], dist)
    xs = at[0]
    sm = at[1]
    s = at[2]
    wt = wp.clamp(at[3], 0.0, 1.0)
    h = bt[0]
    up = bt[2]
    fold = bt[3]
    g = wp.clamp(h / 650.0, 0.0, 1.0)
    fp = dist / e.focal * e.fp
    cosv = wp.max(-wp.dot(n, d), 0.03)
    fs = fp / wp.max(cosv, 0.25)
    xw = bent(xs, sm)
    sa = s * h * 1.45 - gs.climb * 0.8  # sa: way along the water in true metres
    ex = wp.normalize(wp.cross(vec3(0.0, 0.0, 1.0), n))
    ey = wp.normalize(wp.cross(n, ex))
    h0 = wp.float32(0.0)
    hx = wp.float32(0.0)
    hy = wp.float32(0.0)
    for k in range(3):  # fine relief: threads that run up, ripples across them
        dx = 0.0
        dy = 0.0
        if k == 1:
            dx = 2.0
        if k == 2:
            dy = 2.0
        xx = xw + dx
        ss_ = sm + dy
        s2 = sa + dy
        bx = (xs + dx) * 0.94 - s2 * 0.34 + 22.0 * nz(66, (xs + dx) / 85.0, s2 / 85.0, 1.0)
        by = (xs + dx) * 0.34 + s2 * 0.94 + 16.0 * nz(67, (xs + dx) / 70.0, s2 / 70.0, 4.0)
        hh = (
            9.0 * nz(68, bx / 120.0, by / 62.0, gs.w * 0.5)
            + 1.7 * rdg(nz(61, xx / 17.0, ss_ / 80.0, 1.0), 2.0) * wp.smoothstep(17.0, 5.0, fs)
            + 3.4 * fbm(63, vec3(bx / 58.0, by / 19.0, gs.w * 0.7), 3) * wp.smoothstep(24.0, 6.0, fs)
            + 0.55 * fbm(64, vec3(bx / 14.0, by / 6.5, gs.w), 2) * wp.smoothstep(6.0, 2.0, fs)
            + wt * 5.0 * billow(65, vec3((xs + dx) / 27.0, s2 / 24.0, gs.w), 3)
        )
        if k == 0:
            h0 = hh
        if k == 1:
            hx = (hh - h0) / 2.0
        if k == 2:
            hy = (hh - h0) / 2.0
    calm = wp.smoothstep(-0.02, -0.16, s)
    hx = hx * (1.0 - 0.62 * calm)
    hy = hy * (1.0 - 0.62 * calm)
    nb = wp.normalize(n - ex * (hx * 0.8) - ey * (hy * 0.8))
    ls = e.sun
    ndl = wp.dot(nb, ls)
    nl0 = wp.dot(n, ls)
    # ---- water
    t = vec3(wp.exp(-thick * 0.0165), wp.exp(-thick * 0.0043), wp.exp(-thick * 0.0030))
    through = wp.smoothstep(0.30, -0.20, nl0) * wp.smoothstep(0.30, 0.72, up)
    gl = wp.cw_mul(t, vec3(0.60, 1.16, 1.02)) * through
    body = wp.lerp(
        vec3(0.0014, 0.021, 0.098),
        vec3(0.0045, 0.098, 0.310),
        wp.smoothstep(0.0, 0.85, up + 0.25 * nz(71, xs / 260.0, sm / 300.0, 1.0)),
    ) * (0.42 + 0.85 * ao)
    silk = 0.72 * fbm(74, vec3(xw / 30.0, sm / 330.0, 2.0), 4) + 0.38 * fbm(75, vec3(xs / 170.0, sm / 240.0, 5.0), 3)
    body = body * wp.clamp(1.0 + 1.15 * silk, 0.35, 1.9)
    front_ = (
        vec3(0.004, 0.082, 0.140)
        * (0.50 + 0.50 * gs.white)
        * wp.clamp(1.0 + 0.9 * silk, 0.4, 1.8)
        * ((0.20 + 1.25 * wp.pow(wp.max(nl0 * 0.45 + ndl * 0.55, 0.0), 1.25)) * lit * wp.smoothstep(-0.05, 0.12, nl0))
    )
    fr = 0.02 + 0.98 * wp.pow(1.0 - wp.clamp(-wp.dot(nb, d), 0.0, 1.0), 5.0)
    fr = wp.min(fr * 1.15 + 0.018, 1.0)
    rr = d - nb * (2.0 * wp.dot(d, nb))
    rr = wp.normalize(vec3(rr[0], rr[1], wp.abs(rr[2]) + 0.03))
    mir = env(dull, rr) * (0.35 + 0.65 * ao)
    hv = wp.normalize(ls - d)
    sp_ = (
        wp.pow(wp.max(wp.dot(nb, hv), 0.0), 300.0)
        * 0.30
        * lit
        * wp.smoothstep(-0.02, 0.10, nl0)
        * (0.10 + 0.90 * gs.white)
        * wp.smoothstep(0.30, 0.75, s)
    )
    thin = (
        wp.smoothstep(
            0.40
            + 0.16 * (1.0 - gs.white)
            + 0.30 * nz(72, xw / 70.0, sm / 700.0, 3.0)
            + 0.17 * nz(73, xw / 25.0, sm / 420.0, 5.0),
            1.02,
            s + 0.05 * fold,
        )
        * wp.smoothstep(0.30, 0.62, up)
        * (1.0 - 0.75 * through)
    )
    thin = thin * wp.clamp(0.92 + 1.1 * silk, 0.25, 1.35)
    gl2 = (
        (
            vec3(0.010, 0.315, 0.400) * thin * (0.30 + 0.70 * lit * wp.smoothstep(-0.1, 0.5, nl0) + 0.35 * ao)
            + vec3(0.17, 0.43, 0.40) * wp.pow(thin, 3.0) * (0.25 + 0.60 * lit)
        )
        * (0.30 + 0.70 * gs.white)
        * wp.smoothstep(0.22, 0.90, g)
    )
    col = (
        (body + front_ + gl * (0.55 + 0.62 * fold) + gl2) * (1.0 - fr)
        + mir * fr * (1.0 - 0.35 * calm)
        + vec3(1.0, 0.86, 0.66) * sp_ * (1.0 - calm)
    )
    col = wp.lerp(col, vec3(0.022, 0.066, 0.170) * (0.7 + 0.5 * ao) + mir * fr * 0.45, calm * 0.75)
    # ---- foam: lines drawn out along the water, a net at the foot, white where it breaks
    pat = wp.smoothstep(-0.25, 0.45, nz(81, xs / 290.0, sm / 520.0, 2.0) + 0.45 * nz(82, xs / 88.0, sm / 240.0, 4.0))
    hi = wp.smoothstep(0.55, 1.0, s) * gs.ls[0, 1][1]
    lo_ = wp.smoothstep(0.22, 0.0, s) * wp.smoothstep(-0.24, -0.02, s)
    dn = (
        (0.16 + 0.52 * pat + 0.55 * hi + 0.55 * lo_)
        * wp.smoothstep(0.0, 0.35, g + 0.25)
        * wp.smoothstep(-0.45, -0.04, s)
    )
    bk = 0.55 + 0.75 * fbm(83, vec3(xs / 19.0, sm / 27.0, 1.0), 3) + 0.55 * nz(84, xs / 64.0, sm / 110.0, 6.0)
    fw = wp.smoothstep(0.45, 0.95, gs.white)
    f = vein(91, xw, sm, 74.0, 560.0, 2.1 * bk * (0.4 + dn), fs, (0.26 + 0.5 * dn) * fw) * (0.34 + 0.20 * gs.white)
    f = wp.max(
        f,
        vein(94, xw + 30.0, sm, 41.0, 380.0, 1.6 * bk * (0.4 + dn), fs, (0.15 + 0.7 * dn) * fw)
        * (0.32 + 0.34 * gs.white),
    )
    f = wp.max(
        f,
        vein(97, xw, sm + 90.0, 20.0, 230.0, 1.0 * bk * (0.3 + dn), fs, 0.9 * dn * fw)
        * (0.28 + 0.34 * gs.white)
        * wp.smoothstep(0.30, 0.8, dn),
    )
    f = f * (0.25 + 0.75 * wp.smoothstep(0.45, 1.0, g)) * wp.smoothstep(0.12, 0.45, g) * wp.smoothstep(-0.02, 0.05, s)
    fz = (
        0.5
        + 0.62 * nz(95, xs / 46.0, sa / 40.0, gs.w * 0.6)
        + 0.42 * nz(96, xs / 17.0, sa / 15.0, gs.w * 0.9)
        + 0.28 * nz(98, xs / 6.5, sa / 6.0, gs.w * 1.4)
    )
    f = wp.max(
        f, wp.smoothstep(-0.04, 0.24, lo_ * (0.08 + 0.62 * wp.smoothstep(0.45, 1.0, g)) - 0.10 - fz * 0.92) * 0.85
    )
    speck = (
        fw
        * wp.smoothstep(0.10, 0.42, fbm(99, vec3(xs / 15.0, sm / 36.0, 3.0), 3) + 0.55 * dn - 0.40)
        * 0.60
        * wp.smoothstep(0.35, 0.95, dn)
    )
    f = wp.clamp(wp.max(f, speck), 0.0, 1.0)
    # the bore: a thin torn line of white under the crest that is pulled to shreds while the wall grows
    if gs.bore > 0.001:
        bz = (
            0.5
            + 0.62 * nz(85, xs / 120.0, sm / 46.0, gs.w * 3.0)
            + 0.42 * nz(86, xs / 37.0, sm / 17.0, gs.w * 5.0)
            + 0.34 * nz(87, xs / 12.0, sm / 7.0, gs.w * 7.0)
        )
        wob = 0.050 * nz(88, xs / 260.0, gs.w * 1.2, 3.0) + 0.030 * nz(89, xs / 75.0, gs.w * 2.0, 9.0)
        wid = 0.5 + 0.9 * nz(90, xs / 190.0, gs.w, 5.0)
        s2s = s + wob
        ln = wp.smoothstep(0.93 - 0.13 * wp.clamp(wid, 0.15, 1.0), 0.965, s2s) * wp.smoothstep(
            1.035, 0.985, s2s
        ) + 0.42 * wp.smoothstep(0.60, 0.93, s2s) * wp.smoothstep(1.03, 0.97, s2s)
        f = wp.max(
            f,
            wp.smoothstep(-0.10, 0.24, wp.min(ln, 1.0) * (0.14 + 0.58 * gs.bore) - 0.05 - bz * 0.96)
            * wp.smoothstep(0.0, 0.2, gs.bore)
            * 0.94,
        )
    wn = wp.smoothstep(0.18, 0.55, wt + 0.42 * fbm(101, vec3(xw / 42.0, sm / 70.0, gs.w * 0.4), 3))
    f = wp.max(f * (0.86 - 0.1 * fr), wn)
    foam = (
        (vec3(1.0, 0.88, 0.70) * (1.05 * dry) + vec3(0.30, 0.92, 0.96) * (1.05 * gl_[3]))
        * (wp.clamp(ndl * 0.70 + 0.30, 0.0, 1.0) * wp.smoothstep(-0.12, 0.05, nl0))
        + vec3(0.30, 0.45, 0.70) * (0.68 * ao * hol + 0.17)
        + wp.cw_mul(t, vec3(0.80, 0.95, 0.88)) * (through * 0.50)
    )
    f = wp.clamp(f, 0.0, 1.0)
    milk = f * 0.4 + 0.35 * wp.smoothstep(0.5, 1.1, dn) * (1.0 - wn)
    col = wp.lerp(col, col + vec3(0.02, 0.085, 0.095) * (0.3 + ao), milk)
    col = wp.lerp(col, foam, f)
    if view == 1:
        col = vec3(lit, ao, hol)
    if view == 2:
        col = t * through
    if view == 3:
        col = vec3(0.5 + 0.5 * n[0], 0.5 + 0.5 * n[1], 0.5 + 0.5 * n[2]) * (0.3 + 0.7 * wp.max(-wp.dot(nb, d), 0.0))
    if view == 4:
        col = vec3(wt, f, s)
    c4 = air(p, eye, ls, col)
    r_ = wp.sqrt(p[0] * p[0] + (p[1] - 2200.0) * (p[1] - 2200.0))
    al = wp.smoothstep(gs.rin + 6.0, gs.rin + 150.0, r_ + 42.0 * nz(111, xs / 60.0, sm / 60.0, 1.0))
    al = wp.max(al, wp.smoothstep(6.0, 26.0, p[2]))
    out[y, x] = out[y, x] + vec4(c4[0] * al, c4[1] * al, c4[2] * al, al) * wgt

# ================================================================ 3  broken water
@wp.struct
class Box:
    """a box round the city in cylinder coordinates: angle, distance from the centre, height"""

    th0: float = 0.0
    dth: float = 0.0
    r0: float = 0.0
    z0: float = 0.0
    c: float = 0.0
    n0: int = 0
    n1: int = 0
    n2: int = 0

@wp.func
def into(b: Box, p: wp.vec3f):
    x = p[0]
    y = p[1] - 2200.0
    th = wp.atan2(y, x) - b.th0
    if th < -3.14159:
        th += 6.2831853
    if th > 3.14159:
        th -= 6.2831853
    return vec3(th / b.dth, (wp.sqrt(x * x + y * y) - b.r0) / b.c, (p[2] - b.z0) / b.c)

@wp.kernel(module="unique", enable_backward=False)
def _tips(g: Geo, k: int, u: wp.array[float], out: wp.array3d[wp.vec4f]):
    i, j = wp.tid()
    xi = float(i) / float(out.shape[1] - 1)
    v = u[j]
    if j == 0:
        v = wp.lerp(5.9, 8.75, wp.smoothstep(0.45, 0.70, lateral(g, xi, 0)[2]))
    m = skin(g, xi, v, 0)
    out[k, i, j] = vec4(m[0, 0], m[0, 1], m[0, 2], m[2, 1])

@wp.kernel(module="unique", enable_backward=False)
def _splat(
    cs: wp.array[wp.vec4f],
    ds: wp.array[wp.vec4f],
    b: Box,
    hard: wp.array3d[float],
    soft: wp.array3d[float],
    off: wp.array3d[wp.vec4f],
    fine: wp.array3d[float],
):
    """balls: cs centre and radius ; ds way since birth and density (below zero: mist, above two: the foot, with finer
    teeth)"""
    i = wp.tid()
    c = cs[i]
    rs = c[3]
    d = ds[i]
    dn = float(d[3])
    fi = dn > 1.5
    if dn == 0.0:
        return
    if fi:
        dn = dn - 2.0
    p = vec3(c[0], c[1], c[2])
    q = into(b, p)
    rr = b.r0 + q[1] * b.c
    ex = rs / (rr * b.dth) + 1.0
    e = rs / b.c + 1.0
    o = vec3(d[0], d[1], d[2])
    if (
        q[0] < -ex
        or q[0] > float(b.n0) + ex
        or q[1] < -e
        or q[1] > float(b.n1) + e
        or q[2] < -e
        or q[2] > float(b.n2) + e
    ):
        return
    for x in range(wp.max(int(q[0] - ex), 0), wp.min(int(q[0] + ex) + 1, b.n0)):
        th = b.th0 + (float(x) + 0.5) * b.dth
        ct = wp.cos(th)
        st = wp.sin(th)
        for y in range(wp.max(int(q[1] - e), 0), wp.min(int(q[1] + e) + 1, b.n1)):
            r = b.r0 + (float(y) + 0.5) * b.c
            xs = r * ct - p[0]
            ys = 2200.0 + r * st - p[1]
            h = xs * xs + ys * ys
            if h > rs * rs:
                continue
            for z in range(wp.max(int(q[2] - e), 0), wp.min(int(q[2] + e) + 1, b.n2)):
                zz = b.z0 + (float(z) + 0.5) * b.c - p[2]
                far = wp.sqrt(h + zz * zz) / rs
                if far >= 1.0:
                    continue
                if dn > 0.0:
                    v = wp.smoothstep(1.0, 0.42, far)
                    _ = wp.atomic_max(hard, x, y, z, v * wp.min(dn, 1.0))
                    w = v * v
                    if fi:
                        _ = wp.atomic_max(fine, x, y, z, v)
                    _v = wp.atomic_add(off, x, y, z, vec4(o[0] * w, o[1] * w, o[2] * w, w))
                else:
                    v = 1.0 - far * far
                    v = v * v
                    _ = wp.atomic_add(soft, x, y, z, -dn * v)
                    w = v * 0.10
                    _v = wp.atomic_add(off, x, y, z, vec4(o[0] * w, o[1] * w, o[2] * w, w))

@wp.kernel(module="unique", enable_backward=False)
def _join(
    hard: wp.array3d[float],
    soft: wp.array3d[float],
    off: wp.array3d[wp.vec4f],
    fine: wp.array3d[float],
    ext: wp.array3d[float],
    k: float,
    ks: float,
):
    x, y, z = wp.tid()
    o = off[x, y, z]
    w = wp.max(o[3], 1e-5)
    off[x, y, z] = vec4(o[0] / w, o[1] / w, o[2] / w, wp.where(fine[x, y, z] > 0.0, -hard[x, y, z], hard[x, y, z]))
    s = wp.max(hard[x, y, z] - 0.38, 0.0) * 1.6
    ext[x, y, z] = s * k + soft[x, y, z] * ks

@wp.func
def tri4(arr: wp.array3d[wp.vec4f], q: wp.vec3f):
    x = wp.clamp(q[0] - 0.5, 0.0, float(arr.shape[0]) - 1.001)
    y = wp.clamp(q[1] - 0.5, 0.0, float(arr.shape[1]) - 1.001)
    z = wp.clamp(q[2] - 0.5, 0.0, float(arr.shape[2]) - 1.001)
    i = int(x)
    j = int(y)
    k = int(z)
    a = x - float(i)
    b = y - float(j)
    c = z - float(k)
    return (
        (arr[i, j, k] * (1.0 - c) + arr[i, j, k + 1] * c) * (1.0 - b)
        + (arr[i, j + 1, k] * (1.0 - c) + arr[i, j + 1, k + 1] * c) * b
    ) * (1.0 - a) + (
        (arr[i + 1, j, k] * (1.0 - c) + arr[i + 1, j, k + 1] * c) * (1.0 - b)
        + (arr[i + 1, j + 1, k] * (1.0 - c) + arr[i + 1, j + 1, k + 1] * c) * b
    ) * a

@wp.kernel(module="unique", enable_backward=False)
def _toward(ext: wp.array3d[float], b: Box, ls: wp.vec3f, n: int, h0: float, grow: float, out: wp.array3d[float]):
    """how much white lies between a place and the light"""
    x, y, z = wp.tid()
    th = b.th0 + (float(x) + 0.5) * b.dth
    r = b.r0 + (float(y) + 0.5) * b.c
    p = vec3(r * wp.cos(th), 2200.0 + r * wp.sin(th), b.z0 + (float(z) + 0.5) * b.c)
    s = wp.float32(0.0)
    h = float(h0)
    for _k in range(n):
        p = p + ls * h
        q = into(b, p)
        if q[0] < 0.0 or q[1] < 0.0 or q[2] < 0.0 or q[0] > float(b.n0) or q[1] > float(b.n1) or q[2] > float(b.n2):
            break
        s += tri(ext, q) * h
        h *= grow
    out[x, y, z] = s

@wp.func
def heap(off: wp.array3d[wp.vec4f], p: wp.vec3f, q: wp.vec3f, w: float, oct: int):
    """density of broken water at p: the balls, eaten away by a noise that travels with them"""
    a = tri4(off, q)
    r = wp.abs(a[3])
    sc = wp.where(a[3] < 0.0, 2.1, 1.0)
    if r < 0.02:
        return 0.0
    m = vec3(p[0] - a[0], p[1] - a[1], (p[2] - a[2]) / (1.05 + wp.min(wp.max(-a[2], 0.0) / 150.0, 2.2))) * sc
    e = (
        1.0
        - 0.66 * billow(201, m * (1.0 / 38.0) + vec3(0.0, 0.0, w * 0.5), oct)
        - 0.34 * wp.clamp(0.5 + 1.25 * fbm(209, vec3(m[0] / 24.0, m[1] / 24.0, m[2] / 52.0 - w * 0.6), oct), 0.0, 1.0)
    )
    return wp.smoothstep(0.0, 0.22, r * 1.06 - 0.05 - 0.74 * e)

@wp.kernel(module="unique", enable_backward=False)
def _cloud(
    e: Eye,
    g: Geo,
    b: Box,
    off: wp.array3d[wp.vec4f],
    soft: wp.array3d[float],
    tss: wp.array3d[float],
    tus: wp.array3d[float],
    zs: wp.array2d[float],
    out: wp.array2d[wp.vec4f],
    zws: wp.array2d[float],
    step_: float,
    kh: float,
    ks: float,
):
    y, x = wp.tid()
    rs = wp.rand_init(e.seed + 5, y * e.width + x)
    eye = vec3(e.view[0, 3], e.view[1, 3], e.view[2, 3])
    dw = e.view * vec4((float(x) + 0.5 - e.cx) / e.focal, (e.cy - float(y) - 0.5) / e.focal, -1.0, 0.0)
    d = wp.normalize(vec3(dw[0], dw[1], dw[2]))
    ls = e.sun
    far = zs[y, x]
    # way into and out of the ring
    ox = eye[0]
    oy = eye[1] - 2200.0
    a = d[0] * d[0] + d[1] * d[1]
    hb = ox * d[0] + oy * d[1]
    c0 = ox * ox + oy * oy - b.r0 * b.r0
    r1 = b.r0 + float(b.n1) * b.c
    c1 = ox * ox + oy * oy - r1 * r1
    t = (-hb + wp.sqrt(wp.max(hb * hb - a * c0, 0.0))) / a
    te = (-hb + wp.sqrt(wp.max(hb * hb - a * c1, 0.0))) / a
    z1 = b.z0 + float(b.n2) * b.c
    if d[2] > 1e-5:
        te = wp.min(te, (z1 - eye[2]) / d[2])
    if d[2] < -1e-5:
        te = wp.min(te, (b.z0 - eye[2]) / d[2])
    te = wp.min(te, far)
    t = t + wp.randf(rs) * step_
    tr = wp.float32(1.0)
    col = vec3(0.0, 0.0, 0.0)
    zw = wp.float32(0.0)
    ww = wp.float32(0.0)
    cs = wp.dot(d, ls)
    ph0 = 0.62 * hg(cs, 0.55) + 0.38
    ph1 = 0.62 * hg(cs, 0.25) + 0.38
    for _k in range(420):
        if t >= te or tr < 0.012:
            break
        p = eye + d * t
        q = into(b, p)
        if q[0] < 0.0 or q[0] > float(b.n0):
            break
        sf = tri(soft, q)
        h = heap(off, p, q, g.w, 5)
        st_ = step_
        if sf > 0.0008:  # mist: up in the wind it is drawn out into long veils, at the foot it stands in soft clouds
            oo = tri4(off, q)
            m = vec3(p[0] - oo[0], p[1] - oo[1], p[2] - oo[2])
            hi = wp.smoothstep(170.0, 420.0, p[2])
            la = (m[0] * 0.914 + m[1] * 0.407) / 310.0
            lb = (m[1] * 0.914 - m[0] * 0.407) / 46.0
            v1 = fbm(205, vec3(la, lb, m[2] / 27.0), 4)
            v2 = fbm(207, vec3(m[0] / 70.0, m[1] / 70.0, m[2] / 120.0 + g.w * 0.3), 5)
            sf = sf * wp.lerp(
                wp.pow(wp.clamp(0.48 + 2.3 * v2, 0.0, 1.6), 1.6),
                wp.pow(wp.clamp(0.42 + 2.1 * v1, 0.0, 1.5), 2.0) * 1.5,
                hi,
            )
        ex = h * kh + sf * ks
        if ex > 1e-6:
            ts = tri(tss, q)
            tu = tri(tus, q)
            if h > 0.01:
                ts = (
                    ts * 0.85
                    + (
                        heap(off, p + ls * 6.0, into(b, p + ls * 6.0), g.w, 4) * 9.0
                        + heap(off, p + ls * 17.0, into(b, p + ls * 17.0), g.w, 3) * 18.0
                    )
                    * kh
                    * 1.25
                )
            s0 = wp.exp(-ts) * ph0 * 1.08 + 0.33 * wp.exp(-ts * 0.35) * ph1 + 0.10 * wp.exp(-ts * 0.12)
            sky = 0.22 + 0.78 * wp.exp(-tu * 0.55)
            c = (
                vec3(1.10, 0.90, 0.64) * s0
                + vec3(0.165, 0.420, 0.730) * (sky * 0.95)
                + vec3(0.02, 0.18, 0.27) * 0.55
                + vec3(0.10, 0.15, 0.18) * wp.smoothstep(230.0, 20.0, p[2])
            )
            ab = 1.0 - wp.exp(-ex * st_)
            w = tr * ab
            col = col + c * w
            zw += t * w
            ww += w
            tr *= 1.0 - ab
        elif h <= 0.0:
            st_ = step_ * 1.35
        t += st_
    if ww > 1e-5:
        zm = zw / ww
        c4 = air(eye + d * zm, eye, ls, col * (1.0 / ww))
        o = out[y, x]
        out[y, x] = vec4(
            o[0] * (1.0 - ww) + c4[0] * ww,
            o[1] * (1.0 - ww) + c4[1] * ww,
            o[2] * (1.0 - ww) + c4[2] * ww,
            o[3] * (1.0 - ww) + ww,
        )
        zws[y, x] = wp.where(ww > 0.5, zm, far)

LIFE: Final[tuple[float, float, float]] = (0.62, 0.95, 0.50)  # seconds of wave time a thread lives
KINDS: Final[str] = opt(sys.argv, "--kinds", "0123")
POUR: Final[float] = 1150.0
GS: Final[float] = 3000.0  # gravity of this sea: a wave of 900 metres that stands up in a second

@final
@dataclass(slots=True, frozen=True)
class Heaps:
    """n heaps of one kind: place on the crest line (0..1), moment of birth (wave time), where and how fast the water
    was there, how white, life (seconds of wave time), random numbers; the m balls of every heap: where in it, how large"""

    kind: int
    xi: F64
    w: F64
    p: F64
    v: F64
    wh: F64
    life: F64
    r: F64
    g: F64
    sub: F64
    sr: F64

class Flown(NamedTuple):
    """heaps on their way: centres, radii, density (below zero: mist), how far they have turned over"""

    x: F64
    rad: F64
    den: F64
    roll: F64

@final
class White:
    """all heaps of broken water of a set-up: born on lip, crest and foot, closed formula of wave time"""

    def __init__(self, w: Wave, n: tuple[int, int, int, int] = (9000, 13000, 8000, 6000)) -> None:
        self.wave: Wave = w
        nm = w.name
        a, b = plan25.CUTS[nm].first, plan25.CUTS[nm].last
        self.times: F64 = np.arange(a - 1.0, b + 2.51, 0.5)
        nt = len(self.times)
        self.nx: int = 768
        u: wp.array[float] = wp.array(np.array([8.75, 5.7, 15.7], "f4"), dtype=float, device=DEV)
        o: wp.array3d[wp.vec4f] = wp.zeros((nt, self.nx, 3), dtype=vec4, device=DEV)
        self.w: F64 = np.array([float(plan25.clock(nm, t)) for t in self.times])
        along = np.linspace(0, 1, self.nx)
        wh: list[F64] = []
        for k, t in enumerate(self.times):
            g, ls = w.geo(float(plan25.tau(t)))
            _ = wp.launch(_tips, dim=(self.nx, 3), inputs=[g, k, u, o], device=DEV)
            wh.append(np.interp(along, np.linspace(0, 1, len(ls.s)), ls.white * plan25.ss(0.12, 0.5, ls.a)))
        self.birth: F32 = o.numpy()
        self.wh: F64 = np.array(wh)
        full = np.linspace(0, 1, 2048)
        self.wf: F64 = np.array(
            [
                np.interp(along, full, plan25.ss(0.14, 0.62, plan25.state(nm, float(plan25.tau(t))).a))
                for t in self.times
            ]
        )
        self.sg: F64 = np.interp(along, full, plan25.state(nm, b).stage)
        self.now: F64 = np.zeros(self.birth.shape[1:])
        self.r: np.random.Generator = np.random.default_rng(sum(map(ord, nm)))
        self.heaps: list[Heaps] = [self.born(k, m) for k, m in enumerate(n)]
        self.total: int = sum(len(q.xi) * (q.sub.shape[1] + (q.kind < 2)) for q in self.heaps)
        self.colors: wp.array[wp.vec4f] = wp.zeros(self.total, dtype=vec4, device=DEV)
        self.data: wp.array[wp.vec4f] = wp.zeros(self.total, dtype=vec4, device=DEV)

    def born(self, kind: int, n: int) -> Heaps:
        """kind 0: falls from the lip, 1: rolls out from the foot, 2: mist off the crest, 3: mist that the foot pushes
        before it"""
        r = self.r
        life = (0.70, 1.2, 1.1, 1.6)[kind]
        g = np.linspace(0, 1, self.nx)
        br = plan25.ss(0.36, 0.66, self.sg)
        dn = (
            np.clip(br * (1 + 0.9 * plan25.wob(g * 110 - 55, 71, ((3.2, 0.8), (1.2, 0.6)))), 0.10, None),
            0.45 + 0.55 * br,
            0.25 + 0.75 * br,
            0.6 + 0.4 * br,
        )[kind]
        c: F64 = np.r_[0, np.cumsum((dn[1:] + dn[:-1]) / 2)]
        xi = np.interp(r.random(n), c / c[-1], g)
        on = self.w[np.argmax((self.wf if kind in (1, 3) else self.wh).max(1) > 0.03)]
        w0 = max(self.w[0] - life, on) if on > self.w[0] else self.w[0] - life
        w: F64 = w0 + (self.w[-1] - w0) * r.random(n)
        if kind == 0:
            xi = np.clip(xi + 0.006 * np.round(r.normal(0, 1.2, n)), 0, 1)
        v = np.interp(w, self.w, np.arange(len(self.w)))
        k = np.clip(v.astype(int), 0, len(self.w) - 2)
        f = (v - k)[:, None]
        i = np.clip((xi * (self.nx - 1)).astype(int), 0, self.nx - 2)
        h = (xi * (self.nx - 1) - i)[:, None]

        def at(kk: Ints) -> F64:
            return (
                self.birth[kk, i, (0, 2, 1, 2)[kind], :3] * (1 - h) + self.birth[kk, i + 1, (0, 2, 1, 2)[kind], :3] * h
            )

        p = at(k) * (1 - f) + at(k + 1) * f
        vs = (at(k + 1) - at(k)) / np.maximum(self.w[k + 1] - self.w[k], 1e-4)[:, None] * (w > self.w[0])[:, None]
        wh = (self.wf if kind in (1, 3) else self.wh)[k, i]
        m = (11, 9, 1, 1)[kind]
        u = r.normal(size=(n, m, 3))
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        u *= 0.66 * r.random((n, m, 1)) ** 0.33
        u[:, 0] = 0
        return Heaps(
            kind=kind,
            xi=xi,
            w=w,
            p=p,
            v=vs,
            wh=wh,
            life=life * r.uniform(0.75, 1.15, n),
            r=r.random((n, 6)),
            g=r.normal(size=(n, 3)),
            sub=u,
            sr=r.uniform(0.34, 0.56, (n, m)),
        )

    def way(self, q: Heaps, a: F64, u: F64, n: F64, tn: F64) -> Flown:
        """a: age (seconds of wave time), u: the same as a share of the life; n, tn: towards the city, along the ring"""
        p, v, r, g = q.p, q.v, q.r, q.g
        up = np.array([0, 0, 1.0])
        if q.kind == 0:
            v0 = n * (70 + 210 * r[:, 0:1]) + tn * g[:, :1] * 30 + up * (10 + 50 * r[:, 1:2])
            e = (1 - np.exp(-0.9 * a)) / 0.9
            i = np.clip((q.xi * (self.nx - 1)), 0, self.nx - 1.001)
            j = i.astype(int)
            h = (i - j)[:, None]
            x = self.now[j, 0, :3] * (1 - h) + self.now[j + 1, 0, :3] * h + v0 * e[:, None]
            x[:, 2] -= POUR * (a - e) / 0.9
            den = np.clip(1.20 - u * 1.05, 0, 1) * np.clip(a / 0.03, 0, 1) * plan25.ss(0.30, 0.50, self.now[j, 0, 3])
            return Flown(x, (11 + 24 * r[:, 2] ** 1.8) * (1 + 1.25 * u), den, a * (5 + 4 * r[:, 3]))
        if q.kind == 1:
            v0 = n * (210 + 330 * r[:, 0:1]) + tn * g[:, :1] * 60 + up * (60 + 200 * r[:, 1:2])
            e = (1 - np.exp(-2.1 * a)) / 2.1
            x = p + v0 * e[:, None]
            rad = (9 + 30 * r[:, 2] ** 2) * (0.8 + 2.2 * u)
            x[:, 2] = np.maximum(x[:, 2] - 60, 0) + rad * 0.36
            return Flown(x, rad, np.clip(1.10 - u * 1.10, 0, 1) * np.clip(a / 0.05, 0, 1), a * (3 + 3 * r[:, 3]))
        if q.kind == 2:
            wind = np.array([0.914, 0.407, 0.0])
            v0 = (
                v * 0.80
                + wind * (150 + 240 * r[:, 0:1])
                + n * (-60 + 110 * r[:, 3:4])
                + up * (30 + 190 * r[:, 1:2])
                + g * 26
            )
            e = (1 - np.exp(-1.7 * a)) / 1.7
            x = p + v0 * e[:, None]
            x[:, 2] -= GS * 0.10 * a * a
            rad = (20 + 38 * r[:, 2]) * (1 + 2.3 * u)
            den = (
                -(0.22 + 0.75 * r[:, 4] ** 2)
                * (1 - u) ** 1.4
                * np.clip(a / 0.04, 0, 1)
                * (30 / rad) ** 0.6
                * (1.0 if self.wave.name == "A" else 2.1 * plan25.behind(self.wave.name, p))
            )
            return Flown(x, rad, den, 0 * a)
        v0 = n * (260 + 420 * r[:, 0:1]) + tn * g[:, :1] * 70 + up * (30 + 260 * r[:, 1:2] ** 2)
        e = (1 - np.exp(-1.6 * a)) / 1.6
        x = p + v0 * e[:, None]
        rad = (24 + 44 * r[:, 2]) * (0.8 + 2.0 * u)
        x[:, 2] = np.maximum(x[:, 2], 0) + rad * 0.30
        den = -(0.26 + 0.62 * r[:, 4] ** 2) * (1 - u) ** 1.3 * np.clip(a / 0.06, 0, 1) * (40 / rad) ** 0.5
        return Flown(x, rad, den, 0 * a)

    def at(self, t: float) -> None:
        w = float(plan25.clock(self.wave.name, t))
        c_all: list[F64] = []
        ds: list[F64] = []
        v_ = np.interp(w, self.w, np.arange(len(self.w)))
        k_ = int(min(v_, len(self.w) - 2))
        self.now = self.birth[k_] * (1 - (v_ - k_)) + self.birth[k_ + 1] * (
            v_ - k_
        )  # where the lip stands at this moment
        for q in self.heaps:
            kd = q.kind
            a = w - q.w
            on = (a > 0) & (a < q.life) & (q.wh > 0.02)
            a = np.clip(a, 0, None)
            u = np.minimum(a / q.life, 1.0)
            p = q.p
            c = np.stack([p[:, 0], p[:, 1] - 2200.0], 1)
            n: F64 = -c / np.linalg.norm(c, axis=1, keepdims=True)
            n = np.c_[n, 0 * n[:, 0]]
            tn = np.stack([-n[:, 1], n[:, 0], 0 * n[:, 0]], 1)
            x, rad, den, roll = self.way(q, a, u, n, tn)
            am = plan25.WHITE[self.wave.name][kd in (1, 3)]
            den = (
                den
                * np.where(on & (q.r[:, 5] < (am if kd < 2 else 1.0)), 1, 0)
                * np.clip(q.wh * 1.4, 0, 1)
                * (str(kd) in KINDS)
                * (am if kd > 1 else 1.0)
            )
            cs, sn = np.cos(roll)[:, None], np.sin(roll)[:, None]
            o = q.sub
            f = (o * n[:, None]).sum(-1)
            z = o[..., 2]
            ls = (o * tn[:, None]).sum(-1)
            f, z = f * cs + z * sn, z * cs - f * sn
            y: F64 = (
                x[:, None]
                + (n[:, None] * f[..., None] + tn[:, None] * ls[..., None] + np.array([0, 0, 1.0]) * z[..., None])
                * rad[:, None, None]
            )
            rr = rad[:, None] * (q.sr if o.shape[1] > 1 else 1.0)
            rr = np.broadcast_to(rr, y.shape[:2]).copy()
            if o.shape[1] > 1:
                rr[:, 0] = rad * 0.72
            c_all.append(np.c_[y.reshape(-1, 3), rr.ravel()])
            ds.append(
                np.c_[
                    np.repeat(x - p, o.shape[1], 0),
                    np.repeat(np.where(den > 0, den + 2, den) if kd == 1 else den, o.shape[1]),
                ]
            )
            if kd < 2:
                c_all.append(np.c_[x, rad * 1.75])
                ds.append(np.c_[x - p, -den * (0.10, 0.13)[kd]])
        wp.copy(self.colors, wp.array(np.concatenate(c_all).astype("f4"), dtype=vec4, device=DEV))
        wp.copy(self.data, wp.array(np.concatenate(ds).astype("f4"), dtype=vec4, device=DEV))

    def draw(
        self,
        e: Eye,
        w: Wave,
        q: F64,
        out: wp.array2d[wp.vec4f],
        zs: wp.array2d[float],
        zw: wp.array2d[float],
        cell: float = 8.0,
        kh: float = 0.055,
        ks: float = 0.0016,
    ) -> None:
        """splats the balls into the box in front of this camera, lights them, draws them over the picture `out`.
        zw: where they stand"""
        m = q[:16].reshape(4, 4)
        hf = math.atan(q[17] / 2 / q[16] * WIDE) + 0.06
        d = -m[:3, 2]
        az = math.atan2(d[1], d[0])
        p = m[:3, 3] - np.array([0, 2200.0, 0])

        def rel(k: int, r: float) -> float:
            """angle round the city, from az, at which the edge of the picture meets the ring of radius r"""
            way = np.array([math.cos(az + k * hf), math.sin(az + k * hf)])
            b, c = float(p[:2] @ way), float(p[:2] @ p[:2] - r * r)
            at = p[:2] + way * (-b + math.sqrt(b * b - c))
            return (math.atan2(at[1], at[0]) - az + math.pi) % (2 * math.pi) - math.pi

        a0, a1 = (
            az + min(rel(-1, r) for r in (1250.0, 2000.0, 2900.0)),
            az + max(rel(1, r) for r in (1250.0, 2000.0, 2900.0)),
        )
        a1 = a1 - 2 * math.pi * math.floor((a0 + math.pi) / (2 * math.pi))
        # wide enough for the near and the far stretches of the ring
        a0 = a0 - 2 * math.pi * math.floor((a0 + math.pi) / (2 * math.pi))
        b = Box()
        b.th0 = a0
        b.c = cell
        b.dth = cell / 1950.0
        b.r0 = 1180.0
        b.z0 = -70.0
        b.n0, b.n1, b.n2 = int((a1 - a0) / b.dth) + 1, int(1650 / cell), int(1480 / cell)
        sh = (b.n0, b.n1, b.n2)

        def f() -> wp.array3d[float]:
            return wp.zeros(sh, dtype=float, device=DEV)

        hard, soft, fine, ext, ts, tu = f(), f(), f(), f(), f(), f()
        off: wp.array3d[wp.vec4f] = wp.zeros(sh, dtype=vec4, device=DEV)
        _ = wp.launch(_splat, dim=self.total, inputs=[self.colors, self.data, b, hard, soft, off, fine], device=DEV)
        _ = wp.launch(_join, dim=sh, inputs=[hard, soft, off, fine, ext, kh * 0.75, ks * 0.55], device=DEV)
        _ = wp.launch(_toward, dim=sh, inputs=[ext, b, vec3(*map(float, SUN)), 22, cell * 1.2, 1.13, ts], device=DEV)
        _ = wp.launch(_toward, dim=sh, inputs=[ext, b, vec3(0.0, 0.0, 1.0), 12, cell * 1.2, 1.25, tu], device=DEV)
        _ = wp.launch(
            kernel=_cloud,
            dim=(e.height, e.width),
            inputs=[e, w.now, b, off, soft, ts, tu, zs, out, zw, cell * 0.9, kh, ks],
            device=DEV,
        )

# ================================================================ 4  drops and threads
@wp.kernel(module="unique", enable_backward=False)
def _fly(
    ts: wp.array3d[wp.vec4f],
    wt: wp.array[float],
    wh: wp.array2d[float],
    now: wp.array2d[wp.vec4f],
    cdf: wp.array[float],
    kind: int,
    m: int,
    share: float,
    w: float,
    rate: float,
    life: float,
    w0: float,
    w1: float,
    veil: int,
    clean: wp.vec3f,
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    cs: wp.array[wp.vec4f],
):
    """drops in threads of m: a thread leaves one place of the crest within a short time, so its drops lie behind each
    other on the way of the water. kind 0: torn off by the wind, 1: thrown on when the wave stops, 2: hangs from the
    lip"""
    i = wp.tid()
    j = i // m
    op[i] = 0.0
    a = wp.rand_init(4001 + kind * 17, j)
    b = wp.rand_init(5003 + kind * 31, i)
    u = wp.randf(a)
    lo = wp.int32(0)
    hi = cdf.shape[0] - 1
    for k in range(11):
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid
        else:
            hi = mid
    xi = float(lo) / float(cdf.shape[0] - 1) + wp.randn(a) * 0.0008
    long_ = 0.05 + 0.20 * wp.randf(a)
    if kind == 1:
        long_ = 0.004 + 0.024 * wp.randf(a)
    if kind == 2:
        long_ = 0.02 + 0.09 * wp.randf(a)
    wb = w0 + (w1 - w0) * wp.randf(a) + long_ * wp.randf(b)
    age = w - wb
    lf = life * (0.55 + 0.6 * wp.randf(a))
    if age <= 0.0 or age > lf or wp.randf(a) > share:
        return
    n = wt.shape[0]
    k = wp.int32(0)
    for y in range(n - 1):
        if wt[y + 1] <= wb:
            k = y + 1
    k = wp.min(k, n - 2)
    f = wp.clamp((wb - wt[k]) / wp.max(wt[k + 1] - wt[k], 1e-5), 0.0, 1.0)
    x = wp.clamp(xi, 0.0, 0.9999) * float(ts.shape[1] - 1)
    g = int(x)
    h = x - float(g)
    c = wp.int32(1)
    if kind == 2:
        c = 0
    p0 = ts[k, g, c] * (1.0 - h) + ts[k, g + 1, c] * h
    p1 = ts[k + 1, g, c] * (1.0 - h) + ts[k + 1, g + 1, c] * h
    pb = p0 * (1.0 - f) + p1 * f
    vb = (p1 - p0) * (1.0 / wp.max(wt[k + 1] - wt[k], 1e-5))
    if wb < wt[0]:
        vb = vb * 0.0
    p = vec3(pb[0], pb[1], pb[2])
    vc = vec3(vb[0], vb[1], vb[2])
    on = wh[k, g]
    ax = vec3(-p[0], 2200.0 - p[1], 0.0)
    ax = wp.normalize(ax)
    up = vec3(0.0, 0.0, 1.0)
    tn = wp.cross(up, ax)
    r1 = wp.randn(a)
    r2 = wp.randn(a)
    r3 = wp.randf(a)
    r4 = wp.randf(a)
    q1 = vec3(wp.randn(b), wp.randn(b), wp.randn(b))
    gr = wp.float32(3000.0)
    dr = wp.float32(0.35)
    wd = vec3(0.0, 0.0, 0.0)
    v0 = vc
    tur = wp.float32(0.0)
    r = wp.float32(0.0)
    o = wp.float32(0.0)
    if kind == 0:
        v0 = vc * (0.72 + 0.2 * r3) + up * (40.0 + 230.0 * r4 * r4) + ax * (r1 * 60.0) + tn * (r2 * 60.0) + q1 * 5.0
        dr = 2.1
        wd = vec3(0.914, 0.407, 0.0) * (430.0 + 260.0 * r3) + up * (30.0 + 90.0 * r4)
        gr = 260.0
        tur = 1.0
        r = 0.50 + 0.9 * wp.pow(wp.randf(b), 3.0)
        o = 0.12
    if kind == 1:
        sp = wp.length(vc)
        v0 = (
            vc * (0.62 + 0.36 * r3)
            + ax * (sp * (0.10 * r4 - 0.03))
            + tn * (r1 * 0.22 * sp)
            + up * (r2 * 0.07 * sp)
            + q1 * (4.0 + 0.034 * sp)
        )
        dr = 0.55
        tur = 0.40
        r = 0.55 + 1.9 * wp.pow(wp.randf(b), 4.0)
        o = 0.15 * wp.smoothstep(420.0, 1000.0, sp)
    if kind == 0 and veil == 1:
        big = wp.pow(wp.randf(b), 700.0)
        p = p + ax * (wp.randn(b) * 20.0) + tn * (wp.randn(b) * 34.0) + up * (wp.randn(b) * 9.0 + 3.0)
        v0 = v0 + tn * (wp.randn(b) * 46.0) + ax * (wp.randn(b) * 34.0) + up * (wp.randn(b) * 34.0 - 20.0 * r4)
        wd = wd * (0.62 + 0.5 * wp.randf(b))
        tur = 1.7
        r = 0.34 + 0.30 * wp.randf(b) + 1.5 * big
        o = 0.040 + 0.44 * wp.smoothstep(0.04, 0.40, big)
        th = wp.atan2(pb[1] - 2200.0, pb[0])
        # clean: azimuth, half width, share: the sky behind her face
        o = o * (
            1.0
            - clean[2]
            * wp.smoothstep(clean[1], clean[1] * 0.55, wp.abs(wp.atan2(wp.sin(th - clean[0]), wp.cos(th - clean[0]))))
        )
    if kind == 2:
        v0 = vc * (0.55 + 0.2 * r3) + ax * (40.0 + 130.0 * r4) + tn * (r1 * 22.0) + q1 * 4.0
        gr = 1500.0
        dr = 0.7
        r = 0.6 + 1.0 * wp.pow(wp.randf(b), 3.0)
        o = 0.30
    if kind != 1:
        pn = now[g, c] * (1.0 - h) + now[g + 1, c] * h
        p = vec3(pn[0], pn[1], pn[2])
        v0 = v0 - vc * (0.72 + 0.2 * r3) * (1.0 - float(kind) * 0.5) - vc * (0.55 + 0.2 * r3) * (float(kind) * 0.5)
    lift = wp.randn(a)
    if veil == 1 and kind == 2:
        lift = -wp.abs(lift) - 0.25
        o = o * 0.55  # what hangs from the lip begins at the lip, no ticks stand above it
    p = p + up * (lift * (7.0 + 9.0 * float(wp.min(kind, 2))) - 4.0) + ax * (wp.randn(a) * 6.0)
    e = wp.exp(-dr * age)
    vt = wd - up * (gr / dr)
    pos = p + vt * age + (v0 - vt) * ((1.0 - e) / dr)
    vv = vt + (v0 - vt) * e
    if tur > 0.0:
        cn = wp.curlnoise(wp.uint32(77), wp.vec4f(pos[0] / 230.0, pos[1] / 230.0, pos[2] / 170.0, wb * 0.8))
        pos = (
            pos
            + cn * (wp.min(age * age * 3.0, 1.0) * 120.0 * tur)
            + wp.curlnoise(wp.uint32(78), wp.vec4f(pos[0] / 64.0, pos[1] / 64.0, pos[2] / 52.0, wb * 1.6))
            * (wp.min(age * age * 5.0, 1.0) * 26.0 * tur)
        )
    if pos[2] < 2.0:
        return
    ps[i] = pos
    vs[i] = vv * rate
    ss[i] = r
    sgn = now[g, 0][3] * (1.0 - h) + now[g + 1, 0][3] * h
    lipd = 1.0
    if kind == 2:
        lipd = wp.smoothstep(0.38, 0.56, sgn)
    op[i] = o * on * lipd * wp.smoothstep(0.0, 0.12, age) * wp.smoothstep(lf, lf * 0.45, age)
    cs[i] = vec4(1.0, 1.0, 1.0, 0.0)

def lens(q: F64, f: int, width: int, height: int, sh: float) -> Cam:
    """the camera of a plate: stands still while the shutter is open and sees a tenth more"""
    r = np.array(q, float)
    r[17] *= WIDE
    r[20] = 0.0
    return Cam({int(f): r}, width, height, sh)

@final
@dataclass(slots=True, frozen=True)
class Flight:
    """the drops of a set-up: the crest over wave time (see White) on the card, and for each of the three kinds of _fly
    where along the crest they leave, the first moment and the pool"""

    crest: wp.array3d[wp.vec4f]
    wt: wp.array[float]
    wh: wp.array2d[float]
    cdf: list[wp.array[float]]
    w0: list[float]
    drops: list[Drops]

def flight(wh: White, k: float, ns: tuple[float, float, float]) -> Flight:
    g = np.linspace(0, 1, wh.nx)
    br = plan25.ss(0.34, 0.64, wh.sg)
    cdf: list[wp.array[float]] = []
    for j, d in enumerate((0.18 + br, 0.05 + br**1.5, 0.10 + br)):
        d = d * (1 + 1.1 * np.clip(plan25.wob(g * 100 - 50, 91 + j, ((2.4, 0.8), (0.9, 0.6))), -0.8, 2.2))
        c: F64 = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]
        cdf.append(wp.array((c / c[-1]).astype("f4"), dtype=float, device=DEV))
    first, on = float(wh.w[0]), float(wh.w[np.argmax(wh.wh.max(1) > 0.03)])
    drops = [Drops(int(n * k), j + 1) for j, n in enumerate(ns)]
    for d in drops:
        d.born.zero_()
        d.life.fill_(1e6)
    return Flight(
        crest=wp.array(wh.birth.astype("f4"), dtype=vec4, device=DEV),
        wt=wp.array(wh.w.astype("f4"), dtype=float, device=DEV),
        wh=wp.array(np.ascontiguousarray(wh.wh.astype("f4")), dtype=float, device=DEV),
        cdf=cdf,
        w0=[max(first - life, on) if on > first else first - life for life in LIFE],
        drops=drops,
    )

def fly(
    ws: Wave, wh: White, f: int, q: F64, w: int, h: int, zs: F32, n: tuple[float, float, float] = (9e6, 2.4e6, 4e6)
) -> F32:
    """the layer of drops (h,w,4) over a plate"""
    nm = ws.name
    t = float(plan25.tau(f + plan25.SH / 2))
    ww = float(plan25.clock(nm, t))
    rate = (
        (float(plan25.clock(nm, t + 0.5)) - float(plan25.clock(nm, t - 0.5)))
        * 24.0
        * (float(plan25.tau(f + 1)) - float(plan25.tau(f)))
    )
    k: float = (w / 2400.0) ** 1.3
    if ws.flight is None:
        ws.flight = flight(wh, k, n)
    fs = ws.flight
    ms = np.array(q[:16]).reshape(4, 4)
    d = -ms[:3, 2]
    c0 = ms[:3, 3] + d * 2000.0
    lt = Light((c0[0] - 1900, c0[1] - 1900, -20.0), (c0[0] + 1900, c0[1] + 1900, 1500.0), 20.0)
    c = Canvas(lens(q, f, w, h, plan25.SH), f, zs, near=200.0, far=6000.0, slices=96, dv=3)
    now: wp.array2d[wp.vec4f] = wp.array(np.ascontiguousarray(wh.now.astype("f4")), dtype=vec4, device=DEV)
    for j, ds in enumerate(fs.drops):
        ds.own.zero_()
        _ = wp.launch(
            kernel=_fly,
            dim=ds.n,
            inputs=[
                fs.crest,
                fs.wt,
                fs.wh,
                now,
                fs.cdf[j],
                j,
                (260, 34, 56)[j],
                float(plan25.WHITE[nm][0]) ** (3.0 if j == 1 else 1.0),
                ww,
                rate,
                LIFE[j],
                fs.w0[j],
                float(wh.w[-1]),
                int(nm != "A"),
                vec3(*plan25.clean(nm)),
                ds.pos,
                ds.vel,
                ds.size,
                ds.own,
                ds.color,
            ],
            device=DEV,
        )
        lt.add(ds, f, thick=1.7 / k)
        c.hide(ds, thick=1.0 / k)
    lt.solve(SUN)
    shine = Shine(
        sun_col=(0.86, 0.78, 0.64),
        sky_col=(0.30, 0.52, 0.78),
        back_col=(0.12, 0.36, 0.52),
        g=0.55,
        mixg=0.62,
        thick=1.0 / k,
        haze=(0.42, 0.58, 0.80, 14000.0),
        rmax=6.0 * w / 2400,
        minpx=0.9,
        ztol=12.0,
        glint=0.15,
    )
    for ds in fs.drops:
        c.draw(ds, lt, SUN, shine)
    return c.rgba()

# ================================================================ a plate
@cache
def panorama() -> wp.Texture2D:
    """the sky, quite blurred: what rough water mirrors"""
    import OpenEXR
    import cv2

    path = R + "/cache/s25/sky_small.npy"
    if not os.path.exists(path):
        ch = {n: c.pixels for p in OpenEXR.File(SKY, separate_channels=True).parts for n, c in p.channels.items()}
        big = np.stack([np.asarray(ch[k], "f4") for k in "RGB"], -1)
        big = cv2.resize(big, (4096, round(big.shape[0] * 4096 / big.shape[1])), interpolation=cv2.INTER_AREA)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, big.astype("f2"))
    a: F32 = np.load(path).astype("f4")
    b = cv2.resize(a, (1024, int(a.shape[0] / 4)), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(np.concatenate([b[:, -64:], b, b[:, :64]], 1), (0, 0), 9)[:, 64:-64]
    return wp.Texture2D(np.concatenate([b, np.ones_like(b[..., :1])], -1).astype("f4"), device=DEV)

def camera(path: str, f: int) -> F64:
    with open(path) as h:
        rows: dict[str, list[float]] = json.load(h)
    return np.array(rows[str(f)], float)

def paint(
    ws: Wave,
    f: int,
    q: F64,
    w: int,
    h: int,
    nt: int = 4,
    spp: int = 6,
    parts: Sequence[str] = ("sheet", "white", "drops"),
    view: int = 0,
) -> tuple[F32, F32]:
    """one plate (h,w,4), premultiplied, linear. q: row of the camera table. The seeds do not know the frame: what is
    left of the grain stands still, a wave that is held must not boil"""
    e = Eye()
    ms = q[:16].reshape(4, 4)
    e.view = mat44(*ms.astype("f4").ravel().tolist())
    e.focal = float(q[16] / q[17] * w / WIDE)
    e.width = w
    e.height = h
    e.cx = w / 2.0
    e.cy = h / 2.0
    e.sun = vec3(*map(float, SUN))
    e.fp = 1.0
    dull = panorama()

    def z() -> wp.array2d[wp.vec4f]:
        return wp.zeros((h, w), dtype=vec4, device=DEV)

    o = z()
    zs: wp.array2d[float] = wp.array(np.full((h, w), 1e9, "f4"), dtype=float, device=DEV)
    g = [z() for _ in range(5)]
    t0 = time.time()
    for k in range(nt):
        t = float(plan25.tau(f + plan25.SH * (k + 0.5) / nt))
        m = ws.at(t)
        e.flip = ws.flip
        for j in range(spp):
            e.seed = 17 + (k * 8 + j) * 7919
            _ = wp.launch(_trace, dim=(h, w), inputs=[m.id, e, ws.n, ws.a, ws.b, m.points, ws.index, *g], device=DEV)
            _ = wp.launch(_shade, dim=(h, w), inputs=[ws.now, e, dull, *g, o, zs, 1.0 / nt / spp, view], device=DEV)
    zw = wp.clone(zs)
    if "white" in parts:
        if ws.white is None:
            ws.white = White(ws)
        ws.white.at(float(plan25.tau(f + plan25.SH / 2)))
        ws.white.draw(e, ws, q, o, zs, zw)
    a = o.numpy()
    depth = zw.numpy()
    t2 = time.time()
    if "drops" in parts and ws.white:
        x = fly(ws, ws.white, f, q, w, h, depth)
        a = a * (1 - x[..., 3:]) + x
    say("  sheet and white", round(t2 - t0, 2), "drops", round(time.time() - t2, 2), "s")
    return a, depth

# colour of the coarse wave over the share of the way from the foot to the lip
SHADES: Final[list[tuple[float, tuple[float, float, float]]]] = [
    (-9, (0.055, 0.115, 0.235)),
    (-0.02, (0.055, 0.115, 0.235)),
    (0.02, (0.55, 0.66, 0.74)),
    (0.06, (0.006, 0.040, 0.140)),
    (0.45, (0.006, 0.085, 0.270)),
    (0.80, (0.020, 0.300, 0.430)),
    (0.93, (0.16, 0.62, 0.66)),
    (0.97, (0.80, 0.88, 0.95)),
    (9, (0.80, 0.88, 0.95)),
]

def proxy(path: str) -> None:
    """the wave of every set-up as a coarse coloured shape, for what is seen in glass and gold (bigsea.proxies)"""
    o: dict[str, F32] = {}
    at = [q[0] for q in SHADES]
    for n, cut in plan25.CUTS.items():
        w = Wave(n, 260, 72)
        _ = w.at(float(plan25.tau(cut.last if n not in "AG" else cut.last - 1)))
        s = w.a.numpy().reshape(260, 72, 4)[..., 2]
        o[n + "_P"] = w.p.numpy().reshape(260, 72, 3).astype("f4")
        o[n + "_C"] = np.stack([np.interp(s, at, [q[1][j] for q in SHADES]) for j in range(3)], -1).astype("f4")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    npz.save(path, o)
    say("PROXY", path, list(o)[::2])

def main(argv: list[str]) -> None:
    if "proxy" in argv:
        proxy(R + "/cache/s25/proxy.npz")
        return
    pct = opt(argv, "--pct", PERCENT)
    w, h = round(2400 * pct / 100), round(1350 * pct / 100)
    a, b = map(int, opt(argv, "--frames", "2184-2363").split("-"))
    fr = sorted({int(x) for x in opt(argv, "--only", "").split(",")}) if "--only" in argv else range(a, b + 1)
    out = opt(argv, "--out", R + "/cache/s25/plate")
    ws = None
    t0 = time.time()
    for f in fr:
        n = plan25.cut(f)
        if ws is None or ws.name != n:
            ws = Wave(n)
        x, _z = paint(
            ws=ws,
            f=f,
            q=camera(opt(argv, "--cam", f"{R}/shots/{'S25' if f < 2319 else 'S26'}/cam.json"), f),
            w=w,
            h=h,
            nt=opt(argv, "--nt", 4),
            spp=opt(argv, "--spp", 6),
            view=opt(argv, "--view", 0),
            parts=opt(argv, "--parts", "sheet,white,drops").split(","),
        )
        write_exr(f"{out}/{f:04d}.exr", x)
        say("PLATE", f, n, round(time.time() - t0, 1), "s")

if __name__ == "__main__":
    main(sys.argv[1:])
