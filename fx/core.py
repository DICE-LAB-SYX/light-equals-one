from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from typing import Final, Self, final

from blender.lib import gpuslot
from common.kinds import F32, F64, Floats, Row
from common.paths import ROOT
from fx import gate

import numpy as np
import warp as wp

wp.config.quiet = True
wp.init()
DEV: Final[str] = os.environ.get("FX_DEVICE", "cuda:0")  # engrave.py and the tests work on the processor
R: Final[str] = ROOT
if DEV != "cpu":
    gpuslot.take(need=6000)  # share the card with the Blender workers
vec3 = wp.vec3f
vec4 = wp.vec4f
mat44 = wp.mat44f

type Rgb = tuple[float, float, float]

def times(c: Rgb, k: float) -> Rgb:
    return k * c[0], k * c[1], k * c[2]

# ---------------------------------------------------------------- camera
class Cam:
    """camera of a film frame. T: frames -> [16 numbers of matrix_world, lens, sensor, shift_x, shift_y, fstop or 0,
    focus distance]"""

    def __init__(self, ts: Mapping[int, Row], width: int, height: int, shutter: float = 0.5) -> None:
        self.poses: Mapping[int, Row] = ts
        self.width: int = width
        self.height: int = height
        self.sh: float = shutter

    @classmethod
    def read(cls, path: str, width: int, height: int, shutter: float = 0.5) -> Self:
        """from the table written by Blender (shots/<id>/cam.json)"""
        with open(path) as h:
            rows: dict[str, list[float]] = json.load(h)
        return cls({int(k): v for k, v in rows.items()}, width, height, shutter)

    def raw(self, f: float) -> F64:
        i = math.floor(f)
        f = f if i in self.poses else (i + 1 if i + 1 in self.poses else min(self.poses, key=lambda q: abs(q - f)))
        i = math.floor(f)
        a = np.array(self.poses[i], float)
        if f == i or i + 1 not in self.poses:
            return a
        u = f - i
        b = np.array(self.poses[i + 1], float)
        o = a * (1 - u) + b * u
        m = o[:16].reshape(4, 4)
        x = m[:3, :3]  # blend of two close poses, made orthonormal again
        q = np.linalg.qr(x)[0]
        q *= np.sign((q * x).sum(0))
        m[:3, :3] = q
        o[:16] = m.ravel()
        return o

    def ext(self, t: float, lo: int, hi: int) -> F64:
        """pose at t; beyond the first or last frame of a set-up the camera simply keeps moving"""
        if lo <= t <= hi or hi - lo < 1:
            return self.raw(min(max(t, lo), hi))
        e, i, k = (hi, hi - 1, t - hi) if t > hi else (lo, lo + 1, lo - t)
        a, b = self.raw(e), self.raw(i)
        o = a + (a - b) * k
        x = o[:16].reshape(4, 4)[:3, :3]
        q = np.linalg.qr(x)[0]
        q *= np.sign((q * x).sum(0))
        m = o[:16].reshape(4, 4)
        m[:3, :3] = q
        o[:16] = m.ravel()
        return o

    def view(self, f: float) -> F64:
        return np.linalg.inv(self.raw(f)[:16].reshape(4, 4))

    def fpx(self, f: float) -> float:
        r = self.raw(f)
        return r[16] / r[17] * self.width

    def centre(self, f: float) -> tuple[float, float]:
        r = self.raw(f)
        # where the optical axis meets the picture (lens shift), pixels from the top left
        return self.width * (0.5 - r[18]), self.height * 0.5 + self.width * r[19]

    def pos(self, f: float) -> F64:
        return self.raw(f)[:16].reshape(4, 4)[:3, 3]

    def span(self, f: float, cut: Sequence[int]) -> tuple[int, int]:
        """first and last frame of the set-up that f belongs to (cut: first frames of new set-ups)"""
        ks = sorted(self.poses)
        return max([c for c in cut if c <= f] + [ks[0]]), min([c - 1 for c in cut if c > f] + [ks[-1]])

    def samples(self, f: float, n: int, cut: Sequence[int] = ()) -> F32:
        """view matrices at n moments of the open shutter; never reaches across a cut (cut: first frames of new
        set-ups)"""
        o: list[F64] = []
        lo, hi = self.span(f, cut)
        for k in range(n):
            t = f + ((k + 0.5) / n - 0.5) * self.sh
            o.append(np.linalg.inv(self.ext(t, lo, hi)[:16].reshape(4, 4)))
        return np.array(o, "f4")

# ---------------------------------------------------------------- particles
@final
class Drops:
    """a pool of particles. Arrays on the GPU: pos, vel, size: radius (m), born: birth frame, life (frames), kind
    (free number), color (rgb + strength), own: opacity"""

    def __init__(self, n: int, seed: int = 0) -> None:
        self.n: int = int(n)
        self.seed: int = seed

        def z[T](t: type[T]) -> wp.array[T]:
            return wp.zeros(self.n, dtype=t, device=DEV)

        self.pos: wp.array[wp.vec3f] = z(vec3)
        self.vel: wp.array[wp.vec3f] = z(vec3)
        self.size: wp.array[float] = z(float)
        self.born: wp.array[float] = z(float)
        self.life: wp.array[float] = z(float)
        self.kind: wp.array[float] = z(float)
        self.color: wp.array[wp.vec4f] = z(vec4)
        self.own: wp.array[float] = z(float)
        self._far: wp.array[float] | None = None
        self.born.fill_(1e9)

    @property
    def far(self) -> wp.array[float]:
        """opacity of the drops that are drawn as long lines instead (s24.py); only some pools need the place"""
        if self._far is None:
            self._far = wp.zeros(self.n, dtype=float, device=DEV)
        return self._far

    def put(
        self,
        at: int,
        ps: Row | None = None,
        vs: Row | None = None,
        ss: Row | float | None = None,
        bs: Row | float | None = None,
        ls: Row | float | None = None,
        ks: Row | float | None = None,
        cs: Row | None = None,
        o: Row | float | None = None,
    ) -> int:
        """write numpy arrays into the pool from index `at` on; a single number counts for all of them"""
        m = next(len(a) for a in map(np.asarray, (ps, vs, ss, bs, ls, ks, cs, o)) if a.ndim)

        def lay[T](dst: wp.array[T], given: Row | float | None, t: type[T]) -> None:
            if given is None:
                return
            a = np.asarray(given)
            a = np.broadcast_to(a, (m, *a.shape[1:])) if a.ndim else np.full(m, given)
            wp.copy(dest=dst, src=wp.array(np.asarray(a, "f4"), dtype=t, device=DEV), dest_offset=at, count=m)

        lay(self.pos, ps, vec3)
        lay(self.vel, vs, vec3)
        lay(self.size, ss, float)
        lay(self.born, bs, float)
        lay(self.life, ls, float)
        lay(self.kind, ks, float)
        lay(self.color, cs, vec4)
        lay(self.own, o, float)
        return at + m

@wp.kernel
def _step(
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    bs: wp.array[float],
    ls: wp.array[float],
    t: float,
    dt: float,
    g: float,
    wind: wp.vec3f,
    turb: float,
    tscale: float,
    tspeed: float,
    drag: float,
    seed: int,
    floor: float,
    ks: wp.array[float],
    lift: wp.vec3f,
):
    i = wp.tid()
    a = t - bs[i]
    if a < 0.0 or a > ls[i]:
        return
    p = ps[i]
    v = vs[i]
    st = wp.uint32(seed)
    q = p * (1.0 / tscale)
    u = (
        wind
        + vec3(0.0, 0.0, lift[2] * wp.smoothstep(lift[0], lift[1], p[2]))
        + (wp.curlnoise(st, vec4(q[0], q[1], q[2], t * tspeed), wp.uint32(2), 2.2, 0.5)) * turb
    )
    # small drops ride on the air, heavy ones fly like stones; kind k > 1: mist, k times lighter
    k = (drag * wp.min(1.0, 0.012 / wp.max(ss[i], 1e-4)) + 0.10 * drag) * wp.max(ks[i], 1.0)
    e = wp.exp(-k * dt)
    w = u + vec3(0.0, 0.0, -g / wp.max(k, 0.02))
    vn = w + (v - w) * e
    ps[i] = p + (v + vn) * (0.5 * dt)
    vs[i] = vn
    if ps[i][2] < floor:
        ls[i] = wp.min(ls[i], a + 2.0)
        vs[i] = vn * 0.4

def step(
    drops: Drops,
    f: int,
    wind: tuple[float, float, float] = (0, 0, 0),
    turb: float = 0.0,
    tscale: float = 6.0,
    tspeed: float = 0.03,
    drag: float = 1.0,
    g: float = 9.81,
    sub: int = 2,
    floor: float = -1e9,
    rate: float = 1.0,
    seed: int = 7,
    lift: tuple[float, float, float] = (0, 1, 0),
) -> None:
    """advance one film frame; rate: how much time passes (slow motion < 1); lift: (z0, z1, w) air that rises with w
    m/s above the height z1"""
    dt = rate / 24 / sub
    for k in range(sub):
        _ = wp.launch(
            kernel=_step,
            dim=drops.n,
            inputs=[
                drops.pos,
                drops.vel,
                drops.size,
                drops.born,
                drops.life,
                float(f + k / sub),
                dt,
                g,
                vec3(*wind),
                float(turb),
                float(tscale),
                float(tspeed),
                float(drag),
                seed,
                float(floor),
                drops.kind,
                vec3(*map(float, lift)),
            ],
            device=DEV,
        )

# ---------------------------------------------------------------- light in the spray
@wp.func
def tri(arr: wp.array3d[float], q: wp.vec3f):
    nx = arr.shape[0]
    ny = arr.shape[1]
    nz = arr.shape[2]
    x = wp.clamp(q[0] - 0.5, 0.0, float(nx) - 1.001)
    y = wp.clamp(q[1] - 0.5, 0.0, float(ny) - 1.001)
    z = wp.clamp(q[2] - 0.5, 0.0, float(nz) - 1.001)
    i = int(x)
    j = int(y)
    k = int(z)
    a = x - float(i)
    b = y - float(j)
    c = z - float(k)
    return (1.0 - a) * (
        (1.0 - b) * ((1.0 - c) * arr[i, j, k] + c * arr[i, j, k + 1])
        + b * ((1.0 - c) * arr[i, j + 1, k] + c * arr[i, j + 1, k + 1])
    ) + a * (
        (1.0 - b) * ((1.0 - c) * arr[i + 1, j, k] + c * arr[i + 1, j, k + 1])
        + b * ((1.0 - c) * arr[i + 1, j + 1, k] + c * arr[i + 1, j + 1, k + 1])
    )

@wp.func
def fade(a: float, length: float, fi: float, fo: float):
    return wp.smoothstep(0.0, fi, a) * (1.0 - wp.smoothstep(1.0 - fo, 1.0, a / length))

@wp.kernel
def _dens(
    ps: wp.array[wp.vec3f],
    ss: wp.array[float],
    bs: wp.array[float],
    ls: wp.array[float],
    op: wp.array[float],
    t: float,
    lo: wp.vec3f,
    cell: float,
    arr: wp.array3d[float],
    fi: float,
    fo: float,
    thick: float,
):
    i = wp.tid()
    a = t - bs[i]
    if a < 0.0 or a > ls[i]:
        return
    q = (ps[i] - lo) * (1.0 / cell) - vec3(0.5, 0.5, 0.5)
    x = int(wp.floor(q[0]))
    y = int(wp.floor(q[1]))
    z = int(wp.floor(q[2]))
    if x < 0 or y < 0 or z < 0 or x >= arr.shape[0] - 1 or y >= arr.shape[1] - 1 or z >= arr.shape[2] - 1:
        return
    u = q[0] - float(x)
    v = q[1] - float(y)
    w = q[2] - float(z)
    m = 3.14159 * ss[i] * ss[i] * op[i] * fade(a, ls[i], fi, fo) * thick / (cell * cell * cell)  # extinction per metre
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                _ = wp.atomic_add(
                    arr,
                    x + di,
                    y + dj,
                    z + dk,
                    m
                    * wp.lerp(1.0 - u, u, float(di))
                    * wp.lerp(1.0 - v, v, float(dj))
                    * wp.lerp(1.0 - w, w, float(dk)),
                )

@wp.kernel
def _march(arr: wp.array3d[float], cell: float, d: wp.vec3f, n: int, step: float, tau: wp.array3d[float]):
    i, j, k = wp.tid()
    q = vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    s = wp.float32(0.0)
    h = wp.float32(1.0)
    for _a in range(n):
        q = q + d * h
        if (
            q[0] < 0.0
            or q[1] < 0.0
            or q[2] < 0.0
            or q[0] > float(arr.shape[0])
            or q[1] > float(arr.shape[1])
            or q[2] > float(arr.shape[2])
        ):
            break
        s += tri(arr, q) * h * cell
        h = h * step
    tau[i, j, k] = s

@final
class Light:
    """voxel box of extinction with the optical depth towards the sun (and straight up, for the sky light)"""

    def __init__(self, lo: Row, hi: Row, cell: float) -> None:
        self.lo: F64 = np.array(lo, float)
        self.cell: float = float(cell)
        n = np.maximum(np.ceil((np.array(hi, float) - self.lo) / cell).astype(int), 4)
        self.n: tuple[int, int, int] = (int(n[0]), int(n[1]), int(n[2]))

        def z() -> wp.array3d[float]:
            return wp.zeros(self.n, dtype=float, device=DEV)

        self.grid: wp.array3d[float] = z()
        self.ts: wp.array3d[float] = z()
        self.tu: wp.array3d[float] = z()

    def clear(self) -> None:
        self.grid.zero_()

    def add(self, drops: Drops, f: int, fi: float = 2.0, fo: float = 0.5, thick: float = 1.0) -> None:
        _ = wp.launch(
            kernel=_dens,
            dim=drops.n,
            inputs=[
                drops.pos,
                drops.size,
                drops.born,
                drops.life,
                drops.own,
                float(f),
                vec3(*self.lo),
                self.cell,
                self.grid,
                fi,
                fo,
                float(thick),
            ],
            device=DEV,
        )

    def solve(self, to_sun: Row, steps: int = 26, grow: float = 1.13) -> None:
        d = np.array(to_sun, float)
        d /= np.linalg.norm(d)
        _ = wp.launch(_march, dim=self.n, inputs=[self.grid, self.cell, vec3(*d), steps, grow, self.ts], device=DEV)
        _ = wp.launch(_march, dim=self.n, inputs=[self.grid, self.cell, vec3(0, 0, 1), 14, 1.25, self.tu], device=DEV)

# ---------------------------------------------------------------- drawing
@wp.kernel
def _froxel(
    ps: wp.array[wp.vec3f],
    ss: wp.array[float],
    bs: wp.array[float],
    ls: wp.array[float],
    op: wp.array[float],
    t: float,
    vs: wp.mat44f,
    f: float,
    cx: float,
    cy: float,
    z0: float,
    lz: float,
    gs: wp.array3d[float],
    dv: int,
    fi: float,
    fo: float,
    thick: float,
):
    i = wp.tid()
    a = t - bs[i]
    if a < 0.0 or a > ls[i]:
        return
    q = wp.transform_point(vs, ps[i])
    z = -q[2]
    if z < z0:
        return
    x = (cx + q[0] / z * f) / float(dv) - 0.5
    y = (cy - q[1] / z * f) / float(dv) - 0.5
    r = ss[i] * f / z
    m = 3.14159 * r * r * op[i] * fade(a, ls[i], fi, fo) * thick / float(dv * dv)
    k = int(wp.log(z / z0) * lz)
    i0 = int(wp.floor(x))
    j0 = int(wp.floor(y))
    u = x - float(i0)
    v = y - float(j0)
    m = wp.min(m, 3.0)
    if k < 0 or k >= gs.shape[2] or i0 < 0 or j0 < 0 or i0 >= gs.shape[1] - 1 or j0 >= gs.shape[0] - 1:
        return
    _ = wp.atomic_add(gs, j0, i0, k, m * (1.0 - u) * (1.0 - v))
    _ = wp.atomic_add(gs, j0, i0 + 1, k, m * u * (1.0 - v))
    _ = wp.atomic_add(gs, j0 + 1, i0, k, m * (1.0 - u) * v)
    _ = wp.atomic_add(gs, j0 + 1, i0 + 1, k, m * u * v)

@wp.kernel
def accum(gs: wp.array3d[float]):
    j, i = wp.tid()
    s = wp.float32(0.0)
    for k in range(gs.shape[2]):
        d = gs[j, i, k]
        gs[j, i, k] = wp.exp(-(s + 0.5 * d))
        s += d

@wp.func
def hg(c: float, g: float):
    # 1 = the same in all directions
    return wp.min((1.0 - g * g) / wp.pow(wp.max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5), 7.0)

@wp.struct
class Look:
    sun: wp.vec3f = wp.vec3f()
    sun_col: wp.vec3f = wp.vec3f()
    sky_col: wp.vec3f = wp.vec3f()
    back_col: wp.vec3f = wp.vec3f()
    eye: wp.vec3f = wp.vec3f()
    lo: wp.vec3f = wp.vec3f()
    cell: float = 0.0
    g1: float = 0.0
    mixg: float = 0.0
    amb: float = 0.0
    own: float = 0.0
    focal: float = 0.0
    width: int = 0
    height: int = 0
    z0: float = 0.0
    lz: float = 0.0
    dv: int = 0
    fi: float = 0.0
    fo: float = 0.0
    thick: float = 0.0
    focus: float = 0.0
    coc: float = 0.0
    rmax: float = 0.0
    minpx: float = 0.0
    ztol: float = 0.0
    soft: int = 0
    sh: float = 0.0
    seed: int = 0
    gain: float = 0.0
    glint: float = 0.0
    haze: wp.vec3f = wp.vec3f()
    hazed: float = 0.0
    mir: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    taper: float = 0.0

@wp.kernel
def _zs(
    zs: wp.array2d[float],
    inv: wp.mat44f,
    va: wp.mat44f,
    vb: wp.mat44f,
    f: float,
    cx: float,
    cy: float,
    coc: float,
    focus: float,
    out: wp.array3d[float],
):
    """eight depths per pixel, taken where the open lens and the open shutter have smeared the edge of whatever stands
    here"""
    y, x = wp.tid()
    h = zs.shape[0]
    w = zs.shape[1]
    z = wp.min(zs[y, x], 1e6)
    for r in range(1, 4):  # the nearest thing around decides how far the blur reaches
        z = wp.min(z, zs[wp.max(y - 4 * r, 0), x])
        z = wp.min(z, zs[wp.min(y + 4 * r, h - 1), x])
        z = wp.min(z, zs[y, wp.max(x - 4 * r, 0)])
        z = wp.min(z, zs[y, wp.min(x + 4 * r, w - 1)])
    q = wp.transform_point(inv, vec3((float(x) + 0.5 - cx) / f * z, (cy - float(y) - 0.5) / f * z, -z))
    a = wp.transform_point(va, q)
    b = wp.transform_point(vb, q)
    az = wp.max(-a[2], 0.05)
    bz = wp.max(-b[2], 0.05)
    dx = wp.clamp((b[0] / bz - a[0] / az) * f, -60.0, 60.0)
    dy = wp.clamp(-(b[1] / bz - a[1] / az) * f, -60.0, 60.0)
    c = wp.min(coc * wp.abs(1.0 / z - 1.0 / focus), 24.0)
    for k in range(8):
        u = (float(k) + 0.5) / 8.0 - 0.5
        t = 2.39996 * float(k)
        r_ = c * wp.sqrt((float(k) + 0.5) / 8.0)
        px = wp.clamp(int(float(x) + dx * u + r_ * wp.cos(t) + 0.5), 0, w - 1)
        py = wp.clamp(int(float(y) + dy * u + r_ * wp.sin(t) + 0.5), 0, h - 1)
        out[y, x, k] = zs[py, px]

@wp.func
def vis(zs: wp.array3d[float], y: int, x: int, z: float):
    n = 0.0
    if z < zs[y, x, 0]:
        n += 0.125
    if z < zs[y, x, 1]:
        n += 0.125
    if z < zs[y, x, 2]:
        n += 0.125
    if z < zs[y, x, 3]:
        n += 0.125
    if z < zs[y, x, 4]:
        n += 0.125
    if z < zs[y, x, 5]:
        n += 0.125
    if z < zs[y, x, 6]:
        n += 0.125
    if z < zs[y, x, 7]:
        n += 0.125
    return n

@wp.kernel
def _draw(
    ps: wp.array[wp.vec3f],
    vels: wp.array[wp.vec3f],
    ss: wp.array[float],
    bs: wp.array[float],
    ls: wp.array[float],
    op: wp.array[float],
    cs: wp.array[wp.vec4f],
    t: float,
    vm: wp.array[wp.mat44f],
    tss: wp.array3d[float],
    tus: wp.array3d[float],
    gs: wp.array3d[float],
    zs: wp.array3d[float],
    arr: wp.array2d[wp.vec4f],
    q: Look,
):
    i = wp.tid()
    a = t - bs[i]
    if a < 0.0 or a > ls[i]:
        return
    p = ps[i]
    vel = vels[i]
    fd = fade(a, ls[i], q.fi, q.fo)
    al = op[i] * fd
    if al <= 0.0:
        return
    # light arriving at the drop: three orders of scattering, each one softer and less directed
    w = (p - q.lo) * (1.0 / q.cell)
    ts = tri(tss, w)
    tu = tri(tus, w)
    vd = wp.normalize(p - q.eye)
    c = wp.dot(vd, q.sun)
    ph0 = q.mixg * hg(c, q.g1) + (1.0 - q.mixg) * hg(c, 0.10)
    ph1 = q.mixg * hg(c, q.g1 * 0.5) + (1.0 - q.mixg)
    s0 = wp.exp(-ts) * ph0 + 0.55 * wp.exp(-ts * 0.38) * ph1 + 0.32 * wp.exp(-ts * 0.14)
    col = (
        vec3(q.sun_col[0] * s0, q.sun_col[1] * s0, q.sun_col[2] * s0)
        + q.sky_col * (q.amb * (0.25 + 0.75 * wp.exp(-tu * 0.55)))
        + q.back_col * (q.amb * 0.35 * wp.exp(-tu * 0.2))
    )
    k = cs[i]
    col = wp.cw_mul(col, vec3(k[0], k[1], k[2])) + vec3(k[0], k[1], k[2]) * (k[3] * q.own)
    col = col * q.gain
    if q.hazed > 0.0:
        hz = 1.0 - wp.exp(-wp.length(p - q.eye) / q.hazed)
        col = col * (1.0 - hz) + q.haze * hz
    if q.mir > 0.0:
        p = vec3(p[0], p[1], -p[2])
        vel = vec3(vel[0], vel[1], -vel[2])
        al = al * q.mir  # the picture in the mirror of the sea
    st = wp.rand_init(q.seed, i)
    jt = wp.randf(st)
    nv = vm.shape[0]
    dt = q.sh / 24.0
    if q.glint > 0.0:
        tw = wp.randf(st)
        col = col * (1.0 + q.glint * wp.pow(0.5 + 0.5 * wp.sin(tw * 6.28 + t * (1.5 + 3.0 * wp.randf(st))), 24.0))
    # as many dabs as the streak is long: no strings of beads
    ea = wp.transform_point(vm[0], p - vel * (0.5 * dt))
    eb = wp.transform_point(vm[nv - 1], p + vel * (0.5 * dt))
    za = wp.max(-ea[2], q.z0)
    zb = wp.max(-eb[2], q.z0)
    zm = 0.5 * (za + zb)
    rm = wp.sqrt(
        ss[i] * ss[i] * q.focal * q.focal / (zm * zm)
        + q.coc * q.coc * (1.0 / zm - 1.0 / q.focus) * (1.0 / zm - 1.0 / q.focus)
    )
    trav = wp.length(wp.vec2f(ea[0] / za - eb[0] / zb, ea[1] / za - eb[1] / zb)) * q.focal
    n = wp.clamp(int(trav / wp.max(rm * 0.22, 0.80)) + 1, 2, 160)
    inv = 1.0 / float(n)
    # still: only a drop that hardly moves shows the bright rim of the lens; along a streak the rims would stand there
    # like a string of rings
    still = 1.0 - wp.smoothstep(0.35, 1.4, trav / wp.max(wp.min(rm, q.rmax), 1.0))
    zoom = wp.max(float(q.width) / 1920.0, 1.0)
    for m in range(n):
        s_ = (float(m) + jt) * inv
        vi = wp.clamp(s_ * float(nv) - 0.5, 0.0, float(nv - 1))
        v0 = int(vi)
        v1 = wp.min(v0 + 1, nv - 1)
        pw = p + vel * ((s_ - 0.5) * dt)
        e = wp.transform_point(vm[v0], pw) * (1.0 - (vi - float(v0))) + wp.transform_point(vm[v1], pw) * (
            vi - float(v0)
        )
        z = -e[2]
        if z < q.z0:
            continue
        x = q.cx + e[0] / z * q.focal - 0.5
        y = q.cy - e[1] / z * q.focal - 0.5
        r = ss[i] * q.focal / z
        b = q.coc * wp.abs(1.0 / z - 1.0 / q.focus)
        area = 3.14159 * r * r * al * q.thick
        rad = wp.min(wp.sqrt(r * r + b * b), q.rmax)
        if x < -rad - 1.0 or y < -rad - 1.0 or x > float(q.width) + rad or y > float(q.height) + rad:
            continue
        if q.taper > 0.0:
            # the shutter opens and closes softly: streaks with pointed ends instead of rods
            area = area * (1.0 - q.taper + q.taper * 1.4286 * wp.smoothstep(0.0, 0.3, s_) * wp.smoothstep(1.0, 0.7, s_))
        kz = wp.clamp(wp.log(z / q.z0) * q.lz, 0.0, float(gs.shape[2] - 1))
        gx = wp.clamp(int(x) // q.dv, 0, gs.shape[1] - 1)
        gy = wp.clamp(int(y) // q.dv, 0, gs.shape[0] - 1)
        tc = gs[gy, gx, int(kz)]
        if rad < q.minpx:  # smaller than a pixel: shared between four
            i0 = int(wp.floor(x))
            j0 = int(wp.floor(y))
            u = x - float(i0)
            v = y - float(j0)
            h = wp.min(area, 1.0) * tc * inv
            for dy in range(2):
                for dx in range(2):
                    px = i0 + dx
                    py = j0 + dy
                    if px >= 0 and py >= 0 and px < q.width and py < q.height:
                        ww = (
                            h
                            * wp.lerp(1.0 - u, u, float(dx))
                            * wp.lerp(1.0 - v, v, float(dy))
                            * vis(zs, py, px, z - q.ztol)
                        )
                        _ = wp.atomic_add(arr, py, px, vec4(col[0] * ww, col[1] * ww, col[2] * ww, ww))
        else:
            rr = int(wp.ceil(rad + 0.5))
            dens = wp.min(area / (3.14159 * rad * rad), 1.0) * tc * inv
            for py in range(int(y) - rr, int(y) + rr + 2):
                if py < 0 or py >= q.height:
                    continue
                for px in range(int(x) - rr, int(x) + rr + 2):
                    if px < 0 or px >= q.width:
                        continue
                    vz = vis(zs, py, px, z - q.ztol)
                    if vz <= 0.0:
                        continue
                    d = wp.sqrt((float(px) - x) * (float(px) - x) + (float(py) - y) * (float(py) - y))
                    if q.soft == 1:
                        f_ = wp.max(1.0 - (d * d) / (rad * rad), 0.0)
                        f_ = f_ * f_ * 3.0
                    else:
                        f_ = wp.clamp(rad + 0.5 - d, 0.0, 1.0) * (
                            1.0 + 0.5 * still * wp.smoothstep(0.55, 0.98, d / rad) * wp.smoothstep(2.0, 5.0, rad / zoom)
                        )
                    ww = dens * f_ * vz
                    if ww > 0.0:
                        _ = wp.atomic_add(arr, py, px, vec4(col[0] * ww, col[1] * ww, col[2] * ww, ww))

@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Shine:
    """how a pool of drops takes the light, and what the lens makes of it. fi, fo: frames in which a drop appears, share
    of its life in which it fades; focus, fstop: other than those of the camera; haze: colour and distance (m) of the air
    before it; mirror: strength of the picture that the flat sea shows of it"""

    sun_col: Rgb = (1, 1, 1)
    sky_col: Rgb = (0.4, 0.5, 0.7)
    back_col: Rgb = (0.1, 0.12, 0.2)
    g: float = 0.72
    mixg: float = 0.6
    amb: float = 1.0
    own: float = 0.0
    fi: float = 2.0
    fo: float = 0.5
    thick: float = 1.0
    soft: int = 0
    gain: float = 1.0
    rmax: float = 40.0
    ztol: float = 0.05
    focus: float | None = None
    fstop: float | None = None
    glint: float = 0.0
    minpx: float = 0.75
    seed: int = 1
    moments: int | None = None
    haze: tuple[float, float, float, float] | None = None
    mirror: float = 0.0
    taper: float = 0.0

def _mat(m: F64) -> wp.mat44f:
    return mat44(*np.asarray(m, "f4").ravel().tolist())

@final
class Canvas:
    """picture of one frame. z (H,W) = depth buffer of the Blender frame (None: nothing in the way)"""

    def __init__(
        self,
        cam: Cam,
        f: int,
        z: F32 | None = None,
        near: float = 0.35,
        slices: int = 112,
        dv: int = 3,
        far: float = 4000.0,
        moments: int = 8,
        cut: Sequence[int] = (),
    ) -> None:
        self.cam: Cam = cam
        self.f: int = f
        self.cut: Sequence[int] = cut
        self.width: int = cam.width
        self.height: int = cam.height
        self.near: float = near
        self.lz: float = (slices - 1) / math.log(far / near)
        dv *= max(1, cam.width // 1920)
        self.dv: int = dv
        self.grid: wp.array3d[float] = wp.zeros(
            (self.height // dv + 1, self.width // dv + 1, slices), dtype=float, device=DEV
        )
        self.light: wp.array2d[wp.vec4f] = wp.zeros((self.height, self.width), dtype=vec4, device=DEV)
        self.depth: wp.array2d[float] = wp.array(
            data=np.full((self.height, self.width), 1e9, "f4")
            if z is None
            else np.nan_to_num(z, nan=1e9, posinf=1e9).astype("f4"),
            dtype=float,
            device=DEV,
        )
        self.views: wp.array[wp.mat44f] = wp.array(cam.samples(f, moments, cut), dtype=mat44, device=DEV)
        self.view: wp.mat44f = _mat(cam.view(f))
        self.focal: float = float(cam.fpx(f))
        cx, cy = cam.centre(f)
        self.cx: float = float(cx)
        self.cy: float = float(cy)
        self.ready: bool = False
        self.coarse: wp.array3d[float] = self.smear()
        self._zm: wp.array3d[float] | None = None

    def smear(self) -> wp.array3d[float]:
        """eight depths for every pixel, see _zs"""
        r = self.cam.raw(self.f)
        lo, hi = self.cam.span(self.f, self.cut)
        h = self.cam.sh / 2
        out: wp.array3d[float] = wp.zeros((self.height, self.width, 8), dtype=float, device=DEV)
        _ = wp.launch(
            kernel=_zs,
            dim=(self.height, self.width),
            inputs=[
                self.depth,
                _mat(r[:16]),
                _mat(np.linalg.inv(self.cam.ext(self.f - h, lo, hi)[:16].reshape(4, 4))),
                _mat(np.linalg.inv(self.cam.ext(self.f + h, lo, hi)[:16].reshape(4, 4))),
                self.focal,
                self.cx,
                self.cy,
                0.0 if not r[20] else float((r[16] * 1e-3) ** 2 / r[20] / (r[17] * 1e-3) * self.width * 0.5),
                float(max(r[21], 0.1)),
                out,
            ],
            device=DEV,
        )
        return out

    def mirror_depth(self, level: float = 0.0, tol: float = 0.35) -> wp.array3d[float]:
        """depth buffer of the mirror: open where the picture shows flat water, shut everywhere else"""
        if self._zm is None:
            z = self.depth.numpy()
            r = self.cam.raw(self.f)
            m = r[:16].reshape(4, 4)
            x = (np.arange(self.width) + 0.5 - self.cx) / self.focal
            y = (self.cy - np.arange(self.height) - 0.5) / self.focal
            h = m[2, 0] * x[None, :] + m[2, 1] * y[:, None] - m[2, 2]
            w = m[2, 3] + np.minimum(z, 1e7) * h
            self._zm = wp.array(
                data=np.repeat(
                    np.where(np.abs(w - level) < tol + 0.004 * np.minimum(z, 400.0), 1e9, -1.0).astype("f4")[..., None],
                    8,
                    2,
                ),
                dtype=float,
                device=DEV,
            )
        return self._zm

    def hide(self, drops: Drops, fi: float = 2.0, fo: float = 0.5, thick: float = 1.0) -> None:
        _ = wp.launch(
            kernel=_froxel,
            dim=drops.n,
            inputs=[
                drops.pos,
                drops.size,
                drops.born,
                drops.life,
                drops.own,
                float(self.f),
                self.view,
                self.focal,
                self.cx,
                self.cy,
                self.near,
                self.lz,
                self.grid,
                self.dv,
                fi,
                fo,
                float(thick),
            ],
            device=DEV,
        )

    def draw(self, drops: Drops, light: Light, sun: Row, shine: Shine) -> None:
        if not self.ready:
            _ = wp.launch(accum, dim=self.grid.shape[:2], inputs=[self.grid], device=DEV)
            self.ready = True
        r = self.cam.raw(self.f)
        d = np.array(sun, float)
        d /= np.linalg.norm(d)
        q = Look()
        q.sun = vec3(*d)
        q.sun_col = vec3(*shine.sun_col)
        q.sky_col = vec3(*shine.sky_col)
        q.back_col = vec3(*shine.back_col)
        q.eye = vec3(*self.cam.pos(self.f))
        q.lo = vec3(*light.lo)
        q.cell = light.cell
        q.g1 = shine.g
        q.mixg = shine.mixg
        q.amb = shine.amb
        q.own = shine.own
        q.focal = self.focal
        q.width = self.width
        q.height = self.height
        q.z0 = self.near
        q.lz = self.lz
        q.dv = self.dv
        q.fi = shine.fi
        q.fo = shine.fo
        q.thick = shine.thick
        q.focus = float(shine.focus or max(r[21], 0.1))
        n_ = shine.fstop if shine.fstop is not None else r[20]
        q.coc = 0.0 if not n_ else float((r[16] * 1e-3) ** 2 / n_ / (r[17] * 1e-3) * self.width * 0.5)
        q.rmax = shine.rmax
        q.minpx = shine.minpx
        q.ztol = shine.ztol
        q.soft = shine.soft
        q.sh = self.cam.sh
        q.seed = shine.seed
        q.gain = shine.gain
        q.glint = shine.glint
        q.haze = vec3(*(shine.haze[:3] if shine.haze else (0, 0, 0)))
        q.hazed = float(shine.haze[3]) if shine.haze else 0.0
        q.mir = float(shine.mirror)
        q.cx = self.cx
        q.cy = self.cy
        q.taper = float(shine.taper)
        vm: wp.array[wp.mat44f] = self.views
        if shine.moments:
            vm = wp.array(self.cam.samples(self.f, shine.moments, self.cut), dtype=mat44, device=DEV)
        _ = wp.launch(
            kernel=_draw,
            dim=drops.n,
            inputs=[
                drops.pos,
                drops.vel,
                drops.size,
                drops.born,
                drops.life,
                drops.own,
                drops.color,
                float(self.f),
                vm,
                light.ts,
                light.tu,
                self.grid,
                self.coarse if not shine.mirror else self.mirror_depth(),
                self.light,
                q,
            ],
            device=DEV,
        )

    def rgba(self) -> F32:
        a = self.light.numpy()
        a[..., 3] = np.clip(a[..., 3], 0, 1)
        return a

def write_exr(path: str, rgba: Floats) -> None:
    import OpenEXR

    _ = gate.target(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    a = np.ascontiguousarray(rgba.astype(np.float16))
    with OpenEXR.File(h, {"RGBA": a}) as o:
        o.write(path + ".part")
    os.replace(path + ".part", path)  # half a file never stands there under the right name

def _depth(path: str) -> tuple[F32, F32 | None]:
    """the depth pass of a frame, 1e9 where nothing stands, and the matte of the heroine if there is one"""
    import OpenEXR

    ch: dict[str, OpenEXR.Channel] = {}
    for p in OpenEXR.File(path, separate_channels=True).parts:
        ch.update(p.channels)
    z = next(np.asarray(c.pixels, "f4") for n, c in ch.items() if n.endswith(("Depth.Z", "Depth.V")))
    m = next((np.asarray(c.pixels, "f4") for n, c in ch.items() if ".char" in n), None)
    return np.nan_to_num(z, nan=1e9, posinf=1e9), m

def _fit(q: F32, width: int | None, height: int | None) -> F32:
    if not width or not height or q.shape == (height, width):
        return q
    from PIL import Image

    return np.asarray(Image.fromarray(q).resize((width, height), Image.Resampling.NEAREST))

def read_zc(path: str, width: int | None = None, height: int | None = None) -> F32:
    """depth that can be trusted at every pixel: lens blur and motion blur leave single far or near samples in the
    pass; a median clears them, and the heroine is made solid with the help of her matte"""
    from scipy.ndimage import median_filter, minimum_filter

    z, m = _depth(path)
    q: F32 = median_filter(z, 5)
    if m is not None:
        q = np.where(m > 0.35, np.minimum(q, minimum_filter(median_filter(z, 3), 7)), q)
    return _fit(q, width, height)

def read_zb(path: str, width: int | None = None, height: int | None = None) -> F32:
    """depth of the scene without the heroine: where she stands (and where the lens has smeared her edge) the nearest
    background is continued. For a layer that is laid behind her by her own matte, see comp/film.py layer()"""
    from scipy.ndimage import binary_dilation, distance_transform_edt, median_filter

    z, m = _depth(path)
    q: F32 = median_filter(z, 5)
    if m is not None and (m > 0.004).any():
        h = binary_dilation(m > 0.004, iterations=4 * max(1, m.shape[1] // 1920))
        i = distance_transform_edt(h, return_distances=False, return_indices=True)
        q = q[tuple(i)]
    return _fit(q, width, height)
