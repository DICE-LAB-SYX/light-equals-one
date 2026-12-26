from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools
import math
import os
import sys
import time
from typing import Final, NamedTuple, Protocol, cast, final

from common import gl
from common.kinds import F32, F64, Bools, Floats, Ints, f32
from common.opts import opt
from common.say import say
from common.untyped import module

from PIL import Image, ImageDraw
import cv2
import moderngl
import numba as nb
import numpy as np

# mixed order of 256 numbers, twice; directions of the gradients
type Table = tuple[Ints, F32, F32]
type Pair = tuple[float, float]

HERE: Final[str] = os.path.dirname(os.path.abspath(__file__))
OUT: Final[str] = HERE + "/_ink"

# ---------------------------------------------------------------- the formula
def perm(seed: int) -> Table:
    r = np.random.default_rng(seed)
    p = r.permutation(256).astype(np.int32)
    a = r.uniform(0, 2 * np.pi, 256).astype(np.float32)
    return np.concatenate([p, p]), np.cos(a), np.sin(a)

@nb.njit(fastmath=True, cache=True)
def perlin(x: float, y: float, ps: Ints, gx: F32, gy: F32) -> float:
    xi = math.floor(x)
    yi = math.floor(y)
    xf = x - xi
    yf = y - yi
    u = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
    v = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
    kx = xi & 255
    ky = yi & 255

    def g(ix: int, iy: int, dx: float, dy: float) -> float:
        row: int = ps[ix & 255]
        h: int = ps[row + (iy & 255)]
        return gx[h] * dx + gy[h] * dy

    a = g(kx, ky, xf, yf)
    b = g(kx + 1, ky, xf - 1, yf)
    c = g(kx, ky + 1, xf, yf - 1)
    d = g(kx + 1, ky + 1, xf - 1, yf - 1)
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 1.5

@nb.njit(fastmath=True, cache=True)
def ridged(
    x: float, y: float, ps: Ints, gx: F32, gy: F32, h: float, lac: float, octv: int, offset: float, gain: float
) -> float:
    """Musgrave ridged multifractal: s0=(o-|N|)^2 ; w=clamp(s*g) ; s_i=(o-|N(l^i p)|)^2 w ; sum s_i l^(-iH)"""
    s = offset - abs(perlin(x, y, ps, gx, gy))
    s *= s
    r = s
    w = 1.0
    f = 1.0
    for i in range(1, octv):
        x *= lac
        y *= lac
        f *= lac ** (-h)
        w = s * gain
        w = 0.0 if w < 0 else 1.0 if w > 1 else w
        s = offset - abs(perlin(x + 13.7 * i, y - 7.3 * i, ps, gx, gy))
        s *= s * w
        r += s * f
    return r

@nb.njit(fastmath=True, cache=True)
def fbm(x: float, y: float, ps: Ints, gx: F32, gy: F32, octv: int, rough: float = 0.5) -> float:
    a = 1.0
    s = 0.0
    t = 0.0
    for _i in range(octv):
        s += a * perlin(x, y, ps, gx, gy)
        t += a
        a *= rough
        x = x * 2.03 + 5.1
        y = y * 2.03 - 3.7
    return s / t

@nb.njit(parallel=True, fastmath=True, cache=True)
def field(
    nx: int,
    ny: int,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    ps: Ints,
    gx: F32,
    gy: F32,
    h: float,
    lac: float,
    octv: int,
    offset: float,
    gain: float,
    warp: float,
    p2: Ints,
    gx2: F32,
    gy2: F32,
) -> F32:
    out = np.empty((ny, nx), np.float32)
    for j in nb.prange(ny):
        y = y0 + (y1 - y0) * j / (ny - 1)
        for i in range(nx):
            x = x0 + (x1 - x0) * i / (nx - 1)
            wx = fbm(x * 0.7 + 3.1, y * 0.7 + 1.7, p2, gx2, gy2, 3) * warp
            wy = fbm(x * 0.7 - 8.3, y * 0.7 + 9.2, p2, gx2, gy2, 3) * warp
            out[j, i] = ridged(x + wx, y + wy, ps, gx, gy, h, lac, octv, offset, gain)
    return out

@nb.njit(parallel=True, fastmath=True, cache=True)
def noise2(h: int, w: int, sx: float, sy: float, ps: Ints, gx: F32, gy: F32, octv: int, rough: float) -> F32:
    out = np.empty((h, w), np.float32)
    for j in nb.prange(h):
        for i in range(w):
            out[j, i] = fbm(i / sx, j / sy, ps, gx, gy, octv, rough)
    return out

# ------------------------------------------------------- what the painter sees: front view, hidden parts removed
@nb.njit(parallel=True, fastmath=True, cache=True)
def view(h: F32, w: int, hp: int, base: float, sinb: float, dy: float) -> F32:
    """h[y,x] in pixels of height; y=0 nearest. Screen row (from the bottom) = base + h*1 + y*dy*sinb. -> depth index
    map (-1 = sky)"""
    ny, nx = h.shape
    dep = np.full((hp, w), -1.0, np.float32)
    for c in nb.prange(w):
        fx = c * (nx - 1) / (w - 1)
        i = int(fx)
        i = min(i, nx - 2)
        f = fx - i
        top = 0
        prev = -1e9
        for j in range(ny):
            z = base + (h[j, i] * (1 - f) + h[j, i + 1] * f) + j * dy * sinb
            r = int(z)
            if r >= top:
                r = min(r, hp - 1)
                for k in range(top, r + 1):
                    dep[hp - 1 - k, c] = (
                        j if z <= prev + 1 or r == top else j - 1 + min(1.0, max(0.0, (k - prev) / (z - prev)))
                    )
                top = r + 1
                if top >= hp:
                    break
            prev = z
    return dep

# ---------------------------------------------------------------- brush (moderngl)
VS: Final[str] = """#version 430
in vec2 p; in vec4 a; in vec4 b; in vec4 c; in vec2 d; uniform vec2 res; out vec4 A; flat out vec4 B; flat out vec4 C; flat out vec2 Dd;
void main(){ A=a; B=b; C=c; Dd=d; gl_Position=vec4(p.x/res.x*2.-1.,1.-p.y/res.y*2.,0,1); }"""
FS: Final[str] = """#version 430
in vec4 A; flat in vec4 B; flat in vec4 C; flat in vec2 Dd; out vec4 o; uniform sampler2D paper; uniform int mode;
// A: s, v, half width, u=s/len   B: tone, dry, seed, side   C: t0, duration, soft, wob   Dd: fade along the stroke, wet rim
float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float n(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }
void main(){ float s=A.x,v=A.y,w=max(A.z,.5),u=A.w,tone=B.x,dry=B.y,sd=B.z,side=B.w,soft=C.z;
 float sg=v>0.?1.:-1.; float e=abs(v)*(1.+C.w*(n(vec2(s/(w*1.3+6.),sd*17.+sg*5.))-.5)+C.w*.6*(n(vec2(s/(w*.35+2.),sd*9.+sg*3.))-.5));
 float cap=max(0.,1.-s/(w*(.75+.5*n(vec2(v*1.7+sd,sd*2.))))); e=length(vec2(e,cap*(.80+.5*n(vec2(v*2.6,sd*5.))))); float body=1.-smoothstep(1.-soft,1.,e); float nb=clamp(w*.62,2.,40.); float g=texture(paper,gl_FragCoord.xy/1024.).r;
 float b1=n(vec2(v*nb*.45+sd*31.+.8*n(vec2(s/90.,sd)),s/(w*7.+46.))); float b2=n(vec2(v*nb+sd*7.,s/(w*2.6+15.))); float skip=n(vec2(s/(w*3.+22.),sd*3.3));
 float load=1.22-dry*(.42+.78*u)-side*dry*.35*(v*.5+.5); float a=smoothstep(-.09,.13,load-(b1*.52+b2*.27+g*.33+skip*.16*dry)); a*=body;
 float t=tone*mix(1.,.38,side*(v*.5+.5))*(1.+.16*(b1-.5))*(1.+.22*exp(-s/(w*1.4+3.))); t*=1.-Dd.x*u*(1.+.5*(b1-.5)); t*=1.+Dd.y*(exp(-(1.-e)*w/3.2)-.25); t*=smoothstep(-.15,.55+soft,s/w); a*=clamp(t,0.,1.);
 if(mode==0) o=vec4(a,a,a,1); else o=vec4(a*(C.x+C.y*u),a,0,1); }"""

@final
@dataclass(slots=True, frozen=True)
class Stroke:
    """a stroke of the brush: points (k,2) in pixels, half width; how black, how dry, the number its hairs come from,
    how much lighter one side is; when it begins and how long it takes; how soft its rim is and how much that wavers;
    how it fades along its way, how dark the ink dries at the rim"""

    points: Floats
    w: float | Floats
    tone: float
    dry: float
    seed: float
    side: float = 0.0
    t0: float = 0.0
    dur: float = 0.1
    soft: float = 0.22
    wob: float = 0.35
    fade: float = 0.0
    rim: float = 0.0

@final
class Brush:
    def __init__(self, width: int, height: int) -> None:
        self.c: moderngl.Context = moderngl.create_standalone_context(require=430)
        self.width: int = width
        self.height: int = height
        self.p: moderngl.Program = self.c.program(vertex_shader=VS, fragment_shader=FS)
        self.p["res"] = (width, height)
        self.paper: moderngl.Texture = self.c.texture(
            (1024, 1024), 1, paper_tooth(1024).astype("f4").tobytes(), dtype="f4"
        )
        self.paper.repeat_x = self.paper.repeat_y = True
        self.p["paper"] = 0

    def draw(self, strokes: Sequence[Stroke]) -> tuple[Floats, Floats]:
        """-> density, arrival (h,w float32)"""
        vs: list[F32] = []
        i_all: list[Ints] = []
        n = 0
        for q in strokes:
            ps: F32 = np.asarray(q.points, "f4")
            k = len(ps)
            if k < 2:
                continue
            ts: F32 = np.gradient(ps, axis=0)
            ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-6
            nn = np.stack([-ts[:, 1], ts[:, 0]], 1)
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
            ls = max(float(d[-1]), 1.0)
            w: F32 = np.broadcast_to(np.asarray(q.w, "f4"), (k,))
            ex = 1.15
            ms = np.zeros((2 * k, 16), "f4")
            ms[0::2, 0:2] = ps + nn * w[:, None] * ex
            ms[1::2, 0:2] = ps - nn * w[:, None] * ex
            ms[0::2, 3] = ex
            ms[1::2, 3] = -ex
            for z in (0, 1):
                ms[z::2, 2] = d
                ms[z::2, 4] = w
                ms[z::2, 5] = d / ls
            ms[:, 6:10] = (q.tone, q.dry, q.seed, q.side)
            ms[:, 10:14] = (q.t0, q.dur, q.soft, q.wob)
            ms[:, 14:16] = (q.fade, q.rim)
            vs.append(ms)
            i = n + 2 * np.arange(k - 1)
            i_all.append(np.stack([i, i + 1, i + 2, i + 1, i + 3, i + 2], 1).ravel())
            n += 2 * k
        out: list[Floats] = []
        if not vs:
            z = np.zeros((self.height, self.width), "f4")
            return z, z
        vb = self.c.buffer(np.concatenate(vs).tobytes())
        ib = self.c.buffer(np.concatenate(i_all).astype("u4").tobytes())
        va = gl.vertex_array(self.c, self.p, [(vb, "2f 4f 4f 4f 2f", "p", "a", "b", "c", "d")], ib)
        t = self.c.texture((self.width, self.height), 4, dtype="f4")
        f = self.c.framebuffer([t])
        self.paper.use(0)
        self.c.enable(moderngl.BLEND)
        self.c.disable(moderngl.CULL_FACE)
        for mode in (0, 1):
            f.use()
            self.c.viewport = (0, 0, self.width, self.height)
            f.clear(0, 0, 0, 0)
            self.p["mode"] = mode
            self.c.blend_func = (
                (moderngl.ONE_MINUS_DST_COLOR, moderngl.ONE) if mode == 0 else (moderngl.ONE, moderngl.ONE)
            )
            va.render(moderngl.TRIANGLES)
            a: F32 = np.frombuffer(f.read(components=4, dtype="f4"), "f4").reshape(self.height, self.width, 4)[::-1]
            out.append(a[..., 0].copy() if mode == 0 else a[..., 0] / np.maximum(a[..., 1], 1e-4))
        for x in (va, vb, ib, f, t):
            x.release()
        return out[0], out[1]

def paper_tooth(n: int, seed: int = 2) -> F32:
    """xuan paper: long soft fibres and fine tooth, tileable, 0..1"""
    rng = np.random.default_rng(seed)
    fs = np.fft.rfft2(rng.standard_normal((n, n)))
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.rfftfreq(n)[None] * n
    r = np.hypot(fx, fy) + 1e-6
    fine = np.fft.irfft2(fs * np.exp(-((r / 300) ** 2)) * (r > 12), s=(n, n))
    _ = np.fft.rfft2(rng.standard_normal((n, n)))
    fib = np.zeros((n, n))
    for a in rng.uniform(0, np.pi, 7).tolist():
        u = fx * np.cos(a) + fy * np.sin(a)
        v = -fx * np.sin(a) + fy * np.cos(a)
        fib += np.abs(
            np.fft.irfft2(
                np.fft.rfft2(rng.standard_normal((n, n))) * np.exp(-((u / 10) ** 2) - (v / 170) ** 2), s=(n, n)
            )
        )
    q = fine / fine.std() * 0.55 + fib / fib.std() * 0.55
    lo, hi = np.percentile(q, (2, 98))
    return np.clip((q - lo) / (hi - lo), 0, 1).astype("f4")

# ---------------------------------------------------------------- reading the mountain
@nb.njit(parallel=True, fastmath=True, cache=True)
def look_up(dep: F32, fs: F32, w: int, hp: int) -> F32:
    """sample a terrain field fs[y,x] on every visible pixel"""
    ny, nx = fs.shape
    out = np.zeros((hp, w), np.float32)
    for r in nb.prange(hp):
        for c in range(w):
            d = dep[r, c]
            if d < 0:
                continue
            fx = c * (nx - 1) / (w - 1)
            i = min(int(fx), nx - 2)
            f = fx - i
            j = min(int(d), ny - 2)
            g = d - j
            out[r, c] = (fs[j, i] * (1 - f) + fs[j, i + 1] * f) * (1 - g) + (
                fs[j + 1, i] * (1 - f) + fs[j + 1, i + 1] * f
            ) * g
    return out

@nb.njit(fastmath=True, cache=True)
def bil(fs: F32, x: float, y: float) -> float:
    ny, nx = fs.shape
    x = min(max(x, 0.0), nx - 1.001)
    y = min(max(y, 0.0), ny - 1.001)
    i = int(x)
    j = int(y)
    f = x - i
    g = y - j
    return (fs[j, i] * (1 - f) + fs[j, i + 1] * f) * (1 - g) + (fs[j + 1, i] * (1 - f) + fs[j + 1, i + 1] * f) * g

@nb.njit(parallel=True, fastmath=True, cache=True)
def walk(
    col: F32,
    row: F32,
    ls: F32,
    h: F32,
    hx: F32,
    hy: F32,
    dep: F32,
    ax: float,
    dy: float,
    base: float,
    sinb: float,
    ms: int,
    lat: F32,
) -> tuple[F32, Ints]:
    """follow the fall line on the terrain from visible pixels and project it back to the picture. lat: sideways
    drift. -> paths (n,ms,2), valid counts"""
    n = len(col)
    hp, wide = dep.shape
    out = np.zeros((n, ms, 2), np.float32)
    cnt = np.zeros(n, np.int32)
    for k in nb.prange(n):
        c = col[k]
        r = row[k]
        j = dep[int(r), int(c)]
        if j < 0:
            continue
        x = c / ax
        st = ls[k] / (ms - 1)
        m = 0
        for q in range(ms):
            z = base + bil(h, x, j) + j * dy * sinb
            pc = x * ax
            pr = hp - 1 - z
            if pc < 1 or pc > wide - 2 or pr < 1 or pr > hp - 2:
                break
            d = dep[int(pr), int(pc)]
            if d < 0 or abs(d - j) > 3.5:
                if q > 0:
                    break
            out[k, m, 0] = pc
            out[k, m, 1] = pr
            m += 1
            gx = bil(hx, x, j)
            gy = bil(hy, x, j)
            g = math.sqrt(gx * gx + gy * gy) + 1e-6
            t = st / math.sqrt(1 + g * g)
            x += (-gx / g * t + lat[k] * st * 0.35) / ax
            j += -gy / g * t / dy
        cnt[k] = m
    return out, cnt

def smooth1(a: Floats, width: float) -> F64:
    k = max(1, int(width))
    if len(a) <= 2:
        return a.astype(float)
    p = np.pad(a, (k, k), mode="edge")
    w = np.hanning(2 * k + 3)[1:-1]
    w /= w.sum()
    return np.convolve(p, w, "valid")

def resample(ps: Floats, step: float) -> F64:
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(ps, axis=0).T))]
    n = max(3, int(d[-1] / step) + 1)
    s = np.linspace(0, float(d[-1]), n)
    return np.stack([np.interp(s, d, ps[:, 0]), np.interp(s, d, ps[:, 1])], 1)

class Edge(NamedTuple):
    """where a near fold hides what is behind it: ordered points, share of them that stand against the sky"""

    points: F32
    sky: float

def contours(dep: F32, slices: F64, jump: float, minlen: int = 26) -> list[Edge]:
    hp: int = dep.shape[0]
    w: int = dep.shape[1]
    out: list[Edge] = []
    prev = -1e9
    vis = dep >= 0
    for d in slices:
        reg = vis & (dep <= d)
        top = np.where(reg.any(0), reg.argmax(0), hp)
        ok = top < hp - 3
        t = np.clip(top, 2, hp - 1)
        front = dep[np.minimum(t + 1, hp - 1), np.arange(w)]
        behind = dep[np.maximum(t - 2, 0), np.arange(w)]
        sky = behind < 0
        ok &= (front > prev) & (sky | (behind - front > jump))
        prev = d
        i = 0
        while i < w:
            if not ok[i]:
                i += 1
                continue
            j = i
            while j + 1 < w and (ok[j + 1] or (j + 2 < w and ok[j + 2])) and abs(int(t[j + 1]) - int(t[j])) < hp * 0.22:
                j += 1
            if j - i >= minlen:
                ps = np.stack([np.arange(i, j + 1), t[i : j + 1]], 1).astype("f4")
                out.append(Edge(ps, float(sky[i : j + 1].mean())))
            i = j + 1
    return out

def ss(a: float | Floats, b: float | Floats, x: float | Floats) -> F64:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def blur(a: Floats, s: float) -> Floats:
    return f32(cv2.GaussianBlur(a.astype("f4"), (0, 0), s)) if s > 0.3 else a

@nb.njit(parallel=True, cache=True)
def edge_dist(dep: F32, jump: float) -> tuple[F32, F32]:
    """pixels below the last edge of the own fold, and pixels above the edge of the fold in front (large = none)"""
    hp, wide = dep.shape
    dn = np.full((hp, wide), 1e4, np.float32)
    up = np.full((hp, wide), 1e4, np.float32)
    for c in nb.prange(wide):
        d = 1e4
        for r in range(1, hp):
            if dep[r, c] < 0:
                d = 1e4
                continue
            if dep[r - 1, c] < 0 or dep[r - 1, c] - dep[r, c] > jump:
                d = 0.0
            dn[r, c] = d
            d += 1
        d = 1e4
        for r in range(hp - 2, -1, -1):
            if dep[r, c] < 0:
                break
            if dep[r, c] - dep[r + 1, c] > jump:
                d = 0.0
            up[r, c] = d
            d += 1
    return dn, up

def bell(x: F64, c: float, w: float) -> F64:
    return np.exp(-(((x - c) / w) ** 2))

@final
@dataclass(slots=True, frozen=True)
class Painting:
    """one range of the scroll. Its picture in texels, `scale` of them to a screen pixel; ground and peaks (height,
    middle, width; x runs 0..1 over the width) form the mountains out of a patch of noise, units = size of the patch.
    h, lac, octv, offset, gain: the ridged multifractal; top: height of the highest summit as a part of the picture"""

    height: int
    seed: int
    ground: float
    peaks: tuple[tuple[float, float, float], ...]
    units: Pair
    pw: float
    top: float
    tone: float
    bold: float
    mist: Pair
    h: float
    width: int = 6144
    scale: float = 2.0
    lac: float = 2.05
    octv: int = 9
    offset: float = 1.0
    gain: float = 1.9
    warp: float = 0.35
    base: float = 0.02
    sinb: float = 0.17
    deep: float = 0.30
    light: tuple[float, float, float] = (-0.62, -0.45, 0.64)
    falls: tuple[tuple[float, float, float, float], ...] = ()  # x, from which height to which, half width
    trees: float = 0.0
    washes: float = 1.7
    lines: float = 1.25
    dry: float = 0.55
    contrast: Pair = (0.03, 0.70)
    fibre: float = 2.0
    wet: float = 0.35
    gap: float = 1.6

@final
@dataclass(slots=True, frozen=True)
class Painted:
    """density of the lines and of the wash, where the range is, when line and wash arrive, how clear of the mist"""

    line: Floats
    wash: Floats
    mask: Floats
    t_line: Floats
    t_wash: Floats
    mist: Floats

def paint(p: Painting) -> Painted:
    t0 = time.time()
    wide, hp, seed, tone, big = p.width, p.height, p.seed, p.tone, p.scale
    rng = np.random.default_rng(seed)
    nx = wide // 3
    ny = int(nx * p.units[1] / p.units[0])
    p1 = perm(seed)
    p2 = perm(seed + 99)
    dy = p.deep * wide / ny * 1.0
    x1, y1 = p.units
    h: Floats = field(nx, ny, 0, x1, 0, y1, *p1, p.h, p.lac, p.octv, p.offset, p.gain, p.warp, *p2)
    lo, hi = h.min(), np.percentile(h, 99.7)
    h = np.clip((h - lo) / (hi - lo), 0, 1.25) ** p.pw
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    e = np.full((1, nx), p.ground)
    for tall, at, spread in p.peaks:
        e = e + tall * bell(x[None, :], at, spread)
    h = h * e * np.clip(y / 0.22, 0, 1)[:, None] ** 0.9
    bk = np.arange(ny)[:, None] * dy * p.sinb
    hill: F32 = (h * np.min((p.top * hp - p.base * hp - bk) / np.maximum(h, 1e-3))).astype("f4")
    ax = (wide - 1) / (nx - 1)
    hx: F32 = np.gradient(hill, ax, axis=1).astype("f4")
    hy: F32 = np.gradient(hill, dy, axis=0).astype("f4")
    bs = p.base * hp
    dep = view(hill, wide, hp, bs, p.sinb, dy)
    vis = dep >= 0
    n = np.stack([-hx, -hy, np.ones_like(hill)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ls = np.array(p.light)
    ls = ls / np.linalg.norm(ls)
    lam = (n @ ls).astype("f4")
    sc = big * 7 / ax
    hollow = (blur(hill, sc * 2.2) - hill) + (blur(hill, sc * 7) - hill) * 0.45
    hollow = (hollow / (np.std(hollow) + 1e-6)).astype("f4")
    steep = np.sqrt(hx**2 + hy**2)
    hol = look_up(dep, hollow, wide, hp)
    lams = look_up(dep, lam, wide, hp)
    ste = look_up(dep, steep.astype("f4"), wide, hp)
    dn, up = edge_dist(dep, ny * 0.022)
    rr = (hp - 1 - np.arange(hp))[:, None] / hp
    mn = noise2(hp // 4, wide // 4, wide / 4 / 3.2, hp / 4 / 9.0, *perm(seed + 5), 4, 0.5)
    mn = cv2.resize(mn, (wide, hp), interpolation=cv2.INTER_CUBIC)
    ms = ss(p.mist[0], p.mist[1], rr + mn * 0.20) * vis
    lumps = noise2(hp // 4, wide // 4, wide / 4 / 11.0, wide / 4 / 11.0, *perm(seed + 6), 4, 0.55)
    lumps = cv2.resize(lumps, (wide, hp))
    fine_n = noise2(hp, wide, 26 * big, 26 * big, *perm(seed + 7), 4, 0.6)
    shade = ss(0.60, 0.02, lams)
    tops = np.exp(-dn / (70 * big))
    behind = np.exp(-up / (34 * big))
    ts = (
        0.10 * ss(-0.2, 1.6, hol)
        + 0.26 * ss(0.4, 2.4, hol)
        + 0.42 * shade * (0.55 + 0.45 * tops)
        + 0.30 * behind
        + 0.12 * ss(1.2, 4.0, ste)
        + 0.10 * tops
    )
    ts = np.clip(ts * (1 + 1.1 * lumps), 0, 1) * vis
    ts = (ss(*p.contrast, ts) * ms).astype("f4")
    say(f"  terrain {time.time() - t0:.1f}s")
    st: list[Stroke] = []

    def shaken(q: Floats, a: float) -> F64:
        return q + np.stack([noise_line(len(q), rng, 9), noise_line(len(q), rng, 9)], 1) * a

    def clear(x: float, y: float) -> np.float64:
        return ms[int(np.clip(y, 0, hp - 1)), int(np.clip(x, 0, wide - 1))]

    def number() -> float:
        return rng.random() * 50

    # 1 contour: from every peak down both sides, wet and heavy at the start, running dry
    if p.lines > 0:
        for edge, sky in contours(dep, np.linspace(ny * 0.04, ny, 34), ny * 0.022, minlen=int(20 * big)):
            r = smooth1(edge[:, 1], 1.0 * big)
            ps = np.stack([edge[:, 0], r], 1)
            g = smooth1(r, 10 * big)
            turns = [
                i
                for i in range(2, len(g) - 2)
                if (g[i] < g[i - 1] and g[i] <= g[i + 1]) or (g[i] > g[i - 1] and g[i] >= g[i + 1])
            ]
            for a, b in itertools.pairwise([0, *turns, len(g) - 1]):
                if b - a < 4:
                    continue
                seg = ps[a : b + 1]
                right = seg[-1, 1] > seg[0, 1]
                seg = seg if right else seg[::-1]
                qs = resample(seg, 5 * big)
                heavy = (1.0 if right else 0.55) * (1.0 if sky > 0.5 else 0.72)
                i = 0
                while i < len(qs) - 4:
                    cut = int(rng.uniform(16, 70))
                    q = qs[max(0, i - 1) : i + cut]
                    i += cut + int(rng.exponential(1.2))
                    if len(q) < 4:
                        continue
                    mm = clear(*q[len(q) // 2])
                    if mm < 0.08 or rng.random() > (0.30 + mm * 1.2) * p.gap:
                        continue
                    u = np.linspace(0, 1, len(q))
                    w = (
                        (1.1 + 6.2 * rng.beta(1.5, 2.4) * heavy)
                        * big
                        * p.lines
                        * (0.40 + 0.85 * np.exp(-u * 4) + 0.40 * np.sin(np.pi * u) ** 0.7)
                        * (1 - 0.85 * u**2.6)
                    )
                    st.append(
                        Stroke(
                            points=shaken(q, 1.3 * big),
                            w=w,
                            tone=tone * mm**0.6 * rng.uniform(0.70, 1.0) * (1.0 if sky > 0.5 else 0.80),
                            dry=float(np.clip(rng.normal(p.dry, 0.25), 0.0, 1)),
                            soft=0.14,
                            side=float(rng.choice([0, 0.35])),
                            wob=0.55,
                            seed=number(),
                            fade=0.25,
                            t0=0.02 + 0.30 * rng.random() + 0.25 * (1 - mm),
                            dur=0.22,
                        )
                    )

    # 2 texture: hung from the edges of the folds and pulled down the fall line. From big wet strokes to small dry ones
    def cun(
        count: float,
        long: Pair,
        wide_: Pair,
        tn: float,
        dr: float,
        side: float,
        power: float,
        start: float = 0.0,
        soft: float = 0.2,
        lat: float = 0.22,
        fade: float = 0.35,
        rim: float = 0.0,
        taper: float = 0.45,
        cls: float = 0.0,
    ) -> None:
        n_ = int(count * wide * hp / (big * big) / 1e6)
        c = rng.uniform(2, wide - 3, n_ * 9)
        r = rng.uniform(2, hp - 3, n_ * 9)
        ri, ci = r.astype(int), c.astype(int)
        t = ts[ri, ci]
        pr = t**power
        if start:
            pr = pr * np.exp(-dn[ri, ci] / (start * big)) * 2.2
        k = rng.random(len(c)) < pr
        c, r, t = c[k][:n_], r[k][:n_], t[k][:n_]
        if not len(c):
            return
        lns = rng.uniform(*long, len(c)) * big * (0.55 + 0.75 * t)
        path, cnt = walk(
            col=c.astype("f4"),
            row=r.astype("f4"),
            ls=lns.astype("f4"),
            h=hill,
            hx=hx,
            hy=hy,
            dep=dep,
            ax=ax,
            dy=dy,
            base=bs,
            sinb=p.sinb,
            ms=15,
            lat=rng.normal(0, lat, len(c)).astype("f4"),
        )
        for i in np.flatnonzero(cnt > 4):
            q = path[i, : cnt[i]]
            u = np.linspace(0, 1, len(q))
            sg = np.diff(q, axis=0)
            ln = np.hypot(sg[:, 0], sg[:, 1])
            an = np.unwrap(np.arctan2(sg[:, 1], sg[:, 0]))
            wm = rng.uniform(*wide_) * big
            if ln.sum() < 2.4 * wm or np.abs(np.diff(an)).sum() > 1.5:
                continue  # a wide brush cannot turn on the spot
            w = wm * (0.35 + 0.9 * np.sin(np.pi * np.clip(u * 0.90 + 0.08, 0, 1)) ** 0.7) * (1 - taper * u)
            tt = t[i]
            mm = clear(*q[0])
            st.append(
                Stroke(
                    points=shaken(q, 1.0 * big),
                    w=w,
                    tone=min(1.0, tone * tn * (0.35 + 0.90 * tt) * mm**0.5 * rng.uniform(0.65, 1.12)),
                    dry=float(np.clip(rng.normal(dr, 0.2), 0, 1)),
                    side=side * float(rng.choice((-1, 1, 1))),
                    soft=soft,
                    wob=0.55,
                    fade=fade,
                    rim=rim,
                    seed=number(),
                    t0=0.14 + cls + 0.34 * rng.random() + 0.25 * (1 - mm),
                    dur=0.12,
                )
            )

    b = p.bold
    # wet masses that hang from the ridges
    cun(
        count=150 * b * p.wet,
        long=(110, 300),
        wide_=(16, 40),
        tn=0.50,
        dr=0.22,
        side=0.55,
        power=1.5,
        start=46,
        soft=0.55,
        fade=0.75,
        rim=0.25,
        taper=0.2,
    )
    # broad side strokes with flying white
    cun(
        count=330 * b * p.wet**0.5,
        long=(60, 170),
        wide_=(9, 22),
        tn=0.74,
        dr=0.62,
        side=0.85,
        power=1.7,
        start=60,
        soft=0.28,
        fade=0.55,
        lat=0.32,
        cls=0.05,
    )
    cun(700 * b, (40, 120), (4, 10), 0.86, 0.60, 0.6, 1.5, start=120, fade=0.45, cls=0.10)
    # hemp-fibre strokes
    cun(3000 * p.fibre, (30, 104), (1.0, 3.0), 0.78, p.dry + 0.05, 0.25, 1.05, fade=0.40, cls=0.15)
    cun(1500 * p.fibre, (16, 52), (0.6, 1.5), 0.90, p.dry, 0.1, 1.5, cls=0.20)
    cun(520, (8, 24), (1.2, 3.4), 1.0, 0.30, 0, 2.4, start=50, cls=0.2)
    # 3 moss dots in clusters and small pines
    if p.trees > 0:
        for ps, _sky in contours(dep, np.linspace(ny * 0.04, ny, 20), ny * 0.03, minlen=int(30 * big)):
            r = smooth1(ps[:, 1], 3 * big)
            i = 0
            while i < len(r):
                i += int(rng.exponential(150 * big / p.trees) + 4)
                if i >= len(r):
                    break
                x0, y0 = ps[i, 0], r[i]  # single and double precision: the dots keep them
                mm = clear(x0, y0 + 3 * big)
                if mm < 0.30:
                    continue
                for _ in range(rng.integers(5, 18)):
                    cx = x0 + rng.normal(0, 15 * big)
                    cy = r[int(np.clip(cx - ps[0, 0], 0, len(r) - 1))] + rng.normal(1.5, 4.5) * big
                    a = rng.normal(0.2, 0.6)
                    ln = rng.uniform(1.0, 5.0) * big
                    st.append(
                        Stroke(
                            points=np.array(
                                [
                                    [cx - ln * math.cos(a), cy - ln * math.sin(a)],
                                    [cx, cy],
                                    [cx + ln * math.cos(a), cy + ln * math.sin(a)],
                                ]
                            ),
                            w=np.array([0.6, 1.0, 0.5]) * rng.uniform(0.9, 3.6) * big,
                            tone=tone * rng.uniform(0.45, 1.0) * mm**0.4,
                            dry=0.2,
                            soft=0.35,
                            wob=0.9,
                            seed=number(),
                            t0=0.6 + 0.3 * rng.random(),
                            dur=0.02,
                        )
                    )
                if rng.random() < 0.5:
                    for _k in range(rng.integers(1, 4)):
                        q = int(np.clip(i + int(rng.normal(0, 16 * big)), 0, len(r) - 1))
                        tall = rng.uniform(16, 42) * big * p.trees**0.3
                        st += pine(float(ps[q, 0]), float(r[q]) + 2 * big, tall, rng, tone * mm**0.4, big)
    l_, tl = Brush(wide, hp).draw(st)
    inside = ss(0.2, 0.8, blur(vis.astype("f4"), 1.6 * big))
    # ink that has crept into the wet paper around the heavy strokes
    fib = np.tile(paper_tooth(1024, 9), (hp // 1024 + 1, wide // 1024 + 1))[:hp, :wide]
    c1 = blur(l_, 5 * big)
    c2 = blur(l_, 15 * big)
    creep = (
        np.clip(
            ss(0.30, 0.85, c1 + (fine_n + fib - 0.5) * 0.22) * 0.30
            + ss(0.32, 0.80, c2 + (fine_n * 1.2 + fib - 0.5) * 0.16) * 0.24,
            0,
            1,
        )
        * ms
        * inside
    )
    l_ = 1 - (1 - l_) * (1 - creep * tone)
    say(f"  {len(st)} strokes {time.time() - t0:.1f}s")
    # 4 wash: transparent layers with drying edges, pigment settles in the paper; soft and level where the mist begins
    pt = np.tile(paper_tooth(1024), (hp // 1024 + 1, wide // 1024 + 1))[:hp, :wide]
    t0s = ts / np.maximum(ms, 0.05)
    g0 = blur(np.where(vis, t0s, 0), 7 * big) * 0.62 + blur(np.where(vis, t0s, 0), 30 * big) * 0.62
    wds = np.zeros((hp, wide), "f4")
    vv = blur(vis.astype("f4"), 1.0)
    for i, (lv, a) in enumerate(((0.07, 0.10), (0.17, 0.14), (0.30, 0.18), (0.46, 0.22), (0.63, 0.24))):
        nz = noise2(hp // 2, wide // 2, 70 * big / 2, 70 * big / 2, *perm(seed + 20 + i), 5, 0.62)
        nz = cv2.resize(nz, (wide, hp))
        xw = g0 + nz * 0.17 + fine_n * 0.035
        d = ss(lv - 0.015, lv + 0.045, xw)
        rim = np.exp(-np.maximum(xw - lv, 0) / 0.022) * d
        wds = 1 - (1 - wds) * (1 - np.clip(a * p.washes * tone * d * (1 + 0.45 * rim) * (0.86 + 0.30 * pt), 0, 1))
    soft_top = ss(p.mist[0] * 0.7, p.mist[1] * 1.15, rr + mn * 0.16 + fine_n * 0.015)
    wds = (wds * soft_top + blur(wds * soft_top, 40 * big) * 0.25) * vv
    tw = np.clip(0.35 + 0.5 * (1 - g0 / (g0.max() + 1e-6)) + fine_n * 0.12, 0, 1)
    for cx, z0, z1, wd in p.falls:  # a waterfall is paper left empty: one upright stroke, broken by ledges
        rows = np.arange(int(hp * (1 - z1)), int(hp * (1 - z0)))
        for r in rows:
            u = (r - rows[0]) / len(rows)
            c = cx * wide + 3.5 * big * math.sin(u * 5.3 + 1) + 2.0 * big * math.sin(u * 13.1)
            ww = wd * big * (0.50 + 0.85 * u + 0.16 * math.sin(u * 41))
            cc = np.arange(max(0, int(c - ww * 7)), min(wide, int(c + ww * 7)))
            fr = fine_n[r, cc]
            m = ss(ww * 1.15, ww * 0.80, np.abs(cc - c + fr * ww * 0.6))
            gapd = ss(0.55, 0.8, abs(math.sin(u * 7.7 + 0.5))) * 0.0
            keep = 1 - m * 0.98 * (1 - gapd)
            l_[r, cc] *= keep
            wds[r, cc] *= keep
            edge = (
                np.exp(-(((np.abs(cc - c) - ww * 1.9) / (ww * 0.85)) ** 2))
                * np.clip(0.55 + 1.1 * fr, 0, 1)
                * ss(0, 0.06, u)
                * ss(1, 0.55, u)
            )
            l_[r, cc] = 1 - (1 - l_[r, cc]) * (1 - np.clip(edge * 0.9 * tone, 0, 1))
    say(f"  done {time.time() - t0:.1f}s")
    return Painted(
        line=l_,
        wash=np.clip(wds, 0, 1),
        mask=ss(0.15, 0.85, blur(vis.astype("f4"), 0.8)),
        t_line=tl,
        t_wash=tw,
        mist=ms,
    )

def noise_line(n: int, rng: np.random.Generator, k: int) -> F64:
    a = rng.normal(0, 1, n // max(1, k) + 3)
    return np.interp(np.arange(n) / max(1, k), np.arange(len(a)), a)

def pine(x: float, y: float, h: float, rng: np.random.Generator, tone: float, s: float) -> list[Stroke]:
    """small mountain pine: a bent trunk and a few flat pads"""
    st: list[Stroke] = []
    lean = rng.normal(0, 0.22)
    u = np.linspace(0, 1, 7)
    ts = np.stack([x + lean * h * u + h * 0.06 * np.sin(u * 5 + rng.random() * 6), y - h * u], 1)
    st.append(
        Stroke(
            points=ts,
            w=(0.055 * h * (1 - u * 0.75) + 0.3 * s),
            tone=tone * 0.95,
            dry=0.15,
            soft=0.2,
            wob=0.5,
            seed=rng.random() * 50,
            t0=0.7,
            dur=0.1,
        )
    )
    for _i in range(rng.integers(3, 7)):
        v = rng.uniform(0.38, 1.02)
        c = ts[min(6, int(v * 6))]
        sd = float(rng.choice((-1, 1)))
        ln = h * rng.uniform(0.18, 0.42) * (1.25 - v * 0.7)
        for _k in range(rng.integers(2, 5)):
            p0 = c + np.array([sd * ln * rng.uniform(-0.2, 0.6), rng.normal(0, 0.03 * h)])
            st.append(
                Stroke(
                    points=p0 + np.array([[-ln * 0.5, 0.02 * h], [0, -0.045 * h], [ln * 0.5, 0.02 * h]]),
                    w=np.array([0.4, 1.0, 0.35]) * h * rng.uniform(0.035, 0.065),
                    tone=tone * rng.uniform(0.75, 1),
                    dry=0.25,
                    soft=0.35,
                    wob=0.9,
                    seed=rng.random() * 50,
                    t0=0.75 + 0.2 * rng.random(),
                    dur=0.02,
                )
            )
    return st

PAPER: Final[F64] = np.array([0.945, 0.915, 0.860])
INK: Final[F64] = np.array([0.070, 0.058, 0.054])

# ---------------------------------------------------------------- the scroll used in the film
# A long scroll: slender peaks in groups, range behind range, mist between
SCROLL: Final[dict[str, Painting]] = {
    "far2": Painting(
        height=900,
        seed=35,
        ground=0.34,
        peaks=(
            (0.60, 0.30, 0.035),
            (0.42, 0.36, 0.03),
            (0.46, 0.44, 0.05),
            (0.62, 0.76, 0.04),
            (0.50, 0.93, 0.04),
            (0.30, 0.10, 0.06),
        ),
        units=(12, 2.4),
        pw=1.3,
        top=0.92,
        tone=0.25,
        bold=0.35,
        fibre=0.8,
        lines=0.7,
        washes=2.0,
        mist=(0.20, 0.66),
        h=1.2,
        octv=8,
    ),
    "far1": Painting(
        height=1200,
        seed=58,
        ground=0.16,
        peaks=(
            (1.0, 0.520, 0.030),
            (0.80, 0.555, 0.022),
            (0.62, 0.485, 0.020),
            (0.72, 0.155, 0.035),
            (0.55, 0.115, 0.022),
            (0.62, 0.955, 0.035),
            (0.24, 0.33, 0.06),
        ),
        units=(11, 2.3),
        pw=1.7,
        top=0.92,
        tone=0.44,
        bold=0.6,
        fibre=1.2,
        lines=0.9,
        washes=1.8,
        mist=(0.24, 0.62),
        h=1.15,
        octv=8,
    ),
    "left": Painting(
        height=960,
        seed=77,
        ground=0.18,
        peaks=(
            (0.95, 0.235, 0.040),
            (0.70, 0.295, 0.028),
            (0.52, 0.180, 0.028),
            (0.44, 0.445, 0.040),
            (0.80, 0.905, 0.045),
            (0.30, 0.60, 0.08),
        ),
        units=(10.5, 2.2),
        pw=1.5,
        top=0.92,
        tone=0.70,
        bold=0.8,
        fibre=1.6,
        mist=(0.20, 0.58),
        trees=0.7,
        h=1.15,
    ),
    "main": Painting(
        height=1400,
        seed=102,
        ground=0.15,
        peaks=(
            (0.98, 0.640, 0.040),
            (0.86, 0.700, 0.030),
            (0.70, 0.585, 0.026),
            (0.56, 0.765, 0.040),
            (0.40, 0.835, 0.035),
            (0.26, 0.27, 0.06),
            (0.22, 0.44, 0.05),
            (0.20, 0.10, 0.05),
        ),
        units=(9, 2.2),
        pw=2.0,
        top=0.93,
        tone=1.0,
        bold=0.9,
        mist=(0.15, 0.46),
        trees=0.8,
        h=1.2,
        falls=((0.668, 0.17, 0.36, 2.6),),
    ),
    "near": Painting(
        height=520,
        seed=41,
        ground=0.10,
        peaks=(
            (0.90, 0.905, 0.055),
            (0.62, 0.835, 0.035),
            (0.80, 0.105, 0.05),
            (0.46, 0.165, 0.03),
            (0.30, 0.50, 0.05),
            (0.24, 0.60, 0.04),
            (0.18, 0.36, 0.05),
        ),
        units=(12, 1.9),
        pw=1.2,
        top=0.92,
        tone=1.0,
        bold=1.1,
        mist=(-0.06, 0.20),
        trees=0.9,
        h=1.1,
        deep=0.10,
        contrast=(0.04, 0.70),
    ),
}

class _Paths(Protocol):
    def find_costs(self, starts: list[tuple[int, int]]) -> tuple[Floats, Ints]: ...

class _Graph(Protocol):
    def MCP_Geometric(self, costs: Floats) -> _Paths: ...

def travel(speed: Floats, seedmask: Bools) -> F32:
    """time ink needs to creep from the stroke into wet paper: Dijkstra over a field of fibres"""
    ys, xs = np.nonzero(seedmask)
    m = cast(_Graph, module("skimage.graph")).MCP_Geometric(1.0 / np.maximum(speed, 1e-3))
    st = list(zip(ys[::3], xs[::3]))
    c, _trace = m.find_costs(st)
    return c.astype("f4")

def paint_stroke(width: int = 12288, height: int = 768, units: float = 6.0, seed: int = 4) -> tuple[Floats, F64, F64]:
    """the one horizontal stroke: heavy wet start, flying white at the end, splashes; and how it bleeds. Covers
    `units` along and units*height/width across; half width of the stroke about .021 units."""
    px = width / units
    rng = np.random.default_rng(seed)
    st: list[Stroke] = []
    u = np.linspace(0, 1, 260)
    x = u * (width - 1)
    mid = height / 2 + 7 * np.sin(u * 7.1 + 0.5) + 4 * np.sin(u * 17 + 2) + 2.2 * np.sin(u * 43)
    w0 = 0.0205 * px
    ps = np.stack([x, mid], 1)
    press = 0.74 + 0.34 * np.sin(u * 5.3 + 0.6) * 0.8 + 0.22 * np.sin(u * 12.7 + 2.1) + 0.12 * np.sin(u * 31 + 1)
    press = np.clip(press, 0.42, 1.5) * (0.04 + 0.96 * ss(1.0, 0.90, u))
    st.append(Stroke(points=ps, w=w0 * press, tone=0.99, dry=0.70, soft=0.10, wob=0.42, side=0.12, seed=3.1))
    st.append(
        Stroke(
            points=ps + np.array([0, -w0 * 0.12]),
            w=w0 * press * 0.80,
            tone=0.97,
            dry=0.30,
            soft=0.2,
            wob=0.5,
            seed=11.7,
        )
    )
    st.append(
        Stroke(
            points=ps + np.array([0, w0 * 0.42]),
            w=w0 * press * 0.60,
            tone=0.92,
            dry=0.92,
            soft=0.2,
            wob=0.5,
            side=0.3,
            seed=21.3,
        )
    )
    for _ in range(16):
        a = rng.uniform(0.05, 0.92)
        n = int(rng.uniform(14, 40))
        i0 = int(a * 250)
        i1 = min(259, i0 + n)
        q = ps[i0:i1] + np.array([0, rng.choice((-1, 1)) * w0 * rng.uniform(0.75, 1.15)])
        if len(q) > 4:
            st.append(
                Stroke(
                    points=q,
                    w=w0 * rng.uniform(0.05, 0.16),
                    tone=0.85,
                    dry=rng.uniform(0.5, 0.95),
                    soft=0.3,
                    wob=0.6,
                    seed=rng.random() * 50,
                )
            )
    for _ in range(260):  # splashes
        cx = rng.uniform(0, width)
        r = float(np.exp(rng.normal(math.log(2.6), 0.75)))
        cy = height / 2 + float(rng.choice((-1, 1))) * (w0 * 1.2 + rng.exponential(w0 * 1.5))
        a = rng.uniform(-0.6, 0.6)
        st.append(
            Stroke(
                points=np.array(
                    [
                        [cx - r * math.cos(a), cy - r * math.sin(a)],
                        [cx, cy],
                        [cx + r * math.cos(a), cy + r * math.sin(a)],
                    ]
                ),
                w=np.array([0.7, 1, 0.6]) * r,
                tone=rng.uniform(0.6, 0.95),
                dry=0.1,
                soft=0.3,
                wob=0.7,
                seed=rng.random() * 50,
            )
        )
    d, _arrival = Brush(width, height).draw(st)
    k = 4
    h, w = height // k, width // k
    d4 = cv2.resize(d, (w, h), interpolation=cv2.INTER_AREA)
    hair = noise2(h, w, 3.2, 20, *perm(71), 4, 0.62)
    blot = noise2(h, w, 46, 34, *perm(72), 5, 0.6)
    wet = noise2(h, w, 190, 400, *perm(73), 4, 0.55)
    sp = np.clip(0.12 + 1.5 * ss(-0.22, 0.42, wet + blot * 0.45), 0.04, 2.2) * np.exp(hair * 1.9 + blot * 1.2)
    ts = travel(sp, d4 > 0.55)
    ts = cv2.resize(ts, (width, height), interpolation=cv2.INTER_CUBIC)
    fine = noise2(height, width, 9, 13, *perm(74), 4, 0.6)
    ts = np.maximum(ts + fine * 3.0, 0)
    lim = 62.0
    dens = np.exp(-ts / 27.0) * 0.60
    rim = np.exp(-(((ts - lim * 0.82) / 5.5) ** 2)) * 0.15
    edge = ss(0.5, 0.36, np.abs(np.arange(height)[:, None] / height - 0.5))
    b_ = np.where(ts < lim, dens + rim, 0) * ss(lim, lim * 0.90, ts) * edge
    return d, np.clip(b_, 0, 1), np.clip(ts / lim, 0, 1)

def paint_seal(n: int = 1024, seed: int = 9) -> tuple[Floats, Floats]:
    """square seal, 作 cut into the stone so that it prints white on red. -> alpha of the paste, amount of paste"""
    k = n * 2
    im = Image.new("L", (k, k), 0)
    d = ImageDraw.Draw(im)
    m = 0.055

    def on_seal(x: float, y: float) -> Pair:
        return ((m + (1 - 2 * m) * x / 100) * k, (m + (1 - 2 * m) * y / 100) * k)

    d.polygon([on_seal(1, 0), on_seal(99.5, 1), on_seal(100, 99), on_seal(0, 100)], fill=255)
    ws = 9.6 * (1 - 2 * m) / 100 * k

    def st(*pts: Pair) -> None:  # a knife stroke: slightly wedge shaped, square ends
        for a, b in itertools.pairwise(np.array(on_seal(*p), float) for p in pts):
            t: F64 = (b - a) / np.linalg.norm(b - a)
            s_ = np.array([-t[1], t[0]])
            a2, b2 = a - t * ws * 0.45, b + t * ws * 0.45
            corners = (a2 + s_ * ws * 0.50, b2 + s_ * ws * 0.56, b2 - s_ * ws * 0.52, a2 - s_ * ws * 0.46)
            d.polygon([(float(q[0]), float(q[1])) for q in corners], fill=0)

    st((37, 13), (31, 31), (13, 49))
    st((27.5, 45), (27.5, 88))  # 亻
    st((57, 12), (53, 27), (42, 43))
    st((57, 28.5), (89, 28.5))
    st((67.5, 28.5), (67.5, 89))
    st((70, 49.5), (88, 49.5))
    st((70, 70.5), (88, 70.5))  # 乍
    a = np.asarray(im.resize((n, n), Image.Resampling.LANCZOS), "f4") / 255
    e1 = noise2(n, n, 26, 26, *perm(seed), 5, 0.62)
    e2 = noise2(n, n, 6, 6, *perm(seed + 1), 4, 0.6)
    b = blur(a, 3.2)
    ms = ss(0.44, 0.56, b + e1 * 0.26 + e2 * 0.13)
    chip = noise2(n, n, 90, 90, *perm(seed + 2), 5, 0.6)
    y, x = np.mgrid[0:n, 0:n] / n - 0.5
    rim = np.maximum(np.abs(x), np.abs(y))
    ms *= 1 - ss(0.18, 0.34, chip + (rim - 0.40) * 2.2) * ss(0.36, 0.42, rim)  # broken corners and edges
    pt = np.tile(paper_tooth(1024), (n // 1024 + 1, n // 1024 + 1))[:n, :n]
    worn = ss(-0.36, -0.10, noise2(n, n, 120, 120, *perm(seed + 3), 6, 0.62) + 0.30 * (pt - 0.5))
    body = np.clip(0.62 + 0.38 * worn - 0.30 * ss(0.62, 0.95, pt) * (1 - worn * 0.5), 0, 1)
    return ms * np.clip(0.35 + worn, 0, 1), body

def u16(a: Floats) -> Ints:
    return (np.clip(a, 0, 1) * 65535 + 0.5).astype("u2")

def u8(a: Floats) -> Ints:
    return (np.clip(a, 0, 1) * 255 + 0.5).astype("u1")

def save(name: str, *channels: Ints, params: Sequence[int] = (cv2.IMWRITE_PNG_COMPRESSION, 2)) -> None:
    """Write a picture of up to three channels (blue, green, red)."""
    os.makedirs(OUT, exist_ok=True)
    _ = cv2.imwrite(f"{OUT}/{name}.png", np.stack(channels, -1), params)

def write(name: str, q: Painted) -> None:
    save(name + "_a", u16(q.mask), u16(q.wash), u16(q.line))
    save(name + "_t", u8(q.mist), u8(q.t_wash), u8(q.t_line))

def main(args: Sequence[str]) -> None:
    only = opt(args, "--only", "")
    if "--stroke" in args or not (only or "--seal" in args):
        d, blot, arrival = paint_stroke()
        save("stroke", u16(arrival), u16(blot), u16(d))
        say("stroke")
        if "--stroke" in args:
            return
    if "--seal" in args or not only:
        alpha, paste = paint_seal()
        save("seal", u8(alpha), u8(paste), u8(alpha), params=())
        say("seal")
        if "--seal" in args:
            return
    for n in only.split(",") if only else SCROLL:
        say(n)
        write(n, paint(SCROLL[n]))

if __name__ == "__main__":
    main(sys.argv[1:])
