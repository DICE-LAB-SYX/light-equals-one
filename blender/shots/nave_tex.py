from __future__ import annotations

from collections.abc import Callable
import hashlib
import inspect
import math
import os
import subprocess
import sys
import time
from typing import Final

from blender.shots.once import once
from common.kinds import F32, F64, Bools, Floats
from common.paths import ROOT
from common.say import say

import numpy as np

D: Final[str] = ROOT + "/blender/shots/_cache/cathedral"
PY: Final[str] = ROOT + "/.venv/Scripts/python.exe"
NAMES: Final[tuple[str, ...]] = ("lime", "marb", "leaf", "floor", "aisle", "banner", "glass")

def tag(n: str) -> str:
    """a texture is drawn again when its own code (or the drawing it starts from) changes"""
    parts: list[Callable[..., object]] = [PAINTERS[n], fbm, sm, warp, blur, rank, stamp, save, cavity]
    if n in ("floor", "aisle"):
        parts += [_relief, _floor_like]
    body = "".join(map(inspect.getsource, parts))
    if n in ("floor", "aisle", "banner"):
        with open(ROOT + "/blender/shots/cathedral_tex.py", encoding="utf-8") as f:
            body += f.read().split("def surface(")[1].split("def ensure(")[0]
    return hashlib.md5(body.encode()).hexdigest()[:8]

def path(n: str) -> str:
    return f"{D}/nv_{n}_{tag(n)}.exr"

def ensure() -> dict[str, str]:
    """-> {name: path}; computes what is missing (one process, the others wait)"""
    ps = {n: path(n) for n in NAMES}
    if not all(map(os.path.exists, ps.values())):
        with once(D + "/nave_tex"):
            if miss := [n for n in NAMES if not os.path.exists(ps[n])]:
                _ = subprocess.run([PY, "-m", "blender.shots.nave_tex", *miss], check=True)
    return ps

# ---- tools
def fbm(
    n: int,
    rng: np.random.Generator,
    p: float = 1.2,
    lo: int = 1,
    hi: int | None = None,
    ax: float = 1.0,
    ay: float = 1.0,
    m: int | None = None,
) -> F32:
    """tileable noise, amplitude f^-p between lo and hi cycles per tile; ax, ay > 1: features longer along x, y. mean
    0, standard deviation 1"""
    m = m or n
    fy = np.fft.fftfreq(m)[:, None] * m * ay
    fx = np.fft.rfftfreq(n)[None] * n * ax
    f = np.hypot(fx, fy)
    a_all = np.where((f >= lo) & (f <= (hi or n / 2)), np.maximum(f, 1e-6) ** -p, 0)
    ws = np.fft.rfft2(rng.standard_normal((m, n)))
    x = np.fft.irfft2(ws * a_all, s=(m, n))
    return ((x - x.mean()) / (x.std() + 1e-12)).astype("f4")

def sm(a: float, b: float, x: Floats) -> Floats:
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

def warp(tile: Floats, dx: Floats, dy: Floats) -> Floats:
    """tile looked up at x+dx, y+dy (pixels), wrapped"""
    import cv2

    n, m = tile.shape[1], tile.shape[0]
    x, y = np.meshgrid(np.arange(n, dtype="f4"), np.arange(m, dtype="f4"))
    return cv2.remap(
        tile, (x + dx.astype("f4")) % n, (y + dy.astype("f4")) % m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )

def blur(tile: Floats, s: float) -> Floats:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(tile, s, mode="wrap")

def rank(tile: Floats) -> F32:
    """same picture with an even histogram 0..1: a threshold t then covers exactly the part t of the surface"""
    s = np.sort(tile.ravel()[::7])
    return np.interp(tile, s, np.linspace(0, 1, len(s))).astype("f4")

def stamp(hs: F32, x: F64, y: F64, rx: F64, ry: F64, rot: F64, dep: F64, wob: F32, mode: int = 0) -> None:
    """ellipses with a crooked outline pressed into hs (metres in pixels, depth in the unit of hs). wob: tile of noise
    for the outline. mode 0 = pit (minimum), 1 = add a rounded patch"""
    import numba as nb

    @nb.njit(parallel=False, fastmath=True, cache=False)
    def go(h: F32, x: F64, y: F64, rx: F64, ry: F64, rot: F64, dep: F64, wob: F32, mode: int) -> None:
        m, n = h.shape
        for k in range(len(x)):
            r = int(max(rx[k], ry[k]) * 1.4) + 2
            c = math.cos(rot[k])
            s = math.sin(rot[k])
            x0 = int(x[k])
            y0 = int(y[k])
            for j in range(y0 - r, y0 + r + 1):
                for i in range(x0 - r, x0 + r + 1):
                    a = i - x[k]
                    b = j - y[k]
                    u = (a * c + b * s) / rx[k]
                    v = (-a * s + b * c) / ry[k]
                    d = math.sqrt(u * u + v * v) + wob[j % m, i % n] * 0.28
                    if d < 1:
                        q = dep[k] * (1 - d * d) ** 0.6
                        if mode == 0:
                            if -q < h[j % m, i % n]:
                                h[j % m, i % n] = -q
                        else:
                            h[j % m, i % n] += q

    go(hs, x, y, rx, ry, rot, dep, wob, mode)

def save(n: str, *ch: Floats | Bools) -> None:
    """four float channels -> half float EXR, bottom row first as Blender's v axis (row 0 of the arrays is v=0)"""
    import OpenEXR

    a_all = np.stack([np.asarray(c, "f4") for c in ch], -1)[::-1].astype("f2")
    p = path(n)
    t = p + ".tmp.exr"
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGBA": a_all}) as f:
        f.write(t)
    os.replace(t, p)
    say(
        "nave_tex",
        n,
        a_all.shape,
        [
            f"{a_all[..., k].min():.2f}..{a_all[..., k].max():.2f} m{a_all[..., k].mean():.3f}"
            for k in range(a_all.shape[-1])
        ],
        os.path.getsize(p) // 1024,
        "KB",
    )

def cavity(h: Floats, s1: float = 3.0, s2: float = 14.0) -> Floats:
    """how deep a point lies below its surroundings, same unit as h"""
    return 0.5 * (blur(h, s1) - h) + 0.5 * (blur(h, s2) - h)

# ---- textures
def lime(n: int = 2048, seed: int = 11) -> None:
    """dressed limestone, 2 mm per pixel. R height in mm, G brightness (mean 1), B warmth -1 grey .. +1 ochre, A dirt
    that sits in pits, joints of the grain and tool marks"""
    import cv2

    r = np.random.default_rng(seed)
    mm = 2.0

    def noise_band(p: float, lo: int, hi: int, ax: float = 1.0) -> F32:
        return fbm(n, r, p, lo, hi, ax)

    cloud = noise_band(1.5, 1, 24)
    cloud2 = noise_band(1.4, 2, 40)
    grain = noise_band(0.35, 170, 900)
    soft = noise_band(1.0, 30, 220)
    # beds: thin sheets of sediment, nearly level, some of them fade out sideways
    wy = 9 * noise_band(1.9, 1, 10, 3.0) + 2.2 * noise_band(1.4, 8, 70, 3.0)
    line = fbm(8, r, 0.75, 3, 170, 1.0, 1.0, m=n)[:, :1]
    line = (line / line.std()).astype("f4")
    beds = warp(np.repeat(line, n, 1), wy * 0, wy) * (0.45 + 0.55 * sm(-0.6, 0.9, noise_band(1.5, 1, 8, 2.5)))
    thin = sm(1.35, 2.3, beds)
    beds = np.clip(beds, -2.2, 2.2)
    # tool marks: rows of slanted strokes of the claw chisel, worn away in places
    ts = np.zeros((n, n), "u1")
    y = 0.0
    while y < n:
        h_ = r.uniform(85, 140)
        a = math.radians(r.uniform(58, 82)) * (1 if r.random() < 0.8 else -1)
        x = r.uniform(0, 10)
        sp = r.uniform(6.2, 9.0)
        while x < n:
            l_ = h_ * r.uniform(0.55, 1.05)
            x0 = x + r.normal(0, 1.2)
            y0 = y + r.uniform(0, h_ * 0.3)
            x1 = x0 + l_ * math.cos(a)
            y1 = y0 + l_ * abs(math.sin(a))
            c = int(r.uniform(70, 235))
            for ox in (-n, 0, n):
                for oy in (-n, 0):
                    _ = cv2.line(
                        ts,
                        (int((x0 + ox) * 16), int((y0 + oy) * 16)),
                        (int((x1 + ox) * 16), int((y1 + oy) * 16)),
                        c,
                        2,
                        cv2.LINE_AA,
                        4,
                    )
            x += sp * r.uniform(0.75, 1.3)
        y += h_ * 0.92
    tool = blur(ts.astype("f4") / 255, 0.8) * sm(-0.9, 0.7, noise_band(1.3, 2, 30))
    # pits and holes left by shells: many small, few large, drawn out along the beds, in swarms
    wob = noise_band(1.0, 40, 400)
    den = rank(noise_band(1.3, 2, 26, 2.0) + 0.55 * beds)
    ns = 15000
    x, y_ = r.uniform(0, n, ns), r.uniform(0, n, ns)
    ok = r.random(ns) < den[y_.astype(int), x.astype(int)] ** 3.0
    x, y_ = x[ok], y_[ok]
    rad = np.clip(np.exp(r.normal(0.15, 0.62, len(x))), 0.55, 9.0)
    asp = 1 + 1.8 * r.random(len(x)) ** 2
    pit = np.zeros((n, n), "f4")
    stamp(pit, x, y_, rad * asp, rad, r.normal(0, 0.18, len(x)), np.clip(rad * mm * 0.55, 0.5, 7.0), wob)
    # fragments of shells: pale crescents
    ss = np.zeros((n, n), "u1")
    for _ in range(620):
        cx, cy = r.uniform(0, n, 2)
        q = r.uniform(3, 11)
        a0 = r.uniform(0, 360)
        th = 1 if q < 6 else 2
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                if -20 < cx + ox < n + 20 and -20 < cy + oy < n + 20:
                    _ = cv2.ellipse(
                        ss,
                        (int((cx + ox) * 16), int((cy + oy) * 16)),
                        (int(q * 16), int(q * r.uniform(0.5, 1) * 16)),
                        a0,
                        0,
                        r.uniform(80, 210),
                        int(r.uniform(70, 230)),
                        th,
                        cv2.LINE_AA,
                        4,
                    )
    shell = blur(ss.astype("f4") / 255, 0.55)
    # hair cracks, and two crooked pressure seams
    cs = np.zeros((n, n), "u1")
    for _ in range(9):
        p = r.uniform(0, n, 2)
        a = r.uniform(0, 2 * math.pi)
        qs = [p.copy()]
        for _k in range(int(r.uniform(18, 60))):
            a += r.normal(0, 0.33)
            p = p + np.array([math.cos(a), math.sin(a)]) * r.uniform(5, 12)
            qs.append(p.copy())
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                _ = cv2.polylines(
                    cs,
                    [((np.array(qs) + np.array([ox, oy])) * 16).astype(np.int32)],
                    False,
                    int(r.uniform(110, 220)),
                    1,
                    cv2.LINE_AA,
                    4,
                )
    crack = blur(cs.astype("f4") / 255, 0.5)
    seam = np.zeros((n, n), "f4")
    jag = fbm(n, r, 0.9, 4, 300)[0] * 5 + fbm(n, r, 1.2, 1, 8)[1] * 16
    for y0 in (0.21, 0.68):
        d = np.abs((np.arange(n)[:, None] - y0 * n - jag[None] + n / 2) % n - n / 2)
        seam = np.maximum(seam, np.exp(-((d / 1.3) ** 2)) * sm(-1.2, 0.5, noise_band(1.6, 1, 9)))
    h = (
        0.85 * noise_band(1.7, 2, 60)
        + 0.10 * grain
        + 0.16 * soft
        - 0.72 * tool
        + 0.35 * shell
        - 1.6 * crack
        - 1.1 * seam
        - 0.35 * thin
    )
    h = np.minimum(h, h * 0.4 + pit)
    cav = np.clip(cavity(h, 2.0, 9.0) / 0.8, 0, 1)
    deep = sm(0.3, 2.2, -pit)
    a = (
        1
        + 0.052 * cloud
        + 0.030 * cloud2
        + 0.045 * beds
        + 0.022 * soft
        + 0.020 * grain
        - 0.06 * thin
        + 0.16 * shell
        - 0.10 * cav
        - 0.42 * deep
        - 0.45 * crack
        - 0.30 * seam
    )
    w = 0.42 * cloud2 + 0.26 * beds + 0.35 * noise_band(1.6, 1, 12) + 0.7 * seam + 0.5 * thin
    _ = save(
        "lime",
        h,
        np.clip(a, 0.3, 1.4) / np.clip(a, 0.3, 1.4).mean(),
        np.clip(w * 0.6, -1, 1),
        np.clip(0.75 * cav + deep + 0.8 * crack + 0.6 * seam, 0, 1),
    )

def marb(n: int = 2048, seed: int = 23) -> None:
    """black stone with ochre and white veins (portoro), once polished. R ochre veins, G white hair veins, B grey
    clouds 0..1, A traffic: scratches and dull patches 0 polished .. 1 worn"""
    import cv2

    r = np.random.default_rng(seed)

    def noise_band(p: float, lo: int, hi: int, ax: float = 1.0) -> F32:
        return fbm(n, r, p, lo, hi, ax)

    wx, wy = 60 * noise_band(1.7, 1, 14), 44 * noise_band(1.7, 1, 14)
    f1 = warp(noise_band(1.25, 2, 44, 2.4), wx, wy) + 0.05 * noise_band(0.6, 60, 400)
    w = 0.030 + 0.075 * sm(-0.3, 1.6, noise_band(1.5, 2, 20))
    v = np.exp(-((f1 / w) ** 2)) * sm(-0.7, 0.6, warp(noise_band(1.4, 1, 9, 2.0), wx, wy))
    f2 = warp(noise_band(1.1, 4, 90, 1.6), wx * 1.3 + 9 * noise_band(1.2, 8, 80), wy * 1.3)
    v2 = np.exp(-((f2 / 0.030) ** 2)) * sm(0.1, 1.2, noise_band(1.4, 2, 16))
    v = np.clip(v * (0.55 + 0.45 * sm(-1, 1, noise_band(0.9, 20, 260))), 0, 1)
    a_all = np.zeros((n, n), "f4")
    ts = np.zeros((n, n), "u1")
    for k in range(3400):  # scratches: thousands of short, faint arcs
        cx, cy = r.uniform(0, n, 2)
        a = r.uniform(0, math.pi)
        ls = float(np.exp(r.normal(3.0, 0.7)))
        c = r.normal(0, 0.004)
        t = np.linspace(-ls, ls, 12)
        x_ = cx + np.cos(a) * t - np.sin(a) * c * t * t
        y_ = cy + np.sin(a) * t + np.cos(a) * c * t * t
        b = ((np.stack([x_, y_], 1)) * 16).astype(np.int32)
        if k % 400 == 0:
            ts = np.zeros((n, n), "u1")
        _ = cv2.polylines(ts, [b], False, int(r.uniform(25, 150) * r.random() ** 0.6 + 20), 1, cv2.LINE_AA, 4)
        if k % 400 == 399:
            a_all = np.maximum(a_all, ts.astype("f4") / 255)
    dull = sm(-0.2, 1.7, noise_band(1.35, 2, 40) + 0.35 * noise_band(0.8, 20, 200))
    _ = save(
        "marb",
        v,
        np.clip(v2 * 0.9, 0, 1),
        np.clip(0.5 + 0.22 * noise_band(1.5, 2, 50) + 0.10 * noise_band(0.6, 40, 300), 0, 1),
        np.clip(0.62 * dull + 0.55 * a_all + 0.04 * noise_band(0.4, 100, 900), 0, 1),
    )

def leaf(n: int = 1024, seed: int = 31) -> None:
    """gold leaf on red clay, 1 mm per pixel. R wear order 0..1 (a threshold t lays bare exactly the part t), G
    brightness of the leaf (mean 1), B height in mm: wrinkles, overlaps, burnishing, A roughness offset -.1 .. +.25"""
    r = np.random.default_rng(seed)

    def noise_band(p: float, lo: int, hi: int, ax: float = 1.0) -> F32:
        return fbm(n, r, p, lo, hi, ax)

    k = 12
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    x = x + 3.2 * noise_band(1.6, 2, 30)
    y = y + 3.2 * noise_band(1.6, 2, 30)
    s = n / k
    j = np.floor(y / s).astype(int) % k
    off = (r.random(k) * s)[j]
    i = np.floor((x + off) / s).astype(int) % k
    tone = r.normal(1, 0.065, (k, k))[j, i]
    ro = r.normal(0, 0.045, (k, k))[j, i]
    ex = (x + off) % s
    ey = y % s
    lap = np.maximum(np.exp(-((ex / 2.2) ** 2)), np.exp(-((ey / 2.2) ** 2)))
    band = np.maximum(ex < 7, ey < 7).astype("f4")
    wr = np.exp(
        -((warp(noise_band(1.0, 10, 120), 8 * noise_band(1.5, 2, 20), 8 * noise_band(1.5, 2, 20)) / 0.055) ** 2)
    ) * sm(a=-0.2, b=1.2, x=noise_band(1.3, 3, 30))
    wear = rank(noise_band(1.15, 3, 130) + 0.42 * noise_band(0.5, 60, 420) + 0.30 * lap)
    pin = rank(noise_band(0.35, 120, 480))
    wear = np.minimum(wear, 0.02 + pin * 3.2)
    _ = save(
        "leaf",
        wear,
        np.clip(tone + 0.035 * band + 0.05 * noise_band(1.3, 4, 60) - 0.07 * wr, 0.7, 1.25),
        0.16 * noise_band(1.3, 6, 90) + 0.05 * noise_band(0.4, 120, 420) + 0.20 * wr + 0.10 * band,
        np.clip(ro + 0.05 * noise_band(1.2, 4, 80) + 0.12 * wr, -0.12, 0.28),
    )

def _relief(m: Floats, px: float, rise: float) -> F32:
    """drawn mask 0..1 -> height 0..1 of an inlay with rounded edges; px metres per pixel, rise = width of the bevel
    in metres"""
    from scipy.ndimage import distance_transform_edt as edt

    d = edt(m > 0.5) * px
    u = np.clip(d / rise, 0, 1)
    return np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1)).astype("f4")

def floor(px: int = 4096) -> None:
    """one bay of the floor. R gold, G height of the inlay 0..1, B seam round the metal 0..1, A wear order of the
    gold"""
    _floor_like("floor", "floor.png", 26.0 / px)

def aisle(px: int = 2048) -> None:
    _floor_like("aisle", "floor_aisle.png", 15.0 / px)

def _floor_like(n: str, png: str, q: float) -> None:
    from PIL import Image
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter

    m = np.asarray(Image.open(f"{D}/{png}").convert("L")).astype("f4")[::-1] / 255
    h, w = m.shape
    r = np.random.default_rng(5)
    g = _relief(m, q, 0.028)
    out = edt(m <= 0.5) * q
    seam = np.exp(-(((out - 0.004) / 0.007) ** 2)) * (m < 0.6)
    s = max(w, h)
    ws = rank(fbm(s, r, 1.1, 20, 700) + 0.5 * fbm(s, r, 0.5, 300, 1800))[:h, :w]
    _ = save(n, m, gaussian_filter(g, 0.6), seam, ws)

def banner(px: int = 2048) -> None:
    """4.6 x 20 m of heavy cloth, 2.25 mm per pixel. R gold thread, G second colour (0..1), B height of the embroidery
    in mm (padded, laid in stitches), A damask: 0 matt pile .. 1 satin ground"""
    from blender.shots import cathedral_tex

    import cv2
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter

    w, h = 4.6, 20.0
    k = px / w
    hs = int(h * k)
    i_all = np.asarray(cathedral_tex.banner_draw(k))
    g = i_all[..., 0].astype("f4") / 255
    a = i_all[..., 1].astype("f4") / 255
    dr = i_all[..., 2].astype("f4") / 255
    q = 1 / k
    y, x = np.meshgrid(np.arange(hs, dtype="f4") * q, np.arange(px, dtype="f4") * q, indexing="ij")

    def pad(m: Floats, wd: float, hi: float) -> F64:
        u = np.clip(edt(m > 0.5) * q / wd, 0, 1)
        return hi * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1))

    # stitches: laid threads across every shape. direction from the blue channel (angle / pi), so petals shine one
    # after the other
    an = dr * math.pi
    s_ = x * np.cos(an) + y * np.sin(an)
    t_ = -x * np.sin(an) + y * np.cos(an)
    row = np.floor(s_ / 0.0125)
    st = np.abs(((s_ / 0.0125) % 1) - 0.5) * 2
    brick = (t_ / 0.062 + 0.37 * row) % 1
    st = (1 - st**2.2) * (1 - 0.55 * np.exp(-((np.minimum(brick, 1 - brick) / 0.035) ** 2)))
    tone = 0.80 + 0.4 * np.modf(np.sin(row * 12.9898 + np.floor(t_ / 0.062 + 0.37 * row) * 78.233) * 43758.5453)[0] % 1
    hg = pad(g, 0.030, 5.5) + 2.4 * st * (g > 0.5)
    ha = pad(a, 0.020, 2.2) + 1.1 * st * (a > 0.5)
    cord = cv2.morphologyEx((g > 0.5).astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")).astype("f4")
    hh = np.maximum(hg, ha) + 1.6 * cord
    # damask: a repeat of 1.15 x 1.6 m with leaves and a small sun flower, only the shine differs
    dm = np.asarray(cathedral_tex.damask_draw(k))[..., 0].astype("f4") / 255
    dm = np.tile(dm, (hs // dm.shape[0] + 1, px // dm.shape[1] + 1))[:hs, :px]
    _ = save(
        "banner",
        (g * np.clip(tone, 0.62, 1.2))[::-1],
        (a * np.clip(tone, 0.7, 1.15))[::-1],
        gaussian_filter(hh, 0.5)[::-1],
        gaussian_filter(dm, 0.7)[::-1],
    )

def glass(n: int = 2048, seed: int = 47) -> None:
    """mouth-blown glass, 1 mm per pixel. R thickness -1..1 (clouds, long reams along x), G cords: thin lenses, bright
    core and dark flanks (-1..1), B seeds: height of the bubbles 0..1, A dirt and scratches"""
    import cv2

    r = np.random.default_rng(seed)

    def noise_band(p: float, lo: int, hi: int, ax: float = 1.0) -> F32:
        return fbm(n, r, p, lo, hi, ax)

    wy = 26 * noise_band(1.8, 1, 8, 2.0) + 5 * noise_band(1.3, 6, 50, 2.0)
    ream = warp(noise_band(1.35, 2, 46, 8.0), wy * 0, wy)
    cloud = noise_band(1.8, 1, 8)
    th = np.clip(0.46 * cloud + 0.40 * ream, -2, 2) / 2
    c = warp(noise_band(1.2, 5, 60, 16.0), wy * 0, wy * 1.1)
    cord = blur(
        tile=(np.exp(-((c / 0.075) ** 2)) - 0.85 * np.exp(-(((np.abs(c) - 0.20) / 0.085) ** 2)))
        * sm(0.1, 1.4, warp(noise_band(1.4, 1, 14, 6.0), wy * 0, wy)),
        s=1.4,
    )
    bs = np.zeros((n, n), "f4")
    ns = 1700
    x, y = r.uniform(0, n, ns), r.uniform(0, n, ns)
    sw = rank(noise_band(1.4, 2, 18, 3.0))
    ok = r.random(ns) < sw[y.astype(int), x.astype(int)] ** 2.0
    x, y = x[ok], y[ok]
    rad = np.clip(np.exp(r.normal(1.05, 0.66, len(x))), 1.2, 15.0)
    asp = 1 + 2.4 * r.random(len(x)) ** 1.6
    stamp(bs, x, y, rad * asp, rad, r.normal(0, 0.10, len(x)), np.ones(len(x)), np.zeros((n, n), "f4"), 0)
    bs = -bs
    ts = np.zeros((n, n), "u1")
    for _ in range(260):
        cx, cy = r.uniform(0, n, 2)
        a = r.uniform(0, math.pi)
        ls = float(np.exp(r.normal(3.2, 0.8)))
        _ = cv2.line(
            ts,
            (int((cx - math.cos(a) * ls) * 16), int((cy - math.sin(a) * ls) * 16)),
            (int((cx + math.cos(a) * ls) * 16), int((cy + math.sin(a) * ls) * 16)),
            int(r.uniform(20, 110)),
            1,
            cv2.LINE_AA,
            4,
        )
    _ = save(
        "glass",
        th,
        cord,
        bs,
        np.clip(
            0.34 * sm(0.2, 1.9, noise_band(1.2, 3, 60) + 0.4 * noise_band(0.6, 40, 300)) + ts.astype("f4") / 255 * 0.6,
            0,
            1,
        ),
    )

PAINTERS: Final[dict[str, Callable[[], None]]] = {
    "lime": lime,
    "marb": marb,
    "leaf": leaf,
    "floor": floor,
    "aisle": aisle,
    "banner": banner,
    "glass": glass,
}

def look(names: list[str]) -> None:
    """previews next to the cache, for the eye"""
    import OpenEXR
    from PIL import Image

    o = ROOT + "/cache/look/nave/tex"
    os.makedirs(o, exist_ok=True)
    for n in names:
        a_all = OpenEXR.File(path(n)).channels()["RGBA"].pixels.astype("f4")
        say(n, a_all.shape)
        h, w = min(1000, a_all.shape[0]), min(1000, a_all.shape[1])
        cs: list[F64] = []
        for k in range(4):
            c = a_all[..., k]
            a, b = np.percentile(c[::5, ::5], (0.5, 99.5))
            cs.append(np.clip((c - a) / (b - a + 1e-9), 0, 1)[:h, :w])
        sheet = np.concatenate([np.concatenate(cs[:2], 1), np.concatenate(cs[2:], 1)], 0)
        Image.fromarray((sheet * 255).astype("u1")).save(f"{o}/{n}.png")

def main(names: list[str], force: bool) -> None:
    os.makedirs(D, exist_ok=True)
    for n in names:
        if force or not os.path.exists(path(n)):
            t = time.time()
            PAINTERS[n]()
            say(n, round(time.time() - t, 1), "s")

if __name__ == "__main__":
    asked = [a for a in sys.argv[1:] if not a.startswith("--")] or list(NAMES)
    main(asked, "--force" in sys.argv)
    if "--look" in sys.argv:
        look(asked)
