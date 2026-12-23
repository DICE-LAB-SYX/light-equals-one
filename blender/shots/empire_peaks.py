from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
import time
from typing import TYPE_CHECKING, Final, NamedTuple, final

from common.bl import fill, material_cycles, put, read, setup, uv
from common.kinds import F64
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    import bpy

R_: Final[str] = ROOT
EYE: Final[float] = 401.0
RC: Final[float] = 7200.0
V: Final[str] = "v6"
PPD: Final[float] = 62.0
# height of her eyes, distance of the sheets, version, pixels per degree, elevation covered by the pictures
EL0: Final[float] = -3.0
EL1: Final[float] = 17.5

class Peak(NamedTuple):
    """Azimuth, elevation of the top as she sees it (degrees), distance and half width (metres)."""

    az: float
    el: float
    dist: float
    half: float

@final
@dataclass(slots=True, frozen=True)
class Massif:
    """a0, a1: first and last azimuth (degrees from north, + = east)"""

    a0: float
    a1: float
    seed: int
    peaks: tuple[Peak, ...]

MASSIFS: Final[tuple[Massif, ...]] = (
    Massif(
        a0=-34.0,
        a1=17.0,
        seed=5,
        peaks=(
            Peak(-20.6, 13.6, 6900, 1250),
            Peak(-15.4, 12.9, 6700, 1150),
            Peak(-11.2, 10.6, 7200, 1100),
            Peak(-25.6, 12.4, 7300, 1300),
            Peak(-7.0, 8.7, 7600, 1150),
            Peak(9.6, 9.5, 7300, 1000),
            Peak(13.0, 10.0, 7700, 1150),
            Peak(-30.5, 11.0, 7800, 1300),
        ),
    ),
    Massif(
        a0=26.0,
        a1=72.0,
        seed=11,
        peaks=(
            Peak(45.8, 12.2, 6700, 1250),
            Peak(41.4, 11.3, 7000, 1150),
            Peak(51.4, 10.2, 7300, 1200),
            Peak(36.6, 9.8, 7500, 1200),
            Peak(57.6, 9.2, 7600, 1250),
        ),
    ),
)

def gnoise(x: F64, y: F64, seed: int) -> tuple[F64, F64, F64]:
    """gradient noise with its slopes"""
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    u, v = x - xi, y - yi
    fu, fv = u * u * u * (u * (u * 6 - 15) + 10), v * v * v * (v * (v * 6 - 15) + 10)
    du, dv = 30 * u * u * (u * (u - 2) + 1), 30 * v * v * (v * (v - 2) + 1)

    def g(i: int, j: int) -> tuple[F64, F64]:
        h = (xi + i) * 374761393 + (yi + j) * 668265263 + seed * 1274126177
        h = (h ^ (h >> 13)) * 1274126177
        h = (h ^ (h >> 16)) & 0xFFFF
        a = h * (2 * np.pi / 65536)
        return np.cos(a), np.sin(a)

    (ax, ay), (bx, by), (cx, cy), (dx, dy) = g(0, 0), g(1, 0), g(0, 1), g(1, 1)
    a = ax * u + ay * v
    b = bx * (u - 1) + by * v
    c = cx * u + cy * (v - 1)
    d = dx * (u - 1) + dy * (v - 1)
    k = a - b - c + d
    return (
        a + fu * (b - a) + fv * (c - a) + fu * fv * k,
        ax + fu * (bx - ax) + fv * (cx - ax) + fu * fv * (ax - bx - cx + dx) + du * (fv * k + b - a),
        ay + fu * (by - ay) + fv * (cy - ay) + fu * fv * (ay - by - cy + dy) + dv * (fu * k + c - a),
    )

def eroded(x: F64, y: F64, seed: int, octv: int, gain: float = 0.5, k: float = 0.65) -> F64:
    """octaves of gradient noise, each held back where the ground is steep already: smooth flanks, broken crests"""
    h = np.zeros_like(x)
    a = 1.0
    sx, sy = np.zeros_like(x), np.zeros_like(x)
    c, s = 0.80, 0.60
    for i in range(octv):
        n, nx, ny = gnoise(x, y, seed + i * 17)
        sx = sx + nx * a * k
        sy = sy + ny * a * k
        h = h + 1.6 * a * n / (1 + sx * sx + sy * sy)
        a *= gain
        x, y = (c * x + s * y) * 2.02 + 11.3, (-s * x + c * y) * 2.02 + 4.7
    return h

def ridged(x: F64, y: F64, seed: int, octv: int, gain: float) -> F64:
    """crests and gullies (Musgrave): every octave grows on the crests of the one before"""
    h = np.zeros_like(x)
    a = 1.0
    w = np.ones_like(x)
    c, s = 0.80, 0.60
    tot = 0.0
    for i in range(octv):
        n, _, _ = gnoise(x, y, seed + i * 23)
        r = 1 - np.sqrt((n * 1.7) ** 2 + 0.004)
        r = np.clip(r, 0, 1) ** 2
        h = h + a * r * w
        tot += a
        w = np.clip(r * 1.7, 0.15, 1)
        a *= gain
        x, y = (c * x + s * y) * 2.07 + 3.1, (-s * x + c * y) * 2.07 + 8.9
    return h / tot

def height(x: F64, y: F64, of: Massif) -> F64:
    s = of.seed
    w1, _, _ = gnoise(x / 1300.0, y / 1300.0, s + 91)
    w2, _, _ = gnoise(x / 1300.0 + 7.0, y / 1300.0 + 3.0, s + 92)
    xw, yw = x + w1 * 430.0, y + w2 * 430.0
    hs = np.zeros_like(x)
    for i, (az, el, r, w) in enumerate(of.peaks):
        a = math.radians(az)
        px, py = math.sin(a) * r, math.cos(a) * r
        top = EYE + r * math.tan(math.radians(el))
        xs, ys = xw - px, yw - py
        th = np.arctan2(ys, xs)
        d = np.hypot(xs, ys) * (1 + 0.13 * np.cos(3 * th + i * 1.9) + 0.06 * np.cos(5 * th + i))
        d = np.sqrt(d * d + 130.0**2) - 130.0
        h = top * np.exp(-((d / w) ** 1.10) * 0.74)
        q = np.exp(-(((hs - h) / 140.0) ** 2)) * 35.0
        hs = np.maximum(hs, h) + q + 0.05 * np.minimum(hs, h)  # three or four ridges run down from every summit
    k = np.clip(hs / 1000.0, 0, 1)
    big = eroded(x / 1450.0, y / 1450.0, s, 7)
    rg = ridged(x / 1180.0, y / 1180.0, s + 40, 7, 0.40) - 0.45
    fn = ridged(x / 260.0 + 5.0, y / 260.0, s + 80, 4, 0.45) - 0.42
    return hs * (0.95 + 0.10 * big) + (130.0 * big + 640.0 * rg + 34.0 * fn) * k + (1 - k) * 70.0 * big - 20.0

def paint(i: int, ss: int = 2) -> str:
    path = f"{R_}/blender/shots/_cache/peaks_{V}_{i}.png"
    if os.path.exists(path):
        return path
    from blender.shots import empire_sky

    m = MASSIFS[i]
    ws = int((m.a1 - m.a0) * PPD) * ss
    n = 1000
    az = np.radians(m.a0 + (np.arange(ws) + 0.5) / ws * (m.a1 - m.a0))
    r = np.linspace(3500.0, 10800.0, n)
    th = az[None]
    rr = r[:, None]
    x, y = np.sin(th) * rr, np.cos(th) * rr
    h = height(x, y, m).astype("f4")
    from scipy.ndimage import gaussian_filter, uniform_filter

    h = gaussian_filter(h, (0.8, 0.9 * ss))
    # light: slopes along the look and across it; cast shadows by walking towards the sun over the height field
    dr = np.gradient(h, r, axis=0)
    ds = np.gradient(h, az, axis=1) / rr
    ns = np.stack([-dr, -ds, np.ones_like(h)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True)
    s_all = np.array(empire_sky.sun())
    sr = s_all[0] * np.sin(az) + s_all[1] * np.cos(az)
    st = s_all[0] * np.cos(az) - s_all[1] * np.sin(az)
    lam = np.clip(ns[..., 0] * sr + ns[..., 1] * st + ns[..., 2] * s_all[2], 0, 1)
    sh = np.ones_like(h)
    hd = s_all[:2] / np.linalg.norm(s_all[:2])
    tn = s_all[2] / np.linalg.norm(s_all[:2])
    for d in np.geomspace(24, 2300, 26):
        xs, ys = x + hd[0] * d, y + hd[1] * d
        ri = (np.hypot(xs, ys) - r[0]) / (r[1] - r[0])
        ai = (np.arctan2(xs, ys) - az[0]) / (az[1] - az[0])
        i0 = np.clip(ri, 0, n - 1).astype(int)
        j0 = np.clip(ai, 0, ws - 1).astype(int)
        ok = (ai >= 0) & (ai < ws)
        sh = np.minimum(sh, np.where(ok, np.clip(1 - (h[i0, j0] - (h + d * tn)) / (10 + d * 0.05), 0, 1), 1))
    cav = np.clip((h - gaussian_filter(h, (9, 16 * ss))) / 75.0, -1, 1)
    slope = ns[..., 2]
    q, _, _ = gnoise(x / 140.0, y / 140.0, 77)
    q2, _, _ = gnoise(x / 36.0, y / 36.0 + h / 50.0, 78)
    up = (h - EYE) / 1500.0
    snow = np.clip((slope - (0.57 - 0.07 * q - 0.16 * np.clip(up, 0, 1))) / 0.13, 0, 1) * np.clip(
        (h - 380 - 200 * q) / 260.0, 0, 1
    )
    str_ = 0.5 + 0.5 * np.sin(h / 26.0 + q * 3.0 + q2 * 1.2)
    rock = (
        np.array([0.215, 0.190, 0.180])[None, None]
        * (0.78 + 0.26 * str_ + 0.12 * q2)[..., None]
        * np.where((q > 0.12)[..., None], np.array([1.05, 0.96, 0.88]), np.array([0.92, 0.97, 1.05]))
    )
    alb = rock * (1 - snow[..., None]) + np.array([0.86, 0.90, 0.94]) * snow[..., None]
    ice = np.clip((0.52 - slope) / 0.12, 0, 1) * np.clip((h - 900) / 400, 0, 1) * np.clip((q2 + 0.05) * 4, 0, 1)
    alb = alb * (1 - 0.55 * ice[..., None]) + np.array([0.42, 0.60, 0.72]) * 0.55 * ice[..., None]
    ao = np.clip(0.80 + 0.55 * cav, 0.32, 1.15)
    col = alb * (
        np.array([1.0, 0.79, 0.55]) * 1.62 * (lam * sh)[..., None]
        + np.array([0.30, 0.46, 0.82]) * (0.58 * (0.55 + 0.45 * slope) * ao)[..., None]
        + np.array([0.62, 0.58, 0.52]) * 0.10
    )
    f = 1 - np.exp(-(rr - 2300.0) / 7600.0)
    hz = np.array([0.385, 0.575, 0.905])
    col = col * (1 - f[..., None]) + hz * f[..., None]
    low = np.exp(-np.clip(h - 150, 0, None) / 470.0)[..., None] * 0.95
    col = col * (1 - low) + np.array([0.74, 0.86, 0.98]) * low
    # what of it can be seen: for every column the nearest ground that reaches a given elevation
    el = np.degrees(np.arctan2(h - EYE, rr))
    cm = np.maximum.accumulate(el, axis=0)
    hp = int((EL1 - EL0) * PPD) * ss
    al = EL1 - (np.arange(hp) + 0.5) / hp * (EL1 - EL0)
    img = np.zeros((hp, ws, 4), "f4")
    for j in range(ws):
        k = np.searchsorted(cm[:, j], al)
        ok = k < n
        img[ok, j, :3] = col[k[ok], j]
        img[ok, j, 3] = 1.0
    z = EYE + RC * np.tan(np.radians(al))
    img[..., 3] *= np.clip((z - 40.0) / 220.0, 0, 1)[:, None]
    img[..., :3] *= img[..., 3:]
    img = img.reshape(hp // ss, ss, ws // ss, ss, 4).mean((1, 3))
    a_all = img[..., 3:]
    cs = img[..., :3] / np.maximum(a_all, 1e-4)
    # colour runs a little beyond the outline, so that no dark rim appears where the picture is filtered
    for _ in range(4):
        b = np.stack([uniform_filter(cs[..., q] * (a_all[..., 0] > 0.01), 3) for q in range(3)], -1)
        w = uniform_filter((a_all[..., 0] > 0.01).astype("f4"), 3)[..., None]
        cs = np.where(a_all > 0.01, cs, b / np.maximum(w, 1e-3))
        a_all = np.where((a_all <= 0.01) & (w > 0), 0.0101, a_all)
    cs = np.clip(cs / 1.6, 0, 1)
    s = np.where(cs <= 0.0031308, 12.92 * cs, 1.055 * np.clip(cs, 1e-6, 1) ** (1 / 2.4) - 0.055)
    from PIL import Image

    im = np.concatenate([s, np.where(a_all <= 0.0102, 0, a_all)], -1)
    tmp = f"{path}.{os.getpid()}.png"
    Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype("u1"), "RGBA").save(tmp)
    os.replace(tmp, path)
    return path

def peaks(fr: F64, t: F64, hits: Sequence[int] = (3, 7, 11)) -> list[bpy.types.Object]:
    from blender.lib.opus_lib import add_node, connect, new_mat
    from blender.shots import empire_answers, empire_base

    import bpy

    o_all: list[bpy.types.Object] = []
    for i, m_all in enumerate(MASSIFS):
        n = 48
        a = np.radians(np.linspace(m_all.a0, m_all.a1, n + 1))
        m = 24
        el = np.radians(np.linspace(EL0, EL1, m + 1))
        ps = [(math.sin(q) * RC, math.cos(q) * RC, EYE + RC * math.tan(e)) for e in el for q in a]
        fs = [
            (j * (n + 1) + k, j * (n + 1) + k + 1, (j + 1) * (n + 1) + k + 1, (j + 1) * (n + 1) + k)
            for j in range(m)
            for k in range(n)
        ]
        me = bpy.data.meshes.new(f"peaks{i}")
        me.from_pydata(ps, [], fs)
        v = np.empty(len(me.loops), np.int32)
        read(me.loops, "vertex_index", v)
        fill(uv(me, "UV"), "uv", np.stack([(v % (n + 1)) / n, (v // (n + 1)) / m], 1).astype("f4").ravel())
        mt, nt, o = new_mat(f"peaks{i}")
        im = add_node(nt, "ShaderNodeTexImage")
        _ = setup(im, image=bpy.data.images.load(paint(i), check_existing=True))
        _ = setup(im, interpolation="Cubic")
        _ = setup(im, extension="CLIP")
        em = add_node(nt, "ShaderNodeEmission")
        put(em.inputs[1], 1.40)
        mx = add_node(nt, "ShaderNodeMix")
        _ = setup(mx, data_type="RGBA")
        _ = setup(mx, blend_type="MULTIPLY")
        put(mx.inputs[0], 1.0)
        put(mx.inputs[7], (0.90, 0.965, 1.06, 1))
        connect(nt, im.outputs[0], mx.inputs[6])
        connect(nt, mx.outputs[2], em.inputs[0])
        tr = add_node(nt, "ShaderNodeBsdfTransparent")
        ms = add_node(nt, "ShaderNodeMixShader")
        connect(nt, im.outputs[1], ms.inputs[0])
        connect(nt, tr.outputs[0], ms.inputs[1])
        connect(nt, em.outputs[0], ms.inputs[2])
        connect(nt, ms.outputs[0], o.inputs["Surface"])
        material_cycles(mt).emission_sampling = "NONE"
        me.materials.append(mt)
        ob = empire_base.put(f"peaks{i}", me, (empire_base.CC[0], empire_base.CC[1], 0))
        ob.visible_shadow = False
        ob.visible_diffuse = False
        hs = max(EYE + p.dist * math.tan(math.radians(p.el)) for p in m_all.peaks)
        up = empire_answers.rise(t, [empire_answers.beat(h) - 1 + i * 0.8 for h in hits], 7.5, 0.06, 0.018, 0.62)
        for f, x in zip(fr, up, strict=True):
            ob.location[2] = -hs * 1.02 * (1 - min(x, 1.05))
            _ = ob.keyframe_insert("location", index=2, frame=float(f))
        o_all.append(ob)
    return o_all

if __name__ == "__main__":
    for i in range(len(MASSIFS)):
        t = time.time()
        say(paint(i), round(time.time() - t, 1), "s")
