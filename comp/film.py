from __future__ import annotations

import math
import os
from typing import Final, NamedTuple

from common import exr as layers
from common.kinds import F32, F64, U8, Bools, f32
from common.paths import ROOT
from common.size import odd
from comp.engine import Frame, read_exr
from comp.options import Finish, Rgb

import cv2
import numpy as np

R: Final[str] = ROOT
END: Final[int] = 3218
SHOTS: Final[list[tuple[str, int, int]]] = [
    ("S01", 0, 113),
    ("S02", 114, 158),
    ("S03", 159, 248),
    ("S04", 249, 338),
    ("S05", 339, 383),
    ("S06", 384, 473),
    ("S07", 474, 743),
    ("S08", 744, 788),
    ("S09", 789, 833),
    ("S10", 834, 923),
    ("S11", 924, 1013),
    ("S12", 1014, 1103),
    ("S13", 1104, 1148),
    ("S14", 1149, 1193),
    ("S15", 1194, 1283),
    ("S16", 1284, 1418),
    ("S17", 1419, 1553),
    ("S18", 1554, 1643),
    ("S19", 1644, 1733),
    ("S20", 1734, 1823),
    ("S21", 1824, 1913),
    ("S22", 1914, 1958),
    ("S23", 1959, 2003),
    ("S24", 2004, 2183),
    ("S25", 2184, 2318),
    ("S26", 2319, 2363),
    ("S27", 2364, 2678),
    ("S28", 2679, 2723),
    ("S29", 2724, 2768),
    ("S30", 2769, 3038),
    ("S31", 3039, 3083),
    ("S32", 3084, 3218),
]

def shot_at(f: int) -> tuple[str, int, int]:
    return next(s for s in SHOTS if s[1] <= f <= s[2])

def exr(f: int, sid: str | None = None) -> str:
    sid = sid or shot_at(f)[0]
    return f"{R}/shots/{sid}/{f:04d}.exr"

def _blur(a: F32, s: float, k: float = 1.0) -> F32:
    """k: how many pixels a pixel of a film 1920 wide has become; wide blurs are worked out at that size"""
    if k <= 1 or s < 4:
        return f32(cv2.GaussianBlur(a, (0, 0), s * max(k, 1.0)))
    h, w = a.shape[:2]
    small = cv2.resize(a, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA)
    return f32(cv2.resize(cv2.GaussianBlur(small, (0, 0), s), (w, h), interpolation=cv2.INTER_LINEAR))

def _zoom(w: int) -> float:
    """lengths in pixels are written down for a film 1920 wide; a small preview keeps them as they are"""
    return max(1.0, w / 1920)

def _load(q: str, h: int, w: int) -> F32:
    """a layer of particles, premultiplied, with its coverage, at the size of the render"""
    x = layers.joined(q)["RGBA"].astype("f4")
    if x.shape[:2] != (h, w):
        x = f32(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA if x.shape[1] > w else cv2.INTER_CUBIC))
    x[..., :3] = np.maximum(x[..., :3], 0)
    x[..., 3] = np.clip(x[..., 3], 0, 1)
    return x

def _fill(a: F32, v: F32, sizes: tuple[float, ...], k: float = 1.0) -> F32:
    """a continued into the places where v is 0, from the nearest places where it is 1"""
    out: F32 | None = None
    for s in sizes:
        d = _blur(v, s, k)
        share: F32 = np.maximum(d, 1e-4)
        e = _blur(a * v[..., None], s, k) / share[..., None]
        t: F32 = np.clip(d * 8, 0, 1)[..., None]
        out = e if out is None else out * (1 - t) + e * t
    return a if out is None else np.where(v[..., None] > 0, a, out)

def _least(a: F32, b: F32) -> F32:
    return np.minimum(a, b)

def _most(a: F32, b: F32) -> F32:
    return np.maximum(a, b)

def _disk(n: int, k: float = 1.0) -> U8:
    n = odd(n * k)
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)), np.uint8)

def _square(n: int, k: float = 1.0) -> U8:
    n = odd(n * k)
    return np.ones((n, n), "u1")

def _ss(a: float, b: float, x: F32) -> F32:
    u: F32 = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

def whole(m: F32, z: F32 | None = None, k: float = 1.0) -> F32:
    """her matte without holes. In a shot with haze (S07) some samples of every pixel end in the air before they reach
    her and leave neither matte nor depth: 1-exp(-.015 to .020 per metre), and many more over dark cloth, because
    there the air is most of what one sees and Cycles sends its samples
    where the light is. So her black cloth, boots and shaded hair have a matte of .5 to .8 and single pixels with no
    depth (1e10), although nothing can be seen through them. Here the share of samples that arrives is measured round
    every pixel and divided out: what lies inside her is 1, soft edges, gaps
    in the hair and dissolving tips stay as they are (there the depth, one sample per pixel, tells how much of her
    there is). m: matte of the render, z: its depth, k: see _blur()"""
    m = np.clip(np.asarray(m, "f4"), 0, 1)
    on = m > 0.3
    hi = max(float(np.percentile(m[on], 80)), 0.3) if on.any() else 1.0
    b1: F32 = _blur(m, 1.2, k) / hi
    core = (b1 > 0.42).astype("u1")
    n = int(core.sum()) / k**2
    if n < 40:
        return np.clip(m / hi, 0, 1)
    big = n > 6000
    d = f32(cv2.distanceTransform((b1 > 0.05).astype("u1"), cv2.DIST_L2, 5))
    deep = (_ss(8.0 * k, 15.0 * k, d) if big else _ss(2.5 * k, 5.0 * k, d)) * _ss(0.36, 0.56, b1)
    i = cv2.erode(core, _disk(7 if big else 3, k)).astype("f4")
    i = i if i.sum() > 60 * k**2 else core.astype("f4")
    w = _blur(i, 4.0, k)
    g = float(m[i > 0].mean())
    t: F32 = np.clip(w * 12, 0, 1)
    ws: F32 = np.maximum(w, 1e-4)
    q = np.asarray(_blur(m * i, 4.0, k) / ws * t + g * (1 - t), "f4")
    sol: F32 = np.maximum(_blur(cv2.erode(core, _disk(11 if big else 5, k)).astype("f4"), 1.2, k), deep)
    if z is not None and z.shape == m.shape:
        z = np.nan_to_num(np.asarray(z, "f4"), nan=1e10, posinf=1e10)
        a = (i > 0) & (z < 1e9)
        if a.any():
            near = (z < np.median(z[a]) + 2.2).astype("f4")
            full = max(float(near[i > 0].mean()), 0.05)
            c: F32 = np.maximum(np.minimum(_blur(near, 3.0, k) / full, 1.0), deep)
            out = (b1 < 0.02).astype("f4")
            beside: F32 = np.maximum(_blur(out, 6.0, k), 1e-3)
            # ok: what lies beside her is far away (not the floor at her feet), so depth can tell the two apart
            ok = 1 - _ss(0.05, 0.20, _blur(near * out, 6.0, k) / beside)
            c = np.maximum(c, 0.05)
            seen: F32 = np.clip(_blur(m, 3.0, k) / c, 0.4, 4.0)
            q = np.asarray(seen * ok + q * (1 - ok), "f4")
            inside: F32 = np.maximum(
                _ss(0.74, 0.90, _blur(near, 3.5, k) / full) * _ss(0.25, 0.45, _blur(m, 2.0, k) / hi), deep
            )
            sol = np.asarray(inside * ok + sol * (1 - ok), "f4")
    q = np.maximum(q, 0.3)
    return np.clip(np.maximum(m / q * 1.03, sol), 0, 1).astype("f4")

def _around(f: int, frame: Frame, root: str) -> Frame:
    """S07: the water is made in two halves, both as if she were not there (fx/s07.py): fxb/ behind her, fx/ between
    her and the lens. Behind her it is laid with her own soft matte, so no depth picture can cut a hole into her"""
    r, m, z = np.array(frame.rgb, "f4"), frame.matte, frame.z
    h, w = r.shape[:2]
    s = _zoom(w)
    y = _load(f"{root}/fxb/{f:04d}.exr", h, w)
    p = f"{root}/fx/{f:04d}.exr"
    o = np.asarray(r * (1 - y[..., 3:]) + y[..., :3], "f4")
    mm: F32 | None = None
    if m is not None:
        q = m > 0.002
        mm = np.zeros((h, w), "f4")
        if q.any():  # the rest only round her
            a, b = np.flatnonzero(q.any(1)), np.flatnonzero(q.any(0))
            n = round(70 * s)
            ws = np.s_[max(a[0] - n, 0) : a[-1] + n + 1, max(b[0] - n, 0) : b[-1] + n + 1]
            r_, y_ = r[ws], y[ws]
            k = whole(m[ws], None if z is None else z[ws], s)
            c: F32 = 1 - k[..., None]
            u: F32 = c * _fill(r_, (k < 0.01).astype("f4"), (24.0, 8.0, 2.5), s)
            # r = k*her + c*behind: what is behind can never be brighter than the pixel allows
            most: F32 = np.minimum(1.0, np.maximum(r_, 0) / np.maximum(u, 1e-6))
            u = u * most.min(-1, keepdims=True)
            tips = _blur(((k > 0.03) & (k < 0.97)).astype("f4"), 1.5, s)
            t: F32 = np.clip((tips - 0.30) / 0.25, 0, 1)[..., None]
            # among the hair tips the matte is noisy from pixel to pixel: bright water behind them would show it as dots
            c = np.asarray(c + t * (_blur(c, 0.8, s)[..., None] - c), "f4")
            o[ws] = r_ - y_[..., 3:] * u + c * y_[..., :3]
            # the finishing lights her contour by this matte: single noisy pixels in it would become a dotted line
            mm[ws] = np.minimum(_blur(k, 1.1, s), np.maximum(k, 0.985))
    if os.path.exists(p) and os.path.getsize(p) > 14400:
        x = _load(p, h, w)
        o = o * (1 - x[..., 3:]) + x[..., :3]
        if mm is not None:  # an empty layer is a file of 14308 bytes
            mm = np.asarray(mm * (1 - x[..., 3]), "f4")
    return Frame(np.maximum(o, 0), mm, z)

def layer(f: int, frame: Frame, sid: str | None = None) -> Frame:
    """lay the particle layer of the shot (own GPU renderer, folder fx/) over the Blender frame: picture =
    render*(1-A)+RGB. Both know the depth of the scene, so spray passes in front of her and behind her.
    The depth buffer has one value per pixel, so the layer ends in steps where the render ends softly. Two repairs:
    along every edge in depth the layer is smoothed by one pixel; along her outline it is continued
    under her and cut with her own soft matte. fxb/, if there is one: the same water rendered without her in the way,
    for strands that the open lens has made wide and soft. S07 is made in two halves: _around()"""
    sid = sid or shot_at(f)[0]
    root = f"{R}/shots/{sid}"
    p, pb = f"{root}/fx/{f:04d}.exr", f"{root}/fxb/{f:04d}.exr"
    if sid == "S07" and os.path.exists(pb) and os.path.exists(f"{root}/fxb/0474.exr"):
        return _around(f, frame, root)  # only if the whole shot is there in two halves, from 0474 on
    if not os.path.exists(p):
        return frame
    m, z = frame.matte, frame.z
    h, w = frame.rgb.shape[:2]
    n = _zoom(w)
    x = _load(p, h, w)
    r = np.array(frame.rgb, "f4")
    if sid == "S27" and 2476 <= f <= 2487:
        # the print (fx/engrave.py): solid everywhere but on her, cut out with her own matte
        return Frame(np.asarray(r * (1 - x[..., 3:]) + x[..., :3], "f4"), m, z)
    if sid == "S06" and 406 <= f <= 420:
        # the water runs over the lens: it lies before everything, her too
        wet: F32 = np.maximum(r * (1 - x[..., 3:]) + x[..., :3], 0)
        return Frame(wet, None if m is None else np.asarray(m * (1 - x[..., 3]), "f4"), z)
    # while the world stands still the spray is a thin veil round her: at full strength it hides the flags and the
    # crown of the sea
    g = 0.4 if 2307 <= f <= 2363 else 1.0
    close = os.path.exists(pb)
    if not x.any() and not close:
        return frame  # an empty layer (S25 before 2307): nothing to lay over anything, 1.8 s a frame saved
    if g != 1.0:
        x = x * g
    if z is not None and z.shape == (h, w) and not close:
        ls: F32 = np.log(np.clip(np.nan_to_num(np.asarray(z, "f4"), nan=1e6, posinf=1e6), 0.05, 1e6))
        # the focus lies on the globe of water, everything behind it is wide open and its depth is noise
        globe = 2329 <= f <= 2354
        ks = _square(9 if globe else 3, n)
        step = ((cv2.dilate(ls, ks) - cv2.erode(ls, ks)) > (0.35 if globe else 0.06)).astype("f4")
        e: F32 = np.clip(_blur(step, 3.0 if globe else 0.8, n) * 1.6, 0, 1)[..., None]
        x = np.asarray(x * (1 - e) + _blur(x, 5.0 if globe else 0.85, n) * e, "f4")
    a = x[..., 3:]
    o = np.asarray(r * (1 - a) + x[..., :3], "f4")
    if m is None:
        return Frame(o, None, z)
    mm = np.asarray(m * (1 - a[..., 0]), "f4")
    if float(np.max(m)) <= 0.02:
        return Frame(o, mm, z)
    k: F32 = np.clip(m, 0, 1)
    near: F32 | None = None
    # which pixels hold her depth: within reach of her body and hair
    if z is not None and z.shape == k.shape and (k > 0.95).any():
        z_ = np.nan_to_num(np.asarray(z, "f4"), nan=1e6, posinf=1e6)
        near = np.asarray(z_ < np.median(z_[k > 0.95]) + 2.2, "f4")
        # the tips of her hair dissolve; the matte is solid there although one looks through them, the depth knows
        # better
        reach: F32 = np.clip(_blur(near, 2.5 if close else 1.5, n) * 4, 0, 1)
        k = _least(k, reach)
    k = _most(k, np.clip((_blur(k, 1.6, n) - 0.62) / 0.20, 0, 1))
    v = (k < 0.01).astype("f4")
    # her matte is grainy inside dark cloth and hair (samples that end in the ink hull): solid there, soft only at
    # the outline
    hole = np.zeros_like(k)
    if near is not None and not close:
        body: Bools = cv2.dilate((k > 0.01).astype("u1"), _square(31, n)) > 0
        hole = cv2.dilate((near * body * (k < 0.6)).astype("f4"), _square(3, n))
        # a strand that covers a hundredth of a pixel has left its depth there all the same, and the layer has a
        # hole in its shape: fill it too
        v = v * (1 - hole)
    s = (24.0, 8.0, 2.5) if close else (6.0, 2.0)
    y: F32 = _load(pb, h, w) * g if close else _fill(x, v, s, n)
    b = _fill(r, v, s, n)
    c = 1 - k[..., None]
    q: F32 = np.maximum(r + c * (y[..., :3] - y[..., 3:] * b), 0)
    u = c * b
    hers = _fill(r, (k > 0.98).astype("f4"), (24.0, 8.0, 2.5), n)
    lo = r - k[..., None] * (2 * hers + 0.15)
    bad: Bools = ((u > r + 1e-4) | (u < lo - 1e-4)).any(-1, keepdims=True) & (c > 0.01)
    # what the pixel shows bounds what can stand behind her in it: r = k*her + c*behind. Without it single glints
    # on the sea (S11: 370 times white) left black and white specks along the tips of her hair
    q = np.where(bad, np.maximum(r - y[..., 3:] * np.clip(u, lo, np.maximum(r, 0)) + c * y[..., :3], 0), q)
    if close:
        return Frame(q, m, z)
    t = np.asarray(np.clip(k / 0.03, 0, 1) * np.clip((1 - k) / 0.06, 0, 1), "f4")
    t = _most(t, np.clip(_blur(t, 1.0, n) * 1.5 - 0.35, 0, 1) * (k > 0.02))
    t = _most(t, np.clip(_blur(hole * (k < 0.6), 0.8, n) * 1.3, 0, 1))
    w3 = t[..., None]
    return Frame(np.asarray(o * (1 - w3) + q * w3, "f4"), np.asarray(mm * (1 - t) + m * t, "f4"), z)

def steady(f: int, frame: Frame, sid: str | None = None) -> Frame:
    """the colour of the render without the boiling of its noise, if comp/steady.py has made it (shots/<id>/st) and it
    is not older than the render"""
    sid = sid or shot_at(f)[0]
    p = f"{R}/shots/{sid}/st/{f:04d}.exr"
    if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(exr(f, sid)):
        return frame
    x = next(iter(layers.joined(p).values()))
    return frame if x.shape != frame.rgb.shape else frame._replace(rgb=x.astype("f4"))

def tame(f: int, frame: Frame) -> Frame:
    """S07 688-712: where the sun comes past the aisle it burns two patches into the floor at the lower right (31
    times white); left alone they look like flames, pressed under a ceiling like flat pale blobs. Their level
    (edge-aware mean of the logarithm) is brought down to a little above the floor around them, the grain of the stone
    inside them stays"""
    rgb, m = frame.rgb, frame.matte
    # S01: against the first light she is a silhouette, nearly black with a breath of red left in her hair
    if 50 <= f <= 113 and m is not None:
        return frame._replace(rgb=rgb * (1 - 0.86 * np.clip(m, 0, 1)[..., None]).astype("f4"))
    if not 686 <= f <= 714:
        return frame
    k = min(1.0, (f - 685) / 3, (715 - f) / 3)
    h, w = rgb.shape[:2]
    y0, x0 = int(0.68 * h), int(0.50 * w)
    a = np.asarray(rgb[y0:, x0:], "f4")
    ls: F32 = np.log2(np.maximum(a @ np.array([0.2126, 0.7152, 0.0722], "f4"), 1e-4))
    n = _zoom(w)
    b = cv2.bilateralFilter(ls, odd(29 * n), 1.3, 10 * n)
    b0 = np.log2(0.045)
    d: F64 = np.minimum(0, (b0 + 0.07 * (b - b0)) - b)
    e = (
        np.clip((np.arange(y0, h, dtype="f4") / h - 0.70) / 0.10, 0, 1)[:, None]
        * np.clip((np.arange(x0, w, dtype="f4") / w - 0.52) / 0.08, 0, 1)[None, :]
        * k
    )
    o = rgb.copy()
    t: F64 = (np.clip(-d / 3.0, 0, 1) * e)[..., None]
    warm: F64 = 1 - t + t * np.array([1.12, 0.84, 0.60], "f4")
    o[y0:, x0:] = (a * np.exp2(d * e)[..., None] * warm).astype("f4")
    return frame._replace(rgb=o)

def solid(f: int, m: F32) -> F32:
    """her matte for the lettering that stands behind her. In S08 the sheet of water that leaps up in front of the
    boot (f769-773) takes the boot out of the matte, and the character would jump in front of the toe:
    the boot stands still from 768 to 774, so what both of these frames show of it is hers in between too"""
    if not 769 <= f <= 773:
        return m
    before, after = read_exr(exr(768)).matte, read_exr(exr(774)).matte
    if before is None or after is None:
        return m
    q = np.minimum(before, after)
    q[: int(0.62 * q.shape[0])] = 0
    return np.maximum(m, q)

class Impact(NamedTuple):
    shake: float
    ca: float  # pixels
    flash: Rgb | None = None
    frames: int = 0

# flashes are rare on purpose: never more than one pair within a second
IMPACT: Final[dict[int, Impact]] = {
    384: Impact(1.0, 14, (1, 0.97, 0.92), 2),
    474: Impact(0.9, 12, (1, 0.95, 0.88), 2),
    834: Impact(0.25, 5),
    924: Impact(0.35, 5),
    1014: Impact(0.2, 4),
    1104: Impact(0.2, 4),
    2004: Impact(1.0, 14),
    2364: Impact(0.5, 8),
    3084: Impact(0.5, 8),
}

class Exposure(NamedTuple):
    first: int
    last: int
    radius: float  # frames
    ramp: float

# long exposures: where the camera (or the storm) runs so fast that every spot of the screen would flicker,
# neighbouring frames are averaged
EXPOSE: Final[list[Exposure]] = []

def expose(f: int) -> list[tuple[int, float]]:
    """[(offset, weight)], empty for a frame that stands for itself"""
    for a, b, r, ramp in EXPOSE:
        if a <= f <= b:
            u = min(1.0, (f - a + 1) / ramp, (b - f + 1) / ramp)
            q = r * u * u * (3 - 2 * u)
            if q < 0.35:
                return []
            s = q / 1.7
            ks = [k for k in range(-math.ceil(q), math.ceil(q) + 1) if a - 1 <= f + k <= b + 1]
            w = [math.exp(-0.5 * (k / s) ** 2) for k in ks]
            t = sum(w)
            return [(k, x / t) for k, x in zip(ks, w, strict=True)]
    return []

def auto(f: int, p: Finish) -> None:
    """what the hits and the great changes of light add to the look p in film frame f"""
    sx = sy = rot = 0.0
    ca = 0.0
    for h, hit in IMPACT.items():
        t = f - h
        if 0 <= t < 26:
            a = 0.0065 * hit.shake * math.exp(-t / 3.2)
            sx += a * math.sin(t * 2.7 + h)
            sy += a * 1.2 * math.cos(t * 3.3 + h * 0.7)
            rot += a * 0.35 * math.sin(t * 2.1)
            ca += hit.ca * math.exp(-t / 2.2)
        if hit.flash and 0 <= t < hit.frames:
            p.flash = 1.0 if t == 0 else 0.45
            p.flashc = hit.flash
    if abs(sx) + abs(sy) > 1e-5:
        p.dx, p.dy, p.rot = sx, sy, rot
        p.zoom = 1 + 0.018 * max(math.exp(-(f - h) / 6) if 0 <= f - h < 26 else 0 for h in IMPACT)
    if ca > 0.2:
        p.ca = 0.9 + ca
    if 468 <= f <= 473 or 1908 <= f <= 1913:
        p.fade = 1.0
    if f == 1914:
        p.flash, p.flashc = 1.0, (1, 1, 1)
        p.grain = p.vig = p.fade = 0.0
    if 1915 <= f <= 1934:
        t = f - 1914
        # the eye gets used to the light within half a second
        p.burst = 15 * math.exp(-t / 2.9) * min(1.0, (1935 - f) / 6)
        p.flash = max(0.0, 0.80 - 0.29 * (t - 1)) * (t <= 3)
        p.flashc = (1, 0.99, 0.96)
    if 1995 <= f <= 2003:
        p.burst = 13 * ((f - 1994) / 9) ** 2.4
        p.flash = max(0.0, (f - 1999) / 4) ** 1.4
        p.flashc = (1, 1, 1)
    if 2004 <= f < 2010:
        p.scope = 2.39 + (1.7778 - 2.39) * (1 - (1 - (f - 2003) / 6) ** 3)  # the frame opens on the hit
    if 2010 <= f < 3039:
        p.scope = 1.0
