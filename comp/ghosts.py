from __future__ import annotations

import math
import os
from typing import Final, NamedTuple

from common.kinds import F32, U8, f32
from comp import film
from comp.engine import Engine, read_exr
from comp.looks import params

import cv2
import numpy as np

CUT: Final[list[int]] = [797, 806, 811, 817, 823, 828]  # the picture before each of these stays
SIDE: Final[list[int]] = [-1, 1, -1, 1, -1, 1]  # wire, clay, ink | print, pixels, water: older ones farther out
X: Final[dict[int, list[float]]] = {-1: [0, 0.185, 0.330, 0.440], 1: [0, 0.165, 0.290, 0.385]}
SC: Final[list[float]] = [1.0, 0.87, 0.76, 0.66]
OP: Final[list[float]] = [1.0, 0.96, 0.88, 0.78]
AIR: Final[list[float]] = [0.0, 0.10, 0.24, 0.38]
PAPER: Final[F32] = np.array((244, 239, 231), "f4")

class Phase(NamedTuple):
    """one way of drawing, cut out along her outline, at the size of the film"""

    rgb: F32
    alpha: F32
    top: int  # rows of the picture between the bars
    bottom: int

_c: dict[tuple[int, int], Phase] = {}

def picture(engine: Engine, i: int) -> Phase:
    if not (phase := _c.get((id(engine), i))):
        phase = _c[(id(engine), i)] = _picture(engine, i)
    return phase

def _picture(engine: Engine, i: int) -> Phase:
    ls = CUT[i] - 1
    p = film.exr(ls, "S09")
    frame = read_exr(p if os.path.exists(p) else p.replace("/shots/S09/", "/shots/_prev/S09/exr/"))
    if frame.matte is None:
        raise ValueError(f"{p} has no matte of the heroine")
    q = params("S09", ls)
    film.auto(ls, q)
    q.grain = q.vig = q.flash = q.fade = 0.0
    im = engine.process(frame, q, seed=ls).astype("f4")
    hs, ws = im.shape[:2]
    h, w = frame.matte.shape
    m = cv2.resize(np.clip(frame.matte, 0, 1).astype("f4"), (ws, round(ws * h / w)), interpolation=cv2.INTER_LINEAR)
    a = np.zeros((hs, ws), "f4")
    y = (hs - m.shape[0]) // 2
    a[y : y + m.shape[0]] = m
    s = ws / 1920
    d = np.asarray(np.abs(im - PAPER).max(2), "f4")
    near = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(9 * s) + 1,) * 2))
    stick = np.asarray(np.clip((im[..., 0] - im[..., 2] - 62) / 50, 0, 1), "f4")
    stick[: y + 2] = 0
    stick[y + m.shape[0] - 2 :] = 0
    a = np.maximum(np.maximum(cv2.dilate(a, np.ones((3, 3), "u1")), near * np.clip((d - 26) / 50, 0, 1)), stick)
    # what the brush, the wobble and the glow of the baton add outside her outline comes along
    return Phase(im, f32(cv2.GaussianBlur(a, (0, 0), 0.9 * s)), y, y + m.shape[0])

def ramp(t: int) -> float:
    """0..1: how far the old picture has moved; it sets out gently, so that on the cut itself only the way of drawing
    changes"""
    return 0.0 if t <= 0 else (1 - math.exp(-t / 2.4) * (1 - min(1.0, t / 12))) * min(1.0, t / 3.0) ** 0.7

def lerp(ts: list[float], r: float) -> float:
    k = min(int(r), len(ts) - 2)
    return ts[k] + (ts[k + 1] - ts[k]) * (r - k)

def layer(engine: Engine, f: int, her: float = 0.565) -> U8 | None:
    if not 797 <= f <= 833:
        return None
    out: F32 | None = None
    ns = [i for i in range(6) if f >= CUT[i]]
    rs = {i: ramp(f - CUT[i] + 1) + sum(ramp(f - CUT[j] + 1) for j in ns if j > i and SIDE[j] == SIDE[i]) for i in ns}
    for i in sorted(ns, key=lambda i: -rs[i]):  # the farthest first
        im, alpha, y0, y1 = picture(engine, i)
        h, w = alpha.shape
        r = rs[i]
        s = lerp(SC, r)
        dx = SIDE[i] * lerp(X[SIDE[i]], r) * w
        cx = her * w
        ms = np.array([[s, 0, cx + dx - s * cx], [0, s, y1 - s * y1]], "f4")
        u = min(1.0, (f - CUT[i]) / 6.0)
        a: F32 = (
            f32(cv2.warpAffine(alpha, ms, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
            * lerp(OP, r)
            * (u * u * (3 - 2 * u))
        )
        c = cv2.warpAffine(im, ms, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        c = c + (PAPER - c) * lerp(AIR, r)
        a[:y0] = 0
        a[y1:] = 0
        if out is None:
            out = np.zeros((h, w, 4), "f4")
        out[..., :3] = out[..., :3] * (1 - a[..., None]) + c * a[..., None]
        out[..., 3] = out[..., 3] * (1 - a) + 255 * a
    return None if out is None else np.clip(out + 0.5, 0, 255).astype("u1")
