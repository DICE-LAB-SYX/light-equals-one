from __future__ import annotations

import sys
from typing import Final

from common.kinds import F32, U8, Floats
from common.paths import ROOT
from common.say import say
from comp.engine import Engine, Frame, read_exr
from comp.looks import params

import OpenEXR
import cv2
import numpy as np

D: Final[str] = ROOT + "/shots/S32"
PAPER: Final[tuple[float, float, float]] = (250, 240, 220.0)
INK: Final[tuple[float, float, float]] = (30, 19, 16.0)

def save(name: str, picture: U8) -> None:
    _ = cv2.imwrite(f"{D}/pic_{name}.png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))

def srgb(x: Floats) -> Floats:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)

def between(lo: float, hi: float, q: Floats) -> Floats:
    return np.clip((q - lo) / (hi - lo), 0, 1)

def soft(a: Floats, sigma: float) -> Floats:
    return cv2.GaussianBlur(a, (0, 0), sigma)

def grey(rgb: U8 | F32) -> Floats:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")

def edge(a: Floats) -> Floats:
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    return g.max(-1) if g.ndim == 3 else g

def normals(path: str) -> F32:
    ch: dict[str, OpenEXR.Channel] = {}
    for part in OpenEXR.File(path, separate_channels=True).parts:
        ch.update(part.channels)
    return np.stack([np.asarray(next(ch[c] for c in ch if c.endswith("Normal." + k)).pixels, "f4") for k in "XYZ"], -1)

def graded(final: Frame, f: int) -> U8:
    """the finished picture, as the film shows it, but without the edges of the lens"""
    h, w = final.rgb.shape[:2]
    e = Engine(w, round(w * 9 / 16 / 2) * 2)
    p = params("S07", f)
    p.scope, p.vig, p.grain, p.ca = 1.7778, 0.05, 0, 0
    y0 = (e.height - h) // 2
    return e.process(final, p, seed=f)[y0 : y0 + h]

def hatching(tone: Floats, far: Floats, matte: Floats) -> Floats:
    """two crossing layers of strokes: the darker, the denser; none on her"""
    h, w = tone.shape
    y, x = np.mgrid[0:h, 0:w].astype("f4")
    s = w / 1920
    a = np.abs(((x + y * 0.92) / (6.4 * s)) % 1 - 0.5) * 2
    b = np.abs(((x - y * 0.92) / (6.4 * s)) % 1 - 0.5) * 2
    k1 = between(0.60, 0.25, tone) * 0.55
    k2 = between(0.34, 0.10, tone) * 0.50
    ha = np.clip((a - (1 - k1)) / 0.20, 0, 1) * (k1 > 0.02)
    hb = np.clip((b - (1 - k2)) / 0.20, 0, 1) * (k2 > 0.02)
    return np.maximum(ha, hb) * (1 - far * 0.55) * (matte < 0.5)

def drawn(finished: U8, final: Frame) -> U8:
    """ink on paper: geometry lines come from the clay pass (no bump, no water), her lines and the light from the
    finished picture"""
    clay = read_exr(f"{D}/_clay.exr")
    if clay.z is None:
        raise ValueError("the clay pass has no depth")
    light = grey(finished) / 255
    matte = np.zeros(light.shape, "f4") if final.matte is None else final.matte
    far = np.clip(clay.z / 70, 0, 1)
    ed = np.clip((edge(np.log(np.clip(clay.z, 0.05, 4000))) - 0.12) / 0.45, 0, 1)
    en = np.clip((edge(soft(normals(f"{D}/_clay.exr"), 0.6)) - 0.9) / 1.7, 0, 1) * (1 - 0.75 * far)
    e = np.maximum(ed, en) * (1 - 0.55 * far)
    line = np.clip((soft(light, 2.4) - light - 0.040) / 0.09, 0, 1) * np.clip((0.55 - light) / 0.25, 0, 1)
    black = np.clip((0.13 - light) / 0.07, 0, 1)
    e = np.where(matte > 0.5, np.maximum(line, black * 0.92), e)
    shade = soft(grey(np.clip(clay.rgb / np.percentile(clay.rgb, 99), 0, 1).astype("f4")), 1.8)
    tone = 0.55 * shade + 0.45 * np.clip(soft(light, 2.5) * 2.2, 0, 1)
    tone = np.where(clay.z > 3e3, 1.0, tone)
    ink = np.clip(np.maximum(e, hatching(tone, far, matte) * 0.80), 0, 1)[..., None]
    return np.clip(np.array(PAPER) * (1 - ink) + np.array(INK) * ink, 0, 255).astype("u1")

def main() -> None:
    f = int(sys.argv[1]) if len(sys.argv) > 1 else 626
    final = read_exr(f"{D}/_final.exr")
    finished = graded(final, f)
    save("final", finished.copy())
    save("ink", drawn(finished, final))
    for name in ("clay", "wire"):
        c = read_exr(f"{D}/_{name}.exr").rgb
        if name == "clay":
            c = c / np.percentile(c, 99) * 0.93
            c = c**1.12
        save(name, (srgb(c) * 255 + 0.5).astype("u1"))
    say("PICS", D)

if __name__ == "__main__":
    main()
