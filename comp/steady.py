from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import json
import os
import sys
import time
from typing import Final, NamedTuple, final

from common.kinds import F32, F64, U8, Floats
from common.paths import ROOT
from common.say import say
from comp import film
from comp.engine import read_exr

import OpenEXR
import cv2
import numpy as np

cv2.setNumThreads(2)
R: Final[str] = ROOT
# S16: from 1354 on it is line art on paper without any noise, and the drops of ink that fly off at the end are
# smaller than a reading may be
ONLY: Final[dict[str, tuple[int, int]]] = {"S16": (1284, 1353)}
BOX: Final[U8] = np.ones((3, 3), "u1")

def path(f: int, sid: str, to: str) -> str:
    return f"{R}/shots/{sid}/{to}/{f:04d}.exr"

def tone(c: F32) -> F32:
    return c / (1 + c)

def top(a: F32) -> F32:
    # the largest of three channels: the same as a.max(-1), six times as fast
    return np.maximum(np.maximum(a[..., 0], a[..., 1]), a[..., 2])

class View(NamedTuple):
    """one render as its neighbours see it"""

    c: F32
    matte: F32
    z: F32
    soft: F32  # the picture without its noise, in tones

@final
class Set:
    """the frames of a shot; reach: a frame farther away than that is not needed again"""

    def __init__(self, sid: str, reach: int = 0) -> None:
        self.sid: str = sid
        self.reach: int = reach
        with open(f"{R}/shots/{sid}/cam.json") as file:
            self.poses: dict[int, F64] = {int(k): np.array(v, float) for k, v in json.load(file).items()}
        self.views: dict[int, View] = {}

    def get(self, f: int) -> View:
        if f not in self.views:
            rgb, m, depth = read_exr(film.exr(f, self.sid))
            if depth is None:
                raise ValueError(f"{film.exr(f, self.sid)} has no depth")
            c: F32 = np.minimum(rgb, 40.0)
            m = np.zeros(c.shape[:2], "f4") if m is None else m
            z = np.clip(np.nan_to_num(depth, nan=1e6, posinf=1e6), 0.01, 1e6)
            self.views[f] = View(
                c=c,
                matte=cv2.dilate(m, np.ones((5, 5), "u1")),
                z=cv2.medianBlur(z, 5),
                soft=cv2.GaussianBlur(tone(c), (0, 0), 2.6 * max(1.0, c.shape[1] / 1920)),
            )
            for k in [k for k in self.views if abs(k - f) > self.reach]:
                del self.views[k]
        return self.views[f]

    def lens(self, f: int, w: int, h: int) -> tuple[float, float, float]:
        """focal length and centre in pixels"""
        q = self.poses[f]
        return q[16] / q[17] * w, w * (0.5 - q[18]), h * 0.5 + w * q[19]

    def pose(self, f: int) -> F64:
        return self.poses[f][:16].reshape(4, 4)

    def between(self, f: int, k: int) -> F32:
        """from the camera of frame f to that of frame k"""
        return (np.linalg.inv(self.pose(k)) @ self.pose(f)).astype("f4")

def cuts(s: Set, a: int, b: int) -> list[list[int]]:
    """the shot falls into runs without a cut: the camera does not jump"""
    fs = [f for f in range(a, b + 1) if f in s.poses and os.path.exists(film.exr(f, s.sid))]
    ps = {f: s.pose(f) for f in fs}
    out: list[list[int]] = []

    def step(f: int, g: int) -> tuple[float, float, float]:
        """how far the camera goes between two frames: metres, degrees, zoom"""
        turned = np.clip((np.trace(ps[f][:3, :3].T @ ps[g][:3, :3]) - 1) / 2, -1, 1)
        return (
            float(np.linalg.norm(ps[f][:3, 3] - ps[g][:3, 3])),
            float(np.degrees(np.arccos(turned))),
            float(abs(np.log(s.poses[f][16] / s.poses[g][16]))),
        )

    for f in fs:
        if out and f == out[-1][-1] + 1:
            g = out[-1][-1]
            d = step(f, g)
            p = step(g, g - 1) if len(out[-1]) > 1 else d
            jump = (d[0] > 0.12 and d[0] > 4 * p[0] + 0.05) or (d[1] > 3 and d[1] > 4 * p[1] + 1) or d[2] > 0.12
            if not jump:
                out[-1].append(f)
                continue
        out.append([f])
    return out

@final
@dataclass(frozen=True, slots=True)
class Job:
    sid: str
    piece: list[int]  # frames to work out
    seg: list[int]  # the run without a cut they belong to
    rad: int
    force: bool
    to: str

class Done(NamedTuple):
    sid: str
    first: int
    last: int
    written: int
    frames: float  # how many frames an average pixel was made of

@final
class _Pixels:
    """the points of the world that the pixels of frame f show, and where another frame of the set has them"""

    def __init__(self, ss: Set, f: int, z0: F32) -> None:
        self.ss: Set = ss
        self.f: int = f
        h, w = z0.shape
        self.h: int = h
        self.w: int = w
        f0, cx, cy = ss.lens(f, w, h)
        y, x = np.mgrid[0:h, 0:w].astype("f4")
        self.x: F32 = x + 0.5
        self.y: F32 = y + 0.5
        self.ps: F32 = np.stack([(self.x - cx) / f0 * z0, -(self.y - cy) / f0 * z0, -z0], -1).astype("f4")

    def seen(self, k: int, every: int = 1) -> tuple[Floats, Floats, F32]:
        """-> column, row and depth in frame k, of every nth pixel"""
        fk, ax, ay = self.ss.lens(k, self.w, self.h)
        a = self.ss.between(self.f, k)
        qs: F32 = self.ps[::every, ::every] @ a[:3, :3].T + a[:3, 3]
        d: F32 = np.maximum(-qs[..., 2], 1e-3)
        return ax + fk * qs[..., 0] / d, ay - fk * qs[..., 1] / d, d

    def run(self, k: int) -> float:
        """how far the picture runs from here to frame k"""
        u, v, _ = self.seen(k, 16)
        return float(np.median(np.hypot(u - self.x[::16, ::16], v - self.y[::16, ::16])))

def _steadied(ss: Set, f: int, seg: list[int], rad: int) -> tuple[F32, float] | None:
    """the colour of frame f averaged with its neighbours, and how many frames an average pixel was made of; None if
    the camera runs too fast"""
    c0, m0, z0, t0 = ss.get(f)
    h, w = z0.shape
    here = _Pixels(ss, f, z0)
    k = f + 1 if f + 1 in seg else f - 1
    # in a fast move the colour is blurred by the open shutter and the depth is not, and nobody sees noise there
    go = here.run(k) if k in seg else 0.0
    slow = float(np.clip((8.0 - go / max(1.0, w / 1920)) / 3.0, 0, 1))
    if slow <= 0:
        return None
    near = cv2.erode(z0, BOX)
    flat = cv2.dilate(z0, BOX) - near < 0.05 * near + 0.02
    l0 = top(t0)
    ws = np.asarray(np.ones((h, w), "f4") / (1 + l0 * 2), "f4")
    acc = np.asarray(c0 * ws[..., None], "f4")
    still = m0 < 0.01
    sg: F32 = 0.010 + 0.11 * t0
    tc = tone(c0)
    lo = np.asarray(np.maximum(cv2.erode(tc, BOX) - 0.4 * sg, 0), "f4")
    hi = np.asarray(np.minimum(cv2.dilate(tc, BOX) + 0.4 * sg, 0.976), "f4")
    like = np.zeros((h, w), "u1")
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                like += top(np.abs(np.roll(tc, (a, b), (0, 1)) - tc)) < 0.05
    # what this pixel should look like: itself, but a lonely speck counts as its neighbours
    mine: F32 = np.where((like < 2)[..., None], np.dstack([cv2.medianBlur(tc[..., i].copy(), 3) for i in range(3)]), tc)
    for k in range(f - rad, f + rad + 1):
        if k == f or k not in seg:
            continue
        ck, mk, zk, tk = ss.get(k)
        across, down, d = here.seen(k)
        u: F32 = (across - 0.5).astype("f4")
        v: F32 = (down - 0.5).astype("f4")
        ins = (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
        zz = cv2.remap(zk, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        ok = (
            ins
            & still
            & (np.abs(zz - d) < 0.02 * d + 0.01)
            & (flat | (np.abs(zz - d) < 0.004 * d + 0.003))
            & (cv2.remap(mk, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) < 0.01)
        )
        # the depth pass has one sample per pixel: single wrong ones do not count
        ok = ins & still & (cv2.medianBlur(ok.astype("u1"), 5) > 0)
        if ok.mean() < 0.03:
            continue
        col = cv2.remap(ck, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        col: F32 = np.clip(tone(np.maximum(col, 0)), lo, hi)
        col = col / (1 - col)
        tt = cv2.remap(tk, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dt = top(np.asarray(np.abs(tt - t0) / sg, "f4"))
        wt = np.where(ok, np.exp(-(dt**2)), 0.0) * (1 - 0.08 * abs(k - f))
        inner = np.where(cv2.erode(ok.astype("u1"), np.ones((3, 3), "u1")) > 0, wt, 0).astype("f4")
        # the last factor keeps thin lines and edges crisp: there the readings differ by more than noise
        wt = (
            cv2.GaussianBlur(inner, (0, 0), 1.6)
            * slow
            / (1 + top(tt) * 2)
            * np.exp(-(top(np.asarray(np.abs(tone(col) - mine) / (1.8 * sg), "f4")) ** 2))
        )
        acc += col * wt[..., None]
        ws += wt
    g: F32 = np.clip(1 - cv2.GaussianBlur(m0, (0, 0), 1.0), 0, 1)[..., None]
    return np.asarray(acc / ws[..., None] * g + c0 * (1 - g), "f4"), float((ws * (1 + l0 * 2)).mean())

def run(job: Job) -> Done:
    sid, seg, rad = job.sid, job.seg, job.rad
    ss = Set(sid, 2 * rad + 2)
    keep: list[float] = []
    for f in job.piece:
        o = path(f, sid, job.to)
        src = [film.exr(k, sid) for k in seg if abs(k - f) <= rad]
        if not job.force and os.path.exists(o) and os.path.getmtime(o) > max(map(os.path.getmtime, src)):
            continue
        if not (made := _steadied(ss, f, seg, rad)):
            if os.path.exists(o):
                os.remove(o)
            continue
        out, frames = made
        os.makedirs(os.path.dirname(o), exist_ok=True)
        q = o + f".{os.getpid()}.tmp.exr"
        OpenEXR.File(
            {"compression": OpenEXR.PIZ_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": out.astype("f2")}
        ).write(q)
        os.replace(q, o)
        keep.append(frames)
    return Done(sid, job.piece[0], job.piece[-1], len(keep), round(float(np.mean(keep)), 2) if keep else 0.0)

@final
@dataclass(slots=True)
class Options:
    shots: list[str] = field(default_factory=list)
    r: int = 5
    jobs: int = 8
    to: str = "st"
    force: bool = False

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="average the noise of still stone over neighbouring frames")
    _ = parser.add_argument("shots", nargs="+", metavar="S07[:500-520]")
    _ = parser.add_argument("--r", type=int, help="neighbours on either side")
    _ = parser.add_argument("--jobs", type=int)
    _ = parser.add_argument("--to", metavar="FOLDER", help="in shots/<id>/")
    _ = parser.add_argument("--force", action="store_true", help="also what is newer than its frames")
    return parser.parse_args(args, Options())

def main(q: Options) -> None:
    jobs: list[Job] = []
    t = time.time()
    for a in q.shots:
        sid, _, r = a.partition(":")
        _, first, last = next(s for s in film.SHOTS if s[0] == sid)
        lo, hi = map(int, r.split("-")) if r else ONLY.get(sid, (first, last))
        for seg in cuts(Set(sid), lo, hi):
            # long runs are shared out; every piece reads a few frames of its neighbours
            m = max(1, round(len(seg) / 10))
            jobs += [
                Job(sid, seg[len(seg) * i // m : len(seg) * (i + 1) // m], seg, q.r, q.force, q.to) for i in range(m)
            ]
    with ProcessPoolExecutor(q.jobs) as ex:
        for done in ex.map(run, jobs):
            say("STEADY", *done)
    say(f"{time.time() - t:.0f}s")

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
