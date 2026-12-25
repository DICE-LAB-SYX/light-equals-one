from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import sys
import time
from typing import Final, final

from common.kinds import F64
from common.opts import opt
from common.say import say
from common.size import PERCENT
from fx import gate, plan25
from fx.core import Cam, Canvas, Drops, Light, R, Shine, read_zc, write_exr

import numpy as np

TERRACE: Final[tuple[float, float, float]] = (*plan25.C0, plan25.TZ)

@final
@dataclass(slots=True, frozen=True)
class Halo:
    """places on the terrace, speeds, radii, opacities"""

    p: F64
    v: F64
    s: F64
    o: F64

def halo_drops(n: int, seed: int = 6) -> Halo:
    """S26: drops that have stopped in mid-air round her: five torn veils of water on rising arcs, wide and thin, and
    dust between them. Terrace space"""
    r = np.random.default_rng(seed)
    m = int(n * 0.74)
    k = r.integers(0, 5, m)
    ph: F64 = np.array([0.4, 1.7, 2.9, 4.1, 5.4])[k]
    u = r.beta(1.2, 1.5, m)
    a = ph + u * (1.35 + 0.2 * k) + r.normal(0, 0.03, m)
    w = r.normal(0, 1, m)
    tear = 0.5 + 0.5 * np.sin(u * 21 + k * 2.1 + np.sin(u * 47) * 1.3)
    r_ = 2.35 + 0.42 * k + 0.9 * u * u + w * (0.05 + 0.26 * u * tear)
    z = 0.18 + 0.26 * k + 1.7 * u - 0.95 * u**2.3 + r.normal(0, 1, m) * (0.05 + 0.20 * u * tear)
    p1 = np.stack([np.cos(a) * r_, np.sin(a) * r_, z], 1)
    q = n - m
    p2 = np.stack([r.uniform(-7, 7, q), r.uniform(-7, 7, q), r.uniform(0.05, 4.6, q)], 1)
    ps = np.concatenate([p1, p2])
    ss = np.concatenate(
        [
            np.exp(r.normal(math.log(0.0010), 0.78, m)).clip(0.0003, 0.012),
            np.exp(r.normal(math.log(0.0009), 0.6, q)).clip(0.0003, 0.006),
        ]
    )
    vs = np.concatenate(
        [
            np.stack([-np.sin(a), np.cos(a), 0.5 - 1.2 * u], 1) * (1.6 + 1.8 * u)[:, None],
            np.tile([3.0, 0.9, 0.5], (q, 1)),
        ]
    )
    o_all = np.concatenate([(0.03 + 0.20 * r.random(m) ** 2) * (0.30 + 0.70 * tear), 0.15 * r.random(q) ** 1.5])
    # nothing hangs between the lens and her, wherever the camera stands on its arc
    keep = np.ones(n, bool)
    for sid, f0, f1 in (("S25", 2307, 2318), ("S26", 2319, 2363)):
        if not os.path.exists(path := f"{R}/shots/{sid}/cam.json"):
            continue
        with open(path) as h:
            rows: dict[str, list[float]] = json.load(h)
        for f in range(f0, f1 + 1, 3):
            if str(f) not in rows:
                continue
            c = np.array(rows[str(f)][:16], float).reshape(4, 4)[:3, 3] - np.array(TERRACE)
            for height, rad in ((1.45, 0.34), (1.0, 0.42)):
                way = np.array([0, 0, height]) - c
                far = np.linalg.norm(way)
                d = ps - c
                s = d @ (way / far)
                e = np.linalg.norm(d - s[:, None] * (way / far), axis=1)
                keep &= ~((s > 0) & (s < far + 0.2) & (e < rad * s / far + 0.05))
                keep &= ~(np.linalg.norm(d, axis=1) < 2.0)
    return Halo(p=ps[keep], v=vs[keep], s=ss[keep], o=o_all[keep])

def spray(argv: list[str]) -> None:
    pct = opt(argv, "--pct", PERCENT)
    n = opt(argv, "--n", 1.0)
    w, h = round(1920 * pct / 100), round(1080 * pct / 100)
    with open(f"{R}/shots/S25/events.json") as j:
        events: dict[str, list[float]] = json.load(j)
    sun = np.array(events["sun"])
    a, b = map(int, opt(argv, "--frames", "2184-2363").split("-"))
    fr = sorted({int(x) for x in opt(argv, "--only", "").split(",")} if "--only" in argv else set(range(a, b + 1)))
    t0 = time.time()
    made: tuple[Halo, Drops] | None = None
    shine = Shine(
        sun_col=(1.25, 1.10, 0.88),
        sky_col=(0.34, 0.46, 0.66),
        back_col=(0.16, 0.22, 0.32),
        g=0.50,
        mixg=0.62,
        rmax=46.0 * pct / 100,
        glint=1.4,
        ztol=0.02,
    )
    x0, y0, z0 = TERRACE
    for f in fr:
        sid = "S25" if f < 2319 else "S26"
        out = f"{opt(argv, '--out', '') or R + '/shots/' + sid + '/fx'}/{f:04d}.exr"
        if f < 2307:
            write_exr(out, np.zeros((h, w, 4), "f4"))
            continue
        cam = Cam.read(f"{R}/shots/{sid}/cam.json", w, h, shutter=0.35 if f < 2319 else 0.12)
        zp = gate.frame(sid, f)
        zp = zp if os.path.exists(zp) and "--prev" not in argv else f"{R}/shots/_prev/{sid}/exr/{f:04d}.exr"
        z = read_zc(zp, w, h) if os.path.exists(zp) else None
        if made is None:
            halo = halo_drops(int(2.6e6 * n))
            made = halo, Drops(len(halo.p), 2)
        halo, pool = made
        xs = halo.p + halo.v * ((float(plan25.tau(f)) - 2319) / 24.0) + np.array(TERRACE)
        on = np.clip((f - 2307) / 8.0, 0, 1)
        _ = pool.put(
            at=0,
            ps=xs.astype("f4"),
            vs=(halo.v * (1.0 if f < 2319 else 0.015)).astype("f4"),
            ss=halo.s,
            bs=0.0,
            ls=1e6,
            ks=0.0,
            cs=np.tile([1.0, 1.0, 1.0, 0.0], (len(xs), 1)),
            o=(halo.o * on / n).astype("f4"),
        )
        lt = Light((x0 - 8, y0 - 8, z0), (x0 + 8, y0 + 8, z0 + 5), 0.12)
        lt.add(pool, f)
        lt.solve(sun)
        c = Canvas(cam, f, z, near=0.12, far=60.0, cut=plan25.STARTS)
        c.hide(pool)
        c.draw(pool, lt, sun, shine)
        rgba = c.rgba()
        write_exr(out, rgba)
        say("SPRAY", f, round(time.time() - t0, 1), "cover", round(float(rgba[..., 3].mean()), 3))

def main(argv: list[str]) -> None:
    """the same as on the command line, for blender/lib/layers.py"""
    spray(argv)

if __name__ == "__main__":
    spray(sys.argv[1:])
