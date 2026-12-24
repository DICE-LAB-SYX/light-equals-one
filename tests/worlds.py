from __future__ import annotations

from collections.abc import Callable
import inspect
import itertools
import math
import pickle
import sys
from typing import Final
from unittest.mock import MagicMock, patch

from common.kinds import F32, F64, Ints
from tests.clock import FPS
from tests.records import Fall, Flowers, Galaxy, Glass, Mountains, Ridge, Sea, Worlds

import numpy as np

# they exist only inside Blender; silent stand-ins let its scripts load here
BLENDER: Final[tuple[str, ...]] = ("bpy", "bmesh", "mathutils", "bpy_extras", "bpy_extras.object_utils", "gpu")

type Broken = dict[str, str]

def default(fn: Callable[..., object], name: str) -> float:
    return inspect.signature(fn).parameters[name].default

def complaint(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"

def flowers(broken: Broken) -> Flowers:
    """where does the code really put seed n?"""
    from blender.shots import worlds

    try:
        from blender.shots import S10
    except Exception as e:
        broken["S10"] = complaint(e)
        c = default(worlds.flowers, "c")
    else:
        c = S10.C
    n = np.arange(1, 6001)
    ps = np.asarray(worlds.vogel(n, c))
    t = np.diff(np.degrees(np.arctan2(ps[:, 1], ps[:, 0]))) % 360
    r = np.hypot(ps[:, 0], ps[:, 1]) / np.sqrt(n)
    return Flowers(
        seeds=len(n),
        turn=float(t.mean()),
        turn_spread=float(np.ptp(t)),
        c_in=c,
        c_out=float(r.mean()),
        c_spread=float(np.ptp(r)),
    )

def sea() -> Sea:
    """The water she stands on in S11, made by the engine that made the pictures (fx/).
    x = x0 - sum A d sin(phi), z = sum A cos(phi), phi = k d.x0 - w t + p, written out once more, one drop at a time"""
    from fx import plan11, wave

    s = wave.Water(
        comps=plan11.COMPS,
        calm=(0, 0, 1e-3, 1.0),
        chop=0.0,
        pull=0.0,
        r=(0.5, 110.0),
        nr=48,
        na=48,
        fan=(-180, 180),
    )
    a, k, dx, dy, w, p = s.c.T  # amplitude, wave number, direction, speed of the phase, phase
    worst, drops, pick = 0.0, 0, np.random.default_rng(1914).integers(0, 48, (57, 2))
    for f in (930, 969, 1008):
        got, at = s.sheet(f, (0.0, 0.0))
        for i, j in pick:
            x0, y0 = float(at.x[i, j]), float(at.s[i, j])
            x, y, z = x0, y0, 0.0
            for n in range(len(a)):
                q = k[n] * (dx[n] * x0 + dy[n] * y0) - w[n] * f / FPS + p[n]
                x -= a[n] * dx[n] * math.sin(q)
                y -= a[n] * dy[n] * math.sin(q)
                z += a[n] * math.cos(q)
            worst, drops = max(worst, float(np.abs(np.asarray(got[i, j]) - (x, y, z)).max())), drops + 1
    return Sea(
        dispersion=w**2 / (9.81 * k),
        waves=[(float(a), float(length)) for a, length, *_ in plan11.COMPS],
        drops=drops,
        circle_error=worst,
    )

def fall() -> Fall:
    """The drops of the breaking wave: one as heavy as a stone, thrown up at 0 to 14 m/s in still air.
    z = z0 + w t - g t^2 / 2, looked at after half a second and after one second"""
    from fx import core

    up = np.linspace(0, 14, 8)
    d = core.Drops(8)
    _ = d.put(0, np.tile([0.0, 0.0, 100.0], (8, 1)), np.stack([0 * up, 0 * up, up], 1), 0.2, 0.0, 1e6, 1.0)
    core.step(d, 0, drag=0.125, sub=3)
    g = float(((up - d.vel.numpy()[:, 2]) * FPS)[0])
    off: list[float] = []
    for f in range(1, 24):
        core.step(d, f, drag=0.125, sub=3)
        if f in (11, 23):
            t = (f + 1) / FPS
            off.append(np.abs(d.pos.numpy()[:, 2] - (100 + up * t - 9.81 * t * t / 2)).max() / (9.81 * t * t / 2))
    return Fall(g=g, error=float(max(off)))

def mountains() -> Mountains:
    """listen to every call of the noise and add the ridges up again"""
    from blender.shots import inkpaint

    own = inkpaint.SCROLL["main"]
    h, lac, octv, offset, gain = own.h, own.lac, own.octv, own.offset, own.gain
    noise = inkpaint.perlin
    calls: list[tuple[float, float, float]] = []

    def spy(x: float, y: float, order: Ints, gx: F32, gy: F32) -> float:
        v = noise(x, y, order, gx, gy)
        calls.append((x, y, v))
        return v

    fold = inspect.unwrap(inkpaint.ridged)  # as it is written, not as numba compiles it
    table, g, err = inkpaint.perm(5), np.random.default_rng(6), 0.0
    ratio: list[float] = []
    with patch.object(inkpaint, "perlin", spy):
        for _ in range(300):
            seen: list[list[tuple[float, float, float]]] = []
            for x, y in g.uniform(-3, 3, (2, 2)):
                calls.clear()
                got = fold(float(x), float(y), *table, h, lac, octv, offset, gain)
                seen.append(list(calls))
                v, total = 0.0, 0.0
                for i, (_x, _y, ns) in enumerate(calls):
                    w = min(1.0, max(0.0, v * gain)) if i else 1.0
                    v = (offset - abs(ns)) ** 2 * w
                    total += v * lac ** (-i * h)
                err = max(err, abs(got - total))
            # the same two places in one octave and in the next
            ratio += [
                (q[0] - p[0]) / (u[0] - t[0])
                for (t, u), (p, q) in itertools.pairwise(zip(*seen, strict=True))
                if abs(u[0] - t[0]) > 1e-3
            ]
    return Mountains(
        folds=600,
        fold_error=float(err),
        lacunarity=float(np.median(ratio)),
        falloff=float(lac**-h),
        ridge=Ridge(h=h, lac=lac, octv=octv, offset=offset, gain=gain),
    )

def galaxy(broken: Broken) -> Galaxy:
    """the angle between the arm and the circle, from the centre to the rim"""
    from blender.shots import worlds

    try:
        from blender.shots import seq
    except Exception as e:
        broken["seq"] = complaint(e)
        a, pitch, rim = (default(worlds.galaxy, k) for k in ("a", "pitch", "radius"))
    else:
        a, pitch, rim = seq.GAL.a, seq.GAL.pitch, seq.GAL.radius
    r = np.geomspace(0.05 * rim, 1.1 * rim, 600)
    th = worlds.spiral_theta(r, a, math.tan(math.radians(pitch)))
    p: F64 = np.degrees(np.arctan(np.diff(np.log(r)) / np.diff(th)))
    return Galaxy(pitch=float(p.mean()), pitch_spread=float(np.ptp(p)), arm_a=float(a), arm_pitch=float(pitch))

def glass() -> Glass:
    """the rose window: which names does its own code engrave, and how are the panes counted?"""
    from blender.shots import window2d

    return Glass(names=window2d.names(), petals=window2d.N, rings=window2d.RINGS, middle=window2d.HERO_I)

def tried[T](measure: Callable[[], T], script: str, broken: Broken) -> T | None:
    try:
        return measure()
    except Exception as e:
        broken[script] = complaint(e)
        return None

def main(out: str) -> None:
    """Import the code of the worlds, in a process of its own, call its formulas and measure what they really do, with
    the parameters the film itself uses: S10.C, the sea of S11 (fx/plan11.py, fx/wave.py, fx/core.py),
    inkpaint.SCROLL['main'], seq.GAL; where a shot has none, the defaults of the function."""
    for n in BLENDER:
        sys.modules[n] = MagicMock(name=n)
    from blender.lib.shot import Shot

    broken: Broken = {}
    with patch.object(Shot, "run"):  # nothing may start to render
        found = Worlds(
            flowers=flowers(broken),
            sea=tried(sea, "S11", broken),
            fall=tried(fall, "S11", broken),
            mountains=mountains(),
            galaxy=galaxy(broken),
            glass=tried(glass, "window2d", broken),
            broken=broken,
        )
    with open(out, "wb") as fh:
        pickle.dump(found, fh)

if __name__ == "__main__":
    main(sys.argv[1])
