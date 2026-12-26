from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import final

from common.gpu import wp
from common.kinds import F32, F64, Ints, Row
from fx import s24
from fx.core import DEV, Cam, Canvas, Drops, Light, Rgb, Shine, vec3
from fx.wave import Breaker

import numpy as np


# ---------------------------------------------------------------- long drops as lines (s24.py)
def outlook(c: Canvas, light: Light, sun: Row, shine: Shine) -> s24.Q:
    """what the kernels of s24.py have to know of a picture"""
    d = np.array(sun, float)
    d /= np.linalg.norm(d)
    q = s24.Q()
    q.f = float(c.f)
    q.seed = 5
    q.width = c.width
    q.height = c.height
    q.focal = c.focal
    q.cx = c.cx
    q.cy = c.cy
    q.sh = c.cam.sh
    q.eye = vec3(*map(float, c.cam.pos(c.f)))
    q.sun = vec3(*map(float, d))
    q.sun_col = vec3(*shine.sun_col)
    q.sky_col = vec3(*shine.sky_col)
    q.lo = vec3(*map(float, light.lo))
    q.cell = light.cell
    q.z0 = c.near
    q.lz = c.lz
    q.dv = c.dv
    return q

@final
class Strands:
    def __init__(
        self,
        n: int,
        m: int,
        x: tuple[float, float],
        seed: int = 1,
        reach: float = 9.0,
        size: float = 0.022,
        width: float = 0.05,
        g: float = 0.045,
        push: tuple[float, float] = (1.0, 1.3),
        sway: float = 0.10,
        out: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gate: Callable[[F64, int], F64] | None = None,
        cl: float = 0.62,
        near: float = 1.0,
    ) -> None:
        """n points in m strands between x[0] and x[1] ; reach: frames until a strand is gone ; size: radius of the
        threads (m), width: how far the points of one strand spread ; g: metres per frame^2 ; push: speed as a share
        of the lip's own ; out: extra speed (m per frame) ; gate(X,f) -> 0..1: how far the lip has broken there ; cl:
        how much the strands gather in groups ; near > 1: more of them at the x[0] end, where the lens is"""
        r = np.random.default_rng(seed)
        self.n: int = n
        self.m: int = m
        self.span: tuple[float, float] = x
        self.reach: float = reach
        self.g: float = g
        self.gate: Callable[[F64, int], F64] | None = gate
        ls = x[1] - x[0]

        def u_(q: int) -> F64:
            return x[0] + ls * r.random(q) ** near

        c = u_(m // 9 + 1)
        grp = c[r.integers(0, len(c), m)] + r.normal(0, ls / len(c) * 1.1, m)
        self.xs: F64 = np.where(r.random(m) < cl, grp, u_(m)).clip(x[0] + 0.02 * ls, x[1] - 0.02 * ls)
        self.thick: F64 = np.exp(r.normal(0, 0.55, m)).clip(0.35, 3.2)
        self.push: F64 = r.uniform(*push, m)
        self.ph: F64 = r.uniform(0, 6.283, (m, 4))
        self.len: F64 = (0.35 + 0.65 * r.random(m)) * reach
        self.kick: F64 = (
            np.stack([r.normal(0, 0.010, m), r.normal(0, 0.016, m), r.normal(-0.006, 0.012, m)], 1)
            + np.array(out) * (0.4 + 1.2 * r.random(m))[:, None]
        )
        w = self.thick * self.len
        k = np.sort(r.choice(m, n, p=w / w.sum()))
        self.k: Ints = k
        self.a01: F64 = r.random(n) ** 1.12
        self.j: F64 = r.normal(size=(n, 3))
        self.b: F64 = r.random(n)
        self.size: float = size
        self.width: float = width
        self.sway: float = sway

    def at(
        self, surface: Callable[[float], F32], breaker: Breaker, f: int, ks: int = 9, ut: float = 9.0
    ) -> tuple[F64, F64, F64, F64]:
        """-> positions, velocities (m/s at 24 frames), radii, opacities"""
        k = self.k
        a = self.a01 * self.len[k]
        ka = np.linspace(0, self.reach, ks)
        ju = int(np.clip(np.searchsorted(breaker.arc, ut), 0, breaker.nu - 1))
        ix = (self.xs - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1)
        i = np.clip(ix.astype(int), 0, breaker.nx - 2)
        w = (ix - i)[:, None]

        def tip(ps: F32) -> F64:
            return ps[i, ju] * (1 - w) + ps[i + 1, ju] * w

        tips: list[F64] = []
        ways: list[F64] = []
        d = 0.35
        for q in ka:
            a0, a1 = tip(surface(f - q - d)), tip(surface(f - q + d))
            tips.append((a0 + a1) / 2)
            ways.append((a1 - a0) / (2 * d))
        qs, us = np.stack(tips), np.stack(ways)
        t = np.clip(a / self.reach * (ks - 1), 0, ks - 1.001)
        j = t.astype(int)
        v = (t - j)[:, None]
        p0 = qs[j, k] * (1 - v) + qs[j + 1, k] * v
        v0 = us[j, k] * (1 - v) + us[j + 1, k] * v
        vs = v0 * self.push[k][:, None] + self.kick[k]
        q = a / self.len[k]
        b = f - a
        ph = self.ph[k]
        sw = self.sway * np.minimum(a / 3.0, 1.6) * self.thick[k] ** -0.4
        lat = (np.sin(b * 0.9 + ph[:, 0]) * 0.6 + np.sin(b * 2.1 + ph[:, 1]) * 0.4) * sw
        dep = (np.sin(b * 0.8 + ph[:, 2]) * 0.6 + np.sin(b * 1.9 + ph[:, 3]) * 0.4) * sw * 0.7
        # beads: the older, the more the points of a strand gather round fixed births
        fr_ = 3.0 + 2.6 * ((ph[:, 0] * 7.3) % 1.0)
        bead = np.clip((q - 0.30 - 0.25 * ((ph[:, 1] * 5.7) % 1.0)) / 0.30, 0, 1)
        w_ = b * fr_ + 0.35 * np.sin(b * 2.3 + ph[:, 2])
        bc = (np.round(w_) - 0.35 * np.sin(b * 2.3 + ph[:, 2])) / fr_
        a2 = a + (b - bc) * bead * 0.90
        p = p0 + vs * a2[:, None]
        p[:, 2] -= 0.5 * self.g * a2 * a2
        p[:, 0] += lat
        p[:, 1] += dep
        th = self.thick[k] * (1 - 0.62 * q)
        p += self.j * self.width * (0.30 + 0.70 * th[:, None]) * (1.0 - 0.55 * bead[:, None]) * np.array([1, 0.8, 0.6])
        ws = vs.copy()
        ws[:, 2] -= self.g * a2
        r = self.size * th * (0.55 + 0.9 * self.b**3) * (1 + 0.9 * bead * (self.b > 0.55))
        g_ = self.gate(self.xs, f)[k] if self.gate else 1.0
        return p, ws * 24.0, r, np.clip((1 - q) * 2.6, 0, 1) * g_ * np.clip(a * 2.2 + 0.35, 0, 1) * (p[:, 2] > 0.02)

@final
class Curtain:
    """strands as drops on the graphics card: draw() lays them over a Canvas; long thin streaks as lines (s24.py),
    round soft ones as drops (core.py). c: colour of the water, green where the light stands behind it"""

    def __init__(self, strands: Strands, c: Rgb = (0.86, 0.96, 0.88)) -> None:
        self.v: Strands = strands
        self.drops: Drops = Drops(strands.n, 71)
        self.drops.born.zero_()
        self.drops.life.fill_(1e6)
        self.drops.color.assign(np.tile(np.array([*c, 0.0]), (strands.n, 1)).astype("f4"))

    def draw(
        self,
        c: Canvas,
        cam: Cam,
        f: int,
        breaker: Breaker,
        surface: Callable[[float], F32],
        lt: Light,
        sun: tuple[float, float, float],
        shine: Shine,
        thick: float = 1.0,
        glint: float = 0.6,
        pct: int = 100,
        ahead: bool = True,
        opac: float = 0.62,
        clear: float = 0.0,
    ) -> None:
        """clear: metres round the lens in which nothing hangs; a single bead right before it would be a bright box of
        parallel lines"""
        p, v, r_, o = self.v.at(surface, breaker, f)
        o = o * np.clip(np.linalg.norm(p - cam.pos(f), axis=1) / clear * 2.5 - 1.5, 0, 1) if clear else o
        ds = self.drops
        _ = ds.put(0, p.astype("f4"), v.astype("f4"), r_.astype("f4"))
        wp.copy(ds.own, wp.array((o * opac).astype("f4"), dtype=float, device=DEV))
        lt.add(ds, f)
        lt.solve(sun)
        look = replace(shine, thick=thick, glint=glint)
        q = outlook(c, lt, sun, look)
        if not c.ready:
            c.hide(ds, thick=thick)
        _ = wp.launch(
            s24.split, dim=ds.n, inputs=[ds.pos, ds.vel, ds.own, c.views, q, 50.0 * pct / 100, ds.far], device=DEV
        )
        keep = c.coarse
        if ahead:
            # the curtain hangs before everything else: the ragged edge of the lip in the depth picture would cut it
            c.coarse = wp.full(keep.shape, 1e9, dtype=float, device=DEV)
        c.draw(ds, lt, sun, look)
        s24.streaks(c, ds, lt, q, look)
        c.coarse = keep
