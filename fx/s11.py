from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache
import os
import sys
import time
from typing import Final, final

from common.gpu import wp
from common.kinds import F32, F64, Bools, Floats, Ints
from common.opts import opt
from common.say import say
from common.size import PERCENT
from fx import froth, gate, plan11, veil
from fx.core import DEV, Cam, Canvas, Drops, Light, R, Shine, read_zb, read_zc, step, times, vec3, write_exr
from fx.crown import Flown
from fx.froth import Pair, clusters
from fx.wave import Breaker, Skin, Water, dump, stand

import numpy as np

type Spot = tuple[float, float, float]
type Kick = Callable[[np.random.Generator, int], F64]

C: Final[str] = R + "/cache/s11"
STARTS: Final[list[int]] = [q[0] for q in plan11.CUTS.values()]

def breaker(cut: str) -> Breaker:
    if cut == "A":
        return Breaker(
            h=plan11.HA,
            sig=plan11.sig_a,
            hs=plan11.hs_a,
            yc=plan11.yc_a,
            x=(-215.0, 235.0),
            nx=2700,
            nu=760,
            flow=30.0,
            amp=1.0,
            fing=6.5,
            warp=1.5,
            seed=3,
        )
    if cut == "B":
        return Breaker(
            h=plan11.HB,
            sig=plan11.sig_b,
            hs=plan11.hs_b,
            yc=plan11.yc_b,
            x=(-34.0, 300.0),
            nx=2800,
            nu=900,
            flow=22.0,
            amp=1.0,
            fing=6.0,
            warp=1.3,
            seed=8,
        )
    return Breaker(
        h=plan11.HD,
        sig=plan11.sig_d,
        hs=plan11.hs_d,
        yc=plan11.yc_d,
        x=(-205.0, 205.0),
        nx=2800,
        nu=760,
        flow=30.0,
        amp=1.0,
        fing=6.5,
        warp=1.5,
        seed=21,
    )

def water(cut: str) -> Water:
    if cut == "A":
        return Water(
            comps=plan11.COMPS,
            calm=(0, 0, 2.4, 0.10),
            chop=0.20,
            pull=5.0,
            r=(0.3, 115.0),
            nr=1150,
            na=1500,
            fan=(-62, 62),
            seed=5,
        )
    if cut == "B":
        return Water(
            comps=[(0.10, 9, 96, 0.3), (0.07, 5.6, 70, 1.9), (0.045, 3.3, 118, 4.0), (0.03, 2.1, 84, 2.2)],
            calm=(-0.3, 0, 1.6, 0.10),
            chop=0.10,
            pull=9.0,
            r=(0.25, 60.0),
            nr=1100,
            na=1500,
            fan=(5, 175),
            seed=9,
        )
    return Water(
        comps=plan11.COMPS,
        calm=(0.1, -3.0, 6.5, 0.10),
        chop=0.18,
        pull=3.0,
        r=(0.3, 520.0),
        nr=1300,
        na=1500,
        fan=(-62, 62),
        seed=5,
    )

@cache
def vnoise(shape: tuple[int, int], cell: tuple[float, float], seed: int) -> F64:
    """smooth random field (h,w), cell = size of a patch in samples"""
    from scipy.ndimage import zoom

    r = np.random.default_rng(seed)
    h, w = shape
    a = r.normal(0, 1, (max(int(h / cell[0]) + 3, 4), max(int(w / cell[1]) + 3, 4)))
    z = zoom(a, (h / (a.shape[0] - 3) + 0.0, w / (a.shape[1] - 3) + 0.0), order=3)[:h, :w]
    return z / (np.abs(z).max() + 1e-9)

def cleave(breaker: Breaker, ps: F32, at: Skin, f: int) -> list[tuple[F64, Skin]]:
    """the wave stands aside: both halves slide apart along X; returns the walls of the cut as two more grids"""
    gl, gr = float(plan11.gap_l(f)), float(plan11.gap_r(f))
    x = breaker.along[:, None]
    sg = np.where(x >= 0, 1.0, -1.0)
    a = np.abs(x)
    g = np.where(x >= 0, gr, gl)
    open_ = np.minimum(1.0, g / 6.0)

    def along(cell: float, seed: int) -> F64:
        """noise from row to row of the section"""
        return vnoise((1, breaker.nu), (1, cell), seed)[0]

    def at_(seed: int, big: int, fine: int) -> F64:
        return along(big, seed) * 2.4 + along(fine, seed + 1) * 0.9

    zz = np.clip(ps[..., 2] / (breaker.height * np.maximum(plan11.hs_d(breaker.along, f), 0.2)[:, None]), 0, 1.1)
    rag = np.where(x >= 0, at_(25, 44, 9)[None, :] * 1.35, at_(5, 26, 8)[None, :])
    lean = np.where(
        x >= 0, 7.5 * zz**1.3 + 2.2 * np.sin(zz * 7.0 + 0.6), -6.0 * zz**2.0 - 1.8 * np.sin(zz * 5.2 + 2.2)
    ) * np.minimum(1.0, g / 9.0)

    def tear(seed: int) -> F64:
        return (
            (along(3.6, seed) * 2.6 + along(1.7, seed + 1) * 1.3)
            * np.clip((5.6 - breaker.arc) / 0.8, 0, 1)
            * np.clip((breaker.arc - 0.5) / 0.6, 0, 1)
            * (0.6 + 0.4 * np.sin(breaker.arc * 9.0 + seed))
        )

    rag = rag + np.where(x >= 0, tear(61)[None, :], tear(71)[None, :])
    # the left edge hangs over the gap, the right one falls back, each torn in its own way
    ps[..., 0] = ps[..., 0] + sg * (g * np.exp(-a / 70.0) + rag * open_ * np.exp(-a / 5.0) + lean * np.exp(-a / 34.0))
    low = np.clip((16.4 - breaker.arc[None, :]) / 1.6, 0, 1)
    at.lip = np.maximum(at.lip, open_ * np.exp(-a / 2.2) * (0.62 + 0.45 * rag / 2.4) * low)
    at.thick = np.minimum(at.thick, np.where(open_ > 0, 0.03 + a / 26.0 + (1 - open_) * 9, 9e3))
    m = breaker.nx // 2
    h = breaker.height * float(plan11.hs_d(np.array([0.0]), f)[0])
    return [
        side(breaker, ps[m - 1], -1, gl, h, f, ((26, 9), (9, 3.2), (70, 40))),
        side(breaker, ps[m], 1, gr, h, f, ((40, 12), (13, 4.0), (120, 46))),
    ]

def side(
    breaker: Breaker, c: F32, sd: int, g: float, h: float, f: int, cells: tuple[tuple[float, float], ...]
) -> tuple[F64, Skin]:
    """one wall of the cut, spanned between the back and the front of the torn edge c; sd: -1 left, 1 right; cells:
    patches of its three noises"""
    n, k = 560, 150
    s = np.linspace(0, 1, n)
    v = np.linspace(0, 1, k)[None, :]
    rows = np.arange(breaker.nu)

    def edge(j: F64) -> F64:
        return np.stack([np.interp(j, rows, c[:, q]) for q in range(3)], 1)

    back = edge(np.interp(np.minimum(s / 0.42, 1.0) * 4.75 + 0.35, breaker.arc, rows))
    face = edge(np.interp(16.9 - s**0.92 * (16.9 - 5.05), breaker.arc, rows))
    gs: F64 = back[:, None] * (1 - v[..., None]) + face[:, None] * v[..., None]
    fall = int((f - 991) * 9)
    n1 = np.roll(vnoise((n, k), cells[0], 31 + sd), -fall, 0)
    n2 = np.roll(vnoise((n, k), cells[1], 41 + sd), -int(fall * 1.4), 0)
    n3 = vnoise((n, k), cells[2], 51 + sd)
    e = np.minimum(np.minimum(v, 1 - v) * k / 9.0, 1.0)
    bul = (n3 * 3.2 + n1 * 1.5 + n2 * 0.55) * np.sqrt(e) + 1.2 * np.sin(np.pi * v)
    gs[..., 0] += -sd * bul * min(1.0, g / 8.0) * (0.10 + 0.90 * plan11.ss(0.10, 0.42, gs[..., 2] / h))
    rim = np.exp(-np.minimum(v, 1 - v) * k / 7.0)
    z: F64 = gs[..., 2]
    up = np.clip(z / h, 0, 1)
    return gs, Skin(
        x=gs[..., 1] * 1.0,
        s=-z * 1.0 - (f - 991) * 1.1,
        u=0 * z + 12.0,
        up=up,
        ridge=0.5 + 0.6 * n1,
        lip=np.clip(rim * 1.1 + 0.28 * n2 + 0.10, 0, 1) * plan11.ss(2.0, 12.0, z),
        thick=0.05 + 0.30 * (1 - up) ** 1.5 + 0.10 * np.sin(np.pi * v) * np.ones_like(z),
    )

def sheets(cut: str, fr: Iterable[int]) -> None:
    b, w = breaker(cut), water(cut)
    for f in fr:
        t = time.time()
        p, at = b.sheet(f)
        u = b.arc[None, :]
        # the flat water in front lies under the finer sea round the camera
        p[..., 2] -= 0.55 * np.clip((u - 16.5) / 0.9, 0, 1)
        if cut == "D":
            for q, (g, ga) in zip("lr", cleave(b, p, at, f), strict=True):
                dump(f"{C}/{cut}/cut{q}_{f:04d}.npz", g, ga)
        dump(f"{C}/{cut}/wave_{f:04d}.npz", p, at)
        m, _ = plan11.cam(f)
        p, at = w.sheet(f, m[:2, 3])
        x: F32 = p[..., 0]
        y: F32 = p[..., 1]
        yc = np.interp(x, b.along, b.yc(b.along, f))
        hh = b.height * np.interp(x, b.along, b.hs(b.along, f))
        hid = (
            np.clip((y - (yc - (0.98 if cut == "A" else 0.72) * hh)) / (0.10 * hh), 0, 1)
            if cut != "B"
            else np.clip((y - (yc - 0.42 * hh)) / (0.06 * hh), 0, 1)
        )
        if cut == "D":
            hid = hid * np.clip((np.abs(x) - plan11.gap(f, x) - 1.0) / 3.0, 0, 1)
        p[..., 2] -= 1.2 * hid
        p = stand(p, 0.0, 0.0) if cut == "D" else p
        dump(f"{C}/{cut}/near_{f:04d}.npz", p, at)
        say("SHEET", f, round(time.time() - t, 2))

# ---------------------------------------------------------------- drops
@wp.kernel
def _born(
    p0: wp.array2d[wp.vec3f],
    p1: wp.array2d[wp.vec3f],
    row: wp.array[float],
    col: wp.array[float],
    bs: wp.array[float],
    ks: wp.array[wp.vec3f],
    f: float,
    share: float,
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
):
    """drops born between frame f and f+1 leave the surface where it is at that moment, with a share of its speed plus
    their own kick"""
    n = wp.tid()
    b = bs[n] - f
    if b < 0.0 or b >= 1.0:
        return
    x = wp.clamp(row[n], 0.0, float(p0.shape[0]) - 1.01)
    y = wp.clamp(col[n], 0.0, float(p0.shape[1]) - 1.01)
    i = int(x)
    j = int(y)
    u = x - float(i)
    v = y - float(j)
    a = (p0[i, j] * (1.0 - u) + p0[i + 1, j] * u) * (1.0 - v) + (p0[i, j + 1] * (1.0 - u) + p0[i + 1, j + 1] * u) * v
    c = (p1[i, j] * (1.0 - u) + p1[i + 1, j] * u) * (1.0 - v) + (p1[i, j + 1] * (1.0 - u) + p1[i + 1, j + 1] * u) * v
    w = (c - a) * 24.0
    ps[n] = a + w * (b / 24.0)
    vs[n] = w * share + ks[n]

@final
class Emit:
    """drops torn from a surface: xs: range, u: band (middle, spread), size (middle, spread, largest), kick. few: share,
    smallest and largest radius, opacity of the large drops among the mist. rows: they leave along both edges of the cut
    instead (left and right in turn; late: frames by which the right ones follow, right: their opacity)"""

    def __init__(
        self,
        breaker: Breaker,
        drops: Drops,
        at: int,
        n: int,
        f0: int,
        f1: int,
        u: tuple[float, float],
        xs: tuple[float, float],
        size: tuple[float, float, float],
        kick: Kick,
        life: tuple[int, int],
        rng: np.random.Generator,
        opac: float = 1.0,
        scale: float = 60.0,
        sharp: float = 2.0,
        share: float = 1.0,
        burst: Kick | None = None,
        gate: Callable[[F64, F64], F64] | None = None,
        air: float = 1.0,
        rows: tuple[int, int] | None = None,
        late: float = 0.0,
        right: float = 1.0,
        few: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.at: int = at
        self.n: int = n
        self.share: float = share
        odd = np.arange(n) % 2
        x = np.zeros(n) if rows else clusters(rng, n, xs[0], xs[1], scale, sharp)
        tb = np.sort(rng.uniform(f0, f1, n)) if burst is None else np.sort(burst(rng, n))
        uu = rng.uniform(3.2, 16.6, n) if rows else rng.normal(u[0], u[1], n)
        tb = tb + late * odd if late else tb
        ii = (
            np.where(odd == 0, rng.uniform(rows[0], breaker.nx // 2 - 1, n), rng.uniform(breaker.nx // 2, rows[1], n))
            if rows
            else (x - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1)
        )
        self.row: wp.array[float] = wp.array(ii.astype("f4"), dtype=float, device=DEV)
        self.col: wp.array[float] = wp.array(
            np.interp(uu, breaker.arc, np.arange(breaker.nu)).astype("f4"), dtype=float, device=DEV
        )
        self.kick: wp.array[wp.vec3f] = wp.array(kick(rng, n).astype("f4"), dtype=vec3, device=DEV)
        ss = np.exp(rng.normal(np.log(size[0]), size[1], n)).clip(size[0] * 0.15, size[2])
        al = np.full(n, opac)
        if few:
            big = rng.random(n) < few[0]
            ss = np.where(big, few[1] + (few[2] - few[1]) * rng.random(n) ** 2.2, ss)
            al = al * np.where(big, few[3] / max(opac, 1e-9), 1.0)
        if gate:
            al = al * gate(x, tb)
        if rows:
            al = al * np.where(odd == 0, 1.0, right)
        self.end: int = drops.put(
            at=at,
            ps=np.full((n, 3), -1e6, "f4"),
            vs=np.zeros((n, 3)),
            ss=ss,
            bs=tb,
            ls=rng.uniform(life[0], life[1], n),
            ks=float(air),
            cs=np.tile(np.array((1, 1, 1, 0), "f4"), (n, 1)),
            o=al,
        )
        self.t: tuple[float, float] = (float(tb.min()), float(tb.max()))

    def go(self, drops: Drops, p0: wp.array2d[wp.vec3f], p1: wp.array2d[wp.vec3f], f: int) -> None:
        if f + 1 < self.t[0] or f > self.t[1]:
            return
        a, b = self.at, self.end
        _ = wp.launch(
            kernel=_born,
            dim=self.n,
            inputs=[
                p0,
                p1,
                self.row,
                self.col,
                drops.born[a:b],
                self.kick,
                float(f),
                self.share,
                drops.pos[a:b],
                drops.vel[a:b],
            ],
            device=DEV,
        )

@final
@dataclass(slots=True, frozen=True)
class Air:
    """the wind that carries the drops, see core.step"""

    wind: Spot
    turb: float
    tscale: float
    tspeed: float
    drag: float
    lift: Spot = (0, 1, 0)

    def move(self, drops: Drops, f: int) -> None:
        step(
            drops=drops,
            f=f,
            wind=self.wind,
            turb=self.turb,
            tscale=self.tscale,
            tspeed=self.tspeed,
            drag=self.drag,
            lift=self.lift,
        )

@final
@dataclass(slots=True, frozen=True)
class Rags:
    """heaps of one kind: side of the cut (-1, 1), place on the section, birth, life (s), random numbers, their balls
    (none: mist). far: how far from the edge they lie (foot), dr: speed (torn), way: how far they go (rim, hem)"""

    sd: F64
    u: F64
    tb: F64
    life: F64
    r: F64
    g: F64
    sb: Pair | None
    far: F64
    dr: F64
    way: F64

@final
@dataclass(slots=True, frozen=True)
class Whips:
    """threads of water: side, place on the section, first moment, how long they leave (frames), speed; of the drops in
    them: when, how far beside the thread; thickness"""

    sd: F64
    u: F64
    tb: F64
    dur: F64
    v: F64
    q: F64
    j: F64
    th: F64

@final
class Rent:
    """D: the stroke tears the wave in two (froth.py). torn: what is ripped out along both edges, in jets, thrown
    forward and up, falling; foot: the churn along the line where the walls of the cut stand in the sea; spume: the
    fine water over both; front: the blow that sweeps low over the sea.
    The sun stands behind the wave: only what flies before the gap is in the light, right and left of it the cliffs
    keep it in their shade"""

    def __init__(self, breaker: Breaker) -> None:
        r = np.random.default_rng(77)
        self.breaker: Breaker = breaker
        self.froth: froth.Froth = froth.Froth((-70.0, 1.5, -2.0), (70.0, 66.0, 70.0), 0.45, 0.034)
        self.edges: dict[int, F32] = {}
        self.k: dict[str, Rags] = {}
        self.now: float = 0.0  # the moment that at() was called for last
        none = np.zeros(0)

        def start_of(sd: F64) -> F64:
            return np.where(sd < 0, 992.0, 994.3)

        def k(
            name: str, m: int, life: float, sd: F64, u: F64, tb: F64, far: F64 = none, dr: F64 = none, way: F64 = none
        ) -> None:
            n = len(sd)
            self.k[name] = Rags(
                sd=sd,
                u=u,
                tb=tb,
                life=life * r.uniform(0.7, 1.2, n),
                r=r.random((n, 8)),
                g=r.normal(size=(n, 3)),
                sb=froth.sub(r, n, m) if m else None,
                far=far,
                dr=dr,
                way=way,
            )

        nj = 300
        sj = np.where(r.random(nj) < 0.56, -1.0, 1.0)
        uj = 4.9 + 11.4 * r.random(nj) ** 0.92
        bj = start_of(sj) + np.where(r.random(nj) < 0.74, r.gamma(1.4, 1.7, nj), r.uniform(0, 19, nj))
        dj = (
            np.stack(
                [
                    sj * (-1.0 + 7.5 * r.random(nj) ** 1.6),
                    -(2.5 + 17.0 * r.random(nj) ** 1.7),
                    1.5 + 11.0 * r.random(nj) ** 1.5,
                ],
                1,
            )
            * (0.65 + 0.7 * r.random((nj, 1)))
            * np.where(sj > 0, 0.82, 1.0)[:, None]
        )
        n = nj * 44
        j = np.repeat(np.arange(nj), 44)
        k(
            name="torn",
            m=7,
            life=0.92,
            sd=sj[j],
            u=uj[j] + r.normal(0, 0.20, n),
            tb=bj[j] + np.abs(r.normal(0, 1.5, n)),
            dr=dj[j] * (0.18 + 0.82 * r.random((n, 1))) + r.normal(size=(n, 3)) * 0.75,
        )
        n = 9000
        sd = np.where(r.random(n) < 0.53, -1.0, 1.0)
        far = 17.0 * r.random(n) ** 1.9
        uf = 14.7 + 2.15 * r.random(n) ** 0.75
        k(
            name="foot",
            m=8,
            life=1.05,
            sd=sd,
            far=far,
            u=uf,
            tb=start_of(sd)
            + 0.5
            + (uf - 14.7) * 3.6
            + np.where(r.random(n) < 0.45, r.gamma(1.3, 2.4, n), r.uniform(0, 20, n)),
        )
        n = 3600
        sd = np.where(r.random(n) < 0.55, -1.0, 1.0)
        k("spume", 0, 1.25, sd=sd, u=5.0 + 11.4 * r.random(n), tb=start_of(sd) + r.gamma(1.2, 3.6, n))
        n = 1500
        k("front", 0, 1.2, sd=np.zeros(n), u=np.full(n, 10.0), tb=992.4 + r.gamma(1.3, 1.4, n))
        n, m = 3000, 230
        sw = np.where(r.random(n) < 0.56, -1.0, 1.0)
        near = r.integers(0, nj, n)
        own = r.random(n) < 0.72
        sw = np.where(own, sj[near], sw)
        w = Whips(
            sd=sw,
            u=np.where(own, uj[near] + r.normal(0, 0.35, n), 4.9 + 11.4 * r.random(n)),
            tb=np.where(own, bj[near] + r.normal(0.5, 1.4, n), start_of(sw) + r.gamma(1.6, 3.4, n)),
            dur=1.2 + 3.6 * r.random(n),
            v=np.where(
                own[:, None],
                dj[near],
                np.stack(
                    [sw * (-1.0 + 7.5 * r.random(n)), -(2.0 + 13.0 * r.random(n) ** 1.6), 2.0 + 9.0 * r.random(n)], 1
                ),
            )
            * (0.75 + 0.9 * r.random((n, 1)))
            * 1.5
            + r.normal(0, 0.9, (n, 3)),
            q=r.random((n, m)),
            j=r.normal(size=(n, m, 3)) * 0.045,
            th=np.exp(r.normal(0, 0.5, n)).clip(0.4, 2.4),
        )
        self.w: Whips = w
        self.drops: Drops = Drops(n * m, 43)
        self.drops.born.zero_()
        self.drops.life.fill_(1e6)
        self.drops.color.assign(np.tile(np.array([1.0, 1.0, 1.0, 0.0]), (n * m, 1)).astype("f4"))
        self.wr: F64 = (0.0105 * w.th[:, None] * (0.5 + 0.9 * r.random((n, m)) ** 3)).ravel()
        # rim: the back edges of the cut, which stand against the light: rags of water break out of them into the gap
        self.ground: froth.Froth = froth.Froth((-52.0, 54.0, -2.0), (52.0, 236.0, 72.0), 0.85, 0.075)
        n = 4200
        j = r.integers(0, 70, n)
        sj2 = np.where(r.random(70) < 0.5, -1.0, 1.0)
        uj2 = 0.9 + 4.3 * r.random(70) ** 0.8
        bj2 = start_of(sj2) + r.uniform(-1.0, 18.0, 70)
        k(
            name="rim",
            m=8,
            life=1.0,
            sd=sj2[j],
            u=np.clip(uj2[j] + r.normal(0, 0.16, n), 0.5, 5.3),
            tb=bj2[j] + np.abs(r.normal(0, 2.6, n)),
            way=r.random(n),
        )
        n = 5200
        sd = np.where(r.random(n) < 0.5, -1.0, 1.0)
        gu = np.linspace(0.6, 5.2, 900)

        def du(p: float) -> F64:
            a = np.sin(gu * 3.1 + p) + 0.8 * np.sin(gu * 7.3 + 2.0 * p) + 0.5 * np.sin(gu * 15.7 - p)
            return 0.10 + np.clip(a, 0, None) ** 1.6

        def inv(p: float, q: F64) -> F64:
            return np.interp(q, np.cumsum(du(p)) / du(p).sum(), gu)

        q_ = r.random(n)
        # thick in some places, bare in others
        k(
            name="hem",
            m=7,
            life=1.1,
            sd=sd,
            u=np.where(sd < 0, inv(0.4, q_), inv(2.9, q_)),
            tb=start_of(sd) + r.uniform(-1.0, 21.0, n),
            way=r.random(n),
        )

    def whips(self, g: int, opac: float = 0.20) -> Drops:
        """threads of water: what one place of the edge has thrown away within a sixth of a second, and what now lies
        behind each other on its way through the air"""
        w = self.w
        n, m = w.q.shape
        tl: F64 = w.tb[:, None] + w.q * w.dur[:, None]
        t = (g - tl) / 24.0
        ts = 0.75
        on = (t > 0) & (t < ts)
        t = np.clip(t, 0, ts)
        x = self.edge(tl.ravel(), np.repeat(w.sd, m), np.repeat(w.u, m)).reshape(n, m, 3)
        now = self.edge(np.full(n, float(g)), w.sd, w.u)
        x = (
            x * 0.25
            + now[:, None] * 0.75
            + w.v[:, None] * froth.drag(t, 0.8)[..., None]
            + w.j * (0.3 + 3.4 * t / ts)[..., None]
        )
        x[..., 2] -= 4.9 * t * t
        v: F64 = w.v[:, None] * np.exp(-0.8 * t)[..., None]
        v = v.copy()
        v[..., 2] -= 9.8 * t
        # none right before the lens: there a thread would be a ribbed worm
        _ = self.drops.put(
            at=0,
            ps=x.reshape(-1, 3).astype("f4"),
            vs=v.reshape(-1, 3).astype("f4"),
            ss=self.wr,
            o=(
                np.where(on, opac, 0.0)
                * np.clip(t * 14, 0, 1)
                * np.clip((1 - t / ts) * 2.0, 0, 1)
                * np.clip((x[..., 1] - 21.0) / 8.0, 0, 1)
            ).ravel(),
        )
        return self.drops

    def know(self, f: int, ps: F32) -> None:
        m = self.breaker.nx // 2
        self.edges[f] = ps[m - 1 : m + 1].copy()

    def edge(self, t: F64, sd: F64, u: F64) -> F64:
        """the torn edge at the moments t (n,), side sd, row u"""
        f0, f1 = min(self.edges), max(self.edges)
        q = np.clip(t, f0, f1)
        a = np.minimum(np.floor(q).astype(int), f1 - 1)
        h = (q - a)[:, None]
        known = np.stack([self.edges[k] for k in range(f0, f1 + 1)])
        lr = (sd > 0).astype(int)
        j = np.interp(u, self.breaker.arc, np.arange(self.breaker.nu)).clip(0, self.breaker.nu - 1.001)
        i = j.astype(int)
        v = (j - i)[:, None]

        def g(k: Ints) -> Floats:
            return known[k, lr, i] * (1 - v) + known[k, lr, i + 1] * v

        return g(a - f0) * (1 - h) + g(a - f0 + 1) * h

    def way(self, nm: str, q: Rags, g: float, t: F64, v: F64) -> Flown:
        """where the heaps of one kind are at the moment g. t: age (s), v: the same as a share of the life"""
        r, n, sd = q.r, q.g, q.sd
        born = np.clip(t / 0.05, 0, 1)
        this = np.full(len(sd), float(g))

        def at_(sh: F64) -> F64:
            """between the edge of this moment and that of the birth"""
            return self.edge(this, sd, q.u) * sh[:, None] + self.edge(q.tb, sd, q.u) * (1 - sh[:, None])

        if nm == "torn":
            x0 = at_(0.80 + 0.24 * r[:, 0])
            e = froth.drag(t, 1.5)[:, None]
            xs = x0 + q.dr * e * 1.5 + np.array([0, 0, -4.9]) * (t * t)[:, None]
            rad = (0.36 + 1.35 * r[:, 4] ** 2.1) * (1 + 1.5 * v)
            return Flown(xs, rad, (1.10 - 1.25 * v).clip(0, 2) * born, t * 4.0 * n[:, 2])
        if nm == "foot":
            x0 = self.edge(this, sd, q.u) + np.stack([sd * q.far, 0 * t, 0 * t], 1)
            # along the line where the wall of the cut stands in the sea
            x0[:, 2] = x0[:, 2] * 0.12 * np.clip(1 - q.far / 20.0, 0, 1) - 0.35
            xs = x0 + np.stack(
                [
                    sd * (-3.0 + 9.0 * r[:, 0]) * t + 0.7 * n[:, 0],
                    1.5 - (2.0 + 9.0 * r[:, 1]) * t + 0.8 * n[:, 1],
                    (1.6 + 8.5 * r[:, 3] ** 2.2) * t - 4.9 * t * t,
                ],
                1,
            )
            rad = (0.34 + 1.30 * r[:, 4] ** 2.4) * (0.8 + 0.8 * v)
            xs[:, 2] = np.maximum(xs[:, 2], -0.4) + rad * 0.34
            den = 1.14 * (1 - v**2.4) * born * np.where(sd < 0, 1.0, 0.92) * (1 - 0.8 * np.clip(q.far / 17.0, 0, 1))
            return Flown(xs, rad, den, t * (3 + 3 * r[:, 5]))
        if nm == "spume":
            x0 = at_(0.70 + 0.3 * r[:, 0])
            e = froth.drag(t, 1.7)[:, None]
            xs = (
                x0
                + np.stack([sd * (-1.0 + 9.0 * r[:, 1]), -(2.0 + 15.0 * r[:, 2] ** 1.4), 1.0 + 9.0 * r[:, 3]], 1) * e
                + n * 0.5
            )
            xs[:, 2] = np.maximum(xs[:, 2], 0.4) - 2.0 * t * t
            rad = (0.9 + 2.5 * r[:, 4]) * (1 + 1.9 * v)
            den = (0.34 + 1.5 * r[:, 6] ** 2) * (1 - v) ** 1.3 * born * np.where(sd < 0, 1.0, 0.7)
            return Flown(xs, rad, den, 0 * t)
        if nm == "front":
            an = (r[:, 0] - 0.5) * 2.9
            w = (34.0 + 34.0 * r[:, 1]) * froth.drag(t, 1.7)
            xs = np.stack([np.sin(an) * w, 30.0 - np.cos(an) * w * 0.62, 0.5 + 3.2 * r[:, 2] ** 2 * (1 + 2.0 * t)], 1)
            rad = (1.5 + 2.8 * r[:, 4]) * (1 + 1.6 * v)
            return Flown(xs, rad, (0.07 + 0.42 * r[:, 6] ** 2) * (1 - v) ** 1.4 * np.clip(t / 0.12, 0, 1), 0 * t)
        # rim and hem, far away (60 to 230 m): everything larger; it flies towards the light, tears and sinks
        far = nm == "hem"
        x0 = self.edge(this, sd, q.u)
        big = (x0[:, 1] / 75.0) ** 0.55
        e = froth.drag(t, 1.2)
        xs = x0 + np.stack(
            [
                -sd
                * (
                    ((1.2 + 3.6 * q.way) if far else (5.0 + 27.0 * q.way**1.5)) * e * big
                    + (0.2 if far else 0.8) * n[:, 0]
                ),
                1.2 * n[:, 1],
                ((2.0 + 4.0 * r[:, 3]) if far else (3.0 + 11.0 * r[:, 3])) * t - 4.9 * t * t,
            ],
            1,
        )
        rad = (
            ((0.55 + 1.0 * r[:, 4] ** 2) if far else (0.75 + 1.9 * r[:, 4] ** 1.8) * (1 - 0.35 * q.way))
            * (1 + 0.8 * v)
            * big
        )
        return Flown(xs, rad, (1.12 - 1.05 * v) * born, t * 3.0 * n[:, 2])

    def at(self, g: float) -> None:
        self.now = g
        near: list[Pair] = []
        back: list[Pair] = []
        for nm, q in self.k.items():
            t = (g - q.tb) / 24.0
            v = t / q.life
            ok = (t > 0) & (v < 1)
            t = np.clip(t, 0, None)
            xs, rad, den, roll = self.way(nm, q, g, t, np.clip(v, 0, 1))
            if nm in ("rim", "hem") and q.sb:
                den = np.where(ok & (g >= 992), den, 0.0)
                ws = xs - np.stack([q.sd * 30.0, q.u * 9.0, 0 * t], 1)
                back.append(froth.heaps(xs, ws, rad, den, q.sb, roll, halo=0.16))
                continue
            den = np.where(ok & (xs[:, 1] > 2.0), den, 0.0)
            ws = xs - np.stack([q.sd * 20.0 + 9 * q.r[:, 7], q.u * 3.0, 0 * t], 1)
            near.append(froth.heaps(xs, ws, rad, den, q.sb, roll) if q.sb else froth.mist(xs, ws, rad, den))
        self.froth.fill(np.concatenate([c for c, _ in near]), np.concatenate([d for _, d in near]))
        self.froth.shade(plan11.SUN_D, self.lit)
        self.ground.fill(np.concatenate([c for c, _ in back]), np.concatenate([d for _, d in back]))
        self.ground.shade(plan11.SUN_D)

    def lit(self, x: F64, y: F64, z: F64) -> F64:
        """the light that comes through the gap, at the moment that at() was called for"""
        e = self.edges[min(max(self.edges), round(self.now))]
        ju = [int(np.searchsorted(self.breaker.arc, u)) for u in np.linspace(12.6, 16.4, 24)]

        def across(side: int, h: F64) -> F64:
            """X of an edge at the height h"""
            height: F32 = e[side, ju, 2][::-1]
            place: F32 = e[side, ju, 0][::-1]
            o = np.argsort(height)
            return np.interp(h, height[o], place[o])

        hc = float(e[0, np.searchsorted(self.breaker.arc, 5.0), 2])
        zc = z + np.maximum(50.0 - y, 0) * (plan11.SUN_D[2] / plan11.SUN_D[1])
        w = np.minimum(x - across(0, zc), across(1, zc) - x)
        return (
            0.045
            + 0.13 * np.exp(-np.maximum(-w, 0) / 6.0)
            + 0.83 * np.maximum(plan11.ss(-1.5, 2.5, w), plan11.ss(hc - 3.0, hc + 5.0, zc))
        )

    def draw(self, cam: Cam, g: int, zs: F32, z8: wp.array3d[float], moments: int = 2) -> tuple[F32, F32]:
        """moments: the shutter is open for half a frame, and the water is fast"""
        out = np.zeros((cam.height, cam.width, 4), "f4")
        depth = zs
        for k in range(moments):
            self.at(g + ((k + 0.5) / moments - 0.5) * cam.sh)
            a, depth = self.froth.see(
                cam=cam,
                f=g,
                zs=zs,
                sun_col=(0.30, 0.255, 0.185),
                sky=(0.19, 0.26, 0.36),
                low=(0.010, 0.032, 0.045),
                w=g / 24.0 * 1.8,
                seed=g * 7 + 3 + k * 101,
                step=0.6,
                wind=(0.0, -2.0, 5.0),
                kh=0.62,
                ks=0.55,
                teeth=0.86,
                edge=0.14,
            )
            b, _ = self.ground.see(
                cam=cam,
                f=g,
                zs=zs,
                sun_col=(0.30, 0.255, 0.185),
                sky=(0.20, 0.25, 0.33),
                low=(0.012, 0.030, 0.040),
                w=g / 24.0 * 1.8,
                seed=g * 7 + 5 + k * 101,
                step=0.7,
                wind=(0.0, -2.0, 5.0),
                kh=0.62,
                ks=0.5,
                teeth=0.80,
                edge=0.16,
            )
            out += (b * (1 - a[..., 3:]) + a) / moments
        return out * froth.before(z8, 12.3), depth

@wp.kernel
def _off(ps: wp.array[wp.vec3f], op: wp.array[float], eye: wp.vec3f, near: float):
    """what comes nearer to the lens than that is gone: there one drop is as large as a plate"""
    i = wp.tid()
    if wp.length(ps[i] - eye) < near:
        op[i] = 0.0

def nrm(rng: np.random.Generator, n: int, *sd: float) -> F64:
    return np.stack([rng.normal(0, q, n) for q in sd], 1)

def churn(r: np.random.Generator, n: int) -> F64:
    """thrown up where the foot of the wave rolls"""
    return nrm(r, n, 2.6, 3.0, 1.6) + np.stack([0 * r.random(n), 0 * r.random(n) + 2.0, 2.5 + r.gamma(2.0, 2.2, n)], 1)

def blown(*sd: float, way: Spot = (0, -1.8, 0.5)) -> Kick:
    """taken from the lip by the wind"""

    def kick(r: np.random.Generator, n: int) -> F64:
        return nrm(r, n, *sd) + np.array(way) * r.gamma(1.6, 0.8, (n, 1))

    return kick

def splashed(r: np.random.Generator, n: int) -> F64:
    """where the lip of a tube falls into the water"""
    return nrm(r, n, 2.6, 2.6, 1.4) + np.stack(
        [-3.0 - 7.0 * r.random(n), 2.0 * r.random(n) - 1.0, r.gamma(2.2, 2.1, n)], 1
    )

@final
@dataclass(slots=True, frozen=True)
class Rain:
    """drops close to the lens, and the random numbers that tell where"""

    drops: Drops
    r: F64

@final
@dataclass(slots=True, frozen=True)
class Take:
    """everything that flies in a cut. clear: nothing nearer to the lens than that (m); flow, box, gap: way of the drops
    close to the lens, the box they fill, distance they keep; travel: they ride with the camera; focus: for them"""

    drops: Drops
    emits: list[Emit]
    air: Air
    sun: Spot
    light: Light
    shine: Shine
    near: Rain
    flow: Spot
    box: Spot
    gap: float
    travel: bool
    focus: float
    clear: float
    mist: Spit | SurgeMist | None = None
    foam: froth.Breaking | None = None
    hang: veil.Curtain | None = None
    rent: Rent | None = None

def take_a(rng: np.random.Generator, bs: Breaker, a: int, b: int, ns: float) -> Take:
    nm = int(16e6 * ns)
    nv = int(9e6 * ns)
    nb = int(9e6 * ns)
    ds = Drops(nm + nv + nb, 1)
    xs = (-190.0, 190.0)
    # churning foot: nearly all of it mist, one drop in a thousand can be seen by itself, thrown up
    foot = Emit(
        breaker=bs,
        drops=ds,
        at=0,
        n=nm,
        f0=a - 60,
        f1=b,
        u=(5.5, 0.45),
        xs=xs,
        size=(0.0082, 0.48, 0.034),
        kick=churn,
        life=(30, 90),
        rng=rng,
        opac=0.07 / ns,
        scale=46.0,
        sharp=1.2,
        share=0.9,
        air=7.0,
        gate=lambda x, t: 0.35 + 0.65 * plan11.ss(0.45, 0.75, plan11.sig_a(x, t)),
    )
    # spindrift: fine water blown back over the crest in long veils
    spindrift = Emit(
        breaker=bs,
        drops=ds,
        at=nm,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.22),
        xs=xs,
        size=(0.0088, 0.44, 0.032),
        kick=blown(0.6, 0.8, 0.5),
        life=(24, 60),
        rng=rng,
        opac=0.13 / ns,
        scale=7.0,
        sharp=2.4,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.62, 0.86, plan11.sig_a(x, t)),
    )
    # veil that falls from the lip
    lip = Emit(
        breaker=bs,
        drops=ds,
        at=nm + nv,
        n=nb,
        f0=a - 60,
        f1=b,
        u=(16.35, 0.40),
        xs=xs,
        size=(0.0068, 0.40, 0.022),
        kick=lambda r, n: (
            nrm(r, n, 1.5, 1.6, 0.9)
            + np.stack([0 * r.random(n), -1.5 * r.random(n), 1.0 + 2.3 * r.gamma(1.7, 1.0, n)], 1)
        ),
        life=(12, 34),
        rng=rng,
        opac=0.13 / ns,
        scale=9.0,
        sharp=2.6,
        share=0.8,
        air=3.0,
        few=(0.0026, 0.022, 0.062, 0.80),
    )
    return Take(
        drops=ds,
        emits=[foot, spindrift, lip],
        air=Air(wind=(3.0, 7.0, 1.0), turb=2.6, tscale=12.0, tspeed=0.020, drag=0.85, lift=(30.0, 60.0, 15.0)),
        sun=plan11.SUN_A,
        light=Light((-150, -45, -3), (170, 215, 98), 1.0),
        shine=Shine(
            sun_col=(0.66, 0.56, 0.42), sky_col=(0.20, 0.27, 0.38), back_col=(0.05, 0.08, 0.13), g=0.62, mixg=0.75
        ),
        near=lens_drops(rng, 14000, a),
        flow=(3.6, 1.2, 5.6),  # with the wind, and up the wall as the wave rolls
        box=(20.0, 20.0, 12.0),
        gap=3.2,
        travel=True,
        focus=22.0,
        clear=11.0,
        foam=froth.Breaking(
            a=a,
            b=b,
            w=froth.Wall(sig=plan11.sig_a, hs=plan11.hs_a, yc=plan11.yc_a, height=plan11.HA, sun=plan11.SUN_A),
            xs=(-136.0, 112.0),
            lo=(-140.0, 8.0, -2.0),
            hi=(118.0, 176.0, 78.0),
            cell=0.5,
            her=-15.0,
            many=1.35,
            blur=0.0,
            bite=(0.86, 0.14),
            jet=(0.42, 1.0, 2.6),
            step=0.5,
            sun_col=(0.43, 0.365, 0.275),
            sky=(0.235, 0.305, 0.385),
            low=(0.012, 0.038, 0.046),
        ),
    )

def take_b(rng: np.random.Generator, bs: Breaker, a: int, b: int, n: float) -> Take:
    nv = int(12e6 * n)
    ns = int(9e6 * n)
    ds = Drops(nv + ns, 1)
    xs = (-30.0, 190.0)
    lip = Emit(
        breaker=bs,
        drops=ds,
        at=0,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.16),
        xs=xs,
        size=(0.0080, 0.48, 0.038),
        kick=blown(0.7, 0.8, 0.6, way=(-1.0, -0.9, -0.5)),
        life=(24, 70),
        rng=rng,
        opac=0.85 / n,
        scale=3.2,
        sharp=1.5,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.74, 0.92, plan11.sig_b(x, t)),
    )
    landing = Emit(
        breaker=bs,
        drops=ds,
        at=nv,
        n=ns,
        f0=a - 60,
        f1=b,
        u=(9.05, 0.22),
        xs=xs,
        size=(0.0084, 0.48, 0.038),
        kick=splashed,
        life=(14, 44),
        rng=rng,
        opac=0.80 / n,
        scale=6.0,
        sharp=1.2,
        share=0.35,
        air=1.8,
        gate=lambda x, t: plan11.ss(0.93, 0.985, plan11.sig_b(x, t)),
    )
    return Take(
        drops=ds,
        emits=[lip, landing],
        air=Air(wind=(-9.0, 0.0, 0.4), turb=2.2, tscale=7.0, tspeed=0.03, drag=0.9),
        sun=plan11.SUN_B,
        light=Light((-30, -32, -2), (200, 34, 46), 0.6),
        shine=Shine(
            sun_col=(0.30, 0.245, 0.17), sky_col=(0.13, 0.19, 0.27), back_col=(0.04, 0.07, 0.11), g=0.58, mixg=0.75
        ),
        near=lens_drops(rng, 7000, a),
        flow=(-1.2, 2.2, 4.8),
        box=(16.0, 16.0, 10.0),
        gap=3.0,
        travel=True,
        focus=22.0,
        clear=4.5,
        mist=Spit(rng, a, b),
        # only where the lip really falls: on a rising crest they would shoot upwards
        hang=veil.Curtain(
            veil.Strands(
                n=int(3.6e6 * n),
                m=4200,
                x=(-13.0, 120.0),
                seed=31,
                reach=9.0,
                size=0.0046,
                width=0.0060,
                g=0.045,
                sway=0.055,
                push=(1.0, 1.32),
                gate=lambda x, g: plan11.ss(0.70, 0.88, plan11.sig_b(x, g)),
                near=1.9,
            )
        ),
    )

def take_d(rng: np.random.Generator, bs: Breaker, a: int, b: int, ns: float) -> Take:
    nj = int(16e6 * ns)
    nv = int(6e6 * ns)
    ne = int(10e6 * ns)
    ds = Drops(nj + nv + ne, 1)

    def jets(r: np.random.Generator, n: int) -> F64:
        return np.where(r.random(n) < 0.80, 992.0 + r.gamma(1.4, 1.0, n), 992.0 + r.random(n) * 21.0).clip(992.0, b)

    def kick(r: np.random.Generator, n: int) -> F64:
        sd = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
        s = r.gamma(2.2, 1.0, n)
        return np.stack(
            [
                -sd * (1.5 + 3.2 * r.gamma(1.5, 1.0, n)) + r.normal(0, 1.6, n),
                -(1.0 + 3.6 * s) + r.normal(0, 2, n),
                4.0 + 7.5 * r.gamma(1.9, 1.0, n),
            ],
            1,
        )

    edges = Emit(
        breaker=bs,
        drops=ds,
        at=0,
        n=nj,
        f0=a,
        f1=b,
        u=(9.0, 3.2),
        xs=(-1.0, 1.0),
        size=(0.0092, 0.50, 0.050),
        kick=kick,
        life=(9, 30),
        rng=rng,
        opac=0.045 / ns,
        scale=1e3,
        sharp=0.0,
        share=0.5,
        burst=jets,
        air=1.3,
        rows=(bs.nx // 2 - 7, bs.nx // 2 + 6),
        late=2.6,
        right=0.50,
    )
    lip = Emit(
        breaker=bs,
        drops=ds,
        at=nj,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.22),
        xs=(-190.0, 190.0),
        size=(0.0105, 0.50, 0.045),
        kick=blown(1.0, 1.3, 0.8),
        life=(40, 120),
        rng=rng,
        opac=0.17 / ns,
        scale=5.5,
        sharp=2.3,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.60, 0.80, plan11.sig_d(x, t)),
    )
    crest = Emit(
        breaker=bs,
        drops=ds,
        at=nj + nv,
        n=ne,
        f0=a - 60,
        f1=b,
        u=(5.5, 0.45),
        xs=(-190.0, 190.0),
        size=(0.0085, 0.50, 0.040),
        kick=churn,
        life=(30, 90),
        rng=rng,
        opac=0.26 / ns,
        scale=46.0,
        sharp=3.2,
        share=0.9,
        air=7.0,
    )
    return Take(
        drops=ds,
        emits=[edges, lip, crest],
        air=Air(wind=(0.0, 2.0, 1.0), turb=3.4, tscale=11.0, tspeed=0.025, drag=0.85, lift=(34.0, 60.0, 13.0)),
        sun=plan11.SUN_D,
        light=Light((-150, -45, -3), (150, 165, 98), 1.0),
        shine=Shine(
            sun_col=(0.46, 0.385, 0.28), sky_col=(0.17, 0.23, 0.33), back_col=(0.05, 0.08, 0.13), g=0.60, mixg=0.78
        ),
        near=lens_drops(rng, 5000, a),
        flow=(1.0, -22.0, 2.0),
        box=(9.0, 9.0, 4.5),
        gap=2.6,
        travel=False,
        focus=11.0,
        clear=5.0,
        mist=SurgeMist(rng),
        rent=Rent(bs),
    )

def run(cut: str, fr: set[int], pct: int, n: float, prev: str, out: str) -> None:
    w, h = round(1920 * pct / 100), round(804 * pct / 100)
    cam = Cam.read(f"{R}/shots/S11/cam.json", w, h)
    a, b = plan11.CUTS[cut]
    bs = breaker(cut)
    q = {"A": take_a, "B": take_b, "D": take_d}[cut](np.random.default_rng(11), bs, a, b, n)
    ds, lt, sun, shine = q.drops, q.light, q.sun, q.shine
    t = time.time()

    def points(f: float) -> wp.array2d[wp.vec3f]:
        """the wave as it stands in the picture"""
        if cut != "D":
            return bs.gpu(f)[0]
        p, at = bs.sheet(f)
        _ = cleave(bs, p, at, int(f))
        return wp.array2d(p.astype("f4"), dtype=vec3, device=DEV)

    for f in range(a - 60 if cut != "D" else a - 34, b + 1):
        p0 = points(f)
        p1 = points(f + 1)
        if q.rent and f + 1 >= 989:
            q.rent.know(f + 1, p1.numpy())
        for e in q.emits:
            e.go(ds, p0, p1, f)
        q.air.move(ds, f)  # state at the end of frame f = picture f+1
        if f + 1 not in fr:
            continue
        g = f + 1
        _ = wp.launch(_off, dim=ds.n, inputs=[ds.pos, ds.own, vec3(*map(float, cam.pos(g))), q.clear], device=DEV)
        zp = gate.frame("S11", g)
        zp = zp if os.path.exists(zp) and not prev else f"{prev or R + '/shots/_prev/S11'}/exr/{g:04d}.exr"
        z = read_zc(zp, w, h) if os.path.exists(zp) else None
        lt.clear()
        lt.add(ds, g)
        if q.mist:
            q.mist.at(g)
            lt.add(q.mist.drops, g, thick=0.6)
        lt.solve(sun)
        # the white water first, a volume as in S27 K; drops then fly before and behind it, in the same shade
        volume: tuple[F32, F32] | None = None
        if q.foam or (q.rent and g >= 992):
            z8 = Canvas(cam, g, z, near=0.25, cut=STARTS).coarse
            behind = read_zb(zp, w, h) if z is not None else np.full((h, w), 1e9, "f4")
            if q.foam:
                q.foam.at(bs, p1.numpy(), g)
                volume = q.foam.draw(cam, g, behind, z8, pct, front=float(np.hypot(*cam.pos(g)[:2])) + 2.5)
            elif q.rent:
                volume = q.rent.draw(cam, g, behind, z8)
        if volume:
            z = np.minimum(z if z is not None else 1e9, np.where(volume[0][..., 3] > 0.55, volume[1] + 1.5, 1e9))
        if q.foam:
            froth.darken(lt, q.foam.lit)
        if q.rent and volume:
            froth.darken(lt, q.rent.lit)
        c = Canvas(cam, g, z, near=0.25, cut=STARTS)
        c.hide(ds)
        if q.mist:
            if cut != "D":
                c.hide(q.mist.drops)
            soft = replace(
                shine, amb=1.2, soft=1, rmax=260.0 * pct / 100, ztol=1.5 if cut == "D" else 0.6, moments=1, fo=0.6
            )
            c.draw(q.mist.drops, lt, sun, soft)
        c.draw(ds, lt, sun, shine)
        if q.rent and volume:
            c.draw(q.rent.whips(g), lt, sun, shine)
        if q.hang:
            # what falls from the lip
            q.hang.draw(
                c=c,
                cam=cam,
                f=g,
                breaker=bs,
                surface=lambda b: points(b).numpy(),
                lt=lt,
                sun=sun,
                shine=replace(shine, sun_col=times(shine.sun_col, 0.85), sky_col=times(shine.sky_col, 0.20)),
                pct=pct,
                opac=0.30 / n,
                thick=0.6,
            )
        way = plan11.CAMS[cut]
        vc = (way(g + 0.5)[0][:3, 3] - way(g - 0.5)[0][:3, 3]) * 24.0 if q.travel else None
        near_step(q.near, g, cam, box=q.box, v=q.flow, vc=vc, clear=q.gap)
        glass = replace(shine, gain=0.8, amb=1.3, fstop=2.2, focus=q.focus, rmax=60.0 * pct / 100, fi=0.1, fo=0.05, taper=1.0)
        c.draw(q.near.drops, lt, sun, glass)
        rgba = c.rgba()
        rgba = volume[0] * (1 - rgba[..., 3:]) + rgba if volume else rgba
        write_exr(f"{out}/{g:04d}.exr", rgba)
        say("SPRAY", g, round(time.time() - t, 1), "cover", round(float(rgba[..., 3].mean()), 3))

@final
class Spit:
    """the breath of the tube: when the lip closes, air and mist are blown out towards us"""

    def __init__(self, rng: np.random.Generator, a: int, b: int, n: int = 15000) -> None:
        r = rng.random((n, 8))
        self.r: F64 = r
        self.drops: Drops = Drops(n, 3)
        self.b: F64 = np.where(r[:, 0] < 0.25, a - 20 + (b - a + 20) * r[:, 1], 967.5 + 9 * r[:, 1] ** 1.4)
        _ = self.drops.put(
            at=0,
            ps=np.zeros((n, 3)),
            vs=np.zeros((n, 3)),
            ss=0.7 + 2.3 * r[:, 2] ** 1.6,
            bs=self.b,
            ls=16 + 26 * r[:, 3],
            ks=0.0,
            cs=np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
            o=np.where(r[:, 0] < 0.25, 0.004, 0.0052) * (0.25 + 1.5 * r[:, 4] ** 2),
        )

    def at(self, g: int) -> None:
        r = self.r
        t = np.maximum((g - self.b) / 24.0, 0)
        slow = r[:, 0] < 0.25
        th = 2 * np.pi * r[:, 5]
        q = np.sqrt(r[:, 6])
        x0 = np.where(slow, -20 + 150 * r[:, 7], 38 + 90 * r[:, 7])
        v = np.where(slow, -6.0, -(44 + 30 * r[:, 4]))
        xs = np.stack(
            [
                x0 + v * t * (1 - 0.25 * t),
                np.where(slow, -10 - 7 * r[:, 5], 1.0 + 9.5 * q * np.cos(th) * (1 + 0.3 * t)),
                np.where(slow, 0.6 + 3.5 * r[:, 6] ** 2, 8.5 + 8.0 * q * np.sin(th) * (1 + 0.3 * t)),
            ],
            1,
        )
        _ = self.drops.put(0, xs.astype("f4"), np.stack([v, 0 * v, 0 * v], 1).astype("f4"))

@final
class SurgeMist:
    """the blow of the stroke: a low front of mist runs over the water from the cut, past her and past the lens; and
    the feet of the cliffs smoke"""

    def __init__(self, rng: np.random.Generator, n: int = 26000) -> None:
        r = rng.random((n, 8))
        self.r: F64 = r
        self.drops: Drops = Drops(n, 3)
        self.k: Bools = r[:, 0] < 0.42
        self.b: F64 = np.where(self.k, 992.2 + 2.6 * r[:, 1] ** 1.5, 992.0 + 7 * r[:, 1] ** 1.5)
        _ = self.drops.put(
            at=0,
            ps=np.zeros((n, 3)),
            vs=np.zeros((n, 3)),
            ss=np.where(self.k, 0.6 + 1.9 * r[:, 2] ** 1.5, 1.0 + 3.2 * r[:, 2] ** 1.6),
            bs=self.b,
            ls=np.where(self.k, 8 + 11 * r[:, 3], 8 + 16 * r[:, 3]),
            ks=0.0,
            cs=np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
            o=np.where(self.k, 0.0005, 0.0) * (0.2 + 1.6 * r[:, 4] ** 2),
        )

    def at(self, g: int) -> None:
        r = self.r
        t = np.maximum((g - self.b) / 24.0, 0)
        an = (r[:, 5] - 0.5) * 2.5
        way = (52.0 + 34 * r[:, 6]) * (1 - np.exp(-1.7 * t)) / 1.7 * 1.35
        x1 = np.stack([np.sin(an) * way * 0.8, 34 - np.cos(an) * way, 0.35 + 1.9 * r[:, 7] ** 2 * (1 + 1.6 * t)], 1)
        sd = np.where(r[:, 5] < 0.56, -1.0, 1.0)
        gp = plan11.gap(g, sd)
        x2 = np.stack(
            [
                sd * (np.maximum(gp - 1.0, 0) + 1.5 * r[:, 6] - 4 * r[:, 7] * t),
                20 + 90 * r[:, 6] ** 1.4 - 3 * t,
                0.4 + 5 * r[:, 7] ** 2 + 3.5 * t,
            ],
            1,
        )
        xs = np.where(self.k[:, None], x1, x2)
        v = np.where(
            self.k[:, None], np.stack([np.sin(an), -np.cos(an), 0 * an], 1) * (40 * np.exp(-1.7 * t))[:, None], 0.0
        )
        _ = self.drops.put(0, xs.astype("f4"), v.astype("f4"))

@final
class Puffs:
    """the finest water: soft clouds at the foot of the wall and along the crest, carried by the wind"""

    def __init__(self, rng: np.random.Generator, a: int, b: int, n: int = 170000, foot: float = 1.0) -> None:
        self.drops: Drops = Drops(n, 3)
        r = rng.random((n, 8))
        self.r: F64 = r
        self.top: Bools = r[:, 7] < 0.38
        self.x: F64 = np.where(self.top, -190 + 380 * r[:, 0], -200 + 420 * r[:, 0])
        self.b: F64 = a - 70 + (b - a + 72) * r[:, 1]
        self.life: F64 = np.where(self.top, 22 + 30 * r[:, 2], 34 + 50 * r[:, 2])
        q = np.random.default_rng(97)
        wob = np.zeros(n)
        for w, length, v in (
            (1.0, 171.0, 0.10),
            (0.9, 97.0, -0.06),
            (0.8, 58.0, 0.15),
            (0.6, 33.0, 0.24),
            (0.45, 19.0, 0.35),
            (0.3, 11.0, 0.5),
        ):
            wob += w * np.sin(2 * np.pi * (self.x + self.b * v) / length + q.uniform(0, 6.28))
        # plumes: here high and dense, there nothing
        self.pl: F64 = np.clip(0.44 + 0.36 * wob / np.std(wob), 0, 1) ** 1.7
        _ = self.drops.put(
            at=0,
            ps=np.zeros((n, 3)),
            vs=np.zeros((n, 3)),
            ss=np.where(self.top, 0.9 + 2.4 * r[:, 3] ** 2, 1.2 + 3.4 * r[:, 3] ** 1.6),
            bs=self.b,
            ls=self.life,
            ks=0.0,
            cs=np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
            o=np.where(self.top, 0.0085, 0.0027)
            * (0.10 + 2.0 * r[:, 4] ** 3)
            * (40000 / n * 4.25) ** 0.25
            * np.where(self.top, 1.0, foot * (0.05 + 2.3 * self.pl)),
        )
        self.p0: F64 = np.full((n, 3), 1e5)

    def at(self, breaker: Breaker, ps: wp.array2d[wp.vec3f], g: int) -> None:
        """born on the surface, then drifting; positions in closed form"""
        r = self.r
        age = (g - self.b) / 24.0
        new = (age >= 0) & (self.p0[:, 0] > 9e4)
        if new.any():
            pn = ps.numpy()
            i = np.clip(
                ((self.x - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1)).astype(int),
                0,
                breaker.nx - 1,
            )
            ju = np.searchsorted(
                breaker.arc, np.where(self.top, 5.2 + 1.2 * (r[:, 5] - 0.5), 15.6 + 1.6 * (r[:, 5] - 0.5))
            )
            self.p0[new] = pn[i[new], np.clip(ju[new], 0, breaker.nu - 1)]
        t = np.maximum(age, 0)[:, None]
        v = np.where(
            self.top[:, None],
            np.stack([2 + 3 * r[:, 5], 6 + 4 * r[:, 6], 11 + 6 * r[:, 4]], 1),
            np.stack([2 * (r[:, 5] - 0.5), -4 * r[:, 6], (0.4 + 5.2 * self.pl) * (0.35 + 1.3 * r[:, 4])], 1),
        )
        x = self.p0 + v * (1 - np.exp(-1.1 * t)) / 1.1
        x[:, 2] += np.where(self.top, 0.0, 0.6)
        _ = self.drops.put(0, x.astype("f4"), (v * np.exp(-1.1 * t)).astype("f4"))

def lens_drops(rng: np.random.Generator, n: int, a: int) -> Rain:
    """drops close to the lens: they fly past it with the storm, out of focus. a: first frame"""
    d = Drops(n, 5)
    r = rng.random((n, 6))
    _ = d.put(
        at=0,
        ps=np.zeros((n, 3)),
        vs=np.zeros((n, 3)),
        ss=np.exp(rng.normal(np.log(0.0013), 0.55, n)).clip(0.0004, 0.0060),
        bs=a - 1.0,
        ls=1e4,
        ks=0.0,
        cs=np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
        o=1.0,
    )
    return Rain(d, r)

def near_step(
    rain: Rain,
    f: int,
    cam: Cam,
    box: Spot = (9.0, 9.0, 4.5),
    v: Spot = (7.0, -13.0, 1.5),
    vc: F64 | None = None,
    clear: float = 0.0,
) -> None:
    """an endless box of drops that travels with the camera. vc (m/s): the camera's own way; with it v is the way
    across the picture, so that all streaks lie in one direction and none shoots at the lens. clear (m): nothing
    nearer than that, there a drop is a grey rod"""
    r = rain.r
    p = cam.pos(f)
    b = np.array(box)
    u: F64 = np.array(v) * (0.6 + 0.8 * r[:, 3:4])
    if vc is not None:
        u = u + (r[:, 3:6] - 0.5) * np.array([1.2, 0.8, 1.2])
        x = np.mod(r[:, :3] * b + u * f / 24.0, b) - b / 2 + p
    else:
        x = np.mod(r[:, :3] * b + u * f / 24.0 - p, b) - b / 2 + p
        x[:, 2] = np.mod(r[:, 2] * b[2] + u[:, 2] * f / 24.0, b[2]) - 0.1
    vs = u + (vc if vc is not None else 0 * x)
    if vc is None and not clear:
        _ = rain.drops.put(0, x.astype("f4"), vs.astype("f4"))
        return
    d = np.linalg.norm(x - p, axis=1)
    e = np.abs((x - p) / b).max(1) if vc is not None else 0 * d
    o = np.clip((d - clear) / (0.45 * clear), 0, 1) ** 1.5 * np.clip((0.5 - e) / 0.08, 0, 1)
    _ = rain.drops.put(0, x.astype("f4"), vs.astype("f4"), o=o.astype("f4"))

def main(argv: list[str]) -> None:
    """the same as on the command line, also for blender/lib/layers.py"""
    cut = argv[1]
    a, b = plan11.CUTS[cut]
    if "--frames" in argv:
        a, b = map(int, opt(argv, "--frames", "").split("-"))
    if argv[0] == "sheets":
        sheets(cut, range(a, b + 1, opt(argv, "--step", 1)))
    if argv[0] == "spray":
        run(
            cut=cut,
            fr={int(x) for x in opt(argv, "--only", "").split(",")} if "--only" in argv else set(range(a, b + 1)),
            pct=opt(argv, "--pct", PERCENT),
            n=opt(argv, "--n", 1.0),
            prev=opt(argv, "--prev", ""),
            out=opt(argv, "--out", f"{R}/shots/S11/fx"),
        )

if __name__ == "__main__":
    main(sys.argv[1:])
