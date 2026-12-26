from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import os
import sys
import time
from typing import Final, final

from common.gpu import wp
from common.kinds import F32, F64
from common.opts import opt
from common.say import say
from common.size import PERCENT
from fx import froth, gate, plan11, plan27, veil
from fx.core import Cam, Canvas, Drops, Light, R, Shine, read_zb, read_zc, times, write_exr
from fx.s11 import Air, Emit, Puffs, Rain, Spot, blown, churn, lens_drops, near_step, nrm, splashed
from fx.wave import Breaker, Water, dump, join, stand

import numpy as np

C: Final[str] = R + "/cache/s27"
STARTS: Final[list[int]] = [*(q[0] for q in plan27.CUTS.values()), 2499]

def breaker(c: str) -> Breaker:
    if c == "T":
        return Breaker(
            h=plan27.HT,
            sig=plan27.sig_t,
            hs=plan27.hs_t,
            yc=plan27.yc_t,
            x=(-34.0, 300.0),
            nx=2800,
            nu=900,
            flow=26.0,
            amp=1.0,
            fing=6.0,
            warp=1.3,
            seed=8,
        )
    if c == "W":
        return Breaker(
            h=plan27.HW,
            sig=plan27.sig_w,
            hs=plan27.hs_w,
            yc=plan27.yc_w,
            x=(-215.0, 235.0),
            nx=2700,
            nu=760,
            flow=30.0,
            amp=1.0,
            fing=6.5,
            warp=1.5,
            seed=3,
        )
    return Breaker(
        h=plan27.HK,
        sig=plan27.sig_k,
        hs=plan27.hs_k,
        yc=plan27.yc_k,
        x=(-230.0, 230.0),
        nx=2700,
        nu=760,
        flow=30.0,
        amp=1.0,
        fing=6.5,
        warp=1.5,
        seed=17,
    )

def water(c: str) -> Water:
    if c == "T":
        return Water(
            comps=[(0.22, 9, 96, 0.3), (0.15, 5.6, 70, 1.9), (0.09, 3.3, 118, 4.0), (0.06, 2.1, 84, 2.2)],
            calm=(-0.3, 0, 0.1, 1.0),
            chop=0.16,
            pull=9.0,
            r=(0.4, 120.0),
            nr=1000,
            na=1500,
            fan=(5, 175),
            seed=9,
        )
    if c == "W":
        return Water(
            comps=plan11.COMPS,
            calm=(0, 0, 2.4, 0.10),
            chop=0.20,
            pull=5.0,
            r=(0.3, 115.0),
            nr=1150,
            na=1500,
            fan=(-66, 66),
            seed=5,
        )
    return Water(
        comps=plan11.COMPS,
        calm=(0, 0, 2.4, 0.10),
        chop=0.20,
        pull=5.0,
        r=(0.3, 160.0),
        nr=900,
        na=1200,
        fan=(-66, 66),
        seed=5,
    )

def sheets(c: str) -> None:
    bs, ws = breaker(c), water(c)
    for f in range(plan27.CUTS[c][0], plan27.CUTS[c][1] + 1):
        p, at = bs.sheet(f)
        raw = p.copy()
        u = bs.arc[None, :]
        p[..., 2] -= 0.55 * np.clip((u - 16.5) / 0.9, 0, 1)
        dump(f"{C}/{c}/wave_{f:04d}.npz", p, at)
        m, _ = plan27.cam(f)
        p, at = ws.sheet(f, m[:2, 3])
        yc, hh = bs.yc(bs.along, f), bs.height * bs.hs(bs.along, f)
        if c == "T":
            p, w = join(bs, raw, yc, hh, p)
            at.lip = np.maximum(at.lip, (0.40 * w).astype("f4"))
        else:
            x: F32 = p[..., 0]
            crest = np.interp(x, bs.along, yc)
            high = bs.height * np.interp(x, bs.along, bs.hs(bs.along, f))
            p[..., 2] -= 1.2 * np.clip((p[..., 1] - (crest - 0.98 * high)) / (0.10 * high), 0, 1)
            p = stand(p, 0.0, 0.0)
        dump(f"{C}/{c}/near_{f:04d}.npz", p, at)
    say("SHEETS", c)

def eye(width: int, height: int, shutter: float) -> Cam:
    """the camera of these three cuts, straight from the score: shots/S27/cam.json is shared by a dozen scripts, and
    the last one that runs with --cam writes its own camera over everybody's frames"""
    rows: dict[int, list[float]] = {}
    for c, (a, b) in plan27.CUTS.items():
        lens = (5.6, 1.12) if c == "K" else (0.0, 10.0)
        for f in range(a, b + 1):
            m, ls = plan27.CAMS[c](f)
            rows[f] = [*m.ravel().tolist(), ls, plan27.SW, 0.0, 0.0, *lens]
    return Cam(rows, width, height, shutter)

def beads(rain: Rain, f: int) -> None:
    """a few heavy drops that hang in the air behind her, large and soft in the open lens"""
    r = rain.r
    b = np.array((9.0, 11.0, 4.2))
    u: F64 = np.array((-2.6, -0.7, 0.25)) * (0.5 + r[:, 3:4])
    x = np.mod(r[:, :3] * b + u * f / 24.0, b) + np.array((-4.5, 0.75, 0.0))
    _ = rain.drops.put(0, x.astype("f4"), (u + 0 * x).astype("f4"))

@final
@dataclass(slots=True, frozen=True)
class Take:
    """everything that flies in a cut; near, flow: the drops close to the lens and their way; heavy: see beads()"""

    drops: Drops
    emits: list[Emit]
    air: Air
    light: Light
    shine: Shine
    near: Rain
    flow: Spot
    mist: Puffs | None = None
    hang: veil.Curtain | None = None
    foam: froth.Breaking | None = None
    threads: froth.Threads | None = None
    heavy: Rain | None = None

def take_t(rng: np.random.Generator, bs: Breaker, a: int, b: int, n: float) -> Take:
    nv = int(12e6 * n)
    ns = int(9e6 * n)
    d = Drops(nv + ns, 1)
    xs = (-30.0, 190.0)
    lip = Emit(
        breaker=bs,
        drops=d,
        at=0,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.16),
        xs=xs,
        size=(0.0080, 0.52, 0.045),
        kick=blown(0.7, 0.8, 0.6, way=(-1.0, -0.9, -0.5)),
        life=(24, 70),
        rng=rng,
        opac=0.50 / n,
        scale=3.2,
        sharp=1.5,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.70, 0.90, plan27.sig_t(x, t)),
    )
    landing = Emit(
        breaker=bs,
        drops=d,
        at=nv,
        n=ns,
        f0=a - 60,
        f1=b,
        u=(9.05, 0.22),
        xs=xs,
        size=(0.0088, 0.52, 0.045),
        kick=splashed,
        life=(14, 44),
        rng=rng,
        opac=0.50 / n,
        scale=6.0,
        sharp=1.2,
        share=0.35,
        air=1.8,
        gate=lambda x, t: plan11.ss(0.88, 0.95, plan27.sig_t(x, t)),
    )
    return Take(
        drops=d,
        emits=[lip, landing],
        air=Air(wind=(-9.0, 0.0, 0.4), turb=2.2, tscale=7.0, tspeed=0.03, drag=0.9),
        light=Light((-30, -32, -2), (200, 34, 46), 0.6),
        shine=Shine(
            sun_col=(0.36, 0.29, 0.20), sky_col=(0.13, 0.19, 0.27), back_col=(0.04, 0.07, 0.11), g=0.60, mixg=0.75
        ),
        near=lens_drops(rng, 7000, a),
        flow=(-14.0, -1.0, 0.3),
        # threads that fall from the edge of the lip: they end the strands of the surface in points
        hang=veil.Curtain(
            veil.Strands(
                n=int(4.2e6 * n),
                m=5200,
                x=(-24.0, 150.0),
                seed=37,
                reach=8.0,
                size=0.0044,
                width=0.0055,
                g=0.045,
                sway=0.050,
                push=(1.0, 1.30),
                gate=lambda x, g: plan11.ss(0.66, 0.84, plan27.sig_t(x, g)),
                near=1.35,
            )
        ),
    )

def take_w(
    rng: np.random.Generator,
    bs: Breaker,
    a: int,
    b: int,
    ns: float,
    sig: Callable[[F64, F64], F64] = plan27.sig_w,
    foot: float = 0.30,
    near: int = 9000,
) -> Take:
    nm = int(14e6 * ns)
    nv = int(7e6 * ns)
    nb = int(7e6 * ns)
    d = Drops(nm + nv + nb, 1)
    xs = (-200.0, 200.0)
    rolling = Emit(
        breaker=bs,
        drops=d,
        at=0,
        n=nm,
        f0=a - 60,
        f1=b,
        u=(5.5, 0.45),
        xs=xs,
        size=(0.0125, 0.75, 0.17),
        kick=churn,
        life=(30, 90),
        rng=rng,
        opac=0.55 / ns,
        scale=46.0,
        sharp=3.0,
        share=0.9,
        air=7.0,
        gate=lambda x, t: 0.35 + 0.65 * plan11.ss(0.42, 0.72, sig(x, t)),
    )
    spindrift = Emit(
        breaker=bs,
        drops=d,
        at=nm,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.22),
        xs=xs,
        size=(0.0160, 0.72, 0.18),
        kick=blown(1.0, 1.3, 0.8),
        life=(40, 120),
        rng=rng,
        opac=0.42 / ns,
        scale=5.5,
        sharp=1.7,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.58, 0.82, sig(x, t)),
    )
    lip = Emit(
        breaker=bs,
        drops=d,
        at=nm + nv,
        n=nb,
        f0=a - 60,
        f1=b,
        u=(16.2, 0.55),
        xs=xs,
        size=(0.0130, 0.75, 0.13),
        kick=lambda r, n: (
            nrm(r, n, 2.0, 2.0, 1.2) + np.stack([0 * r.random(n), -1.0 * r.random(n), r.gamma(1.7, 1.0, n)], 1)
        ),
        life=(12, 40),
        rng=rng,
        opac=0.24 / ns,
        scale=7.0,
        sharp=1.1,
        share=0.6,
        air=2.2,
    )
    return Take(
        drops=d,
        emits=[rolling, spindrift, lip],
        air=Air(wind=(3.0, 7.0, 1.0), turb=2.6, tscale=12.0, tspeed=0.020, drag=0.85, lift=(30.0, 60.0, 15.0)),
        light=Light((-160, -45, -3), (170, 225, 104), 1.05),
        shine=Shine(
            sun_col=(0.62, 0.53, 0.40), sky_col=(0.20, 0.27, 0.38), back_col=(0.05, 0.08, 0.13), g=0.62, mixg=0.75
        ),
        mist=Puffs(rng, a, b, foot=foot),
        near=lens_drops(rng, near, a),
        flow=(7.0, -13.0, 1.5),
    )

def take_k(rng: np.random.Generator, bs: Breaker, a: int, b: int, ns: float) -> Take:
    """behind her face: no grain. Mist that stands in plumes, threads of water thrown up out of it, a few large drops"""
    # these drops took the place of a rougher set in the same pool and go on with its random numbers
    rough = take_w(rng, bs, a, b, ns, sig=plan27.sig_k, foot=1.0, near=15000)
    d = rough.drops
    nm, nv, nb = (e.n for e in rough.emits)
    xs = (-200.0, 200.0)
    rolling = Emit(
        breaker=bs,
        drops=d,
        at=0,
        n=nm,
        f0=a - 60,
        f1=b,
        u=(5.5, 0.45),
        xs=xs,
        size=(0.0080, 0.45, 0.032),
        kick=churn,
        life=(30, 90),
        rng=rng,
        opac=0.05 / ns,
        scale=46.0,
        sharp=1.6,
        share=0.9,
        air=7.0,
        gate=lambda x, t: 0.35 + 0.65 * plan11.ss(0.42, 0.72, plan27.sig_k(x, t)),
    )
    spindrift = Emit(
        breaker=bs,
        drops=d,
        at=nm,
        n=nv,
        f0=a - 60,
        f1=b,
        u=(9.0, 0.22),
        xs=xs,
        size=(0.0085, 0.42, 0.030),
        kick=blown(0.5, 0.7, 0.4),
        life=(20, 46),
        rng=rng,
        opac=0.10 / ns,
        scale=7.5,
        sharp=3.4,
        share=1.0,
        gate=lambda x, t: plan11.ss(0.58, 0.82, plan27.sig_k(x, t)),
    )
    lip = Emit(
        breaker=bs,
        drops=d,
        at=nm + nv,
        n=nb,
        f0=a - 60,
        f1=b,
        u=(16.0, 0.45),
        xs=xs,
        size=(0.0075, 0.40, 0.022),
        kick=lambda r, n: (
            nrm(r, n, 1.2, 1.2, 0.7) + np.stack([0 * r.random(n), -1.0 * r.random(n), 1.4 * r.gamma(1.7, 1.0, n)], 1)
        ),
        life=(10, 26),
        rng=rng,
        opac=0.07 / ns,
        scale=9.0,
        sharp=2.6,
        share=0.6,
        air=4.0,
    )
    threads = froth.Threads(rng, a, b)
    near = lens_drops(rng, 900, a)
    heavy = lens_drops(rng, 150, a)
    size = np.exp(np.random.default_rng(8).normal(np.log(0.0055), 0.50, 150)).clip(0.002, 0.018)
    heavy.drops.size.assign(size.astype("f4"))
    heavy.drops.own.assign(np.random.default_rng(9).uniform(0.25, 0.80, 150).astype("f4"))
    return Take(
        drops=d,
        emits=[rolling, spindrift, lip],
        air=rough.air,
        light=rough.light,
        shine=Shine(
            sun_col=(0.42, 0.36, 0.28), sky_col=(0.17, 0.25, 0.36), back_col=(0.04, 0.08, 0.13), g=0.60, mixg=0.72
        ),
        near=near,
        flow=(-15.0, -7.0, 1.0),
        foam=froth.Breaking(
            a=a, b=b, w=froth.Wall(sig=plan27.sig_k, hs=plan27.hs_k, yc=plan27.yc_k, height=plan27.HK, sun=plan27.SUN_K)
        ),
        threads=threads,
        heavy=heavy,
    )

def spray(c: str, fr: set[int], pct: int, n: float, prev: str, out: str) -> None:
    w, h = round(1920 * pct / 100), round(1080 * pct / 100)
    cam = eye(w, h, 0.35)
    a, b = plan27.CUTS[c]
    bs = breaker(c)
    rng = np.random.default_rng(23)
    q = take_t(rng, bs, a, b, n) if c == "T" else take_w(rng, bs, a, b, n) if c == "W" else take_k(rng, bs, a, b, n)
    d, lt, shine, sun = q.drops, q.light, q.shine, plan27.SUNS[c]
    close = c == "K"  # her face fills the picture
    t = time.time()

    def points(f: float) -> wp.array2d[wp.vec3f]:
        return bs.gpu(f)[0]

    for f in range(a - 60, b + 1):
        p0, p1 = points(f), points(f + 1)
        for e in q.emits:
            e.go(d, p0, p1, f)
        q.air.move(d, f)
        if f + 1 not in fr or f + 1 < a:
            continue
        g = f + 1
        zp = gate.frame("S27", g)
        zp = zp if os.path.exists(zp) and not prev else f"{prev or R + '/shots/_prev/S27'}/exr/{g:04d}.exr"
        z = read_zc(zp, w, h) if os.path.exists(zp) else None
        lt.clear()
        lt.add(d, g)
        if q.mist:
            q.mist.at(bs, p1, g)
            lt.add(q.mist.drops, g, thick=0.6)
        if q.threads:
            q.threads.at(bs, p1, g)
            lt.add(q.threads.drops, g)
        lt.solve(sun)
        fz: F32 | None = None
        # the volume first: it stands behind her; the drops then fly before and behind it, and in the same shade
        if q.foam:
            q.foam.at(bs, p1.numpy(), g)
            z8 = Canvas(cam, g, z, near=0.25, cut=STARTS).coarse
            behind = read_zb(zp, w, h) if z is not None else np.full((h, w), 1e9, "f4")
            fz, zf = q.foam.draw(cam, g, behind, z8, pct)
            z = np.minimum(z if z is not None else 1e9, np.where(fz[..., 3] > 0.55, zf + 1.5, 1e9))
            froth.darken(lt, q.foam.lit)
        c_ = Canvas(cam, g, z, near=0.25, cut=STARTS)
        c_.hide(d)
        if q.mist:
            c_.hide(q.mist.drops)
            soft = replace(shine, amb=1.2, soft=1, rmax=190.0 * pct / 100, ztol=1.5, moments=1, fi=6.0, fo=0.6)
            c_.draw(q.mist.drops, lt, sun, soft)
        c_.draw(d, lt, sun, shine)
        if q.threads:
            c_.draw(q.threads.drops, lt, sun, shine)
        if q.hang:
            q.hang.draw(
                c=c_,
                cam=cam,
                f=g,
                breaker=bs,
                surface=lambda b: points(b).numpy(),
                lt=lt,
                sun=sun,
                shine=replace(shine, sun_col=times(shine.sun_col, 1.1), sky_col=times(shine.sky_col, 0.5)),
                pct=pct,
                opac=0.30 / n,
                thick=0.7,
                clear=13.0,
            )
        if q.heavy:
            beads(q.heavy, g)
            c_.draw(q.heavy.drops, lt, sun, replace(shine, amb=1.4, gain=1.25, rmax=40.0 * pct / 100, fi=0.1, fo=0.05))
        near_step(q.near, g, cam, box=(6.0, 6.0, 3.0) if close else (9.0, 9.0, 4.5), v=q.flow)
        glass = replace(
            shine,
            gain=0.8,
            amb=1.3,
            fstop=2.8 if close else 2.2,
            focus=1.1 if close else 11.0,
            rmax=60.0 * pct / 100,
            fi=0.1,
            fo=0.05,
            taper=1.0,
        )
        c_.draw(q.near.drops, lt, sun, glass)
        rgba = c_.rgba()
        rgba = rgba if fz is None else fz * (1 - rgba[..., 3:]) + rgba
        write_exr(f"{out}/{g:04d}.exr", rgba)
        say("SPRAY", g, round(time.time() - t, 1), "cover", round(float(rgba[..., 3].mean()), 3))

def main(argv: list[str]) -> None:
    """as on the command line, also for blender/lib/layers.py"""
    for c in [x for x in argv[1:] if x in plan27.CUTS] or list(plan27.CUTS):
        if argv[0] == "sheets":
            sheets(c)
            continue
        a, b = plan27.CUTS[c]
        spray(
            c=c,
            fr={int(x) for x in opt(argv, "--only", "").split(",")} if "--only" in argv else set(range(a, b + 1)),
            pct=opt(argv, "--pct", PERCENT),
            n=opt(argv, "--n", 1.0),
            prev=opt(argv, "--prev", ""),
            out=opt(argv, "--out", "") or R + "/shots/S27/fx",
        )

if __name__ == "__main__":
    main(sys.argv[1:])
