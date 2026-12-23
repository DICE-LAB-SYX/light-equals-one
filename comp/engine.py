from __future__ import annotations

from dataclasses import replace
import math
from typing import NamedTuple, final

from common.kinds import F32, F64, U8, Floats
from comp import styles
from comp.options import Drawing, Finish, Pair, Quad, Rgb
from comp.shaders import PROGRAMS, VS

import OpenEXR
import moderngl
import numpy as np

type Uniform = float | tuple[float, ...]

class Frame(NamedTuple):
    """one rendered picture"""

    rgb: F32  # (h, w, 3), linear, top row first
    matte: F32 | None = None  # (h, w), 1 on the heroine
    z: F32 | None = None  # (h, w), metres

class Target(NamedTuple):
    """a texture and what it takes to draw into it"""

    tex: moderngl.Texture
    fbo: moderngl.Framebuffer

def _grain_tile(n: int = 1024, sz: float = 1.0, seed: int = 56) -> Floats:
    """four layers (R G B and a common one) of band-limited noise with the spectrum of overlapping grains: many small
    ones, fewer clumps; blue is the coarsest layer. Unit variance."""
    r = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    ts: list[F64] = []
    for k in (1.0, 0.92, 1.35, 1.0):
        s: F64 = sum(
            (w * np.exp(-2 * (np.pi * f * q * k * sz) ** 2) for q, w in ((0.28, 0.72), (0.62, 0.52), (1.20, 0.26))),
            np.zeros(()),
        )
        s *= 1 - np.exp(-((f / 0.010) ** 2))
        x = np.fft.irfft2(np.fft.rfft2(r.standard_normal((n, n))) * s, s=(n, n))
        ts.append(x / x.std())
    return np.clip(np.stack(ts, -1), -3.5, 3.5).astype("f2")

def _dust_tile(w: int = 1024, h: int = 576, seed: int = 24) -> Floats:
    """what sits on the front glass: soft discs with a slightly brighter rim, a few fibres. Only strong light behind
    it makes it visible"""
    r = np.random.default_rng(seed)
    a = np.zeros((h, w), "f4")
    yy, xx = np.mgrid[0:h, 0:w].astype("f4")
    for _ in range(150):
        x, y, q, b = r.uniform(0, w), r.uniform(0, h), 2 + 11 * r.random() ** 3.2, r.uniform(0.15, 1.0) ** 2
        x0, x1, y0, y1 = (int(v) for v in (max(0, x - q - 4), min(w, x + q + 5), max(0, y - q - 4), min(h, y + q + 5)))
        d = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y) / q
        a[y0:y1, x0:x1] += b * (0.55 * np.clip(1.25 - d, 0, 0.25) * 4 + 0.45 * np.exp(-(((d - 0.9) / 0.16) ** 2)))
    for _ in range(14):
        x, y, t, b = r.uniform(0, w), r.uniform(0, h), r.uniform(0, 6.28), r.uniform(0.15, 0.4)
        for _i in range(int(r.uniform(14, 60))):
            t += r.normal(0, 0.10)
            x += math.cos(t)
            y += math.sin(t)
            a[int(y) % h, int(x) % w] += b
    k = np.array([1, 4, 6, 4, 1], "f4") / 16

    def soft(line: F32) -> F32:
        return np.asarray(np.convolve(line, k, "same"), "f4")

    return np.apply_along_axis(soft, 1, np.apply_along_axis(soft, 0, a)).astype("f2")

def _grey(v: float) -> Rgb:
    return v, v, v

@final
class Engine:
    def __init__(self, width: int = 3840, height: int = 2160) -> None:
        self.width: int = width
        self.height: int = height
        self.c: moderngl.Context = moderngl.create_standalone_context(require=430)
        self.vb: moderngl.Buffer = self.c.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())
        self.programs: dict[str, moderngl.Program] = {}
        self.arrays: dict[str, moderngl.VertexArray] = {}
        for n, f in PROGRAMS.items():
            self._add(n, f)
        self.targets: dict[tuple[str, int, int, int, str], Target] = {}
        self.fbo: moderngl.Framebuffer = self.c.framebuffer([self.c.texture((width, height), 4, dtype="f1")])
        self.white: moderngl.Texture = self.c.texture((1, 1), 1, np.zeros(1, "f4").tobytes(), dtype="f4")
        self.black: moderngl.Texture = self.c.texture((1, 1), 4, np.zeros(4, "f4").tobytes(), dtype="f4")
        self.grains: dict[float, moderngl.Texture] = {}
        self.du: moderngl.Texture | None = None

    def _add(self, name: str, fragment: str) -> None:
        self.programs[name] = self.c.program(vertex_shader=VS, fragment_shader=fragment)
        self.arrays[name] = self.c.vertex_array(self.programs[name], [(self.vb, "2f", "p")])

    def tex(self, key: str, w: int, h: int, n: int = 4, dt: str = "f2") -> Target:
        k = (key, w, h, n, dt)
        if k not in self.targets:
            t = self.c.texture((w, h), n, dtype=dt)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self.targets[k] = Target(t, self.c.framebuffer([t]))
        return self.targets[k]

    def run(self, prog: str, dst: moderngl.Framebuffer, binds: dict[str, moderngl.Texture], **u: Uniform) -> None:
        """draw the shader prog into dst; binds: the textures it reads, u: its uniforms, by name"""
        p = self.programs[prog]
        dst.use()
        self.c.viewport = (0, 0, *dst.size)
        for i, (n, t) in enumerate(binds.items()):
            if n in p:
                t.use(i)
                p[n] = i
        for k, v in u.items():
            if k in p:
                p[k] = v
        self.arrays[prog].render(moderngl.TRIANGLES)

    # ---- small tools
    def chain(self, key: str, t0: moderngl.Texture, n: int) -> list[moderngl.Texture]:
        """[t0/2, t0/4 ...] with all four channels"""
        ls: list[moderngl.Texture] = []
        prev = t0
        for i in range(n):
            w, h = max(2, prev.size[0] // 2), max(2, prev.size[1] // 2)
            t, f = self.tex(f"{key}{i}", w, h)
            self.run("down4", f, {"t": prev}, px=(1 / prev.size[0], 1 / prev.size[1]))
            ls.append(t)
            prev = t
        return ls

    def lev(self, sigma: float, n: int) -> tuple[int, int, float]:
        """a blur of that many pixels (film 1920 wide) between two steps of a chain that starts at the size of the
        film: (step, step, share of the second)"""
        x = max(0.0, min(n - 1.001, math.log2(max(sigma * self.width / 1920, 0.5)) - 0.25))
        i = int(x)
        return i, i + 1, x - i

    def blur(
        self, key: str, ls: list[moderngl.Texture], parts: tuple[tuple[float, Rgb], ...], q: int = 4
    ) -> moderngl.Texture:
        """sum of blurred copies out of the chain ls: parts=((sigma, (r,g,b)), ...), smooth, 1/q of the size of the
        film"""
        ws: dict[int, Rgb] = {}
        for sg, (cr, cg, cb) in parts:
            i, j, f = self.lev(sg, len(ls))
            for a, k in ((i, 1 - f), (j, f)):
                if k > 0.001:
                    r, g, b = ws.get(a, (0, 0, 0))
                    ws[a] = (r + cr * k, g + cg * k, b + cb * k)
        it = sorted(ws.items())
        t, f = self.tex(key, self.width // q, self.height // q)
        f.use()
        self.c.clear(0, 0, 0, 1)
        self.c.enable(moderngl.BLEND)
        self.c.blend_func = moderngl.ONE, moderngl.ONE
        nothing = (it[0][0], _grey(0))
        for a in range(0, len(it), 3):
            (ia, wa), (ib, wb), (ic, wc) = [*it[a : a + 3], nothing, nothing][:3]
            self.run("mix", f, {"a": ls[ia], "b": ls[ib], "c": ls[ic]}, wa=wa, wb=wb, wc=wc)
        self.c.disable(moderngl.BLEND)
        return t

    def grain(self, sz: float) -> moderngl.Texture:
        k = round(float(sz), 2)
        if k not in self.grains:
            a = _grain_tile(sz=k)
            t = self.c.texture((a.shape[1], a.shape[0]), 4, a.tobytes(), dtype="f2")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = True
            self.grains[k] = t
        return self.grains[k]

    def dusty(self) -> moderngl.Texture:
        if self.du is None:
            a = _dust_tile()
            self.du = self.c.texture((a.shape[1], a.shape[0]), 1, a.tobytes(), dtype="f2")
            self.du.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.du.repeat_x = self.du.repeat_y = False
        return self.du

    def style(
        self, name: str, src: moderngl.Texture, mask: moderngl.Texture, w: int, h: int, q: Drawing, seed: int
    ) -> moderngl.Texture:
        """the picture src drawn in one of the ways of comp/styles.py"""
        key = "st_" + name
        if key not in self.programs:
            self._add(key, styles.SRC[name])
        t, f = self.tex("style", w, h)
        self.run(
            prog=key,
            dst=f,
            binds={"t": src, "m": mask},
            px=(1 / w, 1 / h),
            sz=(w, h),
            seed=float(seed),
            paper=q.paper,
            ink=q.ink,
            acc=q.acc,
            k0=q.k0,
            k1=q.k1,
            k2=q.k2,
        )
        return t

    def _soft(self, prog: str, src: Target, other: Target, px: Pair, sigma: float) -> None:
        """blur src along and across; other is a texture of the same size"""
        for a, b, v in ((src, other, (1.0, 0.0)), (other, src, (0.0, 1.0))):
            self.run(prog, b.fbo, {"t": a.tex}, px=px, dir=v, sg=sigma)

    def process(self, frame: Frame, p: Finish, overlay: U8 | None = None, seed: int = 0) -> U8:
        """finish a frame; overlay: (H,W,4) premultiplied sRGB. Returns (H,W,3)."""
        rgb, mask, z = frame
        h, w = rgb.shape[:2]
        if p.burst > 0:
            # a flash is light, not white paint: the exposure jumps, what is bright burns out and floods the rest, the
            # dark stays readable
            p, bu = replace(p), p.burst
            p.expo *= 1 + bu
            p.bloom *= 1 + 0.30 * min(bu, 4)
            p.veil += 0.030 * min(bu, 4)
            p.vig /= 1 + bu
            p.grain /= 1 + 0.5 * bu
        z = z if z is not None and z.shape[:2] == (h, w) else None
        a = np.ones((h, w, 4), "f2")
        a[..., :3] = np.clip(rgb[::-1], 0, 1e4)
        cur = self.tex("src", w, h).tex
        cur.write(a.tobytes())
        tm = self.tex("mask", w, h, 1, "f2").tex
        tm.write((np.zeros((h, w), "f2") if mask is None else np.clip(mask[::-1], 0, 1).astype("f2")).tobytes())
        ps = (1 / w, 1 / h)
        sc = w / 1920
        tz = self.tex("z", w, h, 1, "f4").tex
        tz.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tz.write(
            (
                np.full((h, w), 1e5, "f4")
                if z is None
                else np.minimum(np.nan_to_num(z[::-1], nan=1e5, posinf=1e5), 1e5).astype("f4")
            ).tobytes()
        )
        if p.paint > 0.01:
            st = self.tex("st0", w, h)
            self.run("tens", st.fbo, {"t": cur}, px=ps)
            self._soft("gau", st, self.tex("st1", w, h), ps, max(1.0, 1.9 * sc))
            t1, f1 = self.tex("k", w, h)
            self.run(
                prog="brush",
                dst=f1,
                binds={"t": cur, "m": tm, "st": st.tex, "z": tz},
                px=ps,
                rad=p.paint_r * w / 2560,
                amt=p.paint,
                near=p.paint_n if z is not None else 1.0,
                pz=p.paint_z,
                keep=p.paint_keep,
                fk=p.paint_fk if z is not None else 1.0,
            )
            cur = t1
        her = mask is not None and float(mask.max()) > 0.02
        air = p.air if z is not None else 0.0
        if (her and p.wrap + p.amb + p.contact + p.trace + p.rim[2] > 0) or air > 0 or p.sun_a > 0:
            n = max(0, round(math.log2(max(sc, 0.25))))
            fr = self.black
            ls = [self.black] * 8  # a render twice as wide starts one step further down its chain
            if her:
                t1, f1 = self.tex("pb", w // 2, h // 2)
                self.run("prem", f1, {"t": cur, "m": tm, "z": tz}, px=ps, far=0, az=(0.0, 1.0))
                ls = [t1, *self.chain("pb", t1, 7 + n)][n:]
            if air > 0:
                t1, f1 = self.tex("pf", w // 2, h // 2)
                self.run("prem", f1, {"t": cur, "m": tm, "z": tz}, px=ps, far=1, az=p.air_z)
                fr = self.chain("pf", t1, 5 + n)[4 + n]
            ct = p.contact if her and z is not None else 0.0
            tc = self.black
            if ct > 0:
                foot = self.tex("tc0", w // 2, h // 2, 1)
                self.run("touch", foot.fbo, {"m": tm, "z": tz}, zp=ps, cr=0.20 * p.contact_r, asp=w / h)
                self._soft("gau", foot, self.tex("tc1", w // 2, h // 2, 1), (2 / w, 2 / h), max(1.0, 1.7 * sc))
                tc = foot.tex
            t1, f1 = self.tex("seat", w, h)
            self.run(
                prog="seat",
                dst=f1,
                binds={
                    "t": cur,
                    "m": tm,
                    "z": tz,
                    "c1": ls[1],
                    "c2": ls[2],
                    "c3": ls[3],
                    "c4": ls[4],
                    "c5": ls[7],
                    "fa": fr,
                    "tc": tc,
                },
                px=ps,
                scl=sc,
                asp=w / h,
                hasz=int(z is not None),
                wrap=p.wrap,
                amb=p.amb,
                contact=ct,
                trace=p.trace,
                air=air,
                airs=p.air_sky,
                az=p.air_z,
                airc=p.air_c,
                sun=p.sun,
                rim=p.rim,
                rim_c=p.rim_c,
                sun_a=p.sun_a,
                sun_c=p.sun_c,
                sun_g=p.sun_g,
                sun_z=p.sun_z,
            )
            cur = t1
        if p.style:
            t1, f1 = self.tex("k2", w, h)
            self.run(
                prog="move",
                dst=f1,
                binds={"t": cur, "m": tm},
                px=ps,
                xf=(0, 0, 1, 0),
                rot=0.0,
                radial=(0.5, 0.5, 0),
                dirb=(0, 0),
                n=1,
                asp=w / h,
            )
            cur = self.style(p.style, t1, tm, w, h, p.style_opt, seed)
        ws, hs = self.width, self.height
        asp = ws / hs
        src = w / h
        x = ws / 1920
        ih = round(ws / src)
        tv, fv = self.tex("mv", ws, ih)
        # the source is centred with its own aspect: scope renders fill the width; into the bars the edge is
        # continued, so that no blur sees them, and the letterbox is laid over it at the end
        self.run(
            prog="move",
            dst=fv,
            binds={"t": cur, "m": tm},
            px=ps,
            xf=(p.dx, p.dy, p.zoom, 0),
            rot=p.rot,
            radial=(p.rx, p.ry, p.radial),
            dirb=(p.dbx, p.dby),
            n=28,
            asp=src,
        )
        cur = tv
        if ih != hs:
            # lay the picture into the frame; above and below its last row goes on
            cur, f2 = self.tex("full", ws, hs)
            self.run("copy", f2, {"t": tv}, fit=((hs - ih) // 2 / hs, hs / ih))
        e = p.expo
        cl = lw = dfu = self.black
        if p.clar or p.burn or p.veil or p.df or p.dust:
            soft = self.chain("sf", cur, 6 + round(math.log2(x) + 1.4))
            if p.clar:
                cl = self.blur("cl", soft, ((15.0, _grey(1.0)),))
            if p.burn or p.veil or p.dust:
                lw = self.blur("lw", soft, ((150.0, _grey(1.0)),), 16)
            if p.df:
                r = p.df_r
                dfu = self.blur("df", soft, ((9 * r, _grey(0.46)), (26 * r, _grey(0.34)), (70 * r, _grey(0.20))))
        bl = ha = sk = self.black
        if p.bloom > 0 or p.hal > 0:
            lv = self._lights(cur, p.bloom_thr / max(e, 1e-3), p)
            bl = self._glow(lv, p)
            # through the film and back: orange at the edge, red farther out
            if p.hal > 0:
                ha = self.blur(
                    key="ha",
                    ls=lv,
                    parts=((4.5, (0.62, 0.24, 0.055)), (13.0, (0.46, 0.075, 0.010)), (34.0, (0.16, 0.012, 0.0))),
                    q=2,
                )
        if p.streak > 0:
            sk = self._streak(cur, p.streak_thr / max(e, 1e-3), p.streak_l)
        ov = self.white
        if overlay is not None:
            ov = self.tex("ov", overlay.shape[1], overlay.shape[0], 4, "f1").tex
            ov.write(np.ascontiguousarray(overlay[::-1]).tobytes())
        rs = np.random.default_rng(seed % 100003 + 17)
        n = 1024
        gof: Quad = (*(rs.integers(0, n, 2) / n), *(rs.integers(0, n, 2) / n))
        self.run(
            prog="final",
            dst=self.fbo,
            binds={
                "t": cur,
                "bl": bl,
                "ha": ha,
                "sk": sk,
                "cl": cl,
                "df_": dfu,
                "lw": lw,
                "du": self.dusty() if p.dust else self.white,
                "gr": self.grain(p.grain_sz),
                "ov": ov,
            },
            px=(1 / ws, 1 / hs),
            res=(ws, hs),
            hasov=int(overlay is not None),
            oasp=asp,
            scl=x,
            gof=gof,
            expo=e,
            bloom=p.bloom * e,
            hal=p.hal * e,
            streak=p.streak * e,
            grain=p.grain * 0.23,
            ca=p.ca,
            sat=p.sat,
            con=p.con,
            vig=p.vig,
            flash=p.flash,
            inv=p.inv,
            fade=p.fade,
            scope=p.scope,
            shoulder=p.shoulder,
            desat_hi=p.desat_hi,
            wb=p.wb,
            lift=p.lift,
            gain=p.gain,
            flashc=p.flashc,
            fadec=p.fadec,
            shadt=p.shadt,
            hight=p.hight,
            roll=p.roll,
            acu=p.acu,
            clar=p.clar,
            burn=p.burn,
            veil=p.veil,
            df=p.df,
            sat_hi=p.sat_hi,
            sat_sh=p.sat_sh,
            dens=p.dens,
            env_o=p.env_o,
            her_o=p.her_o,
            sh_ab=p.sh_ab,
            hi_ab=p.hi_ab,
            tex=p.tex,
            hold=p.hold,
            streak_c=p.streak_c,
            para=p.para,
            para_c=p.para_c,
            flare=p.flare,
            flare_c=p.flare_c,
            flare_her=p.flare_her,
            pool=p.pool,
            dust=p.dust,
        )
        return np.frombuffer(self.fbo.read(components=3), "u1").reshape(hs, ws, 3)[::-1]

    def _lights(self, cur: moderngl.Texture, thr: float, p: Finish) -> list[moderngl.Texture]:
        """a chain of the light above the threshold"""
        lv: list[moderngl.Texture] = []
        prev = cur
        for i in range(7 + round(math.log2(self.width / 1920) + 0.4)):
            t, f = self.tex(f"d{i}", max(2, prev.size[0] // 2), max(2, prev.size[1] // 2))
            self.run(
                prog="down",
                dst=f,
                binds={"t": prev},
                px=(1 / prev.size[0], 1 / prev.size[1]),
                first=int(i == 0),
                thr=thr,
                knee=p.bloom_knee,
                cap=p.bloom_cap,
            )
            lv.append(t)
            prev = t
        return lv

    def _glow(self, lv: list[moderngl.Texture], p: Finish) -> moderngl.Texture:
        """how much each scale adds falls off like the scattering in a lens, the wide ones carry the tint"""
        ns = len(lv)
        o = math.log2(self.width / 1920)
        sl = 1.15 - 1.1 * p.bloom_sp
        wi = [2 ** (-sl * max(0.0, i - o)) * (1.0 if i >= o - 0.6 else 0.4) for i in range(ns)]
        ts = sum(wi)

        def share(i: int) -> Rgb:
            r, g, b = ((1 + (c - 1) * min(1.0, max(0.0, (i - o - 1) / 3.0))) * wi[i] / ts for c in p.bloom_c)
            return r, g, b

        up = lv[-1]
        wu = share(ns - 1)
        for i in range(ns - 2, -1, -1):
            t, f = self.tex(f"u{i}", *lv[i].size)
            self.run(
                prog="up",
                dst=f,
                binds={"t": up, "b": lv[i]},
                px=(1 / up.size[0], 1 / up.size[1]),
                r=1.0,
                w=share(i),
                wt=wu,
            )
            up = t
            wu = _grey(1.0)
        return up

    def _streak(self, cur: moderngl.Texture, thr: float, length: float) -> moderngl.Texture:
        """the horizontal streak of an anamorphic lens through the strongest lights"""
        ws, hs = self.width, self.height
        x = ws / 1920
        t = cur
        for i in range(2):
            t1, f1 = self.tex(f"k{i}s", ws // (2 << i), hs // (2 << i))
            self.run(
                prog="down",
                dst=f1,
                binds={"t": t},
                px=(1 / t.size[0], 1 / t.size[1]),
                first=int(i == 0),
                thr=thr,
                knee=0.6,
                cap=14.0,
            )
            t = t1
        for i, step in enumerate((1.0, 5.0, 25.0)):
            t1, f1 = self.tex(f"k{i % 2}h", ws // 4, hs // 4)
            self.run("streak", f1, {"t": t}, px=(1 / t.size[0], 1 / t.size[1]), st=x * step, at=length ** (1 / x))
            t = t1
        return t

def read_exr(path: str) -> Frame:
    """Blender 5.3 writes one EXR part per pass."""
    ch: dict[str, OpenEXR.Channel] = {}
    for part in OpenEXR.File(path, separate_channels=True).parts:
        ch.update(part.channels)

    def find(*ends: str) -> F32 | None:
        return next((np.asarray(ch[n].pixels, "f4") for end in ends for n in ch if n.endswith(end)), None)

    r, g, b = find("Combined.R"), find("Combined.G"), find("Combined.B")
    if r is None or g is None or b is None:
        r, g, b = (np.asarray(ch[n].pixels, "f4") for n in "RGB")
    m = next((np.asarray(c.pixels, "f4") for n, c in ch.items() if ".char" in n), None)
    return Frame(
        rgb=np.nan_to_num(np.stack([r, g, b], -1), posinf=1e4),
        matte=None if m is None else np.clip(np.nan_to_num(m), 0, 1),
        z=find("Depth.Z", "Depth.V"),
    )
