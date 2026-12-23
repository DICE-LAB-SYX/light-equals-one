from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Final

from blender.lib import opus_lib
from blender.lib.opus_lib import BEAT, aim, camera
from blender.lib.shot import Shot
from blender.shots import (
    empire,
    empire_act,
    empire_base,
    empire_city,
    empire_far,
    empire_life,
    empire_mats,
    empire_terrace,
    window,
)
from char.lib import toon
from common import bl
from common.bl import scene
from common.kinds import F64, Point, xyz

import bpy
from mathutils import Quaternion
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

S: Final[Shot] = Shot("S24", 2004, 2183, full=True, spp=64, mblur=True, shutter=0.30)
CY: Final[float] = 2200.0
# a frame and a point; a frame and a number
type Stop = tuple[float, float, float, float]
type Key = tuple[float, float]
# ---------------------------------------------------------------- the flight: frame, x, y, z
WAY: Final[list[Stop]] = [
    (2000, 0, 811, 150),
    (2004, 0, 829, 150),
    (2008, 0, 857, 150),
    (2012, 0, 896, 150.5),
    (2015, 0, 931, 152),
    (2019, 0, 970, 155),
    (2024, -1, 1008, 160),
    (2031, -4, 1046, 166),
    (2038, -11, 1081, 169.5),
    (2045, -24, 1116, 168.5),
    (2050, -39, 1144, 163),
    (2055.5, -60, 1180, 150),
    (2060.5, -80, 1217, 132),
    (2066, -95, 1264, 105),
    (2071.5, -97, 1318, 77),
    (2077, -80, 1372, 53),
    (2082.5, -52, 1423, 33),
    (2088, -27, 1470, 17),
    (2094, -7, 1524, 6.4),
    (2099.6, 3, 1585, 4.3),
    (2105.2, 5, 1648, 4.1),
    (2111, 1, 1716, 3.9),
    (2116.3, -4, 1784, 4.0),
    (2121, -2, 1846, 4.0),
    (2125, 2, 1908, 5.6),
    (2129.4, 3, 1960, 15.5),
    (2134, 1, 2008, 45),
    (2138.3, -2, 2046, 95),
    (2142.4, -4, 2084, 154),
    (2146.4, -5, 2116, 219),
    (2150, -5, 2136, 282),
    (2153.2, -4.6, 2153.5, 337),
    (2155.9, -4.5, 2168.2, 378),
    (2158.3, -4.4, 2178.6, 401.5),
    (2160.4, -3.9, 2186.4, 405.3),
    (2163, -2.3, 2193.1, 403.0),
    (2165.8, -0.75, 2196.4, 401.85),
    (2169.5, 0, 2197.55, 401.52),
    (2175, 0.10, 2197.80, 401.47),
    (2184, 0.12, 2197.98, 401.46),
    (2190, 0.12, 2198.05, 401.46),
]
# where the lens looks; frame, x, y, z
AIMS: Final[list[Stop]] = [
    (2000, 0, 2200, 190),
    (2015, 0, 2200, 192),
    (2031, 0, 2200, 196),
    (2045, -16, 1900, 150),
    (2052, -58, 1560, 60),
    (2060.5, -96, 1440, 18),
    (2071.5, -74, 1500, 8),
    (2082.5, -14, 1620, 13),
    (2090, 2, 1780, 38),
    (2099, 0, 2000, 70),
    (2116, 0, 2100, 96),
    (2124, 1, 2120, 118),
    (2130, 2, 2145, 140),
    (2138.3, 1, 2160, 205),
    (2145, 0, 2175, 305),
    (2152, 0, 2196, 398),
    (2158, 0, 2200, 401.1),
    (2163, 0, 2200, 401.34),
    (2169, 0, 2200, 401.45),
    (2190, 0, 2200, 401.47),
]
LENS: Final[list[Key]] = [
    (2004, 24),
    (2046, 24),
    (2070, 20.5),
    (2094, 18.5),
    (2124, 18.5),
    (2142, 19.5),
    (2151, 20.5),
    (2158, 23),
    (2164, 33),
    (2170, 41),
    (2190, 43),
]
# + = bank to the left
ROLL: Final[list[Key]] = [
    (2004, 0),
    (2030, 1.5),
    (2044, 9),
    (2056, 21),
    (2066, 8),
    (2076, -20),
    (2086, -27),
    (2095, -9),
    (2102, 5),
    (2111, 8),
    (2118, -5),
    (2124, -10),
    (2133, -19),
    (2139, -3),
    (2145, 9),
    (2152, 5),
    (2160, 0),
    (2190, 0),
]
# open shutter in frames. Over the roofs the lens pans and rolls so fast that .30 smears every tile by 8 to 17 pixels,
# sharp in the middle and soft at the rims: that reads as the shallow focus of a model railway (this shot has no depth
# of field).
# Short there and on the climb; long over the water, where the walls shall fly (fx/s24.py draws its spray with .30
# from 2083 to 2136)
SHUT: Final[list[Key]] = [
    (2004, 0.22),
    (2036, 0.20),
    (2048, 0.15),
    (2060, 0.16),
    (2072, 0.15),
    (2077, 0.18),
    (2083, 0.30),
    (2136, 0.30),
    (2141, 0.15),
    (2153, 0.15),
    (2160, 0.24),
    (2170, 0.30),
    (2190, 0.30),
]

def shutter() -> None:
    def opened(f: int) -> None:
        scene().render.motion_blur_shutter = float(np.interp(f, [k[0] for k in SHUT], [k[1] for k in SHUT]))

    opus_lib.PRE.append(opened)

def spl(ks: Sequence[Stop]) -> Callable[[float], F64]:
    f = [k[0] for k in ks]
    return CubicSpline(f, np.array([k[1:] for k in ks]), bc_type="natural")

def soft(ks: Sequence[Key]) -> Callable[[float], float]:
    f = [k[0] for k in ks]
    p = PchipInterpolator(f, np.array([k[1] for k in ks]))
    return lambda t: float(np.mean([p(np.clip(t + d, f[0], f[-1])) for d in (-3, -1.5, 0, 1.5, 3)]))

def glide(ks: Sequence[Stop], sig: float = 1.7) -> Callable[[float], F64]:
    """monotone through the keys (no overshoot), then rounded with a Gaussian of sig frames"""
    f = np.array([k[0] for k in ks], float)
    p = PchipInterpolator(f, np.array([k[1:] for k in ks], float))
    g = np.arange(f[0] - 12, f[-1] + 12, 0.25)
    v: F64 = p(np.clip(g, f[0], f[-1]))
    q = np.arange(-24, 25) * 0.25
    w: F64 = np.exp(-0.5 * (q / sig) ** 2)
    w /= w.sum()
    ws: F64 = np.stack([np.convolve(np.pad(v[:, i], 24, "edge"), w, "valid") for i in range(v.shape[1])], 1)
    return lambda t: np.array([np.interp(t, g, ws[:, i]) for i in range(ws.shape[1])])

way: Final[Callable[[float], F64]] = spl(WAY)
aims: Final[Callable[[float], F64]] = glide(AIMS)
lens: Final[Callable[[float], float]] = soft(LENS)
roll: Final[Callable[[float], float]] = soft(ROLL)

def fly(cam: bpy.types.Object, f0: int, f1: int) -> None:
    prev: Quaternion | None = None
    for f in range(f0 - 1, f1 + 2):
        cam.location = xyz(way(f))
        q = aim(cam, aims(f), math.radians(roll(f)))
        if prev and prev.dot(q) < 0:
            q.negate()
            cam.rotation_quaternion = q
        prev = q.copy()
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)
        bl.lens(cam).lens = lens(f)
        _ = bl.lens(cam).keyframe_insert("lens", frame=f)

def ring_bells(bells: Sequence[bpy.types.Object], f0: int, f1: int) -> None:
    """heavy bells: a swing of two beats, full deflection on the beat, each pair answers the next"""
    for k, b in enumerate(bells):
        side = 1 if k % 2 else -1
        pair = k // 2
        for f in range(f0 - 1, f1 + 2):
            b.rotation_euler = (
                0,
                side * math.radians(52) * math.cos((f - 2138.3 - (pair - 1) * 4.2) * math.pi / BEAT + 0.9),
                0,
            )
            _ = b.keyframe_insert("rotation_euler", frame=f)

def life(shot: Shot) -> None:
    f0, f1 = shot.f0, shot.f1
    fs = f1 - f0 + 3
    fr = np.arange(f0 - 1, f1 + 2, dtype=float)
    r = np.random.default_rng(24)
    # ---- 1. thirteen paper cranes in a V lead the camera the whole way, then rise over her head
    cut = 2153.0
    rail = empire_life.Rail(
        way=way,
        f0=f0 - 1,
        f1=cut,
        tail=[
            (-6, 2164, 368),
            (-10, 2180, 396),
            (-11, 2200, 417),
            (0, 2223, 434),
            (20, 2224, 452),
            (28, 2202, 468),
            (16, 2178, 484),
            (-10, 2172, 500),
            (-30, 2190, 516),
            (-26, 2220, 530),
        ],
    )
    tc = np.clip(fr - cut, 0, None)
    sc = np.where(fr <= cut, rail.s_at(fr), rail.s_at(cut) + 14.5 * (1 - np.exp(-tc / 9.0)) * 9.0 + tc * 0.8)
    flown: list[F64] = []
    n = 17

    def inv(x: F64) -> F64:
        return np.interp(x, rail.sf, rail.fr)

    lead = np.interp(
        fr, [2004, 2012, 2024, 2046, 2060, 2094, 2124, 2141, 2155, 2183], [52, 46, 44, 50, 42, 33, 33, 30, 30, 30]
    )
    wide = np.interp(
        fr, [2004, 2030, 2050, 2070, 2094, 2124, 2146, 2160, 2183], [1.5, 1.5, 1.35, 1.0, 0.82, 0.74, 1.0, 1.25, 1.5]
    )
    low_ = np.interp(
        fr, [2004, 2030, 2050, 2075, 2094, 2122, 2136, 2155, 2183], [-3.5, -4.5, -5.0, -3.6, -1.5, -1.5, 1.0, 3.0, 2.0]
    )
    w_ = empire_life.smooth_noise(n, fs, 5, 70)
    for i in range(n):
        k = (i + 1) // 2
        sd = -1 if i % 2 else 1
        x = sc + lead - k * 2.5
        p = rail.pos(x)
        t, rt, up = rail.frame(x)
        bk = np.radians(np.array([roll(q) for q in np.clip(inv(x), f0, f1)])) * 0.8
        r_ = rt * np.cos(bk)[:, None] - up * np.sin(bk)[:, None] * -1
        us = np.cross(r_, t)
        q = (
            p
            + r_ * (sd * k * 1.5 * wide)[:, None]
            + us * (low_ + 0.28 * k)[:, None]
            + w_[i] * np.array([0.5, 0.5, 0.35]) * np.minimum(1, wide)[:, None]
        )
        q[:, 2] = np.maximum(q[:, 2], 1.1 + 0.25 * np.sin(fr * 0.3 + i))
        flown.append(q)
    _ = empire_life.birds("s24_v", np.array(flown), f0 - 1, span=0.95, seed=1, orange=0.0, rate=(2.6, 3.1), glide=0.35)
    # ---- 2. four cutters: their wing tips draw lines of spray on the canal
    flown = []
    n = 4
    w_ = empire_life.smooth_noise(n, fs, 9, 40)
    cut_lat = np.array([-6.6, 5.4, -3.9, 7.8])
    cut_d = np.array([24.0, 19.0, 30.0, 33.0])
    for i in range(n):
        x = sc + cut_d[i] * np.interp(fr, [2004, 2060, 2094, 2183], [2.6, 2.2, 1, 1.6])
        p = rail.pos(x)
        t, rt, up = rail.frame(x)
        w = np.interp(fr, [2004, 2080, 2096, 2124, 2140, 2183], [3.0, 1.7, 1, 0.85, 1.6, 2.6])
        q = p + rt * (cut_lat[i] * w)[:, None] + w_[i] * 0.4
        zw = np.interp(fr, [2004, 2086, 2095, 2122, 2132, 2183], [-2, -2, 0, 0, 4, 6])
        lowk = np.clip((fr - 2088) / 7, 0, 1) * np.clip((2127 - fr) / 6, 0, 1)
        lowk = lowk * lowk * (3 - 2 * lowk)
        q[:, 2] = np.maximum((q[:, 2] + zw) * (1 - lowk) + (0.72 + 0.12 * np.sin(fr * 0.9 + i)) * lowk, 0.6)
        flown.append(q)
    _ = empire_life.birds("s24_cut", np.array(flown), f0 - 1, span=1.15, seed=2, orange=0, rate=(1.6, 2.0), glide=0.9)
    # the water that belongs to them comes from fx/s24.py. Its drops were drawn here once; the draws stay, the birds
    # below depend on them
    for _ in range(2 * n):
        for draw in (r.uniform, r.uniform, r.normal, r.uniform, r.uniform):
            _ = draw(size=1530)
    for _ in range(len(empire_city.GATES) * 2 * 4):
        for draw in (r.uniform, r.normal, r.uniform, r.normal, r.uniform, r.normal):
            _ = draw(size=520)
    # ---- 3. a cloud of birds bursts out of the window together with us
    n = 210
    a = r.uniform(0, 2 * math.pi, n)
    cam = np.array([way(f) for f in fr])
    u = np.clip((fr - 2005) / 46, 0, 1.6)
    grow = (1 - np.exp(-3.2 * u)) / 0.9592
    r0 = r.uniform(5.0, 21, n)
    r1 = r.uniform(16, 105, n) + r.random(n) ** 3 * 60
    d0 = r.uniform(16, 105, n)
    d1 = d0 * r.uniform(0.2, 0.9, n) + r.uniform(-50, 46, n)
    rad = r0[:, None] + (r1 - r0)[:, None] * grow[None]
    d = d0[:, None] + (d1 - d0)[:, None] * np.clip((fr - 2010) / 60, 0, 2.0)[None] ** 1.2
    late = np.clip((fr - 2046) / 14, 0, None)[None]
    p_all = (
        np.stack(
            [
                np.interp(fr, [2003, 2046, 2183], [0, -20, -20])[None] + np.cos(a)[:, None] * rad * (1 + late * 0.8),
                cam[None, :, 1] * (fr < 2047)[None]
                + np.where(fr < 2047, 0, np.interp(2047, fr, cam[:, 1]) + (fr - 2047) * 3.2)[None]
                + d,
                152 + np.sin(a)[:, None] * rad * 0.62 + 7 * grow[None] + late * 9,
            ],
            -1,
        )
        + empire_life.smooth_noise(n, fs, 12, 85)
        * np.array([3.5, 3.5, 2.5])
        * np.clip((fr - 2012) / 14, 0, 1)[None, :, None]
    )
    _ = empire_life.birds("s24_burst", p_all, f0 - 1, span=1.05, seed=3, orange=0.14, rate=(2.6, 4.2), glide=0.15)
    # ---- 4. slow flocks between the towers, for scale, and the ring that always turns round her terrace
    for q, (cx, cy, cz, r0s, w, n) in enumerate(
        ((-150, 1470, 118, 58, 0.021, 70), (150, 1600, 150, 74, -0.017, 80), (-40, 1900, 232, 86, 0.015, 80))
    ):
        _ = empire_life.birds(
            name=f"s24_flock{q}",
            ps=flock(n, fr, (cx, cy, cz), r0s, w, 40 + q),
            f0=f0 - 1,
            span=1.35,
            seed=20 + q,
            orange=0.05,
        )
    _ = crown(fr, f0 - 1)
    # ---- 5. cloth: slim ribbons under the gallery of the tower, silk on the lamps of the balustrade
    _ = ribbons("s24_ban", f0, f1)
    _ = empire_terrace.silk("s24_pen", f0, f1)

def flock(n: int, fr: F64, c: Point, r0: float, w: float, seed: int, tall: float = 22.0) -> F64:
    r = np.random.default_rng(seed)
    a0 = np.sort(r.uniform(0, 2.6, n))
    rr = r0 * r.uniform(0.72, 1.25, n)
    h = r.normal(size=n) * tall * 0.45
    a = a0[:, None] + w * (fr[None] - 2004) * (r0 / rr)[:, None]
    ps = np.stack(
        [
            c[0] + np.cos(a) * rr[:, None] * 1.25,
            c[1] + np.sin(a) * rr[:, None],
            c[2] + h[:, None] + 6 * np.sin(a * 2 + h[:, None]),
        ],
        -1,
    )
    return ps + empire_life.smooth_noise(n, len(fr), seed + 1, 110) * np.array([4, 4, 2.5])

# world: fr is world time, birds hang still when it stops (S25, S26)
def crown(fr: F64, f0: float, name: str = "crown", n: int = 84, world: bool = False) -> bpy.types.Object:
    """the ring of birds round the top of the great tower (S24, S25, S26, finale): same birds on the same frames
    everywhere"""
    r = np.random.default_rng(77)
    x, y, zs = (0, 2200.0, empire_city.TER_Z)
    rr = r.uniform(24, 62, n)
    a = r.uniform(0, 2 * math.pi, n)[:, None] + (0.030 * np.sqrt(30 / rr))[:, None] * (fr[None] - 2004)
    z = r.uniform(-34, 40, n)[:, None] + 7 * np.sin(a * 1.0 + r.uniform(0, 6, n)[:, None])
    p = np.stack([x + np.cos(a) * rr[:, None], y + np.sin(a) * rr[:, None], zs + z], -1) + empire_life.smooth_noise(
        n=n, f=len(fr), seed=78, period=120, wt=fr if world else None
    ) * np.array([3, 3, 2])
    return empire_life.birds(name, p, f0, span=1.0, seed=7, orange=0.10, wt=fr if world else None)

def ribbons(name: str, f0: int, f1: int, hold: Callable[[float], float] | None = None) -> list[bpy.types.Object]:
    """the cloth of a feast day on the great tower: thirteen slim ribbons of three colours and different lengths,
    nothing on them but one upright stroke"""
    out: list[bpy.types.Object] = []
    ls = [31, 47, 38, 56, 42, 60, 45, 58, 36, 52, 41, 49, 33]
    for tag, col, trim in (
        ("a", (0.95, 0.46, 0.14), (1.0, 0.84, 0.56)),
        ("i", (0.93, 0.86, 0.73), (0.93, 0.50, 0.17)),
        ("o", (0.80, 0.20, 0.05), (1.0, 0.70, 0.34)),
    ):
        w = [
            (46.6 * math.sin(a), CY - 46.6 * math.cos(a), 281.2, a, 2.5, float(h))
            for k, h in enumerate(ls)
            if "aioaiaoaiaoia"[k] == tag
            for a in [(k - 6) * 2 * empire_city.PH]
        ]
        out.append(
            empire_life.banners(
                name=f"{name}_{tag}",
                where=w,
                f0=f0,
                f1=f1,
                mat=empire_life.flag_mat("emp_ribbon_" + tag, col, trim, aspect=18.0, at=0.13, size=1.6),
                nz=60,
                seed=ord(tag),
                hold=hold,
            )
        )
    return out

def build(shot: Shot) -> None:
    _ = empire_act.act(shot)
    h = empire.empire(window=False)
    _ = toon.set_key(
        direction=(0.72, 0.50, -0.48),
        key="#FFF1DC",
        shade="#C6B2CC",
        rim=0.6,
        rim_col="#FFE2B4",
        level=1.0,
        line=0.9,
    )
    way_out(h.plan)
    ring_bells(h.bells, shot.f0, shot.f1)
    life(shot)
    _ = empire_far.far(show=2156)
    c = empire_base.ctl()  # the islands in the mist: from the moment the lens comes over the rail
    for f, v in ((2004, 2.6), (2147, 2.6), (2160, 1.35), (2168, 0.96)):
        c["cursor"] = v
        # the stroke of light calms down behind her, so that her outline stays drawn
        _ = c.keyframe_insert('["cursor"]', frame=f)
    for f, v in ((2004, 0.9), (2157, 0.9), (2169, 0.36)):
        k = bpy.data.objects["TOON_KEY"]
        k["line"] = v
        _ = k.keyframe_insert('["line"]', frame=f)
    for f, v in ((2080, 0.0), (2096, 1.0), (2130, 1.0)):
        c["clear"] = v
        _ = c.keyframe_insert('["clear"]', frame=f)  # down on the canal: clear turquoise water between the two wings
    cam = camera((0, 800, 150), look=(0, 2200, 150), lens=24, clip=200000)
    bl.lens(cam).clip_start = 0.3
    fly(cam, shot.f0, shot.f1)
    shutter()

def way_out(plan: empire_city.Plan) -> None:
    """the rose window at the size of the sun, its heart open: that is the way out"""
    w = window.rose_window("lit", loc=(0, 900, 150), core=False)
    k = 140 / window.WIN_R
    w.root.scale = (k, k, k)
    e = empire_base.put("eye", empire_mats.mesh_from(plan.pieces["eye"], "emp_eye"), (0, 900, 150))
    f = empire_base.put("south_front", empire_mats.mesh_from(plan.pieces["front"], "emp_front"), (0, 900, 0))
    rose = [q for q in bpy.data.objects if q.parent == w.root or (q.parent and q.parent.parent == w.root)]
    for o in (e, f, *rose):
        o.hide_render = False
        _ = o.keyframe_insert("hide_render", frame=2003)
        o.hide_render = True
        _ = o.keyframe_insert("hide_render", frame=2017)

if __name__ == "__main__":
    S.run(build)
