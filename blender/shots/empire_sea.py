from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Final, NamedTuple

from blender.lib.opus_lib import add_node, connect, new_mat
from blender.shots import empire_base, empire_city, empire_mats
from blender.shots.empire_base import Term
from blender.shots.once import once
from common import bl
from common.bl import driver, exact, fill, find, material_cycles, plug, put, scene, setup
from common.kinds import F64, Floats, Point
from common.paths import ROOT
from common.say import say
from fx import ocean

import bmesh
import bpy
from mathutils import Vector, noise
import numpy as np

R: Final[str] = ROOT
# half of the edge of the map of the sea floor (metres), its points along one edge
HALF: Final[float] = 1200.0
NMAP: Final[int] = 2048

# ---------------------------------------------------------------- data
def tiles() -> str:
    """folder with the tiles of fx/ocean.py; made once, by whoever comes first"""
    d = ocean.folder()
    ok = ocean.extra("lace")[:-4] + ".done"
    if not os.path.exists(ok):
        with once(d):
            if not os.path.exists(ok):
                _ = subprocess.run([R + "/.venv/Scripts/python.exe", "-m", "fx.ocean"], check=True)
    return d

def fbm(n: int, cells: int, seed: int, octaves: int = 4, gain: float = 0.5) -> Floats:
    from scipy.ndimage import zoom

    r = np.random.default_rng(seed)
    o = np.zeros((n, n), "f4")
    a = 1.0
    for k in range(octaves):
        c = int(cells * 2**k) + 4
        z = zoom(r.normal(size=(c, c)).astype("f4"), n / (c - 3) + 0.01, order=3)[:n, :n]
        o += a * z
        a *= gain
    return o / o.std()

def boulders(seed: int = 5) -> F64:
    """(x, y, radius, height, turn, variant) from the city centre: they lie before the tips and along the outer flanks
    of the districts, never in the grand canal"""
    r = np.random.default_rng(seed)
    o_all: list[tuple[float, float, float, float, float, int]] = []
    for k in range(empire_city.NP):
        a = (k + 0.5) * 2 * empire_city.PH
        tip = empire_city.SHAPES[empire_city.shape_of(empire_city.KIND[k])].tip
        for _g in range(3 if tip > 900 else 2):  # groups: one large stone and its children
            s = r.choice([-1, 1]) * r.uniform(8, 34)
            q = tip + r.uniform(-8, 26) - abs(s) * 0.55
            big = r.uniform(2.6, 5.2)
            for j in range(int(r.integers(4, 8))):
                e = r.uniform(0, 6.28)
                d = 0 if j == 0 else big * r.uniform(1.0, 2.6)
                rad = big if j == 0 else big * r.uniform(0.22, 0.6)
                ss, qs = s + math.cos(e) * d, q + math.sin(e) * d
                o_all.append(
                    (
                        ss * math.cos(a) + qs * math.sin(a),
                        ss * math.sin(a) - qs * math.cos(a),
                        rad,
                        rad * r.uniform(0.42, 0.75),
                        r.uniform(0, 6.28),
                        int(r.integers(5)),
                    )
                )
    stones = np.array(o_all)
    x, y = stones[:, 0], stones[:, 1]
    keep = ~empire_city.land(x, y, margin=0.0) & ~((np.abs(x) < 44) & (y < 0) & (y > -1010))
    return stones[keep]

def floor_map() -> bpy.types.Image:
    """what lies under the water, image emp_shore: red = distance to stone 0..80 m, green = depth / 32 m, blue = share
    of open-sea waves"""
    if made := find(bpy.data.images, "emp_shore"):
        return made
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf

    src = Path(__file__).read_text(encoding="utf-8")
    src = src[src.index("def fbm") : src.index("def seq(")] + Path(empire_city.__file__).read_text(encoding="utf-8")
    h = hashlib.md5(src.encode()).hexdigest()[:10]
    p = f"{R}/blender/shots/_cache/sea_{h}.npy"
    with once(p):
        if not os.path.exists(p):
            n = NMAP
            px = 2 * HALF / n
            c = (np.arange(n, dtype=float) + 0.5) * px - HALF
            xs, ys = np.meshgrid(c, c)
            land = empire_city.land(xs, ys)
            stone = land.copy()
            for g, r_ in zip(empire_city.GATES, empire_city.GATE_R, strict=True):  # their feet
                stone |= (np.abs(np.abs(xs) - (g.wide / 2 + 7)) < 9) & (np.abs(ys + r_) < g.deep / 2 + 3)
            for x, y, rad, *_ in boulders():
                i, j = int((x + HALF) / px), int((y + HALF) / px)
                w = int(rad / px) + 2
                near = np.s_[max(j - w, 0) : j + w + 1, max(i - w, 0) : i + w + 1]
                stone[near] |= np.hypot(xs[near] - x, ys[near] - y) < rad * 0.95
            sd = edt(~stone) * px
            sl = edt(~land) * px
            big, mid = fbm(n, 26, 1), fbm(n, 120, 2, 3)
            rr = np.hypot(xs, ys)
            dep = 1.3 + 6.2 * (sl / 21.0) ** 1.12
            dep *= np.exp(0.34 * big + 0.12 * mid)
            reef = (
                np.clip((fbm(n, 46, 3, 4) - 0.55) * 1.4, 0, 1)
                * np.clip((rr - 700) / 120, 0, 1)
                * np.clip((85 - sl) / 45, 0, 1)
            )
            dep = dep * (1 - reef) + np.minimum(dep, 2.2 + 1.1 * mid.clip(-1, 1)) * reef
            dep = np.minimum(dep, 0.55 + 1.2 * sd + 0.0 * dep)  # a foot of rubble round every stone
            f = gf(land.astype("f4"), 46 / px)
            openn = np.clip(1.12 - 1.75 * f, 0.24, 1.0)
            np.save(
                p + f".{os.getpid()}.npy",
                np.stack([np.clip(sd / 80, 0, 1), np.clip(dep / 32, 0.01, 1), openn], -1).astype("f2"),
            )
            os.replace(p + f".{os.getpid()}.npy", p)
    a = np.load(p)
    n = a.shape[0]
    im = bpy.data.images.new("emp_shore", n, n, alpha=False, float_buffer=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    px = np.ones((n, n, 4), "f4")
    px[..., :3] = a
    bl.paint(im, px.ravel())
    im.update()
    im.pack()
    return im

class Gust(NamedTuple):
    """The gust of S24 (fx/s24.py): it stands at y0 at frame f0 and runs v metres per frame as far as y1."""

    y0: float
    f0: float
    v: float
    y1: float

GUST: Final[Gust] = Gust(y0=1510.0, f0=2082.75, v=129 / 11.25, y1=1950.0)

def lane_map() -> bpy.types.Image:
    """centre line of the flight over the grand canal, one row per half metre from y=1460 (S24.WAY)"""
    if made := find(bpy.data.images, "emp_lane"):
        return made
    ks = np.array(
        [
            (1400, -65),
            (1470, -27),
            (1504, -12.7),
            (1524, -7),
            (1556, -0.6),
            (1589, 3.4),
            (1612, 4.7),
            (1646, 5),
            (1680, 3.7),
            (1704, 2),
            (1729, -0.1),
            (1754, -2.4),
            (1780, -3.9),
            (1805, -4),
            (1832, -2.9),
            (1861, -1),
            (1908, 2),
            (1945, 3.1),
            (2060, 3),
        ],
        float,
    )
    y = 1460 + (np.arange(1160) + 0.5) / 2
    x = np.interp(y, ks[:, 0], ks[:, 1])
    k = np.hanning(61)
    k /= k.sum()
    x = np.convolve(np.pad(x, 30, "edge"), k, "valid")
    im = bpy.data.images.new("emp_lane", 4, 1160, alpha=False, float_buffer=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    px = np.ones((1160, 4, 4), "f4")
    px[..., 0] = x[:, None]
    bl.paint(im, px.ravel())
    im.update()
    im.pack()
    return im

def still(path: str, name: str) -> bpy.types.Image:
    if made := find(bpy.data.images, name):
        return made
    im = bpy.data.images.load(path)
    im.name = name
    _ = setup(im.colorspace_settings, name="Non-Color")
    im.use_half_precision = True
    return im

# ---------------------------------------------------------------- shader
def seq(nt: bpy.types.ShaderNodeTree, path: str, name: str) -> bpy.types.Node:
    """image node that shows tile number (world time * 24) mod 240"""
    if (im := find(bpy.data.images, name)) is None:
        im = still(path, name)
        im.source = "SEQUENCE"
    t = _picture(nt, im)
    u = exact(t, bpy.types.ShaderNodeTexImage).image_user
    u.frame_duration = 1
    u.frame_start = 1
    u.use_auto_refresh = True
    d = driver(u, "frame_offset")
    v = d.variables.new()
    v.name = "v"
    v.type = "SINGLE_PROP"
    v.targets[0].id = empire_base.ctl()
    v.targets[0].data_path = '["wt"]'
    d.expression = f"int(floor(v*24+.5))%{ocean.NF}-1"
    return t

def _picture(
    nt: bpy.types.ShaderNodeTree, im: bpy.types.Image, extension: str = "REPEAT", interpolation: str = "Linear"
) -> bpy.types.Node:
    t = nt.nodes.new("ShaderNodeTexImage")
    return setup(t, image=im, extension=extension, interpolation=interpolation)

SAND: Final[Point] = (0.62, 0.53, 0.37)
GRASS: Final[Point] = (0.050, 0.075, 0.045)
STONE: Final[Point] = (0.20, 0.165, 0.115)

def _times(c: Point, k: float) -> Point:
    return c[0] * k, c[1] * k, c[2] * k

def group() -> bpy.types.ShaderNodeTree:
    """node group EmpSea: (slope x, slope y, foam, churn: extra slopes and foam of a wake) -> Shader"""
    if made := find(bpy.data.node_groups, "EmpSea"):
        return exact(made, bpy.types.ShaderNodeTree)

    cc = empire_base.CC
    t_ = tiles()
    g = bl.shader_group("EmpSea")
    for k in ("sx", "sy", "foam", "churn"):
        _ = plug(g, k, "NodeSocketFloat")
    _ = plug(g, "Shader", "NodeSocketShader", "OUTPUT")
    a = empire_base.G(g)
    gi = g.nodes.new("NodeGroupInput").outputs
    go = g.nodes.new("NodeGroupOutput")
    m, ss, mix = a.m, a.ss, a.mix

    def add(p: Term, q: Term, *more: Term) -> bpy.types.NodeSocket:
        return m("ADD", p, add(q, *more) if more else q)

    def mul(p: Term, q: Term, *more: Term) -> bpy.types.NodeSocket:
        return m("MULTIPLY", p, mul(q, *more) if more else q)

    def sub(p: Term, q: Term) -> bpy.types.NodeSocket:
        return m("SUBTRACT", p, q)

    def mx(p: Term, q: Term) -> bpy.types.NodeSocket:
        return m("MAXIMUM", p, q)

    def mn(p: Term, q: Term) -> bpy.types.NodeSocket:
        return m("MINIMUM", p, q)

    geo = a.geo()
    ps = geo["Position"]
    vs = geo["Incoming"]
    x, y, _ = a.xyz(ps)
    xr, yr = sub(x, float(cc[0])), sub(y, float(cc[1]))
    cd = g.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    t = g.nodes.new("ShaderNodeValue")
    empire_base.follow(t.outputs[0], "wt")
    ts = t.outputs[0]
    if "clear" not in empire_base.ctl():
        # 0: as everywhere ; 1 (S24 over the canal): the water between the quays is lit from within, clear turquoise,
        # and mirrors less of the pale stone
        empire_base.ctl()["clear"] = 0.0
    cv = g.nodes.new("ShaderNodeValue")
    empire_base.follow(cv.outputs[0], "clear")

    def tex(im: bpy.types.Image, u: Term, v: Term, ext: str = "REPEAT", interp: str = "Linear") -> bpy.types.Node:
        n = _picture(g, im, ext, interp)
        connect(g, a.comb(u, v, 0.0), n.inputs[0])
        return n

    def rgba(n: bpy.types.Node) -> list[bpy.types.NodeSocket]:
        s = g.nodes.new("ShaderNodeSeparateColor")
        connect(g, n.outputs[0], s.inputs[0])
        return [*s.outputs, n.outputs[1]]

    big = a.noise(a.comb(xr, yr, mul(ts, 2.2)), 1 / 210.0, 3, 0.55)
    slow = a.noise(a.comb(xr, yr, 17.0), 1 / 330.0, 2, 0.5)
    wx = mul(sub(slow, 0.5), 34.0)
    wy = mul(sub(big, 0.5), 26.0)  # the tiles are bent a little, so that no eye finds the repeat
    fm = tex(floor_map(), add(m("DIVIDE", xr, 2 * HALF), 0.5), add(m("DIVIDE", yr, 2 * HALF), 0.5), "EXTEND", "Cubic")
    sd, dep, opn, _ = rgba(fm)
    dm = mul(sd, 80.0)
    depth = mul(dep, 32.0)
    gust = ss(big, 0.36, 0.64)
    # ---- surface
    a_all = seq(g, t_ + "/a_000.exr", "sea_a")
    connect(
        nt=g,
        a=a.comb(m("DIVIDE", add(x, wx), ocean.TILE_A), m("DIVIDE", add(y, wy), ocean.TILE_A), 0.0),
        b=a_all.inputs[0],
    )
    ax, ay, ah, af = rgba(a_all)
    bs = seq(g, t_ + "/b_000.exr", "sea_b")
    connect(g, a.comb(m("DIVIDE", x, ocean.TILE_B), m("DIVIDE", y, ocean.TILE_B), 0.0), bs.inputs[0])
    bx, by, bh, _bc = rgba(bs)
    kb = mul(ss(cd, 170.0, 900.0, 1.0, 0.0), add(0.45, mul(gust, 0.75)), add(0.45, mul(opn, 0.55)))
    ka = mul(opn, add(0.75, mul(gust, 0.45)))
    sx = add(mul(ax, ka), mul(bx, kb), gi["sx"])
    sy = add(mul(ay, ka), mul(by, kb), gi["sy"])
    # ---- the lanes of S24
    ln = tex(lane_map(), 0.5, m("DIVIDE", sub(add(yr, 2200.0 - 1460.0), 0.0), 580.0), "EXTEND").outputs[0]
    ab = sub(m("ABSOLUTE", sub(xr, a.xyz(ln)[0])), 4.2)
    tp = add(GUST.f0 / 24.0, mul(sub(yr, GUST.y0 - 2200.0), 1 / (GUST.v * 24.0)))
    age = sub(ts, tp)
    along = mul(
        ss(yr, GUST.y0 - 2204.0, GUST.y0 - 2192.0),
        ss(yr, GUST.y1 - 2200.0, GUST.y1 - 2212.0),
        m("GREATER_THAN", age, 0.0),
        m("LESS_THAN", age, 16.0),
    )
    a0 = mx(age, 0.0)
    mid = mul(sub(1.0, m("EXPONENT", mul(a0, -1.6))), 7.6)
    wd = add(0.5, mul(sub(1.0, m("EXPONENT", mul(a0, -1.2))), 4.4))
    u = m("DIVIDE", sub(ab, mid), wd)
    lane = mul(m("EXPONENT", mul(mul(u, u), -1.0)), m("EXPONENT", mul(a0, -0.26)), along)
    vph = mul(sub(ab, mul(a0, 3.4)), 2.1)
    vw = mul(m("SINE", vph), m("EXPONENT", mul(a0, -0.7)), along, ss(ab, -3.0, 1.0), ss(ab, 16.0, 6.0), 0.20)
    sx = add(sx, mul(vw, m("SIGN", xr)))
    cl = mul(cv.outputs[0], ss(opn, 0.92, 0.60), ss(yr, -215.0, -250.0))
    lane = mul(lane, sub(1.0, mul(cl, 0.78)))
    # ---- light and shade on it
    vx, vy, vz = a.xyz(vs)
    vz = mx(vz, 0.02)
    lost = sub(1.0, ss(cd, 170.0, 900.0, 1.0, 0.0))
    # far away only the sides of the waves that lean towards us are seen: they mirror the blue higher up, not the pale
    # horizon
    lean = mul(lost, 0.15)
    nr = a.v("NORMALIZE", a.comb(add(mul(sx, -1.0), mul(vx, lean)), add(mul(sy, -1.0), mul(vy, lean)), 1.0))
    rough = mn(add(0.045, mul(lost, 0.16), mul(ss(cd, 1200.0, 6000.0), 0.10), mul(gust, lost, 0.05)), 0.36)
    k = m("DIVIDE", 0.75, m("SQRT", add(0.4375, mul(vz, vz, 0.5625))))
    bend = mul(depth, k)
    dxs = mul(-1.0, vx, bend)
    dys = mul(-1.0, vy, bend)
    fx_ = add(x, mul(sx, depth, -0.28), dxs)
    fy_ = add(y, mul(sy, depth, -0.28), dys)  # where the bent ray meets the floor
    path = mul(depth, add(m("DIVIDE", 1.0, m("SQRT", sub(1.0, mul(sub(1.0, mul(vz, vz)), 0.5625)))), 1.36))
    n1 = a.noise(a.comb(fx_, fy_, 0.0), 1 / 19.0, 5, 0.62)
    n2 = a.noise(a.comb(fx_, fy_, 5.0), 1 / 3.1, 4, 0.6)
    n3 = a.noise(a.comb(fx_, fy_, 9.0), 1 / 0.75, 3, 0.55)
    near = ss(cd, 60.0, 420.0, 1.0, 0.0)
    grass = mul(ss(add(n1, mul(sub(n2, 0.5), 0.22), mul(ss(depth, 2.0, 9.0), 0.20)), 0.53, 0.575), ss(depth, 1.3, 3.0))
    rock = mul(ss(add(n2, mul(sub(n1, 0.5), -0.7), mul(ss(dm, 9.0, 1.0), 0.20)), 0.60, 0.66), ss(depth, 14.0, 5.0))
    sand = mix(ss(n3, 0.3, 0.7), _times(SAND, 0.82), _times(SAND, 1.12))
    fl = mix(grass, sand, mix(n3, _times(GRASS, 0.6), _times(GRASS, 1.5)))
    fl = mix(rock, fl, mix(n3, _times(STONE, 0.45), _times(STONE, 1.5)))
    b2 = seq(g, t_ + "/b_000.exr", "sea_b")
    connect(g, a.comb(m("DIVIDE", fx_, ocean.TILE_B * 1.25), m("DIVIDE", fy_, ocean.TILE_B * 1.25), 0.0), b2.inputs[0])
    ca = mul(sub(mul(b2.outputs[1], 4.0), 1.0), ss(depth, 0.2, 1.2), ss(depth, 11.0, 3.5), near, 0.62)
    lit = mx(add(1.0, ca), 0.15)
    red, green, blue = (m("EXPONENT", mul(path, -q)) for q in (0.215, 0.0400, 0.0225))
    tr = a.comb(red, green, blue)
    down = a.v("SCALE", a.v("MULTIPLY", fl, tr), lit)
    inv = sub(1.0, blue)
    deep = mix(ss(big, 0.35, 0.68), (0.0030, 0.0290, 0.1020), (0.0052, 0.0480, 0.1560))
    body = a.v("ADD", down, a.v("SCALE", deep, inv))
    peak = mul(ss(add(ah, mul(bh, 1.5)), 0.10, 0.85), ka)
    body = a.v("ADD", body, a.v("SCALE", (0.004, 0.070, 0.075), peak))  # the light that comes through the crests
    # ---- foam
    lace = rgba(
        tex(
            im=still(ocean.extra("lace"), "sea_lace"),
            u=m("DIVIDE", add(x, mul(ax, 3.0), mul(ts, 0.25)), ocean.TILE_L),
            v=m("DIVIDE", add(y, mul(ay, 3.0)), ocean.TILE_L),
        )
    )
    lc = add(mul(lace[0], ss(cd, 30.0, 160.0, 0.60, 1.0)), mul(lace[1], ss(cd, 30.0, 160.0, 0.40, 0.0)))
    br = m("SINE", add(mul(ts, 1.45), mul(n_ := a.noise(a.comb(xr, yr, 3.0), 1 / 23.0, 2), 24.0)))
    dq = mx(sub(dm, 1.0), 0.0)
    w1 = add(0.40, mul(n_, 1.3), mul(add(br, 1.0), 0.50, add(0.5, opn)))
    wash = m("EXPONENT", mul(m("POWER", m("DIVIDE", dq, w1), 2.0), -1.0))
    ph = m("FRACT", add(mul(dm, 0.115), mul(ts, -0.16), mul(n_, 3.6)))
    strip = mul(
        ss(ph, 0.0, 0.08),
        ss(ph, 0.36, 0.10),
        m("EXPONENT", mul(dq, -0.115)),
        ss(dq, 0.5, 2.0),
        add(0.45, mul(opn, 0.55)),
        ss(n1, 0.34, 0.58),
    )
    expo = ss(opn, 0.52, 0.86)
    wc = add(0.8, mul(expo, add(0.9, mul(n_, 6.5)), add(0.70, mul(br, 0.30))))
    # where the open sea reaches the stone it breaks: a torn collar, metres wide, that breathes ; further out old
    # foam, a thin net that rides on the swell (.13)
    surf = mul(m("EXPONENT", mul(m("DIVIDE", dq, wc), -1.15)), expo, ss(n2, 0.25, 0.65, 0.30, 1.0))
    caps = mul(
        ss(af, 0.30, 1.0), ss(gust, 0.25, 0.95, 0.10, 1.0), ss(opn, 0.60, 1.0), ss(cd, 500.0, 2000.0, 0.80, 0.20)
    )
    d = mn(
        p=add(
            mx(mul(wash, sub(0.92, mul(expo, 0.30))), mul(surf, 0.58)),
            mul(strip, 0.70),
            caps,
            mul(expo, ss(slow, 0.36, 0.60), ss(cd, 650.0, 180.0), 0.13),
            mul(lane, 0.55),
            gi["foam"],
        ),
        q=1.0,
    )
    soft = ss(cd, 260.0, 1100.0)
    cut = ss(sub(d, lc), -0.02, 0.10)
    cut = mul(cut, ss(d, 0.015, 0.07))
    fo = add(mul(cut, sub(1.0, soft)), mul(d, d, add(1.10, mul(d, -0.30)), soft))
    fo = mn(fo, 0.97)
    milk = mn(add(mul(d, 0.55), mul(lane, 0.35), mul(m("EXPONENT", mul(dq, -0.13)), expo, 0.42), gi["churn"]), 1.0)
    body = mix(mul(milk, 0.75), body, (0.085, 0.330, 0.345))
    rough = mx(rough, mul(milk, 0.30))  # air under the surface turns the water pale green
    body = mix(
        f=mul(cl, 0.66),
        a=body,
        b=mix(ss(add(mul(big, 0.55), mul(n1, 0.45)), 0.34, 0.66), (0.006, 0.205, 0.262), (0.020, 0.405, 0.395)),
    )
    # ---- sun glitter: facets that stand just right; a soft field towards the light (north-west), sparse elsewhere
    gx, gy = add(mul(ax, ka), mul(bx, kb, 0.8)), add(mul(ay, ka), mul(by, kb, 0.8))
    field = ss(a.v("DOT_PRODUCT", a.v("NORMALIZE", a.comb(vx, vy, 0.0)), (0.62, -0.785, 0.0), out=1), -0.25, 1.0)
    far = ss(cd, 250.0, 1100.0)
    tx, ty = mul(ss(far, 0.0, 1.0, 0.19, 0.115), -0.62), mul(ss(far, 0.0, 1.0, 0.19, 0.115), 0.785)
    q1, q2 = sub(gx, tx), sub(gy, ty)
    gl = m(
        "EXPONENT",
        mul(add(mul(q1, q1), mul(q2, q2)), m("DIVIDE", -1.0, m("POWER", ss(far, 0.0, 1.0, 0.030, 0.021), 2.0))),
    )
    gl = mul(
        gl,
        add(0.12, mul(field, 0.88)),
        add(0.30, mul(gust, 0.9)),
        sub(1.0, fo),
        ss(cd, 3000.0, 700.0, 0.22, 1.0),
        m("MAXIMUM", g.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], 0.0),
    )
    b = add_node(g, "ShaderNodeBsdfPrincipled")
    connect(g, body, b.inputs["Base Color"])
    connect(g, nr, b.inputs["Normal"])
    connect(g, rough, b.inputs["Roughness"])
    put(b.inputs["IOR"], 1.333)
    connect(g, sub(0.5, mul(cl, 0.34)), b.inputs["Specular IOR Level"])
    connect(g, body, b.inputs["Emission Color"])
    put(b.inputs["Emission Strength"], 0.17)
    wh = mix(ss(sub(d, lc), 0.0, 0.35), (0.60, 0.76, 0.74), (0.93, 0.90, 0.80))
    df = add_node(g, "ShaderNodeBsdfDiffuse")
    connect(g, wh, df.inputs[0])
    connect(g, a.v("NORMALIZE", a.comb(mul(sx, -2.2), mul(sy, -2.2), 1.0)), df.inputs["Normal"])
    ms = add_node(g, "ShaderNodeMixShader")
    connect(g, fo, ms.inputs[0])
    connect(g, b.outputs[0], ms.inputs[1])
    connect(g, df.outputs[0], ms.inputs[2])
    em = add_node(g, "ShaderNodeEmission")
    put(em.inputs[0], (1.0, 0.88, 0.70, 1))
    connect(g, mul(gl, 4.6), em.inputs[1])
    ad = add_node(g, "ShaderNodeAddShader")
    connect(g, ms.outputs[0], ad.inputs[0])
    connect(g, em.outputs[0], ad.inputs[1])
    connect(g, ad.outputs[0], go.inputs[0])
    return g

def material(name: str, wake: bool = False) -> bpy.types.Material:
    if made := find(bpy.data.materials, name):
        return made
    m, nt, out = new_mat(name)
    n = nt.nodes.new("ShaderNodeGroup")
    _ = setup(n, node_tree=group())
    if wake:  # card behind a boat, x forward in object space
        a = empire_base.G(nt)
        o = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        x, y, _ = a.xyz(o)
        t = _picture(nt, still(ocean.extra("wake"), "sea_wake"), "CLIP")
        connect(
            nt=nt,
            a=a.comb(
                x=a.m("ADD", a.m("DIVIDE", a.m("SUBTRACT", x, 12.0), ocean.WAKE_L), 1.0),
                y=a.m("ADD", a.m("DIVIDE", y, ocean.WAKE_W), 0.5),
                z=0,
            ),
            b=t.inputs[0],
        )
        s = nt.nodes.new("ShaderNodeSeparateColor")
        connect(nt, t.outputs[0], s.inputs[0])
        r = nt.nodes.new("ShaderNodeVectorTransform")
        _ = setup(r, vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD")
        connect(nt, a.comb(s.outputs[0], s.outputs[1], 0), r.inputs[0])
        sx, sy, _ = a.xyz(r.outputs[0])
        connect(nt, sx, n.inputs["sx"])
        connect(nt, sy, n.inputs["sy"])
        connect(
            nt=nt,
            a=a.m("ADD", a.m("MULTIPLY", s.outputs[2], 0.66), a.m("MULTIPLY", t.outputs[1], 0.50)),
            b=n.inputs["foam"],
        )
        connect(nt, a.m("MULTIPLY", s.outputs[2], 0.8), n.inputs["churn"])
    empire_base.finish(nt, out, n.outputs[0])
    material_cycles(m).emission_sampling = "NONE"
    return m

def rock_material() -> bpy.types.Material:
    if made := find(bpy.data.materials, "emp_rock"):
        return made
    m, nt, o = new_mat("emp_rock")
    a = empire_base.G(nt)
    p = a.geo()["Position"]
    _ = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    tc = a.v("ADD", p, (0, 0, -float(empire_base.CC[2])))
    _x, _y, z = a.xyz(tc)
    n1 = a.noise(p, 0.9, 5, 0.62)
    n2 = a.noise(p, 5.0, 4, 0.6)
    h = a.m("ADD", z, a.m("MULTIPLY", a.m("SUBTRACT", n1, 0.5), 1.1))
    c = a.mix(a.ss(n1, 0.3, 0.7), (0.27, 0.225, 0.170), (0.52, 0.45, 0.355))
    c = a.mix(a.m("MULTIPLY", a.ss(n2, 0.45, 0.7), 0.35), c, (0.16, 0.13, 0.10))
    c = a.mix(a.ss(h, 1.05, 0.45), c, (0.070, 0.066, 0.048))
    c = a.mix(a.ss(h, 0.42, 0.12), c, (0.045, 0.060, 0.022))
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    connect(nt, c, b.inputs["Base Color"])
    connect(nt, a.ss(h, 0.4, 1.2, 0.22, 0.85), b.inputs["Roughness"])
    bu = add_node(nt, "ShaderNodeBump")
    put(bu.inputs["Distance"], 0.35)
    put(bu.inputs["Strength"], 0.9)
    connect(nt, a.m("ADD", n1, a.m("MULTIPLY", n2, 0.35)), bu.inputs["Height"])
    connect(nt, bu.outputs[0], b.inputs["Normal"])
    empire_base.finish(nt, o, b.outputs[0])
    material_cycles(m).emission_sampling = "NONE"
    return m

def rock_mesh(i: int) -> bpy.types.Mesh:
    if made := find(bpy.data.meshes, f"emp_rock{i}"):
        return made
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)
    o = Vector((i * 7.3, i * 3.1, 1.7))
    for v in bm.verts:
        p = v.co.copy()
        d = 1 + 0.42 * noise.noise(p * 1.1 + o) + 0.20 * noise.noise(p * 2.6 + o) + 0.09 * noise.noise(p * 6.0 + o)
        q = p * d
        v.co = Vector((q.x, q.y, q.z if q.z > -0.3 else -0.3 + (q.z + 0.3) * 0.3))
    me = bpy.data.meshes.new(f"emp_rock{i}")
    bm.to_mesh(me)
    bm.free()
    fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(rock_material())
    return me

# ---------------------------------------------------------------- boats under way
class Boat(NamedTuple):
    """canal: 15 degrees each, 0 = grand canal in the south, counted towards the east; r: radius at world time 87 s,
    off: metres off the axis, to: +1 = towards the city, model: which of the boats"""

    canal: int
    r: float
    off: float
    to: int
    model: int

FLEET: Final[tuple[Boat, ...]] = (
    Boat(1, 905, -9, -1, 0),
    Boat(1, 1120, 16, 1, 1),
    Boat(2, 1015, 6, 1, 2),
    Boat(3, 930, -8, 1, 0),
    Boat(22, 890, 8, 1, 1),
    Boat(23, 960, -13, -1, 0),
    Boat(23, 1180, 20, 1, 2),
    Boat(21, 1000, 5, -1, 0),
    Boat(20, 930, -7, 1, 1),
    Boat(4, 1010, 8, -1, 2),
    Boat(6, 960, -6, 1, 0),
    Boat(9, 1040, 9, -1, 1),
    Boat(12, 980, -8, 1, 2),
    Boat(15, 1020, 7, -1, 0),
    Boat(18, 960, -8, 1, 1),
)

def fleet(sea: bpy.types.Object) -> list[bpy.types.Object]:
    out: list[bpy.types.Object] = []
    mt = material("emp_wake", True)
    x1 = 12.0
    x0 = x1 - ocean.WAKE_L
    w = ocean.WAKE_W / 2
    card = bpy.data.meshes.new("wake")
    card.from_pydata([(x0, -w, 0), (x1, -w, 0), (x1, w, 0), (x0, w, 0)], [], [(0, 1, 2, 3)])
    card.materials.append(mt)
    hull: dict[int, bpy.types.Mesh] = {}
    for i, (k, r, off, to, v) in enumerate(FLEET):
        a = k * 2 * empire_city.PH
        u = np.array([math.sin(a), -math.cos(a)])
        s = np.array([math.cos(a), math.sin(a)])
        d = -u * to
        sp = 4.6 * (0.92 + 0.05 * (i % 4))
        p = u * r + s * off
        t = np.linspace(-4, 33, 60)[:, None]
        way = p + d * sp * t
        if empire_city.land(way[:, 0], way[:, 1], margin=4.0).any():
            say("SEA boat", i, "would run aground, left out")
            continue
        e = bpy.data.objects.new(f"felucca{i}", None)
        scene().collection.objects.link(e)
        e.parent = sea
        e.rotation_euler = (0, 0, math.atan2(d[1], d[0]))
        for q in (0, 1):
            dr = driver(e, "location", q)
            vr = dr.variables.new()
            vr.name = "v"
            vr.type = "SINGLE_PROP"
            vr.targets[0].id = empire_base.ctl()
            vr.targets[0].data_path = '["wt"]'
            dr.expression = f"{p[q]:.4f}+{d[q] * sp:.5f}*(v-87)"
        if v not in hull:
            hull[v] = empire_mats.mesh_from(empire_city.tp(f"boa:{v}"), f"emp_boat{v}")
        b = empire_base.put(f"boat{i}", hull[v], (0, 0, -0.12), parent=e)
        c = empire_base.put(f"wake{i}", card, (0, 0, 0.035 + 0.004 * i), parent=e)
        c.visible_shadow = False
        out += [b, c]
    return out

def build(size: float = 160000, name: str = "EmpireSea", boats: bool = True, rocks: bool = True) -> bpy.types.Object:
    t = time.time()
    me = bpy.data.meshes.new(name)
    h = size / 2
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    o = empire_base.put(name, me, (empire_base.CC[0], empire_base.CC[1], 0))
    me.materials.append(material("emp_sea"))
    if rocks:
        for i, (x, y, rad, hh, tu, v) in enumerate(boulders()):
            _ = empire_base.put(f"rock{i}", rock_mesh(int(v)), (x, y, -0.10 * rad), tu, (rad, rad * 0.82, hh), parent=o)
    if boats:
        _ = fleet(o)
    say(f"SEA {time.time() - t:.1f} s")
    return o
