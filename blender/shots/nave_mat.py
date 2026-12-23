from __future__ import annotations

import math
from typing import Final, final

from blender.shots import nave_tex
from blender.shots.ndsl import Arg, G, Num, X, lin, shader
from common.bl import material_cycles, put, setup

import bpy

type Colour = tuple[float, float, float]

_PATHS: Final[dict[str, str]] = {}

def _measured(path: str) -> bpy.types.Image:
    """a picture whose numbers are no colours"""
    im = bpy.data.images.load(path, check_existing=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    return im

def tile(name: str) -> bpy.types.Image:
    if not _PATHS:
        _PATHS.update(nave_tex.ensure())
    im = _measured(_PATHS[name])
    im.alpha_mode = "CHANNEL_PACKED"
    return im

def img4(g: G, name: str, vec: X, interp: str = "Linear", ext: str = "REPEAT") -> list[X]:
    """-> R, G, B, A of a tile at uv = vec (tiles, not metres)"""
    n = g.node("ShaderNodeTexImage", image=tile(name), interpolation=interp, extension=ext)
    g.put(n.inputs[0], vec)
    s = g.node("ShaderNodeSeparateColor")
    _ = g.link(n.outputs[0], s.inputs[0])
    return [X(g, o) for o in s.outputs[:3]] + [X(g, n.outputs["Alpha"])]

def at(g: G, k: str, kind: str = "GEOMETRY") -> X:
    return g.attr(k, out=2, kind=kind)  # a number

def fp(g: G) -> X:
    """size of one picture pixel in metres at this point"""
    if "fp" not in g.known:

        def a(k: str) -> X:
            return at(g, k, "VIEW_LAYER")

        g.known["fp"] = g.cam() * (
            36.0 / (a("camera.data.lens") * a("render.resolution_x") * a("render.resolution_percentage") * 0.01)
        )
    return g.known["fp"]

def wn(g: G, a: Num, b: Num = 0.0, c: Num = 0.0) -> list[X]:
    """three random numbers from up to three numbers"""
    n = g.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    g.put(n.inputs["Vector"], g.xyz(a, b, c))
    s = g.node("ShaderNodeSeparateColor")
    _ = g.link(n.outputs["Color"], s.inputs[0])
    return [X(g, o) for o in s.outputs[:3]]

def cn(g: G, p: Arg, detail: int = 3, rough: float = 0.55) -> tuple[X, X]:
    """two independent noises for the price of one node"""
    n = g.node("ShaderNodeTexNoise", noise_dimensions="3D")
    g.put(n.inputs["Vector"], p)
    put(n.inputs["Scale"], 1.0)
    put(n.inputs["Detail"], detail)
    put(n.inputs["Roughness"], rough)
    s = g.node("ShaderNodeSeparateColor")
    _ = g.link(n.outputs["Color"], s.inputs[0])
    return X(g, n.outputs[0]), X(g, s.outputs[1])

def rand(g: G) -> X:
    if "rnd" not in g.known:
        g.known["rnd"] = X(g, g.node("ShaderNodeObjectInfo").outputs["Random"])
    return g.known["rnd"]

def prop(g: G, k: str) -> X:
    return at(g, k, "OBJECT")

def tint(g: G, c: Arg, k: Colour, f: Num) -> X:
    """c multiplied by the colour k, as far as f"""
    return g.mix(c, g.vm("MULTIPLY", c, k), f, "VECTOR")

def bumpm(g: G, h: Num) -> X:
    """height in metres -> normal"""
    n = g.node("ShaderNodeBump")
    put(n.inputs["Strength"], 1.0)
    put(n.inputs["Distance"], 1.0)
    g.put(n.inputs["Height"], h)
    return X(g, n.outputs[0])

def principled(g: G, **k: Arg) -> X:
    b = g.node("ShaderNodeBsdfPrincipled")
    for a, v in k.items():
        g.put(b.inputs[a.replace("_", " ")], v)
    return X(g, b.outputs[0])

def linear3(h: str) -> Colour:
    r, g, b, _ = lin(h)
    return r, g, b

@final
class Place:
    """where on the building this point is"""

    def __init__(self, g: G) -> None:
        a, b = g.attr("A", out="Vector"), g.attr("B", out="Vector")
        self.jd, self.cv, self.ed = g.sep(a)
        self.dl, self.hz, self.ch = g.sep(b)
        self.bid: X = at(g, "bid")
        self.uv: X = g.call("ShaderNodeUVMap")
        self.at: X = g.tc("Object")
        self.rnd: X = rand(g)
        self.r: list[X] = wn(g, self.bid * 91.7, self.rnd * 53.1, 1.7)
        self.q: list[X] = wn(g, self.bid * 37.3, self.rnd * 71.9, 8.3)
        self.own: X = self.at + g.xyz(self.rnd * 37.0, self.rnd * 11.0, self.rnd * 23.0)

# ---------------------------------------------------------------- limestone
CREAM: Final[tuple[str, str, str, str]] = (
    "#DDCEB8",
    "#F1E8D9",
    "#D0C9BE",
    "#DEC6A4",
)  # two beds of the same quarry, a grey one, an ochre one

def limestone(
    name: str,
    cols: tuple[str, str, str, str] = CREAM,
    soot: Colour | None = (25.0, 50.0, 0.55),
    damp: float = 3.3,
    wet: bool = True,
    streak: float = 1.0,
    value: float = 1.0,
    cell: bool = False,
) -> bpy.types.Material:
    """cell: the four sided stones of the vault, their joints come from a second uv map. damp: height of the tide line
    over the sea"""
    _m, g, done = shader(name)
    ws = Place(g)
    px = fp(g)
    fine = g.step(0.017, 0.0045, px)
    mid = g.step(0.10, 0.03, px)
    sg = g.m("SIGN", ws.q[1] - 0.5)
    u, v, _ = g.sep(ws.uv)
    q = g.xyz(u * sg * (1 / 4.096) + ws.r[0] * 7.31, v * (1 / 4.096) + ws.r[1] * 5.17, 0.0)
    h, al, wa, di = img4(g, "lime", q)
    c = g.mix(linear3(cols[0]), linear3(cols[1]), ws.r[2])
    c = g.mix(c, linear3(cols[2]), g.step(0.66, 0.92, ws.q[0]) * 0.85)
    c = g.mix(c, linear3(cols[3]), g.step(0.74, 0.95, ws.q[2]) * 0.75)
    p = ws.own
    big, big2 = cn(g, g.vm("MULTIPLY", p, (0.42, 0.42, 0.24)), 3, 0.55)  # clouds of 1 - 4 m
    val = (0.90 + 0.24 * ws.q[1]) * (0.76 + 0.50 * big) * (1.0 + (al - 1.0) * 1.30) * value
    c = g.scale(c, val)
    c = tint(g, c, (1.06, 0.955, 0.80), g.clamp(wa * 0.42 + (big2 - 0.40) * 0.9))
    # water that runs down from every ledge: dark lines, here and there a white one of lime
    s1, s2 = cn(g, g.vm("MULTIPLY", p, (2.7, 2.7, 0.060)), 4, 0.62)
    run = g.exp(ws.dl * -0.20)
    if streak:
        k = g.step(0.50, 0.74, s1) * (0.18 + 0.82 * run) * streak
        c = tint(g, c, (0.50, 0.46, 0.415), k * 0.64)
        c = g.mix(c, (0.72, 0.69, 0.63), g.step(0.64, 0.76, s2) * run * 0.38 * streak)
    # joints: open, dark, stained; a few are pointed with pale mortar
    if cell:
        e = g.call("ShaderNodeUVMap", uv_map="cell")
        a, b, _ = g.sep(e)
        sz = g.attr("sz", out="Vector")
        sx, sy, _ = g.sep(sz)
        jd = g.min(g.min(a, 1.0 - a) * sx, g.min(b, 1.0 - b) * sy)
    else:
        x_, y_, _ = g.sep(ws.at)
        # the flat top of a pier is laid in four stones
        jd = g.min(
            a=ws.jd,
            b=g.mix(
                a=9.0,
                b=g.min(g.abs(x_ - 0.07), g.abs(y_ + 0.05)),
                f=g.step(0.90, 0.96, g.sep(g.geo("True Normal"))[2]) * g.step(43.5, 43.9, ws.hz),
            ),
        )
    jw = g.max(0.013, px * 0.75)
    jl = g.step(jw * 1.5, jw * 0.25, jd - di * 0.012) * g.clamp(0.020 / (px + 1e-5), 0.30, 1.0)
    st = g.exp(jd * -7.5) * (0.25 + 0.75 * g.step(0.35, 0.70, s1))
    c = tint(g, c, (0.60, 0.52, 0.44), st * 0.55)
    c = g.mix(
        c, g.mix(linear3("#3A2C22"), linear3("#B9AB97"), g.step(0.80, 0.84, ws.r[0] + 0.25 * big), "VECTOR"), jl * 0.82
    )
    ch = g.max(ws.ch, g.step(0.70, 0.86, ws.ed * 0.42 + big2 * 0.72))
    h0 = g.step(0.015, 0.003, jd) * -0.006 - ch * 0.004
    # hollows keep their dirt, edges are rubbed clean, broken stone is pale
    dirt = g.clamp(ws.cv * ws.cv * 0.62 * (0.55 + 0.9 * big) + di * 0.60 * mid)
    c = tint(g, c, (0.47, 0.415, 0.36), dirt)
    c = g.mix(c, g.vm("ADD", g.scale(c, 1.16), (0.018, 0.016, 0.012)), ws.ed * (0.35 + 0.65 * big2))
    c = g.mix(c, g.scale(linear3("#EADFCF"), 0.55 + 0.45 * al), ch * 0.50)
    # soot of a thousand candles, thickest where the air stands
    if soot:
        k = g.clamp(g.step(soot[0], soot[1], ws.hz) * (0.45 + 1.1 * big2) * soot[2])
        c = tint(g, c, (0.37, 0.325, 0.29), k)
    # the foot stood in the sea: damp, salt, weed
    ro = 0.84 - 0.10 * ws.ed + 0.10 * (al - 1.0) * -1.0
    if damp:
        hh = ws.hz + (big - 0.5) * 2.6 + (s1 - 0.5) * 0.8
        wetf = g.step(damp + 0.15, damp - 0.55, hh)
        c = tint(g, c, (0.60, 0.56, 0.505), wetf * 0.80)
        c = tint(g, c, (0.86, 0.95, 0.76), g.step(damp * 0.62, damp * 0.2, hh) * 0.45)
        d1 = (hh - damp - 0.18) * (1 / 0.15)
        d2 = (hh - damp * 0.66) * (1 / 0.10)
        cr = (g.exp(d1 * d1 * -1.0) + g.exp(d2 * d2 * -1.0) * 0.55) * g.step(0.34, 0.62, s2 + (al - 1.0) * 0.8)
        c = g.mix(c, (0.74, 0.715, 0.67), cr * 0.62)
        ro = ro - 0.24 * wetf + 0.10 * cr
    hs = (h * 0.00115 + h0) * fine
    spec = 0.30
    if wet:  # wet pores: the colour goes towards its own square (Naughty Dog's wetness; porosity .52)
        w = prop(g, "wet")
        k = g.clamp(w * 1.7 - g.step(0.35, 0.75, s1) * 0.9 * (1.0 - w))
        f = g.frame()
        riv = g.noise(g.vm("ADD", g.vm("MULTIPLY", p, (6.5, 6.5, 0.55)), g.xyz(0.0, 0.0, f * 0.10)), 1.0, 3, 0.55)
        wash = g.step(0.86, 0.97, w) * g.step(0.50, 0.68, riv + (s1 - 0.5) * 0.35)
        c = g.mix(c, g.vm("MULTIPLY", c, c), k * 0.52, "VECTOR")
        c = g.mix(c, (0.66, 0.64, 0.60), wash * 0.70)
        film = g.step(0.44, 0.60, riv)  # the first second out of the sea: white water runs down the hollows
        ro = g.mix(ro, 0.30 - 0.20 * film, k)
        hs = hs * (1.0 - 0.55 * k) + riv * k * 0.0042 * g.step(0.05, 0.012, px)
        spec = 0.30 + 0.30 * k
    nz = bumpm(g, hs)
    b = principled(
        g=g, Base_Color=c, Roughness=g.clamp(ro, 0.06, 0.98), Diffuse_Roughness=0.65, Specular_IOR_Level=spec, Normal=nz
    )
    return done(b)

# ---------------------------------------------------------------- gold
def gilt_parts(
    g: G,
    w: Place,
    wear: float = 0.15,
    base: str = "#E2B062",
    under: Colour = (0.20, 0.155, 0.11),
    damp: float = 2.2,
    uvk: float = 1 / 1.024,
    rough: float = 0.30,
) -> tuple[X, X, X, X, X]:
    """gold leaf: squares of a hand's breadth, rubbed through to the red clay at the edges and to the ground beneath
    it where people and water got at it -> colour, metal, roughness, height, bare"""
    u, v, _ = g.sep(w.uv)
    q = g.xyz(u * uvk + w.r[0] * 3.7 + w.rnd * 5.0, v * uvk + w.r[1] * 2.9, 0.0)
    o, to, hh, ro = img4(g, "leaf", q)
    px = fp(g)
    big, big2 = cn(g, g.scale(w.own, 0.85), 3, 0.6)
    th = (
        wear * (0.10 + 3.6 * big * big) * (0.40 + 0.60 * g.step(0.0, 0.4, w.ed))
        + w.ed * 0.10 * g.step(0.46, 0.84, big2)
        + w.ch * 0.5
    )
    if damp:
        th = th + g.step(damp, damp - 1.8, w.hz) * 0.16
    far = g.step(0.010, 0.030, px)
    soft = g.clamp(px * 6.0, 0.03, 0.10)
    bare = g.mix(g.step(th + soft, th - soft, o), g.clamp(th), far)
    rim = g.mix(g.step(th + soft + 0.13, th + soft * 0.5, o) * (1.0 - bare), 0.12, far)
    c = g.scale(linear3(base), to)  # from afar only the mean of the wear is left
    c = tint(g, c, (0.66, 0.50, 0.32), g.clamp(w.cv * 0.65 + g.step(0.56, 0.84, big2) * 0.30))
    c = tint(g, c, (0.88, 0.52, 0.32), rim * 0.50)
    deep = g.mix(g.step(th - 0.03, th - 0.20, o), 0.5, far)
    cl = g.mix(linear3("#6A3620"), under, deep, "VECTOR")
    return (
        g.mix(c, cl, bare, "VECTOR"),
        1.0 - bare,
        g.mix(rough + ro * 1.2 + 0.10 * w.cv, 0.80, bare),
        hh * 0.001 * g.step(0.012, 0.003, px),
        bare,
    )

def gold(
    name: str,
    wear: float = 0.045,
    under: Colour = (0.30, 0.235, 0.165),
    base: str = "#E6B566",
    damp: float = 2.2,
    glow: str = "#FFC27A",
    rough: float = 0.30,
    gl: bool = True,
) -> bpy.types.Material:
    m, g, done = shader(name)
    w = Place(g)
    c, me, ro, h, bare = gilt_parts(g, w, wear, base, under, damp, rough=rough)
    k = (prop(g, "glow") * (1.0 - 0.75 * bare)) if gl else 0.0
    material_cycles(m).emission_sampling = "NONE"
    # a fifth of it diffuse: under a dark vault pure metal would mirror nothing and look like rust
    return done(
        principled(
            g=g,
            Base_Color=c,
            Metallic=me * 0.80,
            Roughness=ro,
            Normal=bumpm(g, h),
            Emission_Color=lin(glow),
            Emission_Strength=k,
        )
    )

# ---------------------------------------------------------------- black stone
def marble_parts(g: G, w: Place, uv: X | None = None, polish: float = 0.15, damp: bool = True) -> tuple[X, X, X, X]:
    uv = uv if uv is not None else w.uv
    u, v, _ = g.sep(uv)
    v1, v2, cl, tr = img4(
        g=g, name="marb", vec=g.xyz(u * (1 / 4.096) + w.r[0] * 3.3 + w.rnd * 2.1, v * (1 / 4.096) + w.r[1] * 4.7, 0.0)
    )
    big, big2 = cn(g, g.scale(w.own, 0.8), 3, 0.6)
    c = g.scale((0.0125, 0.0112, 0.0105), 0.45 + 1.1 * cl)
    c = g.mix(c, linear3("#A8742F"), v1 * 0.55 * (0.5 + 0.5 * cl), "VECTOR")
    c = g.mix(c, (0.34, 0.32, 0.29), v2 * 0.42, "VECTOR")
    br = g.clamp(w.ch + w.ed * g.step(0.50, 0.66, big2) * 0.8)
    c = g.mix(c, g.scale((0.070, 0.064, 0.058), 0.6 + 0.8 * cl), br * 0.85, "VECTOR")
    ro = polish + 0.40 * tr + 0.50 * br
    h = tr * -0.0003
    if damp:
        z = w.hz + (big - 0.5) * 0.8
        sa = (g.exp((z - 0.62) * (z - 0.62) * -26.0) + 0.6 * g.exp((z - 0.30) * (z - 0.30) * -60.0)) * g.step(
            a=0.40, b=0.66, x=big2 + 0.25 * (tr - 0.2)
        )
        c = g.mix(c, (0.21, 0.20, 0.185), sa * 0.42, "VECTOR")
        ro = ro + 0.30 * sa
        ro = ro * g.step(-0.1, 0.45, z, (0.35, 1.0))
    return c, g.clamp(ro, 0.05, 0.9), h, br

def gilding(
    name: str = "W_GOLD",
    base: str = "#E3AE5E",
    wear: float = 0.08,
    glow: str = "#FFB454",
    rough: float = 0.27,
    blade: bool = False,
) -> bpy.types.Material:
    """the same leaf for parts that know nothing about themselves (lines, studs of the window): object coordinates.
    blade: a beaten blade with chased veins, attribute lf = (0 edge .. 1 ridge, metres along, half width in metres)"""
    m, g, done = shader(name)
    p = g.tc("Object")
    os = p + rand(g) * 29.0
    q = g.xyz((p.x + p.y * 0.6) * (1 / 1.024) + rand(g) * 3.0, (p.z + p.y * 0.6) * (1 / 1.024), 0.0)
    o, to, hh, ro = img4(g, "leaf", q)
    px = fp(g)
    big, big2 = cn(g, g.scale(os, 1.1), 4, 0.6)
    th = wear * (0.10 + 3.6 * big * big)
    hh = hh * 0.001 * g.step(0.012, 0.003, px)
    vein = 0.0
    if blade:  # rubbed along the edge and the ridge only; the veins are cut with a chisel, their bottom stays dark
        rv, al, hw = g.sep(g.attr("lf", out="Vector"))
        a, b = (1.0 - rv) * hw, rv * hw
        ph = (al - a * (0.95 + 1.7 * a) + hw * 0.35 + (big2 - 0.5) * 0.05) * (1 / 0.125)
        no = wn(g, g.floor(ph), g.step(0.49, 0.51, g.tc("Object").x * 0.0 + rand(g)), 4.0)
        vw = g.max(0.050 + 0.035 * no[0], px * (0.9 / 0.125))
        vein = (
            g.step(vw, vw * 0.25, g.abs(ph - g.floor(ph) - 0.5))
            * g.step(0.004, 0.030 + 0.05 * no[1], a)
            * g.step(0.004, 0.030 + 0.03 * no[2], b)
            * g.step(0.055, 0.018, px)
            * (0.65 + 0.35 * no[2])
        )
        th = th * 0.22 + (g.step(0.020, 0.003, b) + g.step(0.014, 0.002, a) * 0.7) * (0.05 + 0.22 * big2)
        hh = hh + rv * (1.0 - rv) * hw * 0.34 - vein * 0.0034
    soft = g.clamp(px * 14.0, 0.03, 0.45)
    bare = g.step(th + soft, th - soft, o)
    rim = g.step(th + soft + 0.13, th + soft * 0.5, o) * (1.0 - bare)
    c = tint(g, g.scale(linear3(base), to), (0.60, 0.42, 0.24), g.step(0.50, 0.78, big2) * 0.55)
    c = tint(g, c, (0.90, 0.52, 0.28), rim * 0.55)
    c = g.mix(c, linear3("#7C3A1E"), bare, "VECTOR")
    material_cycles(m).emission_sampling = "NONE"
    if blade:
        c = tint(g, c, (0.34, 0.22, 0.13), vein * 0.80)
    return done(
        principled(
            g=g,
            Base_Color=c,
            Metallic=1.0 - bare,
            Roughness=g.mix(rough + ro * 1.2 + 0.12 * g.step(0.5, 0.8, big2), 0.78, bare),
            Normal=bumpm(g, hh),
            Emission_Color=lin(glow),
            Emission_Strength=prop(g, "glow"),
        )
    )

def black(name: str, polish: float = 0.15) -> bpy.types.Material:
    _m, g, done = shader(name)
    ws = Place(g)
    c, ro, h, br = marble_parts(g, ws, polish=polish)
    w = prop(g, "wet")
    ro = g.mix(ro, 0.07 + 0.10 * br, w * 0.85)
    jw = g.max(0.008, fp(g) * 0.7)
    jl = g.step(jw * 1.5, jw * 0.3, ws.jd)
    c = g.scale(c, 1.0 - 0.7 * jl)
    return done(
        principled(
            g=g, Base_Color=c, Roughness=ro, Normal=bumpm(g, h * g.step(0.010, 0.003, fp(g))), Specular_IOR_Level=0.5
        )
    )

def engraved(name: str, path: str, glow: str = "#FFC27A") -> bpy.types.Material:
    """letters cut into the black stone and gilt"""
    m, g, done = shader(name)
    ws = Place(g)
    p = ws.at
    uv = g.xyz(p.x + p.y, p.z, 0.0)
    c, ro, _h, _br = marble_parts(g, ws, uv=uv)
    n = g.node("ShaderNodeTexImage", interpolation="Cubic")
    _ = setup(n, image=_measured(path))
    g.put(n.inputs[0], ws.uv)
    q = X(g, n.outputs[0])
    s = g.call("ShaderNodeSeparateColor", {0: q})
    u, v, _ = g.sep(uv)
    o, to, _hh, rg = img4(g, "leaf", g.xyz(u * 0.97, v * 0.97, 0.0))
    big, _b = cn(g, g.scale(ws.own, 1.3), 3, 0.6)
    bare = g.step(0.30 * big + 0.06, 0.30 * big - 0.06, o)
    go = tint(g, g.scale(linear3("#E2B062"), to), (0.55, 0.30, 0.16), bare * 0.8)
    w = prop(g, "wet")
    material_cycles(m).emission_sampling = "NONE"
    return done(
        principled(
            g=g,
            Base_Color=g.mix(c, go, s, "VECTOR"),
            Metallic=s * (0.45 - 0.3 * bare),
            Roughness=g.mix(g.mix(ro, 0.08, w * 0.8), 0.46 + rg, s),
            Normal=bumpm(g, s * -0.0025),
            Emission_Color=lin(glow),
            Emission_Strength=s * prop(g, "glow"),
        )
    )

# ---------------------------------------------------------------- the floor and the water on it
def slabs(g: G, p: X) -> tuple[X, list[X], list[X], X, tuple[X, X]]:
    """black slabs 1.625 x 1.25 m in running bond, the same grid for the stone and for the film of water on it ->
    distance to the joint, random numbers of the slab, height of its crooked bed (m), position in the slab"""
    x, y, _ = g.sep(p)
    sy = (y - 11.0) * (1 / 1.25)
    ro = g.floor(sy)
    sx = x * (1 / 1.625) + g.m("FLOORED_MODULO", ro, 2.0) * 0.5
    ix = g.floor(sx)
    fx = sx - ix
    fy = sy - ro
    jd = g.min(g.min(fx, 1.0 - fx) * 1.625, g.min(fy, 1.0 - fy) * 1.25)
    r = wn(g, ix * 3.17, ro * 7.31, 3.0)
    q = wn(g, ix * 5.71, ro * 2.93, 9.0)
    return (
        jd,
        r,
        q,
        ((r[0] - 0.5) * (fx - 0.5) * 1.625 + (r[1] - 0.5) * (fy - 0.5) * 1.25) * 0.0075 + (q[2] - 0.5) * 0.003,
        (fx, fy),
    )

def inlay(g: G, ps: X) -> list[X]:
    """the gold plan at a world position: mask, relief, seam, wear order"""
    x, y, _ = g.sep(ps)
    v = (y - 11.0) * (1 / 15.0)
    a = img4(g, "floor", g.xyz((x + 13.0) * (1 / 26.0), v, 0.0), "Cubic")
    b = img4(g, "aisle", g.xyz(g.m("SIGN", x) * 0.0 + (g.abs(x) - 13.0) * (1 / 15.0), v, 0.0), "Cubic")
    f = g.m("GREATER_THAN", g.abs(x), 13.001)
    return [g.mix(p, q, f) for p, q in zip(a, b)]

def floor(name: str = "C_floor", centre: float = 123.5) -> bpy.types.Material:
    """black wet stone with a map of brass. object properties: front = how far (m) the gold has run from the point of
    ignition, hot = heat of its edge, glow. surge = y of a light that runs down the nave (S07), slit = how strong: the
    brass burns under it and glows behind it"""
    m, g, done = shader(name)
    p = g.geo("Position")
    x, y, _ = g.sep(p)
    px = fp(g)
    gm, re, seam, wo = inlay(g, p)
    jd, r, q, bed, (_fx, _fy) = slabs(g, p)
    front, hot, gl = (prop(g, k) for k in ("front", "hot", "glow"))
    d = g.len((p - (0.0, centre, 0.0)) * (1.0, 1.0, 0.0))
    on = g.step(0.0, 0.8, front - d)
    edge = g.exp((front - d) * -0.16) * on
    v1, v2, cl, tr = img4(g, "marb", g.xyz(x * (1 / 4.096) + r[2] * 7.0, y * (1 / 4.096) + q[0] * 5.0, 0.0))
    big, big2 = cn(g, p * (0.22, 0.22, 0.0), 4, 0.6)
    c = g.scale((0.0365, 0.0330, 0.0315), (0.35 + 1.3 * cl) * (0.30 + 1.4 * q[1] * q[1] + 0.25 * q[1]))
    c = g.mix(c, g.vm("ADD", g.scale(c, 1.0), (0.006, 0.012, 0.011)), g.step(0.82, 0.9, r[1]), "VECTOR")
    c = g.mix(c, linear3("#A8742F"), v1 * 0.32 * (0.4 + 0.6 * cl), "VECTOR")
    c = g.mix(c, (0.30, 0.28, 0.26), v2 * 0.30, "VECTOR")
    c = c + g.scale((0.022, 0.020, 0.018), tr * g.step(0.40, 0.75, big))  # dull where nobody walks
    jw = g.max(0.007, px * 0.7)
    jl = g.step(jw * 1.6, jw * 0.3, jd) * g.clamp(0.014 / (px + 1e-5), 0.35, 1.0)
    c = g.scale(c, 1.0 - 0.85 * jl)
    u = g.xyz(x * 0.97, y * 0.97, 0.0)
    _o, to, hh, rg = img4(g, "leaf", u)
    th = 0.05 + 0.20 * big2 * big2 * 2.0 + 0.10 * g.step(0.03, 0.0, jd)
    bare = g.step(th + 0.05, th - 0.05, wo)
    go = tint(
        g=g,
        c=g.scale(linear3("#DDAA5A"), to * (0.58 + 0.80 * r[0])),
        k=(0.60, 0.44, 0.26),
        f=g.clamp(0.65 * g.step(0.45, 0.75, big) + 0.35 * (1.0 - re)),
    )
    gold_ = gm * (1.0 - bare * 0.93) * on * g.step(jw * 0.8, jw * 2.2, jd, (0.35, 1.0))
    c = g.scale(c, 1.0 - 0.8 * seam * on)
    c = g.mix(c, go, gold_, "VECTOR")
    ro = 0.24 + 0.38 * tr + 0.18 * r[1]
    ro = g.mix(ro, 0.27 + rg * 1.2 + 0.20 * (1.0 - re), gold_)
    h = re * on * 0.0085 - seam * on * 0.0035 - jl * 0.005 + bed + hh * 0.0006 * gold_ - tr * 0.0004
    nb = bumpm(g, h * g.step(0.040, 0.012, px))
    # the metal stands eight millimetres proud: its flank towards the sun shines, the other one is dark
    rim = g.clamp((g.dot(nb, (0.10, 0.52, 0.848)) - 0.848) * 5.0 + 1.0, 0.42, 2.1)
    material_cycles(m).emission_sampling = "NONE"
    return done(
        principled(
            g=g,
            Base_Color=c,
            Metallic=gold_ * 0.78,
            Roughness=g.clamp(ro, 0.08, 0.9),
            Normal=nb,
            Emission_Color=lin("#FFBE72"),
            Emission_Strength=gold_
            * to
            * rim
            * (
                hot * edge * 7.0
                + gl
                + (g.step(-1.0, 2.5, y - prop(g, "surge")) * 0.60 + g.exp(g.abs(y - prop(g, "surge")) * -0.20) * 2.4)
                * prop(g, "slit")
            ),
        )
    )

def film(g: G, p: X, centre: float = 123.5) -> tuple[X, X, X, X]:
    """water that is only a skin on the floor: puddles are mirrors, between them the stone breaks the picture. ->
    roughness of the wet stone, height, how much of all this applies here (0 open sea), stone 1 .. puddle 0.
    Puddles are perfect mirrors and the stone is never smoother than .28: in between Cycles hands the denoiser the
    noisy things in the mirror as if they were detail, and the floor would crawl"""
    x, y, _ = g.sep(p)
    zone = g.step(28.0, 27.9, g.abs(x)) * g.step(11.0, 11.1, y) * g.step(221.0, 220.9, y)
    d = g.len((p - (0.0, centre, 0.0)) * (1.0, 1.0, 0.0))
    k = zone * g.step(0.0, 6.0, prop(g, "front") - d) * prop(g, "film")
    px = fp(g)
    jd, r, q, bed, _ = slabs(g, p)
    gm, re, seam, _wo = inlay(g, p)
    _v1, _v2, cl, tr = img4(g, "marb", g.xyz(x * (1 / 4.096) + r[2] * 7.0, y * (1 / 4.096) + q[0] * 5.0, 0.0))
    lo, _lo2 = cn(g, p * (0.13, 0.13, 0.0), 4, 0.62)
    dry = g.step(
        a=0.43,
        b=0.60,
        x=lo
        + (r[0] - 0.5) * 0.14
        + (cl - 0.5) * 0.10
        + gm * 0.10
        - g.exp(jd * -22.0) * 0.10
        - 0.20 * g.step(6.5, 3.0, g.abs(x)),
    )
    fine = g.step(0.040, 0.010, px)
    ro = 0.285 + 0.16 * tr + 0.06 * r[1]
    h = (
        bed * (0.35 + 0.65 * dry)
        + (re * 0.0045 * gm - seam * 0.002) * (0.25 + 0.75 * dry)
        - g.step(0.016, 0.004, jd) * 0.003 * dry
    ) * fine + tr * -0.0003 * dry * fine
    return ro, h, k, dry

# ---------------------------------------------------------------- cloth
def velvet(name: str, col: str, col2: str, through: float = 0.3, thread: str = "#E2B062") -> bpy.types.Material:
    """heavy silk velvet, 4.6 x 20 m: a damask of matt pile and satin ground, laid gold thread that stands proud,
    rubbed hems, damp along the lower edge. through: light that comes through where it is single"""
    _m, g, done = shader(name)
    uv = g.call("ShaderNodeUVMap")
    u, v, _ = g.sep(uv)
    x = u * 4.6
    y = (1.0 - v) * 20.0
    px = fp(g)
    a, b, h, dm = img4(g, "banner", uv)
    rnd = rand(g)
    qs = g.xyz(x + rnd * 31.0, y + rnd * 17.0, rnd * 9.0)
    big, big2 = cn(g, g.scale(qs, 0.75), 4, 0.6)
    cr, cr2 = cn(g, g.vm("MULTIPLY", qs, (7.0, 2.6, 1.0)), 3, 0.6)
    rib = g.sin(y * (2 * math.pi / 0.0095)) * 0.5 + 0.5
    warp = g.sin(x * (2 * math.pi / 0.0075) + g.floor(y * (1 / 0.0095)) * math.pi) * 0.5 + 0.5
    near = g.step(0.0046, 0.0024, px)
    weave = g.mix(0.5, rib * 0.6 + warp * 0.4, near)
    a_all, bs = linear3(col), linear3(col2)
    pile = g.clamp(1.0 - dm + (big - 0.5) * 0.5)
    base = g.mix(g.scale(a_all, 0.62), g.scale(a_all, 1.28), dm * 0.75 + 0.25 * big2, "VECTOR")
    base = g.scale(base, (0.80 + 0.40 * cr) * (0.82 + 0.36 * weave))
    base = g.mix(base, g.scale(bs, 0.85 + 0.3 * weave), g.clamp(b), "VECTOR")
    e = g.min(u, 1.0 - u) * 4.6
    lo = y - 17.4 - g.abs(u * 2.0 - 1.0) * 1.2
    worn = g.clamp(
        g.step(0.16, 0.0, e + (cr - 0.5) * 0.20) * 0.8
        + g.step(0.0, 2.0, lo + (big - 0.5) * 2.2) * 0.7
        + g.step(0.66, 0.82, big2) * 0.35
    ) * g.step(0.38, 0.62, cr2 + (big - 0.5) * 0.4)
    grey = g.dot(base, (0.3, 0.6, 0.1))
    base = g.mix(
        a=base,
        b=g.scale(g.xyz(grey * 1.5 + 0.012, grey * 1.4 + 0.010, grey * 1.25 + 0.008), 1.0),
        f=worn * 0.45,
        kind="VECTOR",
    )
    wetl = g.step(0.6, 2.4, lo + (big - 0.5) * 2.0)
    base = g.scale(base, 1.0 - 0.42 * wetl)
    fold = g.step(0.78, 0.985, g.abs(g.sep(g.geo("Normal"))[1]))
    # banners hang across the nave: where the cloth turns away the light has further to go through it
    base = g.scale(base, 0.66 + 0.34 * fold)
    gt = g.clamp(a * 1.6) * g.step(0.10, 0.5, a)
    loose = g.step(0.60, 0.74, cr2 + (big2 - 0.5) * 0.5)
    # every stitch throws the light another way
    spk = g.mix(0.5, wn(g, g.floor(x * (1 / 0.010)) * 1.37, g.floor(y * (1 / 0.010)) * 2.11, 5.0)[0], near)
    gc = tint(
        g=g,
        c=g.scale(linear3(thread), g.clamp(a, 0.35, 1.2) * (0.92 + 0.50 * spk)),
        k=(0.60, 0.42, 0.24),
        f=g.clamp(loose * 0.5 + g.step(0.5, 0.8, big) * 0.3),
    )
    c = g.mix(base, gc, gt, "VECTOR")
    ro = g.mix(g.mix(0.92, 0.46, dm), 0.22 + 0.20 * spk + 0.16 * loose, gt)
    hs = (
        h * 0.001 * (1.0 + near * 0.2) * g.step(0.022, 0.006, px)
        + gt * (spk - 0.5) * 0.0016 * near
        + rib * 0.0005 * near
        + warp * 0.0003 * near
        + cr * 0.004 * (1.0 - gt)
        + dm * -0.0008
    )
    b_ = principled(
        g=g,
        Base_Color=c,
        Metallic=gt * 0.88,
        Roughness=ro,
        Specular_IOR_Level=0.25 + 0.25 * dm,
        Sheen_Weight=(1.0 - gt) * (0.30 + 0.55 * pile),
        Sheen_Roughness=0.38,
        Sheen_Tint=[*(min(1, q * 1.6 + 0.10) for q in a_all), 1],
        Normal=bumpm(g, hs),
    )
    hem = g.step(0.050, 0.043, e)
    thr = (
        (1.0 - gt)
        * (1.0 - 0.55 * g.clamp(b))
        * (1.0 - 0.75 * hem)
        * (0.62 + 0.55 * big)
        * (1.0 - 0.25 * dm)
        * through
        * (0.30 + 1.05 * fold)
    )
    tc = g.mix(
        a=g.vm("POWER", g.max(a_all, (0.001,) * 3), (0.80, 0.95, 1.1)),
        b=g.vm("POWER", g.max(bs, (0.001,) * 3), (0.85, 0.95, 1.05)),
        f=g.clamp(b) * 0.6,
        kind="VECTOR",
    )
    t = g.call("ShaderNodeBsdfTranslucent", {0: g.scale(tc, 0.75 + 0.45 * cr)})
    return done(g.mixsh(g.clamp(thr), b_, t))

# ---------------------------------------------------------------- metal of the windows
def lead(name: str = "W_LEAD", col: Colour = (0.070, 0.072, 0.076)) -> bpy.types.Material:
    """came: soft grey lead, scraped bright on the ridge, white bloom of oxide in the corners, a breath of green where
    copper ties touch it"""
    _m, g, done = shader(name)
    p = g.tc("Object")
    o = p + rand(g) * 17.0
    big, big2 = cn(g, g.scale(o, 3.4), 4, 0.6)
    fi, _fi2 = cn(g, g.scale(o, 26.0), 3, 0.6)
    n = g.geo("Normal")
    _, ny, _2 = g.sep(n)
    top = g.step(0.75, 1.0, ny * -1.0)
    c = g.scale(col, 0.55 + 0.9 * big)
    ox = g.step(0.50, 0.70, big2 + (fi - 0.5) * 0.5) * (1.0 - 0.6 * top)
    c = g.mix(c, (0.27, 0.275, 0.27), ox * 0.55, "VECTOR")
    c = g.mix(c, (0.085, 0.17, 0.135), g.step(0.62, 0.78, big) * 0.40, "VECTOR")
    so = at(g, "sol")
    c = g.mix(c, g.scale((0.21, 0.21, 0.205), 0.5 + 0.8 * big2), so * 0.70, "VECTOR")
    px = fp(g)
    ro = 0.46 + 0.22 * fi + 0.20 * ox - 0.14 * top - 0.10 * so
    return done(
        principled(
            g=g,
            Base_Color=c,
            Metallic=0.70 - 0.55 * ox,
            Roughness=ro,
            Normal=bumpm(g, (fi * 0.0035 + big2 * 0.006) * g.step(0.03, 0.006, px)),
        )
    )
