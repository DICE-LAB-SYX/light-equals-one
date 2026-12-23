from __future__ import annotations

import math
import os
from typing import Final

from blender.lib.opus_lib import add_node, connect, new_mat
from blender.shots import cosmos_clouds
from blender.shots.empire_base import G
from blender.shots.worlds import grid_mesh
from common import bl
from common.bl import driver, material_cycles, mesh, picked, put, scene, setup
from common.kinds import F32, Floats, Point

import bpy
import numpy as np
from scipy.ndimage import gaussian_filter

RE: Final[float] = 6371.0
KAPPA: Final[float] = 1.12

def ctl() -> bpy.types.Object:
    if made := bl.find(bpy.data.objects, "COSMOS_CTL"):
        return made
    o = bpy.data.objects.new("COSMOS_CTL", None)
    scene().collection.objects.link(o)
    for k, v in (("sx", -0.8897), ("sy", -0.1729), ("sz", 0.4226), ("W", 20.0), ("t", 0.0), ("veil", 1.0)):
        o[k] = v
    for k in ("night", "way", "under"):
        o[k] = 0.0
    # way: 1 while the pictures of the way through the clouds are shown; under: 1 while the same clouds are missing in
    # the map. They come back under the full picture before it fades, so no cloud turns thin on the way
    f0, fa, fb = cosmos_clouds.F0, cosmos_clouds.FA, cosmos_clouds.FB
    for k, ks in (
        ("way", ((f0 - 1, 0.0), (f0, 1.0), (fa, 1.0), (fb, 0.0))),
        ("under", ((f0 - 1, 0.0), (f0, 1.0), (fa - 3, 1.0), (fa, 0.0))),
    ):
        for f, v in ks:
            o[k] = v
            _ = o.keyframe_insert(f'["{k}"]', frame=f)
    for fc in bl.fcurves(o):
        for q in fc.keyframe_points:
            q.interpolation = "SINE"
            q.easing = "EASE_IN_OUT"
    return o

def dial(nt: bpy.types.ShaderNodeTree, prop: str, expr: str = "v") -> bpy.types.NodeSocket:
    n = nt.nodes.new("ShaderNodeValue")
    n.label = prop
    d = driver(n.outputs[0], "default_value")
    v = d.variables.new()
    v.name = "v"
    v.type = "SINGLE_PROP"
    v.targets[0].id = ctl()
    v.targets[0].data_path = f'["{prop}"]'
    d.expression = expr
    return n.outputs[0]

def cap(name: str, h: float = 0.0, r0: float = 0.02, r1: float = 1.0, nr: int = 150, na: int = 192) -> bpy.types.Mesh:
    """hemisphere of radius RE+h in km, rings spaced logarithmically round the pole (the empire); z=0 is sea level"""
    r = RE + h
    al = np.r_[0, np.exp(np.linspace(math.log(r0 / r), math.log(math.pi / 2 * r1), nr))]
    ph = np.arange(na) * 2 * math.pi / na
    vs: list[Point] = [(0, 0, float(r - RE))]
    s = np.sin(al[1:])
    z = r - RE - 2 * r * np.sin(al[1:] / 2) ** 2
    for k in range(nr):
        ring = zip(np.cos(ph), np.sin(ph), strict=True)
        vs += [(float(r * s[k] * c), float(r * s[k] * q), float(z[k])) for c, q in ring]
    fs: list[tuple[int, ...]] = [(0, 1 + i, 1 + (i + 1) % na) for i in range(na)]
    fs += [
        (1 + k * na + i, 1 + (k + 1) * na + i, 1 + (k + 1) * na + (i + 1) % na, 1 + k * na + (i + 1) % na)
        for k in range(nr - 1)
        for i in range(na)
    ]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    bl.fill(me.polygons, "use_smooth", np.ones(len(fs), bool))
    me.update()
    return me

def relief(name: str) -> bpy.types.Mesh:
    """the storm as a landscape: the high layer of the map lifted to its true heights (saved by cosmos_clouds.save),
    so that one looks down the steps of the wall into the eye and they move against the sea while the camera climbs.
    Where there is only a veil of ice it hangs 8.5 km high; nowhere does it touch the sea (two surfaces in one place
    swallow the light: a dark, grainy ring).
    Beyond the edge of the cloud the sheet goes on at the height of the nearest cloud, where nobody sees it: the edge
    is cut by the picture alone. With a cliff in the mesh itself the steps from cell to cell stand along the wall like
    the teeth of a comb"""
    ts: Floats = np.load(f"{cosmos_clouds.CACHE}/weather_{cosmos_clouds.VER}_top.npy")
    _ms, w = (int(q) for q in np.load(f"{cosmos_clouds.CACHE}/weather_{cosmos_clouds.VER}.npy"))
    st = w // int(ts.shape[1])
    dl = 2 * math.pi / w * st
    m = (ts > 0.3).astype(np.float32)

    def g(a: Floats, q: float) -> F32:
        return gaussian_filter(a, q, mode=("nearest", "wrap"))

    fs = np.zeros_like(ts)
    w_ = np.zeros_like(ts)
    for q in (3.0, 10.0, 30.0, 90.0):
        a, b = g(ts * m, q), g(m, q)
        k = np.clip(b * 3 - 0.15, 0, 1) * (1 - w_)
        fs += k * a / np.maximum(b, 1e-4)
        w_ += k  # near a cloud its own height, farther out a wider and wider mean
    ts = fs / np.maximum(w_, 1e-4) * np.clip(w_ * 4, 0, 1)

    def row(km: float) -> int:
        return int((math.log(km) - math.log(cosmos_clouds.RHO0)) / dl)

    j = np.r_[
        np.arange(row(10.5), row(85), 2),
        np.arange(row(85), row(420), 5),
        np.arange(row(420), min(row(9400), ts.shape[0] - 1), 12),
    ]
    na: int = ts.shape[1]
    ph = (np.arange(na + 1) * st + 0.5) * 2 * math.pi / w - math.pi
    rho = np.exp(math.log(cosmos_clouds.RHO0) + (j * st + 0.5) * 2 * math.pi / w)
    h = ts[j][:, np.arange(na + 1) % na].astype(float)
    q = np.clip((rho - 40.0) / (75.0 - 40.0), 0, 1)
    h = np.maximum(np.maximum(h, 0.35), 8.5 * (q * q * (3 - 2 * q))[:, None])
    al = rho / RE
    r = (RE + h) * np.sin(al)[:, None]
    co = np.stack([r * np.sin(ph), r * np.cos(ph), h * np.cos(al)[:, None] - 2 * RE * np.sin(al / 2)[:, None] ** 2], -1)
    me = grid_mesh(name, co[..., :2].reshape(-1, 2), len(j), na + 1)
    bl.fill(me.vertices, "co", co.astype("f4").ravel())
    me.update()
    return me

def place(
    nt: bpy.types.ShaderNodeTree, a: G
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """surface coordinates: unit normal, arc length from the pole, flat x,y (azimuthal, km)"""
    o = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    x, y, z = a.xyz(o)
    rr = a.m("SQRT", a.m("ADD", a.m("MULTIPLY", x, x), a.m("MULTIPLY", y, y)))
    al = a.m("ARCTAN2", rr, a.m("ADD", z, RE))
    rho = a.m("MAXIMUM", a.m("MULTIPLY", al, RE), 1e-4)
    k = a.m("DIVIDE", rho, a.m("MAXIMUM", rr, 1e-5))
    n = a.v("NORMALIZE", a.comb(x, y, a.m("ADD", z, RE)))
    return n, a.m("MULTIPLY", x, k), a.m("MULTIPLY", y, k), rho

def light(
    nt: bpy.types.ShaderNodeTree, a: G, n: bpy.types.NodeSocket
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """-> day 0..1, colour of the sunlight at this place, cosine of the angle to the sun, direction of the sun"""
    s = a.comb(dial(nt, "sx"), dial(nt, "sy"), dial(nt, "sz"))
    c = a.v("DOT_PRODUCT", n, s, out=1)
    day = a.m("ADD", a.m("MULTIPLY", a.ss(c, -0.30, 0.16), 0.35), a.m("MULTIPLY", a.ss(c, -0.11, 0.10), 0.65))
    hi = a.ss(c, 0.02, 0.40)
    sun = a.mix(hi, (1.10, 0.46, 0.18), (1.14, 0.95, 0.72))
    return day, sun, c, s

def spiral(
    a: G,
    x: bpy.types.NodeSocket,
    y: bpy.types.NodeSocket,
    rho: bpy.types.NodeSocket,
    a_all: float,
    b: float,
    seed: float,
    detail: int,
    rough: float,
    t: bpy.types.NodeSocket,
    warp: float = 0.0,
) -> bpy.types.NodeSocket:
    ph = a.m("ADD", a.m("ARCTAN2", y, x), a.m("MULTIPLY", a.m("LOGARITHM", rho, math.e), KAPPA))
    lr = a.m("MULTIPLY", a.m("LOGARITHM", rho, math.e), b)
    v = a.comb(a.m("MULTIPLY", a.m("COSINE", ph), a_all), a.m("MULTIPLY", a.m("SINE", ph), a_all), a.m("ADD", lr, seed))
    o = a.noise(v, 1.0, detail, rough, "4D", t)
    put(bl.node_of(o).inputs["Distortion"], warp)
    return o  # warp: else the cells of the noise line up with the spiral

LENS: Final[float] = 28.0

def weather(
    nt: bpy.types.ShaderNodeTree,
    a: G,
    x: bpy.types.NodeSocket,
    y: bpy.types.NodeSocket,
    rho: bpy.types.NodeSocket,
    unit: float,
    layer: str,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """-> colour (three light channels) and coverage of a layer of the map. Three sizes of the picture are blended by
    the number of texels that fall into one pixel, so nothing crawls or flickers while we fly away. Beyond 700 km it
    is read a step softer: the grain of single clouds would be drawn out into a comb by the long exposure"""
    p = f"{cosmos_clouds.CACHE}/weather_{cosmos_clouds.VER}.npy"
    if not os.path.exists(p):
        raise SystemExit("the weather map is missing, make it: uv run film prepare --only clouds")
    m, ws = (int(q) for q in np.load(p))
    dl = 2 * math.pi / ws
    lr = a.m("LOGARITHM", rho, math.e)
    u = a.m("ADD", a.m("DIVIDE", a.m("ARCTAN2", x, y), 2 * math.pi), 0.5)
    v = a.m(
        "MINIMUM",
        a.m("MAXIMUM", a.m("DIVIDE", a.m("SUBTRACT", lr, math.log(cosmos_clouds.RHO0)), m * dl), 0.0016),
        0.9984,
    )
    uv = a.comb(u, v, 0.0)
    cd = a.m("DIVIDE", nt.nodes.new("ShaderNodeCameraData").outputs["View Distance"], unit)
    r = scene().render
    px = a.m("MULTIPLY", cd, 36 / LENS / r.resolution_x)
    lod = a.m("MULTIPLY", a.m("LOGARITHM", a.m("DIVIDE", px, a.m("MULTIPLY", rho, dl)), 2.0), 0.5)
    lod = a.m("ADD", lod, a.m("MULTIPLY", a.ss(rho, 700.0, 2000.0), 1.1))
    ts: list[bpy.types.Node] = []
    for k in range(3):
        im = bpy.data.images.load(cosmos_clouds.weather_file(f"{layer}{k}"), check_existing=True)
        _ = setup(im.colorspace_settings, name="Non-Color")
        im.alpha_mode = "CHANNEL_PACKED"
        t = setup(nt.nodes.new("ShaderNodeTexImage"), image=im, interpolation="Linear", extension="REPEAT")
        connect(nt, uv, t.inputs[0])
        ts.append(t)
    f1 = a.ss(lod, 0.0, 1.0, kind="LINEAR")
    f2 = a.ss(lod, 1.0, 2.0, kind="LINEAR")

    def lin(p_: bpy.types.NodeSocket, q_: bpy.types.NodeSocket, w: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        return a.m("ADD", a.m("MULTIPLY", p_, a.m("SUBTRACT", 1.0, w)), a.m("MULTIPLY", q_, w))

    return (
        a.mix(f2, a.mix(f1, ts[0].outputs[0], ts[1].outputs[0]), ts[2].outputs[0]),
        lin(lin(ts[0].outputs[1], ts[1].outputs[1], f1), ts[2].outputs[1], f2),
        cd,
    )

def deck(name: str, h: float, unit: float, layer: str, near: tuple[float, float]) -> bpy.types.Object:
    """one layer of the weather, the low one on a shell h km above the sea, the high one as a relief. The storm is 12
    km high: it keeps the last red light when the sea under it lies in the dark already"""
    me = relief(name) if layer == "high" else cap(name, h)
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    o.scale = (unit, unit, unit)
    m, nt, out = new_mat(name)
    a = G(nt)
    n, x, y, rho = place(nt, a)
    day, _, cs, _sv = light(nt, a, n)
    c, al, cd = weather(nt, a, x, y, rho, unit, layer)
    l22, l6, am = a.xyz(c)
    k = a.ss(cs, 0.105, 0.375)
    lit = a.m(
        "MULTIPLY",
        a.m(
            "MULTIPLY",
            a.m("ADD", a.m("MULTIPLY", l6, a.m("SUBTRACT", 1.0, k)), a.m("MULTIPLY", l22, k)),
            1.46 if layer == "high" else 1.6,
        ),
        a.ss(cs, *((-0.11, 0.06) if layer == "high" else (-0.035, 0.10))),
    )
    sun = a.mix(a.ss(cs, 0.0, 0.17), (1.05, 0.36, 0.12), (1.14, 0.72, 0.42))
    sun = a.mix(a.ss(cs, 0.19, 0.41), sun, tuple(float(q) for q in cosmos_clouds.SUNC))
    lt = a.v("SCALE", sun, lit)
    sh = a.v(
        "SCALE",
        tuple(float(q) for q in cosmos_clouds.SKYC),
        a.m("MULTIPLY", a.m("MULTIPLY", am, 1.6), a.m("MULTIPLY", day, a.ss(cs, 0.0, 0.40, 0.50, 1.0))),
    )
    col = a.v("ADD", a.v("ADD", lt, sh), (0.0012, 0.0020, 0.0060))
    al = a.m("MULTIPLY", al, a.ss(cd, *near))
    if layer == "low":
        # inside the ring the pictures of the way are shown instead
        al = a.m(
            "MULTIPLY",
            al,
            a.m(
                "SUBTRACT",
                1.0,
                a.m("MULTIPLY", dial(nt, "under"), a.ss(rho, cosmos_clouds.RING - 3.0, cosmos_clouds.RING, 1.0, 0.0)),
            ),
        )
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, col, em.inputs[0])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    ms = add_node(nt, "ShaderNodeMixShader")
    connect(nt, al, ms.inputs[0])
    connect(nt, tr.outputs[0], ms.inputs[1])
    connect(nt, em.outputs[0], ms.inputs[2])
    connect(nt, ms.outputs[0], out.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    me.materials.append(m)
    hidden(o)
    return o

def hidden(o: bpy.types.Object) -> None:
    o.visible_diffuse = False
    o.visible_glossy = False
    o.visible_transmission = False
    o.visible_shadow = False
    o.visible_volume_scatter = False

def way(unit: float) -> bpy.types.Object:
    """the first clouds, seen by the camera of the shot itself (cosmos_clouds.plates): a sheet above the roofs that
    shows the picture of the frame in window coordinates"""
    d = cosmos_clouds.plate_dir()
    if miss := [f for f in range(cosmos_clouds.F0, cosmos_clouds.F1 + 1) if not os.path.exists(f"{d}/{f:04d}.exr")]:
        raise SystemExit(
            f"{len(miss)} pictures of the way through the clouds are missing (new camera path?), make them: "
            + "uv run film prepare --only clouds"
        )
    h = 900.0
    me = bpy.data.meshes.new("DeckWay")
    me.from_pydata([(-h, -h, 0.75), (h, -h, 0.75), (h, h, 0.75), (-h, h, 0.75)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("DeckWay", me)
    scene().collection.objects.link(o)
    o.scale = (unit, unit, unit)
    m, nt, out = new_mat("way")
    a = G(nt)
    t = nt.nodes.new("ShaderNodeTexImage")
    im = bpy.data.images.load(f"{d}/{cosmos_clouds.F0:04d}.exr")
    im.source = "SEQUENCE"
    _ = setup(im.colorspace_settings, name="Linear Rec.709")
    im.alpha_mode = "CHANNEL_PACKED"
    _ = setup(t, image=im, extension="EXTEND", interpolation="Linear")
    q = bl.exact(t, bpy.types.ShaderNodeTexImage).image_user
    q.frame_start = cosmos_clouds.F0
    q.frame_offset = cosmos_clouds.F0 - 1
    q.frame_duration = cosmos_clouds.F1 - cosmos_clouds.F0 + 1
    q.use_auto_refresh = True
    connect(nt, nt.nodes.new("ShaderNodeTexCoord").outputs["Window"], t.inputs[0])
    w = dial(nt, "way")
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, t.outputs[0], em.inputs[0])
    connect(nt, w, em.inputs[1])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    k = a.m("SUBTRACT", 1.0, a.m("MULTIPLY", t.outputs[1], w))
    connect(nt, a.comb(k, k, k), tr.inputs[0])
    ad = nt.nodes.new("ShaderNodeAddShader")
    connect(nt, tr.outputs[0], ad.inputs[0])
    connect(nt, em.outputs[0], ad.inputs[1])
    connect(nt, ad.outputs[0], out.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    me.materials.append(m)
    hidden(o)
    return o

def globe(unit: float = 1.0, decal: str | None = None, half: float = 2.0) -> bpy.types.Object:
    """the sea of the whole world, painted; `decal`: picture of the empire (linear EXR), covering 2*half km round the
    origin"""
    me = cap("Globe", 0.0)
    o = bpy.data.objects.new("Globe", me)
    scene().collection.objects.link(o)
    o.scale = (unit, unit, unit)
    m, nt, out = new_mat("globe")
    a = G(nt)
    n, x, y, rho = place(nt, a)
    t = dial(nt, "t")
    day, _sun, cs, sv = light(nt, a, n)
    b1 = a.noise(a.comb(x, y, 0.0), 0.30, 5, 0.55)
    b2 = spiral(a, x, y, rho, 3.2, 1.5, 7.7, 6, 0.58, t)
    far = a.ss(rho, 4.0, 40.0)
    b2 = a.m("ADD", 0.5, a.m("MULTIPLY", a.m("SUBTRACT", b2, 0.5), a.m("ADD", 0.25, a.m("MULTIPLY", far, 0.75))))
    k = a.m("ADD", a.m("MULTIPLY", b1, 0.35), a.m("MULTIPLY", b2, 0.65))
    nea = a.ss(rho, 15.0, 260.0)
    c = a.mix(
        f=a.ss(k, 0.36, 0.66),
        a=a.mix(nea, (0.0145, 0.052, 0.158), (0.014, 0.040, 0.115)),
        b=a.mix(nea, (0.0245, 0.086, 0.232), (0.030, 0.085, 0.205)),
    )
    st = a.ss(a.m("ABSOLUTE", a.m("SUBTRACT", b2, 0.52)), 0.0, 0.012, 1.0, 0.0)
    c = a.mix(a.m("MULTIPLY", a.m("MULTIPLY", st, far), 0.07), c, (0.20, 0.33, 0.46))  # long drawn currents
    _ = a.comb(-0.98, -0.19, 0.0)
    w = a.ss(
        x=a.v("DOT_PRODUCT", n, a.v("NORMALIZE", a.comb(*[a.m("MULTIPLY", q, 1.0) for q in a.xyz(sv)])), out=1),
        a=0.30,
        b=1.0,
    )
    c = a.mix(a.m("MULTIPLY", w, a.m("ADD", 0.16, a.m("MULTIPLY", nea, 0.34))), c, (0.34, 0.37, 0.42))
    c = a.mix(1.0, c, a.mix(day, (0.030, 0.045, 0.095), (1, 1, 1)), "MULTIPLY")
    gold = a.ss(cs, -0.06, 0.10, 0.0, 1.0)
    g2 = a.ss(cs, 0.10, 0.34, 1.0, 0.0)
    c = a.mix(a.m("MULTIPLY", a.m("MULTIPLY", gold, g2), 0.17), c, (0.44, 0.20, 0.21))
    q, _, cd = weather(nt, a, x, y, rho, unit, "shade")
    s22, s6, _ = a.xyz(q)
    k = a.ss(cs, 0.105, 0.375)
    shd = a.m("SUBTRACT", 1.0, a.m("ADD", a.m("MULTIPLY", s6, a.m("SUBTRACT", 1.0, k)), a.m("MULTIPLY", s22, k)))
    shd = a.m(
        "MULTIPLY",
        shd,
        a.m(
            "SUBTRACT",
            1.0,
            a.m("MULTIPLY", dial(nt, "way"), a.ss(rho, cosmos_clouds.RING - 3.0, cosmos_clouds.RING, 1.0, 0.0)),
        ),
    )
    c = a.mix(1.0, c, a.mix(a.ss(rho, 9.0, 42.0), (1, 1, 1), (0.60, 0.70, 0.78)), "MULTIPLY")
    c = a.mix(a.m("MULTIPLY", shd, 0.88), c, a.mix(1.0, c, (0.17, 0.25, 0.42), "MULTIPLY"))
    c = a.mix(1.0, c, a.mix(a.ss(rho, 12.0, 70.0), (1.225, 0.925, 0.80), (1, 1, 1)), "MULTIPLY")
    gl = a.m(
        "MULTIPLY",
        a.m(
            "MINIMUM",
            a.m("MAXIMUM", a.m("ADD", a.m("MULTIPLY", x, -0.98 / 9.5), a.m("MULTIPLY", y, -0.19 / 9.5)), -1.0),
            1.0,
        ),
        a.ss(rho, 12.0, 70.0, 1.0, 0.0),
    )
    rp = a.m(
        "ADD",
        1.0,
        a.m(
            "MULTIPLY",
            a.m("SUBTRACT", a.noise(a.comb(x, a.m("MULTIPLY", y, 1.6), 7.0), 9.0, 4, 0.62), 0.5),
            a.m("MULTIPLY", a.ss(cd, 18.0, 60.0, 0.95, 0.0), a.ss(rho, 9.0, 20.0, 1.0, 0.0)),
        ),
    )
    # near the city exactly the sea of level A with its glitter towards the sun (measured on f2893), and the same
    # gusts on the water, else the picture of the city stands in a halo
    c = a.v("SCALE", a.v("ADD", c, a.v("SCALE", (0.0105, 0.0040, 0.0), gl)), rp)
    if decal:
        city = bpy.data.images.load(decal, check_existing=True)
        _ = setup(city.colorspace_settings, name="Linear Rec.709")
        im = setup(nt.nodes.new("ShaderNodeTexImage"), image=city, extension="CLIP", interpolation="Linear")
        connect(
            nt=nt,
            a=a.comb(a.m("ADD", a.m("DIVIDE", x, 2 * half), 0.5), a.m("ADD", a.m("DIVIDE", y, 2 * half), 0.5), 0.0),
            b=im.inputs[0],
        )
        q = a.mix(1.0, im.outputs[0], a.mix(day, (0.05, 0.06, 0.12), (1, 1, 1)), "MULTIPLY")
        c = a.mix(a.ss(rho, 1.02, 1.50, 1.0, 0.0), c, q)
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, c, em.inputs[0])
    connect(nt, em.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    return o

def air(unit: float = 1.0, hs: float = 130.0, scale: float = 24.0) -> bpy.types.Object:
    """thin line of air on the limb: blue by day, a red seam at dusk"""
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=RE + hs)
    o = picked()
    o.name = "Air"
    o.location = (0, 0, -RE * unit)
    o.scale = (unit, unit, unit)
    _ = bpy.ops.object.shade_smooth()
    m, nt, out = new_mat("air")
    a = G(nt)
    tc = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    ge = a.geo()
    d = a.v("NORMALIZE", ge["Incoming"])
    d = a.v("SCALE", d, -1.0)
    tm = a.m("MULTIPLY", a.v("DOT_PRODUCT", tc, d, out=1), -1.0)
    pc = a.v("ADD", tc, a.v("SCALE", d, tm))
    b = a.v("LENGTH", pc, out=1)
    h = a.m("SUBTRACT", b, RE)
    sv = a.comb(dial(nt, "sx"), dial(nt, "sy"), dial(nt, "sz"))
    cs = a.v("DOT_PRODUCT", a.v("NORMALIZE", pc), sv, out=1)
    day = a.ss(cs, -0.22, 0.16)
    out_ = a.m("EXPONENT", a.m("DIVIDE", a.m("MULTIPLY", h, -1.0), scale))
    inn = a.m("EXPONENT", a.m("DIVIDE", h, scale * 10.0))
    _ = a.m("MULTIPLY", a.mix(a.m("GREATER_THAN", h, 0.0), (1, 1, 1), (0, 0, 0)), 1.0)
    i = a.m(
        "ADD",
        a.m("MULTIPLY", a.m("GREATER_THAN", h, 0.0), a.m("MULTIPLY", out_, 1.7)),
        a.m("MULTIPLY", a.m("LESS_THAN", h, 0.0), a.m("MULTIPLY", inn, 0.62)),
    )
    i = a.m("MULTIPLY", i, a.ss(h, hs * 0.55, hs * 0.98, 1.0, 0.0))
    col = a.mix(a.ss(cs, -0.14, 0.22), (1.0, 0.30, 0.10), (0.34, 0.62, 1.05))
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, col, em.inputs[0])
    connect(nt, a.m("MULTIPLY", a.m("MULTIPLY", i, day), a.m("SUBTRACT", 1.0, ge["Backfacing"])), em.inputs[1])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    al = a.m("MULTIPLY", a.m("MULTIPLY", a.m("MULTIPLY", i, day), 0.55), a.m("SUBTRACT", 1.0, ge["Backfacing"]))
    connect(nt, a.mix(al, (1, 1, 1), (0, 0, 0)), tr.inputs[0])
    ad = nt.nodes.new("ShaderNodeAddShader")
    connect(nt, tr.outputs[0], ad.inputs[0])
    connect(nt, em.outputs[0], ad.inputs[1])
    connect(nt, ad.outputs[0], out.inputs["Surface"])
    mesh(o).materials.append(m)
    return o

def decks(unit: float) -> list[bpy.types.Object]:
    """everything between the camera and the sea, from below: cumulus, storm with its veils of ice, and the pictures
    of the way through the first clouds"""
    _ = ctl()
    return [
        deck("Deck0", 1.6, unit, "low", (0.6, 3.0)),
        deck("Deck1", 9.0, unit, "high", (1.0, 9.0)),
        way(unit),
    ]

def sun_at(el: float, az: float = -101.0) -> Point:
    a, e = math.radians(az), math.radians(el)
    return math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)

def set_sun(el: float, az: float = -101.0, frame: int | None = None) -> None:
    o = ctl()
    for k, v in zip(("sx", "sy", "sz"), sun_at(el, az), strict=True):
        o[k] = v
        if frame is not None:
            _ = o.keyframe_insert(f'["{k}"]', frame=frame)
