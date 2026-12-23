from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Final, NamedTuple

from blender.shots import empire_base, empire_city, empire_kit, empire_life, empire_mats, flora
from blender.shots.empire_kit import MB, Outline, Tpl
from blender.shots.ndsl import G, X, shader
from common import bl
from common.bl import material_cycles, mesh, setup
from common.kinds import F64, Ints, Point

import bpy
import numpy as np

PED: Final[float] = 1.30  # height of the pedestals (empire_city.terrace)
HOIST: Final[tuple[float, float]] = (3.875, 4.435)  # lower and upper end of the silk on the mast, above the pedestal

# ================================================================= the lamp
def tube(b: MB, p_all: Outline, r: float | Sequence[float], mat: int, n: int = 8, smooth: bool = True) -> None:
    """round bar through the points p_all; r: radius or one per point"""
    ps = np.asarray(p_all, float)
    rs = np.broadcast_to(np.asarray(r, float), (len(ps),))
    t: F64 = np.gradient(ps, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 0, 1.0]) if abs(t[len(t) // 2, 2]) < 0.9 else np.array([1.0, 0, 0])
    s = np.cross(t, ref)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    u = np.cross(s, t)
    a = 2 * np.pi * np.arange(n) / n
    empire_kit.rings(
        b=b,
        rs=[p + (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) * q for p, x, y, q in zip(ps, s, u, rs)],
        mat=mat,
        smooth=smooth,
        cap0=True,
        cap1=True,
    )

def lobed(
    b: MB,
    prof: list[tuple[float, float, float]],
    mat: int,
    n: int = 12,
    m: int = 96,
    smooth: bool = True,
    close: bool = False,
) -> None:
    """turned body with n lobes; prof: (radius, z, depth of the lobes, sign: <0 flutes cut in, >0 leaves standing
    out)"""
    a = 2 * np.pi * np.arange(m) / m
    c = np.cos(n * a)
    rs: list[F64] = []
    for r, z, d in prof:
        q = r * (1 - d * np.maximum(c, 0) ** 0.6) if d >= 0 else r * (1 - d * np.maximum(c, 0) ** 1.6)
        rs.append(np.c_[q * np.cos(a), q * np.sin(a), np.full(m, z)])
    empire_kit.rings(b, rs, mat, smooth, cap1=close)

def lamp_tpl(seed: int = 3) -> Tpl:
    bs = empire_kit.MB(seed)
    g, d = empire_kit.GO, empire_kit.BZ

    def hx(r: float, z: float) -> F64:
        return np.c_[np.array(empire_kit.ngon(6, r, 0)), np.full(6, z)]

    def hexa(prof: list[tuple[float, float]], mat: int) -> None:
        return empire_kit.rings(bs, [hx(r, z) for r, z in prof], mat)

    # marble: attic base, twelve flutes, a little entasis
    empire_kit.lathe(
        bs=bs,
        prof=[
            (0.236, 0),
            (0.236, 0.030),
            (0.214, 0.040),
            (0.232, 0.060),
            (0.236, 0.085),
            (0.222, 0.108),
            (0.186, 0.118),
            (0.176, 0.140),
            (0.184, 0.160),
            (0.196, 0.172),
            (0.190, 0.190),
            (0.160, 0.202),
            (0.150, 0.215),
        ],
        n=32,
        mat=empire_kit.TR,
    )
    z = np.linspace(0.215, 1.895, 15)
    u = (z - z[0]) / (z[-1] - z[0])
    lobed(bs, [(0.140 - 0.024 * q**1.5, h, 0.125 * min(1.0, min(q, 1 - q) * 14)) for q, h in zip(u, z)], empire_kit.TR)
    # gilded: ring, calyx of twelve leaves, foot of the lantern
    empire_kit.lathe(bs, [(0.120, 1.880), (0.142, 1.886), (0.146, 1.902), (0.142, 1.918), (0.122, 1.924)], 32, g)
    lobed(
        b=bs,
        prof=[
            (0.112, 1.924, -0.0),
            (0.114, 1.96, -0.05),
            (0.126, 2.02, -0.10),
            (0.155, 2.09, -0.14),
            (0.196, 2.15, -0.17),
            (0.224, 2.185, -0.20),
            (0.226, 2.205, -0.21),
            (0.196, 2.215, -0.05),
            (0.150, 2.225, 0),
        ],
        mat=g,
    )
    hexa(
        prof=[
            (0.150, 2.225),
            (0.215, 2.235),
            (0.268, 2.255),
            (0.284, 2.262),
            (0.284, 2.292),
            (0.262, 2.304),
            (0.246, 2.312),
            (0.246, 2.330),
            (0.236, 2.338),
        ],
        mat=g,
    )
    bs.add(hx(0.236, 2.338), [tuple(range(6))], d)
    # open-work gallery: twenty-four little uprights, four to a side
    hexa([(0.236, 2.452), (0.250, 2.456), (0.250, 2.476), (0.236, 2.482), (0.214, 2.482)], g)
    for k in range(6):
        p, q = np.array(empire_kit.ngon(6, 0.238, 0))[[k, (k + 1) % 6]]
        for t in (0.14, 0.38, 0.62, 0.86):
            c = p + (q - p) * t
            tube(
                b=bs,
                p_all=[(*c, 2.330), (*c, 2.36), (*c, 2.40), (*c, 2.43), (*c, 2.458)],
                r=[0.008, 0.0085, 0.0055, 0.0085, 0.008],
                mat=g,
                n=6,
            )
    # the glass house
    z0, z1, r0, r1 = 2.482, 3.300, 0.206, 0.246
    c0, c1 = np.array(empire_kit.ngon(6, r0, 0)), np.array(empire_kit.ngon(6, r1, 0))
    for k in range(6):
        p0, p1 = np.r_[c0[k], z0], np.r_[c1[k], z1]

        def at(t: float) -> F64:
            return p0 + (p1 - p0) * t

        t_all = [
            0,
            0.012,
            0.035,
            0.05,
            0.30,
            0.315,
            0.33,
            0.345,
            0.36,
            0.62,
            0.635,
            0.65,
            0.665,
            0.68,
            0.93,
            0.945,
            0.97,
            1.0,
        ]
        ws = [
            0.020,
            0.020,
            0.017,
            0.0115,
            0.0105,
            0.0155,
            0.0175,
            0.0155,
            0.0105,
            0.0105,
            0.0155,
            0.0175,
            0.0155,
            0.0105,
            0.0115,
            0.017,
            0.021,
            0.021,
        ]
        tube(bs, [at(t) for t in t_all], ws, g, 10)
        q0, q1 = np.r_[c0[(k + 1) % 6], z0], np.r_[c1[(k + 1) % 6], z1]

        def silk_point(x: float, t: float) -> F64:
            return (p0 + (p1 - p0) * t) * (0.5 - x) + (q0 + (q1 - q0) * t) * (0.5 + x)

        n = np.cross(q0 - p0, p1 - p0)
        n /= np.linalg.norm(n)
        n = n if n @ np.r_[c0[k] + c0[(k + 1) % 6], 0] > 0 else -n
        wide: F64 = q0 - p0
        w = float(np.linalg.norm(wide))
        l_ = [(-0.40, 0.0), (-0.40, 0.30), (-0.40, 0.60), (-0.40, 0.715)] + [
            (-0.40 + 0.62 * (1 - math.cos(a)), 0.715 + 0.250 * math.sin(a)) for a in np.linspace(0, 1.2075, 10)[1:]
        ]
        tube(bs, [silk_point(x, t) - n * 0.004 for x, t in l_], 0.0062, g, 6)
        tube(bs, [silk_point(-x, t) - n * 0.004 for x, t in l_], 0.0062, g, 6)
        tube(bs, [silk_point(-0.5, 0.965) - n * 0.002, silk_point(0.5, 0.965) - n * 0.002], 0.009, g, 6)
        tube(bs, [silk_point(-0.5, 0.012) - n * 0.002, silk_point(0.5, 0.012) - n * 0.002], 0.010, g, 6)
        for sg in (-1, 1):
            c = silk_point(sg * 0.33, 0.875)
            a = np.linspace(0, 2 * np.pi, 13)
            e = (q0 - p0) / w
            f = np.cross(n, e)
            # a small ring in each spandrel
            tube(bs, [c + (e * math.cos(b) + f * math.sin(b)) * 0.018 for b in a], 0.0042, g, 5)
        m = 5
        xs = np.linspace(-0.47, 0.47, 4)
        ts = np.linspace(0.01, 0.965, m)
        vs = [silk_point(x, t) - n * 0.012 for t in ts for x in xs]
        qs = [(x * w, t * (z1 - z0), w * 0.94, z1 - z0) for t in ts for x in xs]
        bs.add(
            vs=vs,
            fs=[(j * 4 + i, j * 4 + i + 1, j * 4 + i + 5, j * 4 + i + 4) for j in range(m - 1) for i in range(3)],
            mat=empire_kit.GL,
            q=qs,
        )
    # the light: a cup, and one upright stroke of crystal
    empire_kit.lathe(
        bs=bs,
        prof=[
            (0.090, 2.338),
            (0.094, 2.350),
            (0.060, 2.372),
            (0.036, 2.40),
            (0.030, 2.44),
            (0.046, 2.475),
            (0.058, 2.500),
            (0.052, 2.512),
            (0.030, 2.515),
        ],
        n=20,
        mat=g,
    )

    def hexc(r: float, z: float) -> F64:
        return np.c_[np.array(empire_kit.ngon(6, r, 0)), np.full(6, z)]

    empire_kit.rings(
        b=bs, rs=[hexc(0.028, 2.505), hexc(0.034, 2.530), hexc(0.034, 3.120), hexc(0.004, 3.195)], mat=empire_kit.LT
    )
    # cornice with a crest of twenty-four points, dome, mast with its bud
    hexa(
        prof=[
            (0.246, 3.296),
            (0.268, 3.304),
            (0.274, 3.322),
            (0.274, 3.340),
            (0.292, 3.350),
            (0.292, 3.366),
            (0.262, 3.376),
            (0.240, 3.380),
        ],
        mat=g,
    )
    for k in range(6):
        p, q = np.array(empire_kit.ngon(6, 0.280, 0))[[k, (k + 1) % 6]]
        for t, h in ((0, 0.070), (0.25, 0.042), (0.5, 0.055), (0.75, 0.042)):
            c = p + (q - p) * t
            tube(
                b=bs,
                p_all=[(*c, 3.360), (*c, 3.360 + h * 0.30), (*c, 3.360 + h * 0.55), (*c, 3.360 + h)],
                r=[0.0075, 0.0100, 0.0055, 0.0008],
                mat=g,
                n=6,
            )
    og = [
        (0.246, 3.372),
        (0.250, 3.400),
        (0.232, 3.440),
        (0.190, 3.480),
        (0.138, 3.516),
        (0.092, 3.552),
        (0.060, 3.592),
        (0.044, 3.632),
        (0.038, 3.660),
    ]
    hexa(og, d)
    for k in range(6):
        a = k * math.pi / 3
        tube(bs, [(r * math.cos(a) * 1.01, r * math.sin(a) * 1.01, z) for r, z in og], 0.0078, g, 6)
    empire_kit.lathe(
        bs=bs,
        prof=[
            (0.040, 3.655),
            (0.060, 3.668),
            (0.066, 3.690),
            (0.052, 3.714),
            (0.030, 3.728),
            (0.024, 3.742),
            (0.032, 3.756),
            (0.024, 3.772),
            (0.0125, 3.782),
            (0.0115, 4.10),
            (0.0105, 4.470),
            (0.018, 4.478),
            (0.031, 4.500),
            (0.036, 4.525),
            (0.030, 4.560),
            (0.014, 4.600),
            (0.002, 4.660),
        ],
        n=16,
        mat=g,
    )
    for z in HOIST:
        empire_kit.lathe(
            bs=bs,
            prof=[(0.011, z - 0.016), (0.021, z - 0.012), (0.024, z), (0.021, z + 0.012), (0.011, z + 0.016)],
            n=14,
            mat=g,
        )
    return bs.freeze()

def lamp_mesh() -> bpy.types.Mesh:
    if made := bl.find(bpy.data.meshes, "ter_lamp"):
        return made
    ms = list(empire_mats.mats())
    ms[empire_kit.GL], ms[empire_kit.LT], ms[empire_kit.GO], ms[empire_kit.BZ] = (
        pane_mat(),
        core_mat(),
        ormolu(),
        ormolu(True),
    )
    return empire_mats.mesh_from(lamp_tpl(), "ter_lamp", ms)

def lamps(root: bpy.types.Object | None = None, coll: bpy.types.Collection | None = None) -> list[bpy.types.Object]:
    me = lamp_mesh()
    return [
        empire_base.put(
            name=f"ter_lamp{k:02d}",
            me=me,
            loc=(
                math.sin(a) * empire_city.TER_W,
                -math.cos(a) * empire_city.TER_W,
                empire_city.TER_Z - empire_city.POD + PED,
            ),
            rz=a,
            sc=1.0,
            parent=root,
            coll=coll,
        )
        for k, a in enumerate(empire_city.POSTS)
    ]

def _sh(name: str) -> tuple[G, Callable[[X], bpy.types.Material], Callable[[float], X], X, X]:
    m, g, done = shader(name)
    v = g.node("ShaderNodeValue")
    empire_base.follow(v.outputs[0], "pix")
    px = g.cam("View Distance") * X(g, v.outputs[0])
    ls = g.node("ShaderNodeValue")
    empire_base.follow(ls.outputs[0], "lights")

    def fin(sh: X) -> bpy.types.Material:
        f = g.node("ShaderNodeGroup")
        _ = setup(f, node_tree=empire_base.air())
        _ = g.link(sh.s, f.inputs[0])
        _ = done(X(g, f.outputs[0]))
        material_cycles(m).emission_sampling = "NONE"
        return m

    return g, fin, (lambda s: g.step(1.4, 3.0, s / px)), X(g, ls.outputs[0]), px

def core_mat() -> bpy.types.Material:
    """the stroke of light: white where one looks into it, gold where it turns away"""
    if made := bl.find(bpy.data.materials, "ter_core"):
        return made
    g, fin, _lod, on, _px = _sh("ter_core")
    f = g.abs(g.dot(g.geo("Normal"), g.geo("Incoming")))
    z = g.tc("Object").z
    k = g.step(0.30, 0.92, f) * g.step(2.50, 2.64, z) * g.step(3.18, 3.02, z)
    return fin(g.emission(g.mix((1.0, 0.54, 0.15), (1.0, 0.94, 0.82), k), g.mix(1.6, 6.5, k) * on))

def pane_mat() -> bpy.types.Material:
    """old glass: clear, a little wavy, with a ground border. The light hangs round the stroke in it"""
    if made := bl.find(bpy.data.materials, "ter_pane"):
        return made
    g, fin, _lod, on, _px = _sh("ter_pane")
    p = g.tc("Object")
    t = g.node("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT")
    g.put(t.inputs[0], g.geo("Incoming"))
    v = X(g, t.outputs[0])
    h = g.sqrt(g.max(v.x * v.x + v.y * v.y, 1e-4))
    d = g.abs(p.x * v.y - p.y * v.x) / h
    zc = p.z - v.z / h * ((p.x * v.x + p.y * v.y) / h)  # how near the look passes to the stroke, and at which height
    up = g.step(2.40, 2.62, zc) * g.step(3.34, 3.06, zc)
    q = g.call("ShaderNodeAttribute", out="Vector", attribute_name="q")
    w = g.call("ShaderNodeAttribute", out="Alpha", attribute_name="q")
    e = g.min(q.z * 0.5 - g.abs(q.x), g.min(q.y, w - q.y))
    gr = g.step(0.026, 0.018, e)
    n = flora.bump(g, g.noise(p, 7.0, detail=1), 0.0035, 1.0)
    glow = (g.exp(d * (-1.0 / 0.026)) * 0.95 + g.exp(d * (-1.0 / 0.080)) * 0.42 + 0.10) * up + gr * 0.14
    em = g.emission(g.mix((1.0, 0.60, 0.22), (1.0, 0.80, 0.50), g.exp(d * (-1.0 / 0.03))), glow * on)
    fr = g.call("ShaderNodeFresnel", {"IOR": 1.5, "Normal": n})
    tr = g.transparent((0.80, 0.635, 0.480, 1))
    gl = g.call("ShaderNodeBsdfGlossy", {"Color": (1, 1, 1, 1), "Roughness": 0.035, "Normal": n})
    df = g.call("ShaderNodeBsdfDiffuse", {"Color": (0.80, 0.74, 0.62, 1)})
    sh = g.addsh(g.mixsh(g.sat(fr * 1.35), g.mixsh(gr * 0.55, tr, df), gl), em)
    return fin(g.mixsh(g.path("Is Camera Ray"), g.transparent((0.92, 0.84, 0.70, 1)), sh))

def ormolu(dark: bool = False) -> bpy.types.Material:
    """fire-gilt bronze, brighter on what stands out, brown in the hollows, warm where the lamp shines on it; dark:
    the roof, bronze gone green and brown, gilded once"""
    n_ = "ter_bronze" if dark else "ter_ormolu"
    if made := bl.find(bpy.data.materials, n_):
        return made

    g, fin, _lod, on, _px = _sh(n_)
    p = g.tc("Object")
    n = g.noise(p, 11.0, detail=4, rough=0.62)
    f = g.noise(p, 60.0, detail=2)
    up = g.geo("Normal").z
    r = g.sqrt(p.x * p.x + p.y * p.y)
    near = g.step(2.36, 2.52, p.z) * g.step(3.40, 3.26, p.z) * g.step(0.27, 0.17, r)
    if dark:
        c = g.mix((0.085, 0.062, 0.040), (0.150, 0.165, 0.120), g.step(0.46, 0.64, n))
        c = g.mix(c, (0.50, 0.29, 0.095), g.step(0.60, 0.74, f) * 0.45)
        rough, metal = 0.42 + (n - 0.5) * 0.3, 0.45
    else:
        c = g.mix((0.98, 0.68, 0.265), (0.74, 0.440, 0.135), g.step(0.40, 0.72, n))
        c = g.mix(c, c * (0.34, 0.27, 0.22), g.step(-0.05, -0.85, up) * 0.75)
        rough, metal = 0.20 + g.step(0.35, 0.75, n) * 0.22, 0.66
    b = g.call(
        t="ShaderNodeBsdfPrincipled",
        ins={
            "Base Color": c,
            "Roughness": rough,
            "Metallic": metal,
            "Specular IOR Level": 0.5,
            "Emission Color": (1.0, 0.56, 0.18, 1),
            "Emission Strength": near * on * (0.16 if dark else 0.22) + (0.0 if dark else 0.035),
        },
    )
    d = g.call("ShaderNodeBsdfDiffuse", {"Color": (0.10, 0.08, 0.055, 1) if dark else (0.60, 0.38, 0.15, 1)})
    return fin(g.mixsh(g.path("Is Camera Ray"), d, b))

# ================================================================= the silk
WIND: Final[F64] = np.array([1.0, 0.3]) / math.hypot(
    1.0, 0.3
)  # over the ground, the wind of the petals and of her hair
GATE: Final[list[tuple[float, float]]] = [
    (-3.05, 15.2),
    (3.05, 15.2),
]  # the two sides of the frame that holds her stroke of light (terrace space)

def lengths(ps: F64, posts: Sequence[F64] = (), seed: int = 11) -> F64:
    """how long every pennon may be. Seen from the terrace none reaches the next post (they stand 4.35 m apart): where
    the wind blows along the rail 3.3 to 3.8 m, where it blows across up to 5.2 m; and all keep clear of the frame"""
    r = np.random.default_rng(seed)
    c = ps.mean(0) if len(ps) > 8 else None
    ls = r.uniform(4.3, 5.2, len(ps))
    s = np.array([-WIND[1], WIND[0]])
    for i, p in enumerate(ps):
        if c is not None:
            away: F64 = p - c
            q = away / float(np.linalg.norm(away))
            ls[i] = min(ls[i], r.uniform(3.30, 3.80) / max(abs(q @ s), 0.05))
        for o in posts:
            a, b = (o - p) @ WIND, abs((o - p) @ s)
            if 0 < a < 6.5 and b < 0.30 * a + 0.25:
                ls[i] = min(ls[i], a - 0.62 - r.uniform(0, 0.2))
    return np.maximum(ls, 2.6)

class Weave(NamedTuple):
    """What the material of the silk reads at the points of one half of a pennon: way from the mast, way from the
    middle line, distance to the hem, number and length of the pennon."""

    points: Ints
    along: F64
    across: F64
    hem: F64
    pennon: F64
    length: F64

def silk(
    name: str,
    f0: int,
    f1: int,
    hold: Callable[[float], float] | None = None,
    posts: Sequence[Point] | None = None,
    seed: int = 5,
    ns: int = 96,
    nv: int = 6,
    sc: float = 1.0,
) -> bpy.types.Object:
    """posts: list of (x,y,z of the lower end of the hoist); default: the masts of the terrace"""
    own = posts is not None
    if posts is None:
        posts = [
            (
                empire_base.CC[0] + math.sin(a) * empire_city.TER_W,
                empire_base.CC[1] - math.cos(a) * empire_city.TER_W,
                empire_base.CC[2] + empire_city.TER_Z - empire_city.POD + PED + HOIST[0],
            )
            for a in empire_city.POSTS
        ]
    x0s = np.array(posts, float)
    ls = lengths(x0s[:, :2] / sc, [] if own else [np.array(q) + empire_base.CC[:2] for q in GATE]) * sc
    fr = np.arange(f0 - 1, f1 + 2, dtype=float)
    t = (np.array([hold(f) for f in fr]) if hold else fr) / 24.0
    fs = len(t)
    nb = len(x0s)
    r = np.random.default_rng(seed)
    w3 = np.r_[WIND, 0]
    l3 = np.r_[-WIND[1], WIND[0], 0]
    z3 = np.array([0, 0, 1.0])
    u = np.linspace(0, 1, ns + 1)
    hs = (HOIST[1] - HOIST[0]) * sc
    ts = t[:, None]
    cols = 2 * (nv + 1)
    m = (ns + 1) * cols
    ps = np.zeros((fs, nb * m, 3), np.float32)
    at: list[Weave] = []
    sf = 0.70
    for b, (x0, item) in enumerate(zip(x0s, ls)):
        ph = r.uniform(0, 2 * math.pi, 12)
        s = u * item
        la = r.uniform(2.0, 2.75) * sc
        c = r.uniform(4.1, 5.0) * sc
        k1 = 2 * math.pi / la
        k2 = k1 * r.uniform(1.9, 2.3)
        k3 = k1 * r.uniform(3.6, 4.4)
        kt = k1 * r.uniform(0.72, 0.92)
        g = 1 + 0.22 * np.sin(ts * 0.83 + ph[0]) + 0.12 * np.sin(ts * 1.9 + ph[1])
        a_all = r.uniform(0.54, 0.74) * g
        # the waves are tied down at the mast and grow towards the tails
        en = (1 - np.exp(-s / (0.55 * sc))) * (0.55 + 0.45 * u)
        a1, a2, a3 = k1 * (s - c * ts) + ph[2], k2 * (s - c * 1.06 * ts) + ph[3], k3 * (s - c * 1.12 * ts) + ph[4]
        psi = en * a_all * (np.sin(a1) + 0.48 * np.sin(a2) + 0.21 * np.sin(a3)) + 0.10 * np.sin(ts * 0.6 + ph[5])
        th = -(0.060 + 0.20 * u + 0.05 * np.sin(ts * 0.9 + ph[6])) + en * a_all * 0.36 * np.sin(
            k1 * 1.17 * (s - c * ts) + ph[7]
        )
        ds = item / ns
        d = (
            np.cos(th)[..., None] * (np.cos(psi)[..., None] * w3 + np.sin(psi)[..., None] * l3)
            + np.sin(th)[..., None] * z3
        )
        cs = np.zeros((fs, ns + 1, 3))
        cs[:, 1:] = np.cumsum((d[:, 1:] + d[:, :-1]) * 0.5 * ds, axis=1)
        cs += (
            x0 + np.array([0, 0, hs * 0.5]) + w3 * 0.012 * sc
        )  # centre line: angles added up, the length never changes
        u0: F64 = z3 - d * d[..., 2:3]
        u0 /= np.linalg.norm(u0, axis=-1, keepdims=True)
        n_all = np.cross(d, u0)
        tw = (
            en
            * (0.50 * np.sin(kt * (s - c * ts) + ph[8]) + 0.30 * np.sin(k1 * 1.6 * (s - c * 1.05 * ts) + ph[9]))
            * g
            * (0.55 + 0.9 * u)
            + 0.16 * np.sin(ts * 0.5 + ph[10]) * u
        )
        w: F64 = np.cos(tw)[..., None] * u0 + np.sin(tw)[..., None] * n_all
        ms = np.cross(d, w)
        wd = hs * (1 - 0.30 * np.minimum(u / sf, 1) - 0.10 * np.clip((u - sf) / (1 - sf), 0, 1))
        fork = np.clip((u - sf) / (1 - sf), 0, 1)
        dps = np.gradient(psi, ds, axis=1)
        for h, sg in ((0, -1), (1, 1)):
            v = np.linspace(0, 1, nv + 1)
            lo = fork**1.15
            # 0 = middle of the cloth, 1 = hem; from sf on the two tails part
            vv = lo[:, None] + (1 - lo)[:, None] * v[None]
            y = sg * vv * wd[:, None] * 0.5
            diag = 0.38 * sc
            q: F64 = cs[:, :, None] + w[:, :, None] * y[None, ..., None]
            # folds lie across: the upper hem runs ahead of the lower; and the cloth is hollow between them
            off = -(y / (0.5 * hs))[None] * diag * np.sin(psi)[..., None] * 0.55 + (
                dps[..., None] * (4 * (y / hs) ** 2 - 0.33)[None]
            ) * (-0.045 * sc)
            # the tails go their own ways; small pleats start at the cords
            off = (
                off
                + ((fork * sg * 0.10 * sc)[None] * np.sin(k1 * 1.3 * (s - c * ts) + ph[11] + sg * 1.1))[..., None]
                + (
                    (0.015 * sc * np.exp(-s / (0.8 * sc)) * (1 - np.exp(-s / (0.10 * sc))))[:, None]
                    * np.cos(y / (hs * 0.5) * 7.5 + ph[6])
                )[None]
            )
            q = q + ms[:, :, None] * off[..., None]
            i = np.arange(ns + 1)[:, None] * cols + h * (nv + 1) + np.arange(nv + 1)[None]
            ps[:, (b * m + i).ravel()] = q.reshape(fs, -1, 3)
            hem = np.minimum(
                (1 - vv) * wd[:, None] * 0.5, np.where(fork[:, None] > 0, (vv - lo[:, None]) * wd[:, None] * 0.5, 9.0)
            )
            at.append(
                Weave(
                    points=b * m + i.ravel(),
                    along=np.repeat(s, nv + 1) / sc,
                    across=(y / sc).ravel(),
                    hem=np.minimum(hem, 0.5).ravel() / sc,
                    pennon=np.full(i.size, float(b)),
                    length=np.full(i.size, item / sc),
                )
            )
    n_f = int(np.floor(sf * ns))
    sides: list[Ints] = []
    for h in (0, 1):
        j, i = np.meshgrid(np.arange(ns), np.arange(nv), indexing="ij")

        def a(jj: Ints, ii: Ints) -> Ints:
            return jj * cols + (np.where((ii == 0) & (jj <= n_f), 0, h * (nv + 1)) + ii)

        o = np.stack([a(j, i), a(j + 1, i), a(j + 1, i + 1), a(j, i + 1)], -1).reshape(-1, 4)
        sides.append(o if h == 1 else o[:, ::-1])
    qs = np.concatenate(sides)
    nq = len(qs)
    t_ = empire_kit.Tpl(
        verts=ps[0],
        loops=(qs[None] + np.arange(nb)[:, None, None] * m).reshape(-1),
        counts=np.full(nb * nq, 4),
        mats=np.full(nb * nq, empire_kit.CO, np.int16),
        smooth=np.ones(nb * nq, bool),
        tint=np.zeros(nb * m, np.float32),
        rnd=np.zeros(nb * m, np.float32),
    )
    o = empire_life.cached(name, t_, ps, f0 - 1, ms=[silk_mat()] * len(empire_kit.MATS))
    me = mesh(o)
    idx = np.concatenate([q.points for q in at])
    for n_, parts in (
        ("sl", [q.along for q in at]),
        ("sv", [q.across for q in at]),
        ("hem", [q.hem for q in at]),
        ("fid", [q.pennon for q in at]),
        ("len", [q.length for q in at]),
    ):
        a_all = np.zeros(nb * m, np.float32)
        a_all[idx] = np.concatenate(parts)
        bl.layer(me, n_, "FLOAT", "POINT").data.foreach_set("value", a_all)
    return o

def silk_mat() -> bpy.types.Material:
    if made := bl.find(bpy.data.materials, "ter_silk"):
        return made
    g, fin, lod, _on, px = _sh("ter_silk")
    s, v, hem, fid, _ln = [g.attr(k) for k in ("sl", "sv", "hem", "fid", "len")]
    fi = g.round(fid)
    r = g.white(g.xyz(fi, 3.1, 7.7), out="Color")
    back = g.geo("Backfacing")
    uv = g.xyz(s, v, fi * 3.7)
    # cloth: terracotta, a little faded and uneven; the other side old gold. A woven pattern that only the light
    # shows: upright strokes in lozenges
    n = g.noise(uv, 1.6, detail=3, rough=0.6)
    st = g.noise(uv * (38.0, 3.0, 1.0), 1.0, detail=2)
    fr = g.mix((0.430, 0.108, 0.034), (0.560, 0.175, 0.058), g.step(0.30, 0.70, n + (r.x - 0.5) * 0.35))
    bk = g.mix((0.600, 0.250, 0.080), (0.760, 0.390, 0.140), g.step(0.30, 0.70, n))
    a_, b_ = s / 0.150, v / 0.150
    _ = g.floor(a_ + b_) + g.floor(a_ - b_) * 7.0
    p_, q_ = g.m("FRACT", a_ + b_) - 0.5, g.m("FRACT", a_ - b_) - 0.5
    lx, ly = (p_ + q_) * 0.5, (p_ - q_) * 0.5
    dam = g.step(0.30, 0.22, g.abs(ly) + g.abs(lx) * 0.0) * g.step(0.075, 0.050, g.abs(lx))
    rim_ = g.step(0.440, 0.475, g.max(g.abs(p_), g.abs(q_)))
    dam = g.max(dam, rim_ * 0.7) * lod(0.05)
    c = g.mix(fr, bk, back)
    c = c * (0.90 + 0.22 * st) * (1.0 + dam * 0.16)
    # gold: braid along the hem, a thin line inside it, the sun of 24 thin rays, twelve long and twelve short
    hx, hy = s - 0.62, v
    rs = g.sqrt(hx * hx + hy * hy)
    an = g.atan2(hy, hx) * (24.0 / (2 * math.pi))
    i_ = g.floor(an + 0.5)
    da = g.abs(an - i_) * (2 * math.pi / 24.0) * rs
    lg = g.m("FLOORED_MODULO", i_, 2.0)
    len_ = g.mix(0.152, 0.112, lg)
    w = g.max(0.0052, px * 0.55)
    ray = (
        g.step(w * 1.35, w * 0.65, da)
        * g.step(0.058, 0.062, rs)
        * g.step(len_ + 0.004, len_ - 0.004, rs)
        * g.min(1.0, 0.0104 / px)
    )
    core = g.step(0.043, 0.038, rs)
    ring = g.step(0.0045, 0.0020, g.abs(rs - 0.0505))
    sun = g.max(ray, g.max(core, ring))
    br = g.step(0.0310, 0.0285, hem)
    tw = 0.72 + 0.28 * g.sin((s + hem * 1.2) * 620.0) * lod(0.010)
    ln2 = g.step(0.0036, 0.0018, g.abs(hem - 0.0460))
    head = g.step(0.055, 0.050, s)
    gold = g.max(g.max(br, head), g.max(ln2 * lod(0.012) * 0.9 + ln2 * 0.0, sun))
    au = g.mix((0.80, 0.530, 0.180), (1.0, 0.780, 0.360), g.step(0.35, 0.65, g.noise(uv, 31.0, detail=2))) * tw
    c = g.mix(c, au, gold)
    # creases: it lay folded every 46 centimetres and once along its middle; fine wrinkles across; twill
    fx = g.m("FRACT", s / 0.46 + r.y) - 0.5
    cr = g.exp(g.abs(fx) * (-0.46 / 0.012)) + g.exp(g.abs(v) * (-1.0 / 0.010)) * 0.6
    wr = g.noise(uv * (5.0, 13.0, 1.0) + g.xyz(0.0, s * 2.0, 0.0), 1.0, detail=3, rough=0.62)
    tl = g.sin((s * 0.7 + v) * 1400.0) * lod(0.0045) * 0.00012
    h = cr * 0.0060 * lod(0.02) + (wr - 0.5) * 0.0190 * lod(0.05) + dam * 0.0006 + gold * 0.0022 * lod(0.02) + tl
    nr = flora.bump(g, h, 1.0, 0.85)
    c = c * (1.0 - cr * 0.13 * lod(0.03))
    b = g.call(
        t="ShaderNodeBsdfPrincipled",
        ins={
            "Base Color": c,
            "Roughness": g.mix(g.mix(0.46, 0.33, dam), 0.34, gold),
            "Metallic": gold * 0.25,
            "Specular IOR Level": 0.52,
            "Sheen Weight": 0.22,
            "Sheen Roughness": 0.45,
            "Normal": nr,
        },
    )
    if (node := b.s.node) is None:
        raise ValueError("a shader without a node")
    g.put(node.inputs["Sheen Tint"], (1.0, 0.70, 0.45, 1))
    tc = g.mix(fr, bk, 0.35) * (1.75, 1.50, 1.05)
    tc = g.mix(tc, (0.34, 0.20, 0.065), gold * 0.85)
    tr = g.call("ShaderNodeBsdfTranslucent", {"Color": tc * (0.90 + 0.22 * st), "Normal": nr})
    full = g.mixsh(g.mix(0.46, 0.18, gold), b, tr)
    lo = g.mixsh(
        f=0.40,
        a=g.call("ShaderNodeBsdfDiffuse", {"Color": (0.47, 0.16, 0.055, 1)}),
        b=g.call("ShaderNodeBsdfTranslucent", {"Color": (0.60, 0.22, 0.06, 1)}),
    )
    return fin(
        g.mixsh(
            f=g.path("Is Camera Ray"),
            a=lo,
            b=g.addsh(full, g.emission(g.mix(tc * (1.0, 0.92, 0.80), au, gold), g.mix(0.075, 0.16, gold))),
        )
    )
