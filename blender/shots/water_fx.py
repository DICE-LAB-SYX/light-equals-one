from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Final, cast, final

from blender.lib import opus_lib
from blender.lib.opus_lib import add_node, area, connect, emit, lin, new_mat, obj
from blender.shots import nx, sea
from blender.shots.nx import NX, V, gn, use
from blender.shots.once import once
from common import bl
from common.bl import material_cycles, object_cycles, setup
from common.kinds import F64, Ints, Point, Row, Vec, xyz
from common.paths import PYTHON, ROOT

import bmesh
import bpy
import numpy as np

# a mesh that is another one on every frame: positions of the points, values that go with them
type Motion = Callable[[int], tuple[F64, dict[str, F64]]]
# (direction the light comes from, sharpness, strength, colour) of a light that a mirror of rings shows
type Lamp = tuple[Point, float, float, Point]

WIND: Final[tuple[float, float, float]] = (0.25, -1.5, 0.0)
GRAV: Final[float] = 9.81

def _mesh(name: str, ps: F64, fs: Sequence[Sequence[int]], attrs: Mapping[str, F64]) -> bpy.types.Mesh:
    if known := bl.find(bpy.data.meshes, name):
        return known
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(ps, float).tolist(), [], fs)
    for k, v in attrs.items():
        a = np.asarray(v, np.float32)
        flat = a.ndim != 2
        q = bl.layer(me, k, "FLOAT" if flat else "FLOAT_VECTOR", "POINT")
        bl.fill(q.data, "value" if flat else "vector", a.ravel())
    if fs:
        bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    return me

def ballistic(x: NX, i: dict[str, V]) -> tuple[V, V, V, V]:
    """-> t (s since the kick), age (s), position, velocity"""
    t = (nx.frame(x) - i["t0"]) / 24.0
    age = x.max(t - x.named("b"), 0.0)
    tau = x.named("tau")
    v0 = x.named("v0", "FLOAT_VECTOR")
    p = x(x.nt.nodes.new("GeometryNodeInputPosition").outputs[0])
    e = x.exp(age / tau * -1.0)
    vt = x.vec(WIND[0], WIND[1], 0.0) * x.sat(0.55 / tau * 0.35) + x.vec(0.0, 0.0, 1.0) * (tau * -GRAV * i["g"])
    return t, age, p + vt * age + (v0 - vt) * (tau * (1.0 - e)), vt + (v0 - vt) * e

def _alive(g: bpy.types.GeometryNodeTree, x: NX, geo: bpy.types.NodeSocket, t: V, life: V) -> bpy.types.NodeSocket:
    """lazy switch: nothing is computed outside the life of the splash"""
    s = g.nodes.new("GeometryNodeSwitch")
    _ = setup(s, input_type="GEOMETRY")
    a = x.op("MULTIPLY", t > -0.05, t < life)
    x.put(s.inputs[0], a)
    _ = g.links.new(geo, s.inputs[2])
    return s.outputs[0]

def drops_group() -> bpy.types.GeometryNodeTree:
    return nx.group("FX_drops", _drops_group)

def _drops_group(name: str) -> bpy.types.GeometryNodeTree:
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("life", 3.6), ("g", 1.0), ("size", 1.0), ("zmin", -0.05)])
    t = (nx.frame(x) - i["t0"]) / 24.0
    geo = _alive(g, x, geo, t, i["life"])
    t, age, p, ve = ballistic(x, i)
    d = setup(x.node("GeometryNodeDeleteGeometry"), domain="POINT")
    _ = g.links.new(geo, d.inputs[0])
    z = x.xyz(p)[2]
    x.put(d.inputs[1], x.op("MAXIMUM", x.op("MAXIMUM", (t - x.named("b")) < 0.0, z < i["zmin"]), age > x.named("life")))
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(d.outputs[0], n.inputs[0])
    x.put(n.inputs["Position"], p)
    m = x.node("GeometryNodeMeshToPoints")
    _ = g.links.new(n.outputs[0], m.inputs[0])
    fade = (1.0 - x.sat(age / x.named("life")) * 0.55) * (1.0 - x.smooth(0.7, 1.0, age / x.named("life")))
    x.put(m.inputs["Radius"], x.named("r") * fade * i["size"])
    q = x.store(m.outputs[0], "velocity", ve, "FLOAT_VECTOR")
    sm = x.node("GeometryNodeSetMaterial")
    mt = bl.plug(g, "mat", "NodeSocketMaterial")
    gi = next(n for n in g.nodes if n.type == "GROUP_INPUT")
    _ = g.links.new(q, sm.inputs[0])
    _ = g.links.new(gi.outputs["mat"], sm.inputs["Material"])
    _ = g.links.new(sm.outputs[0], out)
    g["ids"] = {**cast(Mapping[str, str], g["ids"]), "mat": mt.identifier}
    return g

def sheet_group() -> bpy.types.GeometryNodeTree:
    return nx.group("FX_sheet", _sheet_group)

def _sheet_group(name: str) -> bpy.types.GeometryNodeTree:
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("life", 2.4), ("g", 1.0)])
    t = (nx.frame(x) - i["t0"]) / 24.0
    geo = _alive(g, x, geo, t, i["life"])
    t, age, p, ve = ballistic(x, i)
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    x.put(n.inputs["Position"], p)
    q = x.store(n.outputs[0], "age", age)
    q = x.store(q, "velocity", ve, "FLOAT_VECTOR")
    _ = g.links.new(q, out)
    return g

# ---------------------------------------------------------------- materials
SUNDIR: Final[tuple[float, float, float]] = (0.0, 0.985, 0.17)

def spray_light(x: NX, lo: float = 0.95, hi: float = 2.1, p: float = 5.0) -> tuple[V, V]:
    """spray scatters light forward: blazing when we look into the sun, soft ivory when the sun is behind us ->
    (colour, strength)"""
    i = x(x.nt.nodes.new("ShaderNodeNewGeometry").outputs["Incoming"])
    c = x.sat(x.dot(i, (-SUNDIR[0], -SUNDIR[1], -SUNDIR[2])))
    w = x.op("POWER", c, p)
    return x.col((1.0, 0.80, 0.60, 1), (1.0, 0.88, 0.70, 1), w), x.mix(lo, hi, w)

def m_drop() -> bpy.types.Material:
    if known := bl.find(bpy.data.materials, "FX_water"):
        return known
    m, nt, o = new_mat("FX_water")
    x = NX(nt)
    c, k = spray_light(x, 0.60, 2.1)
    e = add_node(nt, "ShaderNodeEmission")
    connect(nt, c.s, e.inputs[0])
    connect(nt, k.s, e.inputs[1])
    d = add_node(nt, "ShaderNodeBsdfDiffuse")
    bl.put(d.inputs[0], (0.8, 0.76, 0.70, 1))
    s = add_node(nt, "ShaderNodeMixShader")
    bl.put(s.inputs[0], 0.30)
    connect(nt, e.outputs[0], s.inputs[1])
    connect(nt, d.outputs[0], s.inputs[2])
    connect(nt, s.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    return m

def m_spark() -> bpy.types.Material:
    if known := bl.find(bpy.data.materials, "FX_spark"):
        return known
    m = emit("FX_spark", "#FFC46E", 26)
    material_cycles(m).emission_sampling = "NONE"
    return m

def m_sheet(
    name: str = "FX_sheetm",
    thr: float = 0.30,
    rate: float = 0.62,
    lip: float = 0.30,
    body: float = 0.88,
    fine: float = 3.4,
    born: float = 0.0,
    lum: float = 1.0,
) -> bpy.types.Material:
    """a torn sheet of water: dark glassy body that glows amber against the light, white foam where it tears"""
    if known := bl.find(bpy.data.materials, name):
        return known
    m, nt, o = new_mat(name)
    x = NX(nt)
    age = x.attr("age")
    h = x.attr("h")
    q = x.attr("q", out="Vector")
    n = x.noise(q * (1.0, 1.0, 0.23) + x.vec(0.0, 0.0, age * -0.55), 1.0, 5, 0.62, dist=0.35)
    n2 = x.noise(q * (fine, fine, fine * 0.17) + x.vec(0.0, 0.0, age * -1.1), 1.0, 4, 0.68)
    v = n * 0.62 + n2 * 0.38
    t_ = thr + age * rate + x.smooth(0.62, 1.0, h) * lip - (1.0 - h) * 0.10
    a = x.smooth(t_ - 0.012, t_ + 0.022, v)
    foam = 1.0 - x.smooth(t_ + 0.02, t_ + 0.16, v)
    foam = x.sat(foam + x.smooth(0.45, 1.0, h) * 0.45 + age * 0.55)
    gl = add_node(nt, "ShaderNodeBsdfGlossy")
    bl.put(gl.inputs["Roughness"], 0.12)
    bl.put(gl.inputs[0], (0.75, 0.72, 0.70, 1))
    tl = add_node(nt, "ShaderNodeBsdfTranslucent")
    bl.put(tl.inputs[0], (0.80, 0.42, 0.16, 1))
    b = add_node(nt, "ShaderNodeMixShader")
    bl.put(b.inputs[0], 0.45)
    connect(nt, gl.outputs[0], b.inputs[1])
    connect(nt, tl.outputs[0], b.inputs[2])
    c, k = spray_light(x, 0.90, 1.7)
    shade = 0.62 + n2 * 0.62
    w = add_node(nt, "ShaderNodeEmission")
    connect(nt, c.s, w.inputs[0])
    connect(nt, (k * shade * lum).s, w.inputs[1])
    eb = add_node(nt, "ShaderNodeEmission")
    connect(nt, x.col((0.55, 0.20, 0.05, 1), (1.0, 0.50, 0.18, 1), v).s, eb.inputs[0])
    connect(nt, (k * 0.30).s, eb.inputs[1])
    bb = add_node(nt, "ShaderNodeAddShader")
    connect(nt, b.outputs[0], bb.inputs[0])
    connect(nt, eb.outputs[0], bb.inputs[1])
    b = bb
    material_cycles(m).emission_sampling = "NONE"
    mm = add_node(nt, "ShaderNodeMixShader")
    connect(nt, foam.s, mm.inputs[0])
    connect(nt, b.outputs[0], mm.inputs[1])
    connect(nt, w.outputs[0], mm.inputs[2])
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    out = add_node(nt, "ShaderNodeMixShader")
    connect(nt, ((a * body) if not born else a * body * x.smooth(born * 0.35, born, age)).s, out.inputs[0])
    connect(nt, tr.outputs[0], out.inputs[1])
    connect(nt, mm.outputs[0], out.inputs[2])
    connect(nt, out.outputs[0], o.inputs["Surface"])
    return m

# ---------------------------------------------------------------- launch tables
@final
@dataclass(slots=True, frozen=True)
class Launch:
    """What throws the water up: radius, strength next to a column of the nave, number of drops."""

    r: float
    k: float
    n: int

PRE: Final[dict[str, Launch]] = {
    "column": Launch(r=2.55, k=1.0, n=62000),
    "aisle": Launch(r=1.7, k=0.68, n=26000),
    "pylon": Launch(r=1.6, k=0.78, n=26000),
    "lance": Launch(r=0.25, k=0.16, n=500),
    "ring": Launch(r=2.0, k=0.8, n=9000),
}

def fingers(rng: np.random.Generator, n: int = 19) -> Callable[[F64], F64]:
    """angular profile of a splash crown: broad waves plus sharp jets, 0..1"""
    a = np.linspace(0, 2 * np.pi, 721)
    f = np.zeros_like(a)
    for k in (2, 3, 5, 8):
        f += rng.random() * np.sin(a * k + rng.random() * 6.28) / k**0.55
    f = (f - f.min()) / (np.ptp(f))
    j = np.zeros_like(a)
    for _q in range(n):
        c = rng.random() * 6.28
        w = 0.05 + 0.07 * rng.random()
        d = np.abs((a - c + np.pi) % (2 * np.pi) - np.pi)
        j = np.maximum(j, (0.55 + 0.45 * rng.random()) * np.exp(-((d / w) ** 2)))
    return lambda p: np.interp(np.mod(p, 2 * np.pi), a, np.clip(0.45 * f + 0.62 * j, 0, 1))

def sq(phi: F64, k: float = 0.55) -> F64:
    """radius factor between circle and square (plinths are square)"""
    s = 1 / np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi)))
    return 1 + (np.minimum(s, 1.32) - 1) * k

def drops(kind: str, seed: int) -> bpy.types.Mesh:
    name = f"FXd_{kind}_{seed}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    q = PRE[kind]
    rng = np.random.default_rng(100 + seed)
    r0, k, n = q.r, q.k, q.n
    fg = fingers(rng)
    ps: list[F64] = []
    vs: list[F64] = []
    ts: list[F64] = []
    bs: list[F64] = []
    rs: list[F64] = []
    ls: list[F64] = []

    def put(p: F64, v: F64, tau: F64, b: F64, r: F64, life: F64) -> None:
        ps.append(p)
        vs.append(v)
        ts.append(tau)
        bs.append(b)
        rs.append(r)
        ls.append(life)

    def pol(phi: F64, r: F64, z: F64) -> F64:
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)

    def u(m: int) -> F64:
        return rng.random(m)

    def gauss(m: int) -> F64:
        return rng.normal(size=m)

    def clump(m: int, q: int = 26, s: float = 0.16) -> tuple[Ints, F64]:
        """index of the parent strand and a stretch factor along its flight"""
        c = rng.integers(0, max(1, m // q), m)
        return c, 1 + s * gauss(m)

    m = int(n * 0.52)
    c_, st = clump(m)
    m_ = c_.max() + 1
    phi = (u(m_) * 2 * np.pi)[c_]
    f = fg(phi)
    w = (u(m_) ** 0.55)[c_]
    j1, j2 = (1 + 0.10 * gauss(m_))[c_] * st, (1 + 0.25 * gauss(m_))[c_] * st
    phi = phi + 0.012 * gauss(m)
    r = r0 * sq(phi) + 0.35 * u(m)
    up = k * (15 + 46 * f) * (0.22 + 0.78 * w) * j1
    ou = k * (2.5 + 7 * (1 - w) + 3.0 * f) * j2
    rad = np.exp(gauss(m) * 0.55) * 0.0125
    # the crown
    put(
        p=pol(phi, r, 0 * phi),
        v=pol(phi, ou, up),
        tau=np.clip(0.20 + 0.30 * w + (0.09 * gauss(m_))[c_] + rad * 3, 0.12, 0.75),
        b=0.02 + 0.07 * u(m) * (1 - w),
        r=np.clip(rad, 0.005, 0.050) * k**0.5,
        life=0.40 + 1.5 * u(m) ** 2.6,
    )
    m = int(n * 0.16)
    phi = u(m) * 2 * np.pi
    ou = k * (10 + 17 * u(m))
    up = k * (1.5 + 7 * u(m) ** 2)
    # the low base surge
    put(
        p=pol(phi, r0 * sq(phi) + 0.3, 0 * phi + 0.1),
        v=pol(phi, ou, up),
        tau=0.18 + 0.2 * u(m),
        b=0.0 + 0.06 * u(m),
        r=np.clip(np.exp(gauss(m) * 0.5) * 0.012, 0.005, 0.045) * k**0.5,
        life=0.5 + 0.5 * u(m),
    )
    m = int(n * 0.055)
    phi = u(m) * 2 * np.pi
    tb = u(m) ** 1.4
    b = 0.02 + 0.42 * tb
    zt = (
        np.interp(b * 24, [0, 1, 2, 3, 4, 6, 8, 11], [14, 22, 29, 34, 38, 43, 45, 44])
        if kind == "column"
        else np.interp(b * 24, [0, 1, 2, 3, 4, 6, 8, 11], [8, 13, 17, 20, 22, 25, 26.5, 26])
    )
    c_, st = clump(m, 18, 0.12)
    phi = phi[c_ % m] + 0.02 * gauss(m)
    b = b[c_ % m]
    zt = zt[c_ % m]
    up = np.interp(b * 24, [0, 2, 4, 6, 8, 11], [60, 55, 36, 20, 8, 3]) * 0.55 * (0.6 + 0.5 * u(m)[c_ % m]) * st
    # what the capital carried up: falls as rain
    put(
        p=pol(phi, r0 * sq(phi) * 0.98, zt * (0.75 + 0.25 * u(m)) * (k if kind != "column" else 1)),
        v=pol(phi, 1.5 + 5 * u(m) ** 2, up * k),
        tau=0.35 + 0.55 * u(m),
        b=b,
        r=np.clip(np.exp(gauss(m) * 0.5) * 0.0125, 0.005, 0.045) * k**0.5,
        life=1.9 + 1.7 * u(m),
    )
    m = n - sum(len(p) for p in ps)
    phi = u(m) * 2 * np.pi
    f = fg(phi)
    w = u(m)
    # mist
    put(
        p=pol(phi, r0 * sq(phi) + 0.5 * u(m), 0.2 * u(m)),
        v=pol(phi, k * (5 + 9 * u(m)), k * (10 + 48 * f * w)),
        tau=0.07 + 0.11 * u(m),
        b=0.0 + 0.16 * u(m),
        r=np.clip(np.exp(gauss(m) * 0.35) * 0.0075, 0.004, 0.016) * k**0.5,
        life=0.5 + 1.1 * u(m) ** 1.6,
    )
    return _mesh(
        name=name,
        ps=np.concatenate(ps),
        fs=[],
        attrs={
            "v0": np.concatenate(vs),
            "tau": np.concatenate(ts),
            "b": np.concatenate(bs),
            "r": np.concatenate(rs),
            "life": np.concatenate(ls),
        },
    )

def crown(kind: str, seed: int) -> bpy.types.Mesh:
    """three torn sheets, one inside the other"""
    name = f"FXs_{kind}_{seed}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    q = PRE[kind]
    rng = np.random.default_rng(500 + seed)
    r0, k = q.r, q.k
    nu, nv = 168, 22
    ps: list[F64] = []
    vs: list[F64] = []
    ts: list[F64] = []
    bs: list[F64] = []
    hh: list[F64] = []
    qq: list[F64] = []
    fs: list[tuple[int, ...]] = []
    for s, (up0, up1, ou0, ou1, ta, bb) in enumerate(
        ((5, 58, 6.0, 3.2, 0.34, 0.0), (3, 38, 11, 6.5, 0.28, 0.02), (2, 17, 19, 13, 0.22, 0.0))
    ):
        fg = fingers(rng, [17, 23, 13][s])
        phi = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        h = np.linspace(0, 1, nv)
        ph, hq = np.meshgrid(phi, h)
        f = fg(ph)
        r = r0 * sq(ph) + 0.15 * s
        up = k * (up0 + (up1 - up0) * hq**1.25 * (0.42 + 0.58 * f))
        ou = k * (ou0 + (ou1 - ou0) * hq) * (1 + 0.18 * (f - 0.5))
        n0 = sum(len(p) for p in ps)
        jit = 0.04 * np.sin(ph * 9 + s)
        ps.append(np.stack([r * np.cos(ph), r * np.sin(ph), 0 * ph - 0.05], -1).reshape(-1, 3))
        vs.append(np.stack([ou * np.cos(ph + jit), ou * np.sin(ph + jit), up], -1).reshape(-1, 3))
        ts.append((ta * (0.75 + 0.5 * hq * f)).ravel())
        bs.append((bb + 0.03 * (1 - hq)).ravel())
        hh.append(hq.ravel())
        qq.append(
            np.stack([np.cos(ph) * r0 * 1.1 + s * 9, np.sin(ph) * r0 * 1.1 + seed * 5, hq * 14 * k], -1).reshape(-1, 3)
        )
        fs += [
            (n0 + j * nu + i, n0 + j * nu + (i + 1) % nu, n0 + (j + 1) * nu + (i + 1) % nu, n0 + (j + 1) * nu + i)
            for j in range(nv - 1)
            for i in range(nu)
        ]
    return _mesh(
        name=name,
        ps=np.concatenate(ps),
        fs=fs,
        attrs={
            "v0": np.concatenate(vs),
            "tau": np.concatenate(ts),
            "b": np.concatenate(bs),
            "h": np.concatenate(hh),
            "q": np.concatenate(qq),
        },
    )

def veil_mesh(kind: str = "capital", seed: int = 0) -> bpy.types.Mesh:
    """water let go along the edge of a capital during `pour` seconds; keeps hanging on the edge until its turn"""
    name = f"FXv_{kind}_{seed}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    half, pour, b0 = {"capital": (2.60, 0.95, 0.10), "mid": (1.93, 0.80, 0.08), "aisle": (1.68, 0.7, 0.10)}[kind]
    rng = np.random.default_rng(900 + seed)
    nu, nv = 132, 34
    phi = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    h = np.linspace(0, 1, nv)
    ph, hq = np.meshgrid(phi, h)
    s = 1 / np.maximum(np.abs(np.cos(ph)), np.abs(np.sin(ph))) if kind != "mid" else 1 + 0 * ph
    r = half * np.minimum(s, 1.38)
    fg = fingers(rng, 21)
    f = fg(ph)
    # h=1 leaves first (lowest later on)
    b = b0 + (1 - hq) * pour * (0.55 + 0.75 * f)
    up = (1.0 + 4.5 * f) * hq**3
    ou = (0.35 + 1.1 * f) * (0.4 + 0.6 * hq)
    ps = np.stack([r * np.cos(ph), r * np.sin(ph), 0 * ph], -1).reshape(-1, 3)
    vs = np.stack([ou * np.cos(ph), ou * np.sin(ph), up], -1).reshape(-1, 3)
    fs = [
        (j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i)
        for j in range(nv - 1)
        for i in range(nu)
    ]
    return _mesh(
        name=name,
        ps=ps,
        fs=fs,
        attrs={
            "v0": vs,
            "tau": np.full(nu * nv, 1.25),
            "b": b.ravel(),
            "h": (0.15 + 0.8 * hq).ravel(),
            "q": np.stack([np.cos(ph) * 30 + seed * 7, np.sin(ph) * 30, -hq * 11], -1).reshape(-1, 3),
        },
    )

# ---------------------------------------------------------------- calls
def eruption(
    f0: float, xy: tuple[float, float], kind: str = "column", seed: int = 0, z: float = 0.0
) -> list[bpy.types.Object]:
    out: list[bpy.types.Object] = []
    rot = (0, 0, (seed % 4) * math.pi / 2)
    o = obj(f"spray_{kind}_{f0}", drops(kind, seed % 3), None, loc=(*xy, z), rot=rot)
    _ = use(o, drops_group(), t0=float(f0) - 2.0, life=3.6 if kind == "column" else 2.8, g=1.0, size=1.0, mat=m_drop())
    out.append(o)
    me = crown(kind, seed % 3)
    mt = m_sheet()
    if not me.materials:
        me.materials.append(mt)
    o = obj(f"crown_{kind}_{f0}", me, loc=(*xy, z), rot=rot)
    _ = use(o, sheet_group(), t0=float(f0) - 2.2, life=1.45 if kind == "column" else 1.1, g=1.4)
    out.append(o)
    return out

def veil(
    f0: float, parent: bpy.types.Object | None, z: float, kind: str = "capital", seed: int = 0
) -> bpy.types.Object:
    me = veil_mesh(kind, seed % 2)
    mt = m_sheet("FX_veilm", thr=0.50, rate=0.085, lip=0.10, body=0.40, fine=2.2, born=0.42, lum=0.72)
    if not me.materials:
        me.materials.append(mt)
    o = obj(f"veil_{kind}_{f0}", me, loc=(0, 0, z), parent=parent)
    _ = use(o, sheet_group(), t0=float(f0), life=2.6, g=2.6)
    return o

def spark_mesh(seed: int = 0, n: int = 420) -> bpy.types.Mesh:
    rng = np.random.default_rng(70 + seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 2] = d[:, 2] * 0.7 + 0.15
    sp = 3 + 13 * rng.random(n) ** 2
    return _mesh(
        name=f"FXk_{seed}",
        ps=d * 0.3,
        fs=[],
        attrs={
            "v0": d * sp[:, None],
            "tau": 0.16 + 0.4 * rng.random(n),
            "b": 0.02 * rng.random(n),
            "r": np.clip(np.exp(rng.normal(size=n) * 0.5) * 0.022, 0.008, 0.07),
            "life": 0.25 + 0.9 * rng.random(n),
        },
    )

def lock_spark(f0: float, loc: Vec, seed: int = 0, size: float = 1.0) -> bpy.types.Object:
    o = obj(f"spark_{f0}", spark_mesh(seed % 3), loc=loc)
    _ = use(o, drops_group(), t0=float(f0) - 0.5, life=1.3, g=1.0, size=size, mat=m_spark())
    return o

def arc_mesh(span: float, rs: float, seed: int = 0, n: int = 9000) -> bpy.types.Mesh:
    """water thrown off two halves of an arch that stop dead: flies on along their last movement. origin = middle of
    the springing line, arch in the XZ plane"""
    name = f"FXa_{span:.1f}_{rs:.1f}_{seed}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    rng = np.random.default_rng(300 + seed)
    a = span / 2
    q = (a * a + rs * rs) / (2 * a)
    t1 = math.asin(min(1, rs / q))
    t = t1 * rng.random(n) ** 0.75
    s = np.where(rng.random(n) < 0.5, -1, 1.0)
    x = q - q * np.cos(t)
    z = q * np.sin(t)
    lev = np.hypot(x, z) / math.hypot(a, rs)
    vx = -z
    vz = x
    l_ = np.hypot(vx, vz) + 1e-6
    sp = lev * (5 + 17 * rng.random(n) ** 1.6)
    ps = np.stack([s * (-a + x), 0.9 * (rng.random(n) - 0.5), z + 0.6 * rng.random(n)], 1)
    vs = np.stack(
        [
            s * vx / l_ * sp + rng.normal(size=n) * 1.1,
            rng.normal(size=n) * 1.3,
            vz / l_ * sp + 1.5 + rng.normal(size=n) * 1.2,
        ],
        1,
    )
    return _mesh(
        name=name,
        ps=ps,
        fs=[],
        attrs={
            "v0": vs,
            "tau": 0.25 + 0.5 * rng.random(n),
            "b": 0.03 * rng.random(n),
            "r": np.clip(np.exp(rng.normal(size=n) * 0.5) * 0.014, 0.006, 0.05),
            "life": 1.2 + 1.3 * rng.random(n),
        },
    )

def arc_spray(f0: float, loc: Vec, rotz: float, span: float, rs: float, seed: int = 0) -> bpy.types.Object:
    o = obj(f"arcspray_{f0}", arc_mesh(span, rs, seed % 2), loc=loc, rot=(0, 0, rotz))
    _ = use(o, drops_group(), t0=float(f0) - 0.5, life=2.6, g=1.0, size=1.0, mat=m_drop())
    return o

# ---------------------------------------------------------------- simulated surface
def simulate(
    folder: str,
    events: Sequence[Sequence[float]],
    solid: Sequence[Sequence[float]],
    f0: int,
    f1: int,
    calm: tuple[float, float] = (0.0, 3.6),
) -> str:
    """runs water_sim.py once per set of events (cached by hash) -> folder"""
    j = json.dumps({"f0": f0, "f1": f1, "ev": events, "solid": solid, "calm": calm}, sort_keys=True)
    src = Path(ROOT + "/blender/shots/water_sim.py").read_text(encoding="utf-8")
    h = hashlib.md5((j + src).encode()).hexdigest()[:10]
    d = f"{folder}_{h}"
    with once(d):
        if not os.path.exists(f"{d}/{f1:04d}.exr"):
            os.makedirs(d, exist_ok=True)
            _ = Path(d + "/ev.json").write_text(j)
            _ = subprocess.run([PYTHON, "-m", "blender.shots.water_sim", d + "/ev.json", d], check=True)
    return d

def water_tex(x: NX, p: V, folder: str, f0: int, f1: int) -> list[V]:
    """image sequence of the simulation, looked up at world position p -> height, foam, mist"""
    if (im := bl.find(bpy.data.images, "WATERSIM")) is None:
        im = bpy.data.images.load(f"{folder}/{f0:04d}.exr")
        im.name = "WATERSIM"
        im.source = "SEQUENCE"
        _ = setup(im.colorspace_settings, name="Non-Color")
    t = setup(x.nt.nodes.new("ShaderNodeTexImage"), image=im, extension="EXTEND", interpolation="Cubic")
    u = bl.exact(t, bpy.types.ShaderNodeTexImage).image_user
    u.frame_duration = f1 - f0 + 1
    u.frame_start = f0
    u.frame_offset = f0 - 1
    u.use_auto_refresh = True
    a, b, _ = x.xyz(p)
    connect(x.nt, x.vec((a + 56.0) / 112.0, (b - 18.0) / 214.0, 0.0).s, t.inputs[0])
    s = x.nt.nodes.new("ShaderNodeSeparateColor")
    connect(x.nt, t.outputs[0], s.inputs[0])
    return [x(q) for q in s.outputs[:3]]

def ring_group() -> bpy.types.GeometryNodeTree:
    return nx.group("FX_ring", _ring_group)

def _ring_group(name: str) -> bpy.types.GeometryNodeTree:
    g, x, i, out, geo = gn(name, [("t0", 0.0), ("R", 19.0), ("tau", 0.42), ("w", 0.028), ("life", 1.5)])
    t = (nx.frame(x) - i["t0"]) / 24.0
    geo = _alive(g, x, geo, t + 0.0, i["life"])
    t = x.max((nx.frame(x) - i["t0"]) / 24.0, 0.0)
    p = x(g.nodes.new("GeometryNodeInputPosition").outputs[0])
    d = x.norm(p * (1.0, 1.0, 0.0))
    s_ = x.named("side")
    r = i["R"] * (1.0 - x.exp(t / i["tau"] * -1.0)) + 0.10
    w = i["w"] * (0.35 + r * 0.10)
    n = x.node("GeometryNodeSetPosition")
    _ = g.links.new(geo, n.inputs[0])
    q = d * (r + s_ * w)
    x.put(n.inputs["Position"], q)
    st = x.store(n.outputs[0], "age", t / i["life"])
    _ = g.links.new(st, out)
    return g

def step_rings(
    steps: Sequence[tuple[float, tuple[float, float]]],
    color: str = "#FFE9C4",
    power: float = 5.5,
    rs: float = 19.0,
    tau: float = 0.42,
    w: float = 0.028,
    life: float = 1.5,
) -> list[bpy.types.Object]:
    """a thin ring of light leaves her boot with every step: [(frame,(x,y)),...]. R: how far it runs (metres), tau:
    how soon (seconds), w: how wide it is, life: seconds"""
    n = 360
    a = np.arange(n) * 2 * np.pi / n
    ps = np.concatenate([np.stack([np.cos(a) * r, np.sin(a) * r, 0 * a], 1) for r in (0.98, 1.02)])
    fs = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    me = _mesh("FXring", ps, fs, {"side": np.r_[-np.ones(n), np.ones(n)]})
    if not me.materials:
        m, nt, o = new_mat("FX_ringm")
        x = NX(nt)
        ag = x.attr("age")
        k = x.sat(1.0 - ag)
        e = add_node(nt, "ShaderNodeEmission")
        bl.put(e.inputs[0], lin(color))
        connect(nt, (k * k * power).s, e.inputs[1])
        tr = add_node(nt, "ShaderNodeBsdfTransparent")
        mx = add_node(nt, "ShaderNodeMixShader")
        connect(nt, x.smooth(0.0, 0.35, k).s, mx.inputs[0])
        connect(nt, tr.outputs[0], mx.inputs[1])
        connect(nt, e.outputs[0], mx.inputs[2])
        connect(nt, mx.outputs[0], o.inputs["Surface"])
        material_cycles(m).emission_sampling = "NONE"
        me.materials.append(m)
    out: list[bpy.types.Object] = []
    for f, xy in steps:
        o = obj(f"ring_{f:.0f}", me, loc=(*xy, 0.012))
        _ = use(o, ring_group(), t0=float(int(f)), R=rs, tau=tau, w=w, life=life)
        o.visible_shadow = False
        object_cycles(o).use_motion_blur = False
        out.append(o)
    return out

def burst(
    name: str,
    f0: float,
    loc: Vec,
    r0: float,
    up: tuple[float, float],
    ou: tuple[float, float],
    tau: tuple[float, float],
    n: int,
    rad: tuple[float, float],
    life: tuple[float, float],
    square: float = 0.0,
    seed: int = 1,
    mat: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    arc: tuple[float, float] | None = None,
    g: float = 1.0,
    lead: float = 0.6,
    zmin: float = -0.05,
) -> bpy.types.Object:
    """free splash for close-ups: ring of radius r0; up, ou, tau, rad, life = (min,max) ; square 0..1 follows a square
    plinth; arc=(a0,a1) limits the directions"""
    rng = np.random.default_rng(seed)
    c = rng.integers(0, max(1, n // 14), n)
    m = c.max() + 1
    u = rng.random
    a0, a1 = arc or (0, 2 * np.pi)
    phi = (a0 + (a1 - a0) * u(m))[c] + 0.03 * rng.normal(size=n)
    w = u(m)[c]
    st = 1 + 0.16 * rng.normal(size=n)
    fg = fingers(rng, 23)
    f = fg(phi)
    r = r0 * (sq(phi, 1.0) if square else np.ones(n))
    v = np.stack([np.cos(phi), np.sin(phi)], 1)
    vu = (up[0] + (up[1] - up[0]) * w * (0.35 + 0.65 * f)) * st
    vo = (ou[0] + (ou[1] - ou[0]) * u(m)[c]) * st
    me = _mesh(
        name=f"FXb_{name}",
        ps=np.stack([v[:, 0] * r, v[:, 1] * r, 0 * r], 1),
        fs=[],
        attrs={
            "v0": np.stack([v[:, 0] * vo, v[:, 1] * vo, vu], 1),
            "tau": tau[0] + (tau[1] - tau[0]) * u(n),
            "b": 0.05 * u(n) * (1 - w),
            "r": np.clip(np.exp(rng.normal(size=n) * 0.6) * rad[0], rad[0] * 0.35, rad[1]),
            "life": life[0] + (life[1] - life[0]) * u(n),
        },
    )
    o = obj(name, me, loc=loc, parent=parent)
    _ = use(o, drops_group(), t0=float(f0) - lead, life=life[1] + 0.2, g=g, size=1.0, zmin=zmin, mat=mat or m_drop())
    return o

def shed(
    name: str,
    f0: float,
    loc: Vec,
    size: tuple[float, float],
    speed: tuple[float, float],
    tau: tuple[float, float],
    n: int,
    rad: tuple[float, float],
    life: tuple[float, float],
    seed: int = 1,
    mat: bpy.types.Material | None = None,
    lead: float = 0.6,
) -> bpy.types.Object:
    """drops torn off a whole surface (XZ rectangle, size=(w,h), centre loc), flying towards -Y"""
    rng = np.random.default_rng(seed)
    c = rng.integers(0, max(1, n // 9), n)
    m = c.max() + 1
    u = rng.random
    ps = np.stack(
        [
            (u(m) - 0.5)[c] * size[0] + 0.05 * rng.normal(size=n),
            np.zeros(n),
            (u(m) - 0.5)[c] * size[1] + 0.05 * rng.normal(size=n),
        ],
        1,
    )
    v = (speed[0] + (speed[1] - speed[0]) * u(m) ** 1.5)[c] * (1 + 0.2 * rng.normal(size=n))
    vs = np.stack([v * 0.35 * rng.normal(size=m)[c], -v, v * (0.25 + 0.35 * rng.normal(size=m))[c]], 1)
    me = _mesh(
        name=f"FXh_{name}",
        ps=ps,
        fs=[],
        attrs={
            "v0": vs,
            "tau": tau[0] + (tau[1] - tau[0]) * u(n),
            "b": 0.03 * u(n),
            "r": np.clip(np.exp(rng.normal(size=n) * 0.6) * rad[0], rad[0] * 0.35, rad[1]),
            "life": life[0] + (life[1] - life[0]) * u(n),
        },
    )
    o = obj(name, me, loc=loc)
    _ = use(o, drops_group(), t0=float(f0) - lead, life=life[1] + 0.2, g=1.0, size=1.0, mat=mat or m_drop())
    return o

def lip(
    name: str,
    f0: float,
    loc: Vec,
    r0: float,
    up: tuple[float, float],
    ou: tuple[float, float],
    tau: float,
    seed: int = 1,
    square: float = 1.0,
    life: float = 0.8,
    g: float = 1.4,
    lead: float = 0.6,
    scale: float = 1.0,
) -> bpy.types.Object:
    """free torn sheet for close-ups, three layers like crown()"""
    rng = np.random.default_rng(seed)
    nu, nv = 260, 26
    ps: list[F64] = []
    vs: list[F64] = []
    ts: list[F64] = []
    bs: list[F64] = []
    hh: list[F64] = []
    qq: list[F64] = []
    fs: list[tuple[int, ...]] = []
    for s_ in range(3):
        fg = fingers(rng, [31, 41, 25][s_])
        k = (1, 0.66, 0.36)[s_]
        phi = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        h = np.linspace(0, 1, nv)
        ph, hq = np.meshgrid(phi, h)
        f = fg(ph)
        r = r0 * (sq(ph, 1.0) if square else 1) + 0.02 * s_
        u = up[0] + (up[1] - up[0]) * k * hq**1.2 * (0.40 + 0.60 * f)
        o_ = (ou[0] + (ou[1] - ou[0]) * (1 - 0.45 * hq) * (1.6 - k)) * (1 + 0.25 * (f - 0.5))
        n0 = sum(len(p) for p in ps)
        ps.append(np.stack([r * np.cos(ph), r * np.sin(ph), 0 * ph - 0.01], -1).reshape(-1, 3))
        vs.append(np.stack([o_ * np.cos(ph), o_ * np.sin(ph), u], -1).reshape(-1, 3))
        ts.append((tau * (0.75 + 0.5 * hq * f)).ravel())
        bs.append((0.012 * s_ + 0.02 * (1 - hq)).ravel())
        hh.append(hq.ravel())
        qq.append(
            np.stack(
                [np.cos(ph) * r0 * 3.2 * scale + s_ * 9, np.sin(ph) * r0 * 3.2 * scale + seed * 5, hq * 9 * scale], -1
            ).reshape(-1, 3)
        )
        fs += [
            (n0 + j * nu + i, n0 + j * nu + (i + 1) % nu, n0 + (j + 1) * nu + (i + 1) % nu, n0 + (j + 1) * nu + i)
            for j in range(nv - 1)
            for i in range(nu)
        ]
    me = _mesh(
        name=f"FXl_{name}",
        ps=np.concatenate(ps),
        fs=fs,
        attrs={
            "v0": np.concatenate(vs),
            "tau": np.concatenate(ts),
            "b": np.concatenate(bs),
            "h": np.concatenate(hh),
            "q": np.concatenate(qq),
        },
    )
    if not me.materials:
        me.materials.append(m_sheet("FX_lip", thr=0.27, rate=1.25, lip=0.34, body=0.9, fine=3.4))
    o = obj(name, me, loc=loc)
    _ = use(o, sheet_group(), t0=float(f0) - lead, life=life, g=g)
    return o

# ---------------------------------------------------------------- a boot in shallow water, close enough to count drops
@final
class Live:
    """mesh whose points are a function of the frame: fn(frame) -> positions, {attribute: values}; the faces stay the
    same"""

    def __init__(
        self, name: str, fs: Sequence[Sequence[int]], fn: Motion, frames: tuple[int, int], mat: bpy.types.Material
    ) -> None:
        self.fn: Motion = fn
        self.fr: tuple[int, int] = frames
        p, at = fn(frames[0])
        me = bpy.data.meshes.new(name)
        me.from_pydata(p.tolist(), [], fs)
        bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(mat)
        for k, v in at.items():
            _ = bl.layer(me, k, "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT", "POINT")
        self.o: bpy.types.Object = obj(name, me)
        _LIVING.append(self)
        self.go(frames[0])

    def go(self, f: int) -> None:
        on = self.fr[0] <= f <= self.fr[1]
        if self.o.hide_render == on:
            # only when it changes: every setting makes Blender sort the whole scene again
            self.o.hide_render = self.o.hide_viewport = not on
        if not on:
            return
        p, at = self.fn(f)
        me = bl.mesh(self.o)
        bl.fill(me.vertices, "co", p.astype("f4").ravel())
        for k, v in at.items():
            bl.fill(bl.layer_of(me, k).data, "vector" if v.ndim == 2 else "value", v.astype("f4").ravel())
        me.update()
        me.update_tag()
        self.o.update_tag(refresh={"DATA"})

_LIVING: Final[list[Live]] = []

@bpy.app.handlers.persistent
def _live(sc: bpy.types.Scene, *_a: bpy.types.Depsgraph) -> None:
    for s in _LIVING:
        s.go(sc.frame_current)

def _live_sync(f: int) -> None:
    for s in _LIVING:
        s.go(f)
    if _LIVING:
        bl.refresh()

def live(name: str, fs: Sequence[Sequence[int]], fn: Motion, frames: tuple[int, int], mat: bpy.types.Material) -> Live:
    if _live not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(_live)
        opus_lib.PRE.append(_live_sync)
    return Live(name, fs, fn, frames, mat)

def m_water(name: str = "FX_clear", milk: float = 0.075) -> bpy.types.Material:
    """clear water: glass, a breath of milk in it so that it does not vanish before the dark"""
    if known := bl.find(bpy.data.materials, name):
        return known
    m, nt, o = new_mat(name)
    g = add_node(nt, "ShaderNodeBsdfGlass")
    bl.put(g.inputs["IOR"], 1.333)
    bl.put(g.inputs["Roughness"], 0.0)
    t = add_node(nt, "ShaderNodeBsdfTranslucent")
    bl.put(t.inputs[0], (1.0, 0.93, 0.82, 1))
    x = add_node(nt, "ShaderNodeMixShader")
    bl.put(x.inputs[0], milk)
    connect(nt, g.outputs[0], x.inputs[1])
    connect(nt, t.outputs[0], x.inputs[2])
    connect(nt, x.outputs[0], o.inputs["Surface"])
    return m

# m/s with which surface tension pulls the edge of a film back: sqrt(2 sigma / (rho thickness)), film of half a
# millimetre
CULICK: Final[float] = 0.55

class Crown:
    """The crown of water round a sole (kinematics after Yarin and Weiss 1995: the foot of the wall runs outwards like
    the square root of time, every ring of water keeps the velocity it left with; rim, fingers and pinch-off as in the
    photographs of Worthington and Edgerton).
    outline: centre (x,y), half axes (across, along) ; push: strength ; ahead: how much more is thrown forward (+y)"""

    def __init__(
        self,
        c: tuple[float, float],
        ax: tuple[float, float],
        push: float = 1.0,
        ahead: float = 0.35,
        n: int = 17,
        seed: int = 3,
        ns: int = 264,
        nq: int = 20,
        flare: float = 1.0,
    ) -> None:
        r = np.random.default_rng(seed)
        self.c: F64 = np.array(c, float)
        self.ax: tuple[float, float] = ax
        self.push: float = push
        self.flare: float = flare
        self.ns: int = ns
        self.nq: int = nq
        a = np.linspace(0, 2 * np.pi, ns, endpoint=False)
        self.a: F64 = a
        self.ring: F64 = np.stack([ax[0] * np.sin(a), ax[1] * np.cos(a)], 1)
        nn = np.stack([np.sin(a) / ax[0], np.cos(a) / ax[1]], 1)
        self.n: F64 = nn / np.linalg.norm(nn, axis=1, keepdims=True)
        self.side: F64 = 1 + ahead * np.cos(a)
        w = sum((r.normal() * np.sin(a * k + r.uniform(0, 6.28)) / k for k in (2, 3, 4, 5, 7)), np.zeros(ns))
        self.wave: F64 = 1 + 0.13 * w / np.abs(w).max()
        fa = np.sort((np.arange(n) + r.uniform(-0.34, 0.34, n)) / n * 2 * np.pi)
        self.fa: F64 = np.mod(fa, 2 * np.pi)
        self.fl: F64 = r.uniform(0.45, 1.25, n)
        self.fr: F64 = r.uniform(0.85, 1.35, n)
        self.nf: int = n
        d = np.abs((a[:, None] - self.fa[None] + np.pi) % (2 * np.pi) - np.pi)
        self.near: F64 = np.exp(-((d / 0.085) ** 2)).max(1)

    def at(self, i: Row | Ints, tau: F64, t: float | F64) -> tuple[F64, F64]:
        """water that left at time tau at place i (float index), seen at time t -> position, velocity"""
        i = np.asarray(i, float)
        j = np.floor(i).astype(int) % self.ns
        u = (i - np.floor(i))[..., None]
        k = (j + 1) % self.ns

        def between(q: F64) -> F64:
            return q[j] * (1 - u[..., 0]) + q[k] * u[..., 0]

        c = self.ring[j] * (1 - u) + self.ring[k] * u
        n = self.n[j] * (1 - u) + self.n[k] * u
        sd = between(self.side) * between(self.wave) * self.push
        d = 0.016 + 0.20 * np.sqrt(np.maximum(tau, 0) + 0.0004)
        w = (1.24 * np.exp(-tau / 0.050) + 0.10) * sd
        o = (0.62 * np.exp(-tau / 0.060) + 0.10) * sd * self.flare
        q = np.maximum(t - tau, 0)
        r = (d + o * q)[..., None]
        ps = np.concatenate([self.c + c + n * r, (w * q - 4.905 * q * q)[..., None]], -1)
        vs = np.concatenate([n * o[..., None], (w - 9.81 * q)[..., None]], -1)
        return ps, vs

    def edge(self, t: float) -> F64:
        """which water stands at the rim: the film is pulled back from its edge"""
        eat = CULICK * np.maximum(t - 0.045, 0) / 1.0
        return np.clip(0.003 + eat * 0.62 * (1.25 - 0.55 * self.near), 0.003, None)

    def faces(self) -> list[tuple[int, ...]]:
        ns, nq = self.ns, self.nq
        fs: list[tuple[int, ...]] = []

        def g(side: int, j: int, i: int) -> int:
            return side * ns * nq + j * ns + i % ns

        for j in range(nq - 1):
            for i in range(ns):
                fs += [
                    (g(0, j, i), g(0, j, i + 1), g(0, j + 1, i + 1), g(0, j + 1, i)),
                    (g(1, j, i), g(1, j + 1, i), g(1, j + 1, i + 1), g(1, j, i + 1)),
                ]
        for i in range(ns):
            fs += [
                (g(0, nq - 1, i), g(0, nq - 1, i + 1), g(1, nq - 1, i + 1), g(1, nq - 1, i)),
                (g(0, 0, i), g(1, 0, i), g(1, 0, i + 1), g(0, 0, i + 1)),
            ]
        b = 2 * ns * nq
        m = 8
        for i in range(ns):
            # rim
            fs += [
                (
                    b + i * m + k,
                    b + i * m + (k + 1) % m,
                    b + ((i + 1) % ns) * m + (k + 1) % m,
                    b + ((i + 1) % ns) * m + k,
                )
                for k in range(m)
            ]
        b += ns * m
        q = 12
        for f in range(self.nf):
            fs += [
                (
                    b + (f * q + item) * m + k,
                    b + (f * q + item) * m + (k + 1) % m,
                    b + (f * q + item + 1) * m + (k + 1) % m,
                    b + (f * q + item + 1) * m + k,
                )
                for item in range(q - 1)
                for k in range(m)
            ] + [tuple(b + f * q * m + k for k in range(m))[::-1], tuple(b + (f * q + q - 1) * m + k for k in range(m))]
        return fs

    def mesh(self, t: float) -> F64:
        ns, nq = self.ns, self.nq
        t = max(t, 0.006)
        e = np.minimum(self.edge(t), t - 0.002)
        i = np.arange(ns)
        q = np.linspace(0, 1, nq)[:, None]
        tau = t - (t - e[None]) * q**1.25
        ps, _v = self.at(np.broadcast_to(i, (nq, ns)), tau, t)
        ps[..., 2] = np.maximum(ps[..., 2], -0.004)
        ps[0, :, 2] = -0.004
        t1 = np.roll(ps, -1, 1) - np.roll(ps, 1, 1)
        t2 = np.gradient(ps, axis=0)
        nn = np.cross(t1, t2)
        nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9
        th = (0.00170 - 0.00062 * q)[..., None] * 0.5
        o_all = [(ps + nn * th).reshape(-1, 3), (ps - nn * th).reshape(-1, 3)]
        r: F64 = ps[-1]
        tg = np.roll(r, -1, 0) - np.roll(r, 1, 0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        up: F64 = ps[-1] - ps[-2]
        up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9
        sd = np.cross(tg, up)
        sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-9
        up = np.cross(sd, tg)
        grow = min(1.0, t / 0.05)
        die = np.clip((0.26 - t) / 0.10, 0, 1)
        rr = (0.00095 + 0.00085 * grow + 0.0011 * self.near * grow) * die
        k = np.arange(8) * 2 * np.pi / 8
        o_all.append(
            (
                r[:, None]
                + rr[:, None, None] * (np.cos(k)[None, :, None] * up[:, None] + np.sin(k)[None, :, None] * sd[:, None])
            ).reshape(-1, 3)
        )
        idx = self.fa / (2 * np.pi) * ns
        closed: F64 = np.r_[e, e[0]]
        e_ = np.interp(idx, np.arange(ns + 1), closed)
        b, vb = self.at(idx, e_, t)
        ln = self.fl * np.clip((t - 0.030) * 0.42, 0, 0.034) * np.clip((0.235 - t) / 0.07, 0, 1)
        dr = vb * np.array([1, 1, 0.55]) + np.array([0, 0, 0.55])
        dr /= np.linalg.norm(dr, axis=1, keepdims=True) + 1e-9
        x = np.linspace(0, 1, 12)
        ref = np.cross(dr, np.array([0, 0, 1.0]) + 1e-3)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        bi = np.cross(dr, ref)
        pr = 0.0017 * (1 - 0.58 * np.sin(np.pi * np.clip(x / 0.80, 0, 1)) ** 0.8) + 0.0016 * np.exp(
            -(((x - 0.90) / 0.085) ** 2)
        )
        pr[-1] = 0.0002
        pr[0] = 0.0016
        c = b[:, None] + dr[:, None] * (ln[:, None] * x[None])[..., None]
        rad = (self.fr[:, None] * pr[None]) * np.minimum(1, ln[:, None] / 0.006) * die
        o_all.append(
            (
                c[:, :, None]
                + rad[..., None, None]
                * (
                    np.cos(k)[None, None, :, None] * ref[:, None, None]
                    + np.sin(k)[None, None, :, None] * bi[:, None, None]
                )
            ).reshape(-1, 3)
        )
        ps = np.concatenate(o_all)
        ps[:, 2] = np.maximum(ps[:, 2], -0.004 - 0.002 * (ps[:, 2] < -0.004))
        return ps

    def beads(self, n: int, seed: int = 9) -> tuple[F64, F64, F64, F64]:
        """drops that leave the tips of the fingers, and the fine ones the first instant throws out: birth, place,
        velocity, radius"""
        r = np.random.default_rng(seed)
        m = int(n * 0.42)
        f = r.integers(0, self.nf, m)
        tb = r.uniform(0.034, 0.150, m)
        i = self.fa[f] / (2 * np.pi) * self.ns
        p, v = self.at(i, np.full(m, 0.004), tb)
        e = np.clip((tb - 0.03) * 0.42, 0, 0.03)[:, None]
        d = v * np.array([1, 1, 0.55]) + np.array([0, 0, 0.55])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = p + d * e * self.fl[f][:, None]
        v = v + d * r.uniform(0.05, 0.55, m)[:, None] + r.normal(0, 0.10, (m, 3))
        rs = np.exp(r.normal(np.log(0.0019), 0.36, m)).clip(0.0009, 0.0042)
        k = n - m
        i = r.uniform(0, self.ns, k)
        tb2 = r.uniform(0.003, 0.022, k)
        p2, v2 = self.at(i, tb2 * 0.4, tb2)
        v2 = v2 * r.uniform(0.8, 1.75, k)[:, None] + r.normal(0, 0.22, (k, 3))
        r2 = np.exp(r.normal(np.log(0.00075), 0.45, k)).clip(0.0003, 0.0021)
        return np.r_[tb, tb2], np.r_[p, p2], np.r_[v, v2], np.r_[rs, r2]

def _ball(sub: int = 2) -> tuple[F64, list[tuple[int, ...]]]:
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    vs = np.array([v.co[:] for v in bm.verts])
    fs = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return vs, fs

def boot_splash(
    name: str,
    f0: Vec,
    hits: Sequence[tuple[float, Crown]],
    f1: int,
    voxel: float = 0.0006,
    nb: int = 170,
    mat: bpy.types.Material | None = None,
    lamp: float = 26.0,
    until: int | None = None,
) -> list[bpy.types.Object]:
    """hits: [(frame, Crown), ...] in the frame of the boot (f0 = middle of the sole on the water). One closed
    surface: wall, rim and fingers are melted together, so the light runs through them as through one piece of water;
    the beads fly on their own. until: last frame of the crown, by itself a quarter of a second after the hit"""
    mat = mat or m_water()
    o_all: list[bpy.types.Object] = []
    foot: F64 = np.array(xyz(f0), float)
    bv, bf = _ball()
    for k, (t0, c) in enumerate(hits):

        def stand(f: int, c: Crown = c, t0: float = t0) -> tuple[F64, dict[str, F64]]:
            return c.mesh((f - t0) / 24.0) + foot, {}

        o = live(
            name=f"{name}{k}",
            fs=c.faces(),
            fn=stand,
            frames=(math.ceil(t0), int(t0 + 6) if until is None else until),
            mat=mat,
        ).o
        _ = setup(bl.modifier(o, "melt", "REMESH"), mode="VOXEL", voxel_size=voxel, use_smooth_shade=True)
        _ = setup(bl.modifier(o, "round", "SMOOTH"), factor=0.5, iterations=14)
        o_all.append(o)
        tb, p, v, r_ = c.beads(nb if k == 0 else nb // 2, seed=9 + k)
        n = len(tb)
        fs = [tuple(i + j * len(bv) for i in q) for j in range(n) for q in bf]

        def fly(
            f: int, tb: F64 = tb, ps: F64 = p, vs: F64 = v, rs: F64 = r_, t0: float = t0, n: int = n
        ) -> tuple[F64, dict[str, F64]]:
            a = (f - t0) / 24.0 - tb
            q = np.maximum(a, 0)[:, None]
            x = ps + vs * q
            x[:, 2] -= 4.905 * q[:, 0] ** 2
            u = vs.copy()
            u[:, 2] -= 9.81 * q[:, 0]
            on = (a > 0) & (x[:, 2] > rs * 0.4)
            r = np.where(on, rs, 0.0)
            s_ = np.linalg.norm(u, axis=1, keepdims=True) + 1e-6
            d = u / s_
            b = bv[None] * r[:, None, None]
            wob = 1 + 0.10 * np.sin(q * 95 + np.arange(n)[:, None])
            b = b + d[:, None] * (b @ d[..., None]) * (wob - 1)[..., None]
            return (x[:, None] + b).reshape(-1, 3) * 1.0 + foot, {
                "velocity": np.repeat(np.where(on[:, None], u * 0.45, 0.0), len(bv), 0)
            }

        o_all.append(live(f"{name}_beads{k}", fs, fly, (math.ceil(t0), f1), mat).o)
    # two small lamps that only the water sees: one low behind it, so that it glows through, one from the side of the
    # lens for the sparkle on the rim
    if lamp:
        c = bpy.data.collections.new(name + "_lit")
        for o in o_all:
            c.objects.link(o)
        for d, sz, w, col in (
            ((0.55, 0.75, 0.30), 0.34, lamp, "#FFD9A0"),
            ((-0.75, -0.45, 0.50), 0.18, lamp * 0.34, "#FFF3E2"),
        ):
            ls = area(foot + np.array(d), foot + np.array((0, 0, 0.03)), sz, w, col)
            ls.light_linking.receiver_collection = c
            ls.visible_volume_scatter = False
    return o_all

def ripples(
    name: str,
    steps: Sequence[sea.Footfall],
    lamps: Sequence[Lamp],
    radius: float = 1.5,
    gain: float = 0.20,
    pace: float = 2.0,
    fade: float = 0.9,
    z: float = 0.0035,
    scale: float = 0.55,
) -> bpy.types.Object:
    """still water that starts to ring: the dispersion table of sea.py bends a mirror that only shows the lamps named
    here -> additive sheet, the floor below stays as it is"""
    im = sea.ring_table()
    n = 128
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    me = bpy.data.meshes.new(name)
    me.from_pydata([(radius * math.cos(q), radius * math.sin(q), 0) for q in a], [], [tuple(range(n))])
    m, nt, o = new_mat(name)
    g = sea.G(nt)
    p = g.position()
    x, y, _ = g.sep(p)
    t = g.frame
    sx: sea.X | None = None
    sy: sea.X | None = None
    cx, cy = steps[0].x, steps[0].y
    for t0, px, py, size in steps:
        dx, dy = x - px, y - py
        r = g.max(g.sqrt(dx * dx + dy * dy), 1e-3)
        age = (t - t0) / 24.0
        red, _ = g.tex(im, r * (1.0 / (scale * sea.RING_R)), age * (pace / (math.sqrt(scale) * sea.RING_T)))
        k = red * g.exp(g.max(age, 0.0) * (-fade)) * g.smooth(age, 0.0, 0.06) * (gain * size)
        sx = sea.plus(sx, k * dx / r)
        sy = sea.plus(sy, k * dy / r)
    if sx is None or sy is None:
        raise ValueError("rings without a step")
    nrm = g.norm(g.xyz(sx * -1.0, sy * -1.0, 1.0))
    i = sea.X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True)
    r_ = nrm * (g.dot(nrm, i) * 2.0) - i
    r0 = g.xyz(0, 0, 1.0) * (g.dot((0, 0, 1.0), i) * 2.0) - i
    f = g.clamp(0.03 + 0.97 * g.m("POWER", 1.0 - g.max(g.dot(nrm, i), 0.0), 4.0))
    fd = g.smooth(g.sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)), radius, radius * 0.55)
    tot: bpy.types.NodeSocket | None = None
    for way, sh, st, col in lamps:
        d = np.array(way, float)
        d /= np.linalg.norm(d)
        at = xyz(d)
        e = g.m("POWER", g.max(g.dot(r_, at), 0.0), sh) - g.m("POWER", g.max(g.dot(r0, at), 0.0), sh)
        shine = g.emission((*col, 1), g.max(e, 0.0) * f * fd * st)
        tot = shine if tot is None else g.add(tot, shine)
    if tot is None:
        raise ValueError("a mirror without lamps")
    _ = nt.links.new(g.add(g.clear(), tot), o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    me.materials.append(m)
    b = obj(name, me, loc=(cx, cy, z))
    b.visible_shadow = False
    b.visible_glossy = False
    b.visible_diffuse = False
    return b
