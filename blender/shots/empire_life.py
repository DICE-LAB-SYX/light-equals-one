from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import math
import os
from pathlib import Path
import struct
import time
from typing import Final, final
import zlib

from blender.lib.opus_lib import add_node, connect, new_mat
from blender.shots import empire_base, empire_kit, empire_mats
from common import bl
from common.bl import fill, find, material_cycles, plug, put, setup
from common.kinds import F64, Floats, Point

import bpy
import numpy as np
from scipy.interpolate import CubicSpline

CACHE: Final[str] = empire_base.CACHE + "/pc2"
os.makedirs(CACHE, exist_ok=True)

type Six = tuple[float, float, float, float, float, float]

def points_file(name: str, p: Floats, f0: float, rate: float) -> str:
    """content-addressed cache file: parallel render processes share it, a change of the code makes a new one"""
    ps = np.asarray(p, "<f4")
    h = zlib.crc32(ps.tobytes(), zlib.crc32(f"{f0},{rate},{ps.shape}".encode()))
    path = f"{CACHE}/{name}_{h:08x}.pc2"
    if not os.path.exists(path):
        _write(path, ps, f0, rate)
        for q in os.listdir(CACHE):
            if q.startswith(name + "_") and time.time() - os.path.getmtime(CACHE + "/" + q) > 6 * 3600:
                with contextlib.suppress(OSError):
                    os.remove(CACHE + "/" + q)
    return path

def _write(path: str, ps: Floats, f0: float, rate: float) -> None:
    tmp = f"{path}.{os.getpid()}"
    with Path(tmp).open("wb") as h:
        _ = h.write(b"POINTCACHE2\0")
        _ = h.write(struct.pack("<iiffi", 1, ps.shape[1], float(f0), float(rate), ps.shape[0]))
        _ = h.write(ps.tobytes())
    try:
        os.replace(tmp, path)
    except PermissionError:
        os.remove(tmp)  # another process is reading an identical file

def play(o: bpy.types.Object, name: str, ps: Floats, f0: float, per: int = 1) -> None:
    """Let the points of a mesh move: ps[(f-f0)*per] = their positions at film frame f"""
    m = bl.modifier(o, "cache", "MESH_CACHE")
    _ = setup(m, cache_format="PC2", filepath=points_file(name, ps, f0, 1.0 / per))
    _ = setup(m, interpolation="LINEAR", time_mode="FRAME", play_mode="SCENE")
    _ = setup(m, frame_scale=float(per), frame_start=float(f0) * per, forward_axis="POS_Y", up_axis="POS_Z")

def cached(
    name: str,
    t: empire_kit.Tpl,
    ps: Floats,
    f0: float,
    ms: list[bpy.types.Material] | None = None,
    per: int = 1,
    uv: Floats | None = None,
) -> bpy.types.Object:
    """t: Tpl giving topology and attributes; ps[(f-f0)*per] = vertex positions at film frame f (world space)"""
    me = empire_mats.mesh_from(
        t=empire_kit.Tpl(np.asarray(ps[0], float), t.loops, t.counts, t.mats, t.smooth, t.tint, t.rnd), name=name, ms=ms
    )
    if uv is not None:
        fill(bl.uv(me, "UV"), "uv", np.asarray(uv, np.float32)[t.loops].ravel())
    o = empire_base.put(name, me)
    play(o, name, ps, f0, per)
    return o

# ---------------------------------------------------------------- paper birds
def bird_tpl(n: int, orange: float = 0.10, seed: int = 0) -> empire_kit.Tpl:
    r = np.random.default_rng(seed)
    fs = [(0, 2, 3), (2, 4, 5), (6, 7, 9, 8), (8, 9, 10), (12, 14, 13, 11), (13, 14, 15)]
    ls = np.concatenate([np.array(f) for f in fs])
    ns = np.array([len(f) for f in fs])
    m = 16
    lo = (ls[None] + np.arange(n)[:, None] * m).ravel()
    mat = np.where(r.random(n) < orange, empire_kit.PO, empire_kit.PA)
    return empire_kit.Tpl(
        verts=np.zeros((n * m, 3)),
        loops=lo,
        counts=np.tile(ns, n),
        mats=np.repeat(mat, len(fs)).astype(np.int16),
        smooth=np.zeros(n * len(fs), bool),
        tint=np.repeat(r.random(n), m).astype(np.float32),
        rnd=np.repeat(r.random(n), m).astype(np.float32),
    )

def bird_verts(p: F64, d: F64, up: F64, phi: F64, amp: F64, span: F64) -> Floats:
    """p,d,up (...,3); phi flap phase, amp radians, span = half wing span in metres -> (...,16,3)"""
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    s = np.cross(d, up)
    s /= np.linalg.norm(s, axis=-1, keepdims=True) + 1e-9
    u = np.cross(s, d)
    a1 = amp * np.sin(phi) + 0.10
    a2 = amp * 1.45 * np.sin(phi - 0.95) - 0.02
    c1, s1, c2, s2 = np.cos(a1), np.sin(a1), np.cos(a2), np.sin(a2)
    o = np.ones_like(a1)
    bob = -0.10 * amp * np.sin(phi)
    vs = [(0, 0.66, 0.00), (0, 0, 0.06), (0, -0.55, 0.05), (0, 0.05, -0.17), (-0.17, -0.86, 0.03), (0.17, -0.86, 0.03)]
    qs = [(x * o, y * o, h + bob) for x, y, h in vs]
    for q in (-1, 1):
        qs += [
            (q * 0.04 * o, 0.30 * o, 0.03 + bob),
            (q * 0.04 * o, -0.30 * o, 0.02 + bob),
            (q * (0.04 + 0.46 * c1), 0.20 * o, 0.03 + 0.46 * s1 + bob),
            (q * (0.04 + 0.46 * c1), -0.20 * o, 0.02 + 0.46 * s1 + bob),
            (q * (0.04 + 0.46 * c1 + 0.52 * c2), -0.16 * o, 0.02 + 0.46 * s1 + 0.52 * s2 + bob),
        ]
    a = np.stack([np.stack(q, -1) for q in qs], -2) * np.asarray(span)[..., None, None]
    return (
        p[..., None, :] + a[..., 0:1] * s[..., None, :] + a[..., 1:2] * d[..., None, :] + a[..., 2:3] * u[..., None, :]
    )

def birds(
    name: str,
    ps: F64,
    f0: float,
    span: float = 0.8,
    seed: int = 0,
    orange: float = 0.10,
    rate: tuple[float, float] = (2.4, 3.6),
    per: int = 1,
    glide: float = 0.45,
    vel: F64 | None = None,
    bank: float = 1.0,
    wt: F64 | None = None,
) -> bpy.types.Object:
    """ps (n, frames*per, 3) positions. Direction and bank come from the path, wing beats have gliding pauses. span:
    half wing span.
    wt: world time (frames) of every sample: when it stops the wings stop too, and shots that share a moment show the
    same wings"""
    dt = None if wt is None else np.maximum(np.gradient(np.asarray(wt, float)), 1e-3)[None, :, None]
    n, f, _ = ps.shape
    r = np.random.default_rng(seed + 5)
    v = (np.gradient(ps, axis=1) if dt is None else np.gradient(ps, axis=1) / dt) if vel is None else vel
    k = np.array([1, 2, 3, 2, 1.0]) / 9

    def smooth(x: F64) -> F64:
        return np.convolve(np.pad(x, 2, "edge"), k, "valid")

    vs = np.stack([np.apply_along_axis(smooth, 1, v[..., i]) for i in range(3)], -1)
    acc = np.gradient(vs, axis=1) if dt is None else np.gradient(vs, axis=1) / dt
    sp = np.linalg.norm(vs, axis=-1, keepdims=True) + 1e-6
    d = vs / sp
    al = acc - d * (acc * d).sum(-1, keepdims=True)
    up = np.array([0, 0, 1.0]) + al / (sp * 0.16 + 0.05) * bank
    up = up / np.linalg.norm(up, axis=-1, keepdims=True)
    d = d * np.array([1, 1, 0.75])
    t: F64 = (np.arange(f, dtype=float) / per / 24.0 if wt is None else (np.asarray(wt, float) - 2004.0) / 24.0)[None]
    w = r.uniform(*rate, n)[:, None]
    ph = r.uniform(0, 6.28, n)[:, None]
    g = np.clip(1.6 * np.sin(t * r.uniform(0.8, 1.6, n)[:, None] * 2 + ph * 3) + 0.9 - glide, 0.06, 1)
    phi = 2 * math.pi * w * t + ph
    am = 0.62 * g + 0.05
    sc = np.asarray(span) * np.ones(n) * r.uniform(0.82, 1.18, n)
    v_all = bird_verts(ps, d, up, phi, am, sc[:, None] * np.ones((1, f)))
    v_all = np.transpose(v_all, (1, 0, 2, 3)).reshape(f, -1, 3)
    return cached(name, bird_tpl(n, orange, seed), v_all, f0, per=per)

def smooth_noise(n: int, f: int, seed: int, period: int, per: int = 1, wt: F64 | None = None) -> F64:
    """(n,f,3) band-limited wander, about -1..1"""
    r = np.random.default_rng(seed)
    t = np.arange(f) / per if wt is None else np.asarray(wt, float) - 2004.0
    o = np.zeros((n, f, 3))
    for k, a in ((1.0, 0.6), (2.1, 0.3), (3.7, 0.16)):
        o += a * np.sin(
            2 * math.pi * t[None, :, None] * k / period * r.uniform(0.8, 1.2, (n, 1, 3)) + r.uniform(0, 6.28, (n, 1, 3))
        )
    return o

@final
class Rail:
    """arc length parametrisation of a path given as function f -> (3,) between two film frames, plus extra points
    behind its end"""

    def __init__(
        self, way: Callable[[float], F64], f0: float, f1: float, tail: Sequence[Point] = (), step: float = 0.25
    ) -> None:
        fr = np.arange(f0, f1 + 1e-6, step)
        ps: F64 = np.array([way(f) for f in fr])
        self.fr: F64 = fr
        q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
        self.sf: F64 = q
        if len(tail):
            ts = np.array(tail, float)
            a: F64 = np.r_[ps[-1:], ts]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
            u = np.arange(1.0, d[-1], 1.0)
            c = CubicSpline(d, a, bc_type=((1, (ps[-1] - ps[-5]) / max(1e-3, q[-1] - q[-5])), (2, (0, 0, 0))))
            ps = np.r_[ps, c(u)]
            q = np.r_[q, q[-1] + u]
        self.points: F64 = ps
        self.q: F64 = q
        self.len: float = q[-1]
        g = np.arange(0, self.len, 0.5)
        self.g: F64 = g
        self.grades: F64 = np.stack([np.interp(g, q, ps[:, k]) for k in range(3)], 1)
        k = np.hanning(21)
        k /= k.sum()
        ts = np.gradient(self.grades, axis=0)
        ts = np.stack([np.convolve(np.pad(ts[:, i], 10, "edge"), k, "valid") for i in range(3)], 1)
        self.tangents: F64 = ts / np.linalg.norm(ts, axis=1, keepdims=True)

    def s_at(self, f: float | F64) -> float | F64:
        return np.interp(f, self.fr, self.sf)

    def pos(self, x: F64) -> F64:
        x = np.clip(x, 0, self.g[-1])
        return np.stack([np.interp(x, self.g, self.grades[:, k]) for k in range(3)], -1)

    def frame(self, x: F64) -> tuple[F64, F64, F64]:
        """tangent, right, up at arc length x; on steep parts `up` turns away from the wall"""
        x = np.clip(x, 0, self.g[-1])
        t = np.stack([np.interp(x, self.g, self.tangents[:, k]) for k in range(3)], -1)
        t /= np.linalg.norm(t, axis=-1, keepdims=True)
        r = np.cross(t, np.array([0, 0.0, 1.0]) + 0 * t)
        m = np.linalg.norm(r, axis=-1, keepdims=True)
        r = np.where(m > 0.12, r / np.maximum(m, 1e-6), np.array([1.0, 0, 0]))
        return t, r, np.cross(r, t)

# ---------------------------------------------------------------- droplets
def drop_mat(
    name: str = "emp_drop", col: Point = (0.86, 0.93, 0.97), em: float = 0.55, soft: float = 0.0
) -> bpy.types.Material:
    """soft: cover of a drop that is thick in the middle and ends in nothing, 0: a solid one"""
    if made := find(bpy.data.materials, name):
        return made
    m, nt, o = new_mat(name)
    a = empire_base.G(nt)
    b = add_node(nt, "ShaderNodeBsdfDiffuse")
    put(b.inputs[0], (*col, 1))
    e = add_node(nt, "ShaderNodeEmission")
    put(e.inputs[0], (*col, 1))
    put(e.inputs[1], em)
    ad = add_node(nt, "ShaderNodeAddShader")
    connect(nt, b.outputs[0], ad.inputs[0])
    connect(nt, e.outputs[0], ad.inputs[1])
    sh = ad.outputs[0]
    material_cycles(m).emission_sampling = "NONE"
    if soft:
        ge = a.geo()
        f = a.m("POWER", a.m("ABSOLUTE", a.v("DOT_PRODUCT", ge["Normal"], ge["Incoming"], out=1)), 2.2)
        tr = add_node(nt, "ShaderNodeBsdfTransparent")
        ms = add_node(nt, "ShaderNodeMixShader")
        connect(nt, a.m("MULTIPLY", f, soft), ms.inputs[0])
        connect(nt, tr.outputs[0], ms.inputs[1])
        connect(nt, sh, ms.inputs[2])
        sh = ms.outputs[0]
    empire_base.finish(nt, o, sh)
    return m

def drops(
    name: str, ps: Floats, rs: Floats, f0: float, mat: bpy.types.Material | None = None, per: int = 1
) -> bpy.types.Object:
    """ps (frames*per, n, 3), rs (n,) radii: a mesh of loose vertices played from cache and turned into render spheres
    by one geometry node tree"""
    n = ps.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    fill(me.vertices, "co", np.asarray(ps[0], np.float32).ravel())
    fill(bl.layer(me, "rad", "FLOAT", "POINT").data, "value", np.asarray(rs, np.float32))
    mat = mat or drop_mat()
    me.materials.append(mat)
    o = empire_base.put(name, me)
    play(o, name, ps, f0, per)
    g = bl.geometry_group(name)
    _ = plug(g, "Geometry", "NodeSocketGeometry")
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    i = g.nodes.new("NodeGroupInput")
    q = g.nodes.new("NodeGroupOutput")
    mp = g.nodes.new("GeometryNodeMeshToPoints")
    at = g.nodes.new("GeometryNodeInputNamedAttribute")
    _ = setup(at, data_type="FLOAT")
    put(at.inputs["Name"], "rad")
    sm = g.nodes.new("GeometryNodeSetMaterial")
    put(sm.inputs["Material"], mat)
    _ = g.links.new(i.outputs[0], mp.inputs["Mesh"])
    _ = g.links.new(at.outputs["Attribute"], mp.inputs["Radius"])
    _ = g.links.new(mp.outputs[0], sm.inputs["Geometry"])
    _ = g.links.new(sm.outputs[0], q.inputs[0])
    _ = bl.nodes_modifier(o, g, "pts")
    return o

# ---------------------------------------------------------------- cloth
def flag_mat(
    name: str = "emp_banner",
    col: Point = (0.86, 0.190, 0.040),
    trim: Point = (1.0, 0.66, 0.27),
    aspect: float = 1.0,
    at: float = 0.5,
    size: float = 0.36,
) -> bpy.types.Material:
    """woven ribbon: gold hems and one upright stroke, the cursor, near the free end. No flower, no rays (FILM_BIBLE
    'The number 24'). aspect = height/width, at = height of the stroke 0..1, size = its length in widths"""
    if made := find(bpy.data.materials, name):
        return made
    m, nt, o = new_mat(name)
    a = empire_base.G(nt)
    uv = add_node(nt, "ShaderNodeUVMap")
    u, v, _ = a.xyz(uv.outputs[0])
    e = a.m("MINIMUM", u, a.m("SUBTRACT", 1.0, u))
    hem = a.m("MULTIPLY", a.m("GREATER_THAN", e, 0.035), a.m("LESS_THAN", e, 0.085))
    hem2 = a.m("MULTIPLY", a.m("GREATER_THAN", e, 0.115), a.m("LESS_THAN", e, 0.130))
    mask = a.m("MAXIMUM", hem, hem2)
    x = a.m("ABSOLUTE", a.m("SUBTRACT", u, 0.5))
    y = a.m("ABSOLUTE", a.m("MULTIPLY", a.m("SUBTRACT", v, at), aspect))
    s = a.m("MULTIPLY", a.m("LESS_THAN", x, 0.075), a.m("LESS_THAN", y, size))
    mask = a.m("MAXIMUM", mask, s)
    wv = a.noise(a.comb(a.m("MULTIPLY", u, 60), a.m("MULTIPLY", v, 60 * aspect), 0), 1.0, 2)
    base = a.mix(a.m("MULTIPLY", wv, 0.25), col, (col[0] * 0.72, col[1] * 0.72, col[2] * 0.72))
    c = a.mix(mask, base, trim)
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    connect(nt, c, b.inputs["Base Color"])
    connect(nt, a.m("MULTIPLY", mask, 0.6), b.inputs["Metallic"])
    connect(nt, a.m("SUBTRACT", 0.85, a.m("MULTIPLY", mask, 0.45)), b.inputs["Roughness"])
    put(b.inputs["Specular IOR Level"], 0.2)
    tr = add_node(nt, "ShaderNodeBsdfTranslucent")
    connect(nt, c, tr.inputs[0])
    ms = add_node(nt, "ShaderNodeMixShader")
    put(ms.inputs[0], 0.36)
    connect(nt, b.outputs[0], ms.inputs[1])
    connect(nt, tr.outputs[0], ms.inputs[2])
    empire_base.finish(nt, o, ms.outputs[0])
    return m

def banners(
    name: str,
    where: Sequence[Six],
    f0: int,
    f1: int,
    mat: bpy.types.Material | None = None,
    nx: int = 8,
    nz: int = 48,
    wind: float = 1.0,
    tail: float = 0.10,
    seed: int = 0,
    hold: Callable[[float], float] | None = None,
) -> bpy.types.Object:
    """where: list of (x,y,z top centre, yaw of the outward normal in radians, width, height). Waves run down the
    cloth, stronger at the free end. hold: function f -> phase frame (freeze)"""
    r = np.random.default_rng(seed)
    fs = f1 - f0 + 3
    fr = np.arange(f0 - 1, f1 + 2, dtype=float)
    fr = np.array([hold(f) for f in fr]) if hold else fr
    t = fr / 24.0
    u, vv = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, nz + 1))
    u, vv = u.ravel(), vv.ravel()
    m = len(u)
    ps = np.zeros((fs, len(where) * m, 3))
    qs = np.array(
        [
            (j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
            for j in range(nz)
            for i in range(nx)
        ]
    )
    uv: list[F64] = []
    for b, (x, y, z, yaw, w, h) in enumerate(where):
        ph = r.uniform(0, 6.28, 3)
        s = vv * h
        cut = tail * h * np.abs(u - 0.5) * 2 * np.clip((vv - 0.88) / 0.12, 0, 1)
        k = 2 * math.pi / (w * 2.3)
        a = np.clip(vv * 1.25, 0, 1) ** 1.3
        ts = t[:, None]
        g = 1 + 0.35 * np.sin(ts * 1.1 + ph[0])
        out = (
            wind
            * w
            * (
                0.10 * a * g * np.sin(k * s - ts * 5.2 + ph[0] + 1.4 * (u - 0.5))
                + 0.045 * a * np.sin(2.3 * k * s - ts * 8.3 + ph[1] - 2.2 * (u - 0.5))
                + 0.16 * a * a * (1 + 0.6 * np.sin(ts * 0.9 + ph[2]))
            )
        )
        lat = wind * w * 0.05 * a * np.sin(0.7 * k * s - ts * 2.7 + ph[2])
        xs = (u - 0.5) * w * (1 - 0.03 * a) + lat
        n = (math.sin(yaw), -math.cos(yaw))
        e = (math.cos(yaw), math.sin(yaw))
        ps[:, b * m : (b + 1) * m, 0] = x + xs * e[0] + out * n[0]
        ps[:, b * m : (b + 1) * m, 1] = y + xs * e[1] + out * n[1]
        ps[:, b * m : (b + 1) * m, 2] = z - s * (1 - 0.02 * a * g) - cut
        uv.append(np.stack([u, 1 - vv], 1))
    nb = len(where)
    t_ = empire_kit.Tpl(
        verts=ps[0],
        loops=(qs[None] + np.arange(nb)[:, None, None] * m).reshape(-1),
        counts=np.full(nb * len(qs), 4),
        mats=np.full(nb * len(qs), empire_kit.CO, np.int16),
        smooth=np.ones(nb * len(qs), bool),
        tint=np.zeros(nb * m, np.float32),
        rnd=np.zeros(nb * m, np.float32),
    )
    mm = [mat or flag_mat()] * len(empire_kit.MATS)
    return cached(name, t_, ps, f0 - 1, ms=mm, uv=np.concatenate(uv))
