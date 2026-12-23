from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Final, final

from common import bl
from common.bl import put, scene, setup, skeleton, tree
from common.kinds import F32, F64, Ints, Point, xyz
from common.say import say

import numpy as np

if TYPE_CHECKING:
    import bpy

# places of the bones of a chain and their turns, frame by frame: (F,n,3), (F,n,4)
type Moved = tuple[F64, F64]

# lock, where it leaves (m from the root of the lock), length, side (1: the back of the lock, up when it streams; -1:
# the inner side, below), how far it is out at the tip, bend, width at the foot
LOCKS: Final[list[tuple[str, float, float, int, float, float, float]]] = [
    ("hair_bR1", 0.03, 0.110, 1, 0.058, 0.010, 0.0056),
    ("hair_bL1", 0.09, 0.130, 1, 0.062, -0.008, 0.0050),
    ("hair_bR2", 0.12, 0.095, 1, 0.066, 0.008, 0.0038),
    ("hair_bL2", 0.19, 0.140, 1, 0.066, 0.012, 0.0060),
    ("hair_bR2", 0.27, 0.125, 1, 0.064, -0.010, 0.0046),
    ("hair_bL1", 0.36, 0.135, 1, 0.054, 0.010, 0.0050),
    ("hair_iR2", 0.03, 0.095, -1, 0.050, 0.008, 0.0042),
    ("hair_mR3", 0.13, 0.115, -1, 0.062, -0.008, 0.0054),
    ("hair_bR6", 0.24, 0.130, -1, 0.066, 0.010, 0.0046),
    ("hair_bL6", 0.17, 0.100, -1, 0.060, 0.006, 0.0036),
]
# the layers of her haircut in the outline: broad pointed locks that lie down along the back of the head, tips just
# lifted. angle from straight up where it begins, length, how far the tip is out, width at the foot, side of the
# parting
LAYERS: Final[list[tuple[int, float, float, float, int]]] = [
    (56, 0.080, 0.013, 0.0140, -1),
    (80, 0.084, 0.018, 0.0150, 1),
    (102, 0.090, 0.024, 0.0130, -1),
]
# the points of her fringe, blown about on her brow: the same towards the face, last: how far the tip swings
FRINGE: Final[list[tuple[int, float, float, float, int, float]]] = [
    (-58, 0.062, 0.007, 0.0100, -1, 0.0030),
    (-70, 0.062, 0.011, 0.0110, 1, 0.0040),
    (-85, 0.049, 0.008, 0.0085, -1, 0.0035),
]
C: Final[tuple[float, float]] = (0.012, 1.628)
# the head seen from the side: middle (y, z); outline of the hair, angle from straight up and radius
R: Final[F64] = np.array(
    [(0, 0.0862), (20, 0.0913), (40, 0.0996), (60, 0.1096), (80, 0.1180), (100, 0.1235), (125, 0.127), (150, 0.125)]
)

@final
@dataclass(slots=True, frozen=True)
class Strand:
    """a loose hair: points (n,3) in the rest pose, width (n,), direction across (n,3), the two bones that every point
    follows and how much, phase and height of its wave"""

    points: F64
    w: F64
    nr: F64
    b: list[tuple[tuple[str, float], tuple[str, float]]]
    ph: float
    amp: float

def strands(chains: Mapping[str, tuple[list[str], list[Point]]], seed: int = 3) -> list[Strand]:
    """chains: lock -> (names of its bones, heads of them in the rest pose)"""
    r = np.random.default_rng(seed)
    ls: list[Strand] = []
    us = np.linspace(0, 1, 22)

    def across(ps: F64) -> F64:
        t = np.gradient(ps, axis=0)
        a = np.stack([0 * t[:, 0], -t[:, 2], t[:, 1]], 1)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)

    for a0, ln, out, w, sd in LAYERS:
        a_all = np.radians(np.linspace(a0, a0 + 75, 60))
        rad = np.interp(np.degrees(a_all), R[:, 0], R[:, 1])
        es = np.stack([0 * a_all + 0.022 * sd, C[0] + rad * np.sin(a_all), C[1] + rad * np.cos(a_all)], 1)
        down = np.array([0, 0.10, -1.0])
        down /= np.linalg.norm(down)
        ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(es, axis=0), axis=1))]
        qs = np.stack([np.interp(ln * us, ss, es[:, k]) for k in range(3)], 1)
        for q in range(1, len(qs)):  # past the widest point of the head it hangs instead of following the skull inwards
            st = qs[q] - qs[q - 1]
            if qs[q - 1][1] >= C[0] + 0.112 and st[1] < 0.10 * abs(st[2]):
                qs[q:] = qs[q - 1] + down * np.linalg.norm(np.diff(qs[q - 1 :], axis=0), axis=1).cumsum()[:, None]
                break
        a = across(qs)
        a = a * np.sign(a[:, 1:2] + 1e-9)
        ps = qs + a * ((-w * 0.5 - 0.002) * (1 - us) + out * us**2.3)[:, None]
        c = "hair_bL1" if sd > 0 else "hair_bR1"
        names, heads = chains[c]
        z = heads[0][2]
        g = np.clip((z + 0.035 - ps[:, 2]) / 0.06, 0, 1) * 0.6
        ls.append(
            Strand(
                points=ps,
                w=w * (1 - us**1.9) * np.clip(0.7 + us * 3, 0, 1),
                nr=across(ps),
                b=[(("head", 1 - h), (names[2], h)) for h in g],
                ph=r.random() * 6.283,
                amp=0.0025,
            )
        )
    for a0, ln, out, w, sd, sw in FRINGE:
        rad = 0.0905 + (-w * 0.5 - 0.002) * (1 - us) + out * us**2.1
        a_all = np.radians(a0) - ln * us / 0.0905
        ps = np.stack([0 * a_all + 0.016 * sd, C[0] + rad * np.sin(a_all), C[1] + rad * np.cos(a_all)], 1)
        ls.append(
            Strand(
                points=ps,
                w=w * (1 - us**1.9) * np.clip(0.7 + us * 3, 0, 1),
                nr=across(ps),
                b=[(("head", 1.0), ("head", 0.0))] * len(ps),
                ph=r.random() * 6.283,
                amp=sw,
            )
        )
    for c, s0, ln, side, out, bend, w in LOCKS:
        if c not in chains:
            continue
        names, heads = chains[c]
        xs = np.array(heads, float)
        a_all = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xs, axis=0), axis=1))]
        mid = np.r_[(a_all[1:] + a_all[:-1]) / 2, a_all[-1]]
        s = s0 + ln * us
        over = np.maximum(s - a_all[-1], 0)[:, None]
        qs = np.stack([np.interp(s, a_all, xs[:, k]) for k in range(3)], 1)
        e: F64 = xs[-1] - xs[-2]
        qs = qs + e / np.linalg.norm(e) * over
        ts: F64 = np.gradient(qs, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        n = np.array([0.0, 1.0, 0.0]) * side
        ns = n - (ts @ n)[:, None] * ts
        ns /= np.linalg.norm(ns, axis=1, keepdims=True)
        for k in range(2 if w > 0.0052 else 1):  # the thick ones are two hairs that go apart
            f = 1.0 - 0.30 * k
            d = (
                -0.012
                + (out * (1.0 + 0.20 * k) + 0.012) * np.sin(math.pi / 2 * us) ** 1.6
                + (bend * (1 - 1.6 * k)) * np.sin(math.pi * us * 1.35)
            )
            ps: F64 = qs + ns * d[:, None]
            if k:
                ps = np.stack([np.interp(us * f + 0.02, us, ps[:, j]) for j in range(3)], 1)
            ps[:, 0] += (0.006 * us + 0.002 * k) * np.sign(qs[0, 0])
            sk = s0 + ln * us * (f if k else 1.0)
            j = np.clip(np.searchsorted(mid, sk) - 1, 0, len(names) - 2)
            g = np.clip((sk - mid[j]) / (mid[j + 1] - mid[j] + 1e-9), 0, 1)
            ls.append(
                Strand(
                    points=ps,
                    w=w
                    * (0.62 if k else 1.0)
                    * r.uniform(0.9, 1.1)
                    * (1 - us) ** 0.72
                    * (0.80 + 0.20 * np.sin(us * 7.0 + r.random() * 6.0)),
                    nr=across(ps),
                    b=[((names[q], 1 - h), (names[q + 1], h)) for q, h in zip(j, g)],
                    ph=r.random() * 6.283,
                    amp=r.uniform(0.002, 0.005),
                )
            )
    return ls

def wave(s: Strand, f: float) -> F64:
    u = np.linspace(0, 1, len(s.points))
    return s.nr * (s.amp * u**1.5 * np.sin(6.283 * (f / 9.0 - u * 0.6) + s.ph))[:, None]

def make(rig: bpy.types.Object, f0: int, f1: int, name: str = "LOOSE") -> bpy.types.Object:
    """the hairs as one mesh of flat ribbons that face the side of her head, bound to the bones of the locks; a small
    slow wave (geometry nodes) on top, so that they are not wires. Seen from f0 to f1 only"""
    import bpy

    bs = skeleton(rig).bones
    cs: dict[str, tuple[list[str], list[Point]]] = {}
    for c in {x[0] for x in LOCKS}:
        n: list[str] = []
        k = 0
        while any(q in bs for q in (f"{c}.{k:02d}", f"{c}.{k:02d}~0")):
            if f"{c}.{k:02d}~0" in bs:
                j = 0
            else:
                n.append(f"{c}.{k:02d}")
                k += 1
                continue
            while f"{c}.{k:02d}~{j}" in bs:
                n.append(f"{c}.{k:02d}~{j}")
                j += 1
            k += 1
        if len(n) > 1:
            cs[c] = (n, [xyz(bs[q].head_local) for q in n])
    vs: list[F64] = []
    fs: list[tuple[int, ...]] = []
    a_all: dict[str, list[float]] = {"u": [], "ph": [], "amp": []}
    ns: list[F64] = []
    gs: dict[str, list[tuple[int, float]]] = {}
    for s in strands(cs):
        m = len(s.points)
        u = np.linspace(0, 1, m)
        b = len(vs)
        for i in range(m):
            vs += [s.points[i] - s.nr[i] * s.w[i] / 2, s.points[i] + s.nr[i] * s.w[i] / 2]
            ns += [s.nr[i]] * 2
            a_all["u"] += [float(u[i])] * 2
            a_all["ph"] += [s.ph] * 2
            a_all["amp"] += [s.amp] * 2
            for q, h in s.b[i]:
                if h > 1e-4:
                    gs.setdefault(q, []).append((b + 2 * i, h))
                    gs[q].append((b + 2 * i + 1, h))
        fs += [(b + 2 * i, b + 2 * i + 1, b + 2 * i + 3, b + 2 * i + 2) for i in range(m - 1)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([xyz(v.tolist()) for v in vs], [], fs)
    for k, v in a_all.items():
        bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", np.array(v, "f4"))
    bl.fill(bl.layer(me, "nr", "FLOAT_VECTOR", "POINT").data, "vector", np.array(ns, "f4").ravel())
    dark = bpy.data.materials.new(name)
    dark.use_nodes = True
    nt = tree(dark)
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    put(e.inputs[1], 0.0)
    _ = nt.links.new(e.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    me.materials.append(dark)
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    o.parent = rig
    for q, item in gs.items():
        g = o.vertex_groups.new(name=q)
        for i, h in item:
            g.add([i], float(h), "REPLACE")
    ng = bl.geometry_group(name)
    _ = bl.plug(ng, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(ng, "Geometry", "NodeSocketGeometry", "OUTPUT")
    n_ = ng.nodes.new
    link = ng.links.new

    def at(k: str, t: str = "FLOAT") -> bpy.types.NodeSocket:
        a = n_("GeometryNodeInputNamedAttribute")
        _ = setup(a, data_type=t)
        put(a.inputs[0], k)
        return a.outputs[0]

    def math_node(
        op: str, a: bpy.types.NodeSocket, b: float | bpy.types.NodeSocket | None = None
    ) -> bpy.types.NodeSocket:
        q = n_("ShaderNodeMath")
        _ = setup(q, operation=op)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                put(q.inputs[i], v)
            else:
                _ = link(v, q.inputs[i])
        return q.outputs[0]

    fr = n_("GeometryNodeInputSceneTime").outputs["Frame"]
    u = at("u")
    d = math_node(
        op="MULTIPLY",
        a=math_node("MULTIPLY", at("amp"), math_node("POWER", u, 1.5)),
        b=math_node(
            op="SINE",
            a=math_node(
                "ADD",
                math_node(
                    "MULTIPLY",
                    math_node("SUBTRACT", math_node("DIVIDE", fr, 9.0), math_node("MULTIPLY", u, 0.6)),
                    6.283185,
                ),
                at("ph"),
            ),
        ),
    )
    sc = n_("ShaderNodeVectorMath")
    _ = setup(sc, operation="SCALE")
    _ = link(at("nr", "FLOAT_VECTOR"), sc.inputs[0])
    _ = link(d, sc.inputs["Scale"])
    sp = n_("GeometryNodeSetPosition")
    _ = link(n_("NodeGroupInput").outputs[0], sp.inputs[0])
    _ = link(sc.outputs[0], sp.inputs["Offset"])
    _ = link(sp.outputs[0], n_("NodeGroupOutput").inputs[0])
    _ = bl.nodes_modifier(o, ng, "wave")
    _ = setup(bl.modifier(o, "arm", "ARMATURE"), object=rig)
    for f, h in ((f0 - 1, True), (f0, False), (f1 + 1, True)):
        o.hide_render = o.hide_viewport = h
        _ = o.keyframe_insert("hide_render", frame=f)
        _ = o.keyframe_insert("hide_viewport", frame=f)
    return o

# how far the bones of the fringe are laid back, in degrees
LAID: Final[dict[str, Point]] = {"hair_fC": (12, -6, -30), "hair_fL": (14, 10, -8), "hair_fR": (8, -10, -24)}

def press(rig: bpy.types.Object, f0: int, f1: int, flutter: float = 2.5) -> None:
    """the wind from the front lays the fringe on her brow, its points end at the bridge of the nose: turns about the
    axis through her ears (degrees, bone by bone, + = towards the face), on top of what is baked. Every bone takes
    along what hangs below it (the bones of a lock do not inherit a turn: place and turn of each are keyed)"""
    from mathutils import Matrix, Vector

    sc = scene()
    keep = sc.frame_current
    posed = bl.pose(rig).bones
    hd = posed["head"]
    hr = skeleton(rig).bones["head"].matrix_local.to_quaternion().inverted()
    hid = [o for o in sc.objects if o is not rig and o.type in ("MESH", "CURVE", "CURVES") and not o.hide_viewport]
    for o in hid:
        o.hide_viewport = True
    try:
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            x = (hd.matrix.to_quaternion() @ hr) @ Vector((1, 0, 0))
            for j, (c, an) in enumerate(LAID.items()):
                bs = [posed[f"{c}.{k:02d}"] for k in range(len(an))]
                old = [b.matrix.copy() for b in bs]
                g = Matrix.Identity(4)
                for k, (b, m, a) in enumerate(zip(bs, old, an)):
                    p = m.to_translation()
                    by = math.radians(a + flutter * (k > 0) * math.sin(6.283 * (f / 5.2 - k * 0.22) + j * 1.9))
                    g = g @ (Matrix.Translation(xyz(p)) @ Matrix.Rotation(by, 4, xyz(x)) @ Matrix.Translation(xyz(-p)))
                    b.matrix = g @ m
                    bl.refresh()
                    _ = b.keyframe_insert("rotation_quaternion", frame=f)
                    _ = b.keyframe_insert("location", frame=f)
    finally:
        for o in hid:
            o.hide_viewport = False
        sc.frame_set(keep)

def _lerp(a: F64, b: F64, u: F64) -> F64:
    """turns (or directions) a -> b, the short way, share u of it. a, b (..., k), u (...)"""
    c = (a * b).sum(-1, keepdims=True)
    b = np.where(c < 0, -b, b) if a.shape[-1] == 4 else b
    w = np.arccos(np.clip(np.abs(c) if a.shape[-1] == 4 else c, -1, 1))
    u = u[..., None]
    q = np.sin(w)
    o = np.where(
        q > 1e-4, (np.sin((1 - u) * w) * a + np.sin(u * w) * b) / np.where(q > 1e-4, q, 1.0), a * (1 - u) + b * u
    )
    return o / (np.linalg.norm(o, axis=-1, keepdims=True) + 1e-12)

def _mul(a: F64, b: F64) -> F64:
    w, x, y, z = np.moveaxis(a, -1, 0)
    ws, xs, ys, zs = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w * ws - x * xs - y * ys - z * zs,
            w * xs + x * ws + y * zs - z * ys,
            w * ys - x * zs + y * ws + z * xs,
            w * zs + x * ys - y * xs + z * ws,
        ],
        -1,
    )

def _turn(q: F64, v: F64) -> F64:
    u = q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + q[..., :1] * t + np.cross(u, t)

def droop(
    cs: Mapping[str, Moved],
    par: Mapping[str, tuple[str, int] | None],
    fr: Ints,
    f0: int,
    f1: int,
    t: float = 22.0,
    lag: float = 3.0,
    flutter: float = 4.0,
) -> dict[str, Moved]:
    """The skirt after the hit. Left to itself the wide hem swings on, turns over behind her legs and stands there as
    a black lump. Here the wind from the front holds it out and it sinks once: from the shape of f0 towards the shape
    of f1 (all the way in t frames), the waist first, the hem `lag` frames later, so that it trails in one long line
    to a point; a slow wave of `flutter` degrees runs out along it.
    cs: chain -> (heads of its bones (F,n,3), their turns (F,n,4)), frame by frame as fr; par: chain -> (chain,
    number of the bone) it hangs on, or None. -> the same, changed between f0 and f1"""
    a, b = int(np.searchsorted(fr, f0)), int(np.searchsorted(fr, f1))
    os: dict[str, Moved] = {}
    for c in sorted(cs, key=lambda c: par.get(c) is not None):
        ps, q = cs[c]
        n = ps.shape[1]
        s = np.arange(n, dtype=float) / max(n - 1, 1.0)
        d = np.diff(ps, axis=1)
        ls = np.linalg.norm(d, axis=2)
        e = d / (ls[..., None] + 1e-9)
        p2, q2 = ps.copy(), q.copy()
        h = par.get(c)
        h = h if h and h[0] in os else None
        ph = 0.39 * int(c.partition("#")[2] or 5)  # two waves round the hem
        late = lag * s if not h else np.full(n, lag * h[1] / 8.0)
        for i in range(a + 1, b + 1):
            x = np.clip((fr[i] - f0 - late) / t, 0, 1)
            u = 1 - (1 - x ** (1.2 + 0.5 * late / lag)) ** 2
            m = (u[1:] + u[:-1]) / 2
            q2[i] = _lerp(q[a], q[b], u)
            g = _lerp(e[a], e[b], m) * (ls[a] * (1 - m) + ls[b] * m)[:, None]
            p = ps[i, 0]
            w = (
                math.radians(flutter * (1.0 if c[0] == "s" else 2.0))
                * s
                * min(1.0, (fr[i] - f0) / 3.0)
                * np.sin(6.283 * ((fr[i] - f0) / 8.0 - 0.6 * s) + ph)
            )
            r = np.stack([np.cos(w / 2), np.sin(w / 2), 0 * w, 0 * w], 1)
            q2[i] = _mul(r, q2[i])
            g = _turn(r[1:], g)
            if h:
                po, qo = cs[h[0]]
                pn, qn = os[h[0]]
                j = h[1]
                p = pn[i, j] + _turn(qn[i, j], _turn(qo[i, j] * np.array([1.0, -1, -1, -1]), ps[i, 0] - po[i, j]))
            p2[i] = np.concatenate([p[None], p + np.cumsum(g, axis=0)])
        os[c] = (p2, q2)
    return os

CLOTH: Final[tuple[str, ...]] = (
    "skirt",
    "sash",
    "hipL",
    "hipR",
    "topcord",
    "tail",
    "otail",
    "bow_e",
)

def fall(rig: bpy.types.Object, f0: int, f1: int) -> None:
    """droop() on the baked keys of skirt, sashes and what hangs on them"""
    from char.lib import dyn

    cb = dyn.channelbag(rig)
    ds: dict[str, dict[tuple[str, int], bpy.types.FCurve]] = {}
    ch = {c.name: c.parent for c in dyn.chains(rig) if c.name.startswith(CLOTH)}
    fr = np.arange(f0, f1 + 1)
    bs = skeleton(rig).bones
    for fc in cb.fcurves:
        q = fc.data_path
        if (
            q.startswith('pose.bones["')
            and q.endswith((".location", ".rotation_quaternion"))
            and q.split('"')[1].rpartition(".")[0] in ch
        ):
            ds.setdefault(q.split('"')[1], {})[q.rpartition(".")[2][0], fc.array_index] = fc
    ns = {c: sorted((b for b in ds if b.rpartition(".")[0] == c), key=lambda b: int(b.rpartition(".")[2])) for c in ch}
    rest = {b: np.array(bs[b].matrix_local) for b in ds}
    co: dict[tuple[str, str, int], F32] = {}

    def val(b: str, n: str, m: int) -> F64:
        o: list[F64] = []
        for i in range(m):
            keys = ds[b][n, i].keyframe_points
            v = np.empty(2 * len(keys), np.float32)
            bl.read(keys, "co", v)
            co[b, n, i] = v = v.reshape(-1, 2)
            o.append(np.interp(fr, v[:, 0], v[:, 1]))
        return np.stack(o, 1)

    cs: dict[str, Moved] = {}
    for c, item in ns.items():
        ps: list[F64] = []
        qs: list[F64] = []
        for b in item:
            r = rest[b]
            q0 = dyn.matq(r[:3, :3])
            ps.append(r[:3, 3] + val(b, "l", 3) @ r[:3, :3].T)
            qs.append(dyn.qmul(q0, dyn.qmul(val(b, "r", 4), dyn.qinv(q0))))
        if item:
            cs[c] = (np.stack(ps, 1), np.stack(qs, 1))
    par: dict[str, tuple[str, int] | None] = {}
    for c, p in ch.items():
        chain, _dot, number = (p or "").rpartition(".")
        par[c] = (chain, int(number)) if chain in cs else None
    os = droop(cs, par, fr, f0, f1)
    for c, item in ns.items():
        for j, b in enumerate(item):
            at, turned = os[c][0][:, j], os[c][1][:, j]
            r = rest[b]
            q0 = dyn.matq(r[:3, :3])
            ln = (at - r[:3, 3]) @ r[:3, :3]
            qn = dyn.qmul(dyn.qinv(q0), dyn.qmul(turned, q0))
            old = np.array([np.interp(f0, co[b, "r", i][:, 0], co[b, "r", i][:, 1]) for i in range(4)])
            qn *= (
                np.sign((qn[0] * old).sum())
                * np.cumprod(np.r_[1.0, np.where((qn[1:] * qn[:-1]).sum(1) < 0, -1.0, 1.0)])[:, None]
            )
            for (n, i), fc in ds[b].items():
                v = co[b, n, i]
                k_ = np.searchsorted(v[:, 0], fr - 0.01)
                ok = k_ < len(v)
                v[k_[ok], 1] = (ln if n == "l" else qn)[ok, i]
                bl.fill(fc.keyframe_points, "co", v.ravel())
                fc.update()

def tuck(f: int, names: tuple[str, str] = ("hair_front", "hair_stray")) -> None:
    """from frame f on the two locks that the wind throws over her shoulder are not drawn: in colour they are hair, in
    black they make a handle at her neck"""
    import bpy

    for n in names:
        if o := bl.find(bpy.data.objects, n):
            for g, h in ((f - 1, False), (f, True)):
                o.hide_render = h
                _ = o.keyframe_insert("hide_render", frame=g)

def black(f: int) -> None:
    """from frame f on everything that gives light in the materials of the scene is black: painted tones, gloss, glow
    of the eyes, pearls. What is cut out by transparency stays cut out"""
    n = 0
    for m in {
        s.material
        for o in scene().objects
        if o.type in ("MESH", "CURVE", "CURVES")
        for s in o.material_slots
        if s.material and s.material.node_tree
    }:
        nt = tree(m)
        src = [
            x
            for x in nt.nodes
            if any(q.type == "SHADER" and q.is_linked for q in x.outputs)
            and x.type not in ("BSDF_TRANSPARENT", "MIX_SHADER", "ADD_SHADER", "REROUTE")
        ]
        if not src:
            continue
        v = nt.nodes.new("ShaderNodeValue")
        v.name = v.label = "BLACK"
        k = nt.nodes.new("ShaderNodeEmission")
        put(k.inputs[1], 0.0)
        for x in src:
            for q in [q for q in x.outputs if q.type == "SHADER" and q.is_linked]:
                to = [item.to_socket for item in q.links or ()]
                mx = nt.nodes.new("ShaderNodeMixShader")
                _ = nt.links.new(v.outputs[0], mx.inputs[0])
                _ = nt.links.new(q, mx.inputs[1])
                _ = nt.links.new(k.outputs[0], mx.inputs[2])
                for t in to:
                    if t:
                        _ = nt.links.new(mx.outputs[0], t)
        for g, x in ((f - 1, 0.0), (f, 1.0)):
            put(v.outputs[0], x)
            _ = v.outputs[0].keyframe_insert("default_value", frame=g)
        for fc in bl.fcurves(nt):
            if "BLACK" in fc.data_path:
                for p in fc.keyframe_points:
                    p.interpolation = "CONSTANT"
        n += 1
    say("BLACK", n, "materials from", f)
