from __future__ import annotations

from collections.abc import Sequence
import contextlib
import itertools
import math
from typing import Final

from blender.lib.opus_lib import Colour, add_node, box, connect, empty, lin, new_mat, obj
from common.bl import cross, exact, fill, mesh, modifier, noted, picked, put, uv
from common.kinds import Point, Vec, xyz

import bmesh
import bpy
from mathutils import Vector
import numpy as np

type Pair = tuple[float, float]

def loft(
    rings: Sequence[Sequence[Vec]], name: str, close: bool = True, cap: bool = True, smooth: bool = False
) -> bpy.types.Mesh:
    bm = bmesh.new()
    vs = [[bm.verts.new(xyz(p)) for p in r] for r in rings]
    n = len(vs[0])
    for a, b in itertools.pairwise(vs):
        for k in range(n if close else n - 1):
            _ = bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    if cap and close:
        _ = bm.faces.new(vs[0][::-1])
        _ = bm.faces.new(vs[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    return me

def column_mesh(
    name: str = "column", h: float = 40.0, r: float = 1.5, flutes: int = 20, entasis: float = 0.12
) -> bpy.types.Mesh:
    """Fluted shaft with moulded base and flared capital, origin at the foot."""

    def ring(z: float, rad: float, fl: float = 0.0, sq: float = 0.0) -> list[Point]:
        pts: list[Point] = []
        m = flutes * 6
        for i in range(m):
            a = 2 * math.pi * i / m
            d = 1 - fl * max(0, math.cos(a * flutes)) ** 0.6 if fl and math.cos(a * flutes) > 0 else 1
            x, y = math.cos(a) * rad * d, math.sin(a) * rad * d
            if sq:
                k = 1 / max(abs(math.cos(a)), abs(math.sin(a)))
                x = x * (1 - sq) + math.cos(a) * rad * k * sq
                y = y * (1 - sq) + math.sin(a) * rad * k * sq
            pts.append((x, y, z))
        return pts

    rs = [
        ring(0, r * 1.55, sq=1),
        ring(0.9, r * 1.55, sq=1),
        ring(0.92, r * 1.42),
        ring(1.25, r * 1.5),
        ring(1.6, r * 1.42),
        ring(1.75, r * 1.2),
        ring(2.1, r * 1.28),
        ring(2.4, r * 1.16),
        ring(2.6, r * 1.02),
    ]
    for k in range(9):
        u = k / 8
        rs.append(ring(2.9 + (h - 8.4) * u, r * (1 - entasis * u), fl=0.13))
    t = r * (1 - entasis)
    rs += [
        ring(h - 5.2, t * 1.02),
        ring(h - 5.0, t * 1.16),
        ring(h - 4.75, t * 1.16),
        ring(h - 4.6, t * 1.0),
        ring(h - 3.4, t * 1.12),
        ring(h - 2.2, t * 1.42),
        ring(h - 1.35, t * 1.85, sq=0.25),
        ring(h - 1.3, t * 1.95, sq=1),
        ring(h - 0.7, t * 2.0, sq=1),
        ring(h - 0.65, t * 2.15, sq=1),
        ring(h, t * 2.15, sq=1),
    ]
    return loft(rs, name)

def arch_pts(w: float, h: float, n: int = 18) -> list[tuple[float, float]]:
    """Pointed arch from (0,0) to (w,0) with apex height h."""
    r = (w * w / 4 + h * h) / w
    ph = math.acos(max(-1, min(1, (r - w / 2) / r)))
    ls = [(r - r * math.cos(ph * i / n), r * math.sin(ph * i / n)) for i in range(n + 1)]
    return ls + [(w - x, z) for x, z in ls[-2::-1]]

def tube(
    path: Sequence[Vec],
    name: str,
    rx: float = 0.45,
    ry: float = 0.7,
    prof: Sequence[Pair] | None = None,
    up: Point = (0, 0, 1),
) -> bpy.types.Mesh:
    """Sweep a moulded profile along a 3D polyline."""
    prof = prof or [
        (-1, -1),
        (-1, 0.1),
        (-0.72, 0.35),
        (-0.72, 0.55),
        (-0.35, 0.62),
        (-0.2, 1),
        (0.2, 1),
        (0.35, 0.62),
        (0.72, 0.55),
        (0.72, 0.35),
        (1, 0.1),
        (1, -1),
    ]
    ps = [Vector(xyz(p)) for p in path]
    rings: list[list[Vector]] = []
    above = Vector(up)
    for i, p in enumerate(ps):
        t = (ps[min(i + 1, len(ps) - 1)] - ps[max(i - 1, 0)]).normalized()
        s = cross(t, above)
        s = s.normalized() if s.length > 1e-4 else Vector((1, 0, 0))
        u = cross(s, t).normalized()
        rings.append([p + s * (a * rx) - u * (b * ry) for a, b in prof])
    return loft(rings, name)

def arch_plane(name: str, w: float, h: float, rx: float, ry: float, n: int) -> bpy.types.Mesh:
    prof = [
        (-1, 0),
        (-1, 0.55),
        (-0.7, 0.62),
        (-0.62, 0.85),
        (-0.25, 1),
        (0.25, 1),
        (0.62, 0.85),
        (0.7, 0.62),
        (1, 0.55),
        (1, 0),
    ]
    pts = arch_pts(w, h, n)
    rings: list[list[Vector]] = []
    for i, (x, z) in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, len(pts) - 1)]
        t = Vector((b[0] - a[0], 0, b[1] - a[1])).normalized()
        inn = Vector((t.z, 0, -t.x))
        p = Vector((x, 0, z))
        rings.append([p + Vector((0, u * rx, 0)) + inn * (v * ry - ry * 0.5) for u, v in prof])
    return loft(rings, name)

def rib_mesh(name: str, a: Vec, b: Vec, h: float, r: float = 0.38, n: int = 22) -> bpy.types.Mesh:
    """Pointed rib between two 3D springing points, rising h."""
    start = Vector(xyz(a))
    d = Vector(xyz(b)) - start
    w = d.length
    e = d.normalized()
    side = Vector((-e.y, e.x, 0))
    pts = arch_pts(w, h, n)
    prof = [(-1, -0.6), (-1, 0.2), (-0.5, 0.5), (-0.3, 1), (0.3, 1), (0.5, 0.5), (1, 0.2), (1, -0.6)]
    rings: list[list[Vector]] = []
    for i, (x, z) in enumerate(pts):
        p0 = pts[max(i - 1, 0)]
        p1 = pts[min(i + 1, len(pts) - 1)]
        t = (e * (p1[0] - p0[0]) + Vector((0, 0, p1[1] - p0[1]))).normalized()
        inn = cross(side, t)
        p = start + e * x + Vector((0, 0, z))
        rings.append([p + side * (u * r) + inn * (v * r) for u, v in prof])
    return loft(rings, name)

def banner(
    name: str,
    w: float = 5,
    h: float = 22,
    mat: bpy.types.Material | None = None,
    nx: int = 16,
    nz: int = 50,
    tail: float = 2.5,
) -> bpy.types.Object:
    """Hanging swallow-tail banner in XZ, top edge at z=0, with UVs; wind() moves it."""
    me = bpy.data.meshes.new(name)
    vs: list[Point] = []
    fs: list[tuple[int, int, int, int]] = []
    map_: list[Pair] = []
    for j in range(nz + 1):
        for i in range(nx + 1):
            u, v = i / nx, j / nz
            cut = tail * abs(u - 0.5) * 2 * 1.0 * max(0, (v - 0.8) / 0.2) if v > 0.8 else 0
            vs.append(((u - 0.5) * w, 0, -v * h - cut + 0))
            map_.append((u, 1 - v))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            fs.append((a, a + 1, a + nx + 2, a + nx + 1))
    me.from_pydata(vs, [], fs)
    fill(me.polygons, "use_smooth", np.ones(len(fs), bool))
    fill(uv(me, "UV"), "uv", [x for face in fs for corner in face for x in map_[corner]])
    if mat:
        me.materials.append(mat)
    return obj(name, me)

def wind(o: bpy.types.Object, amp: float = 0.8, wl: float = 9.0, speed: float = 0.16, phase: float = 0.0) -> None:
    """Procedural cloth wave with a displacement built from two sines through Wave modifiers."""
    for k, (a, w, s) in enumerate(((amp, wl, speed), (amp * 0.42, wl * 0.43, speed * 1.35))):
        m = exact(modifier(o, f"w{k}", "WAVE"), bpy.types.WaveModifier)
        m.use_x = k == 1
        m.use_y = False
        m.use_normal = True
        m.use_normal_x = False
        m.use_normal_y = True
        m.use_normal_z = False
        m.height = a
        m.width = w * 0.5
        m.narrowness = 3.0 / w
        m.speed = s * w * 0.25
        m.time_offset = -400 - phase * 37 - k * 13

def cloth_mat(
    name: str,
    color: Colour,
    trimcol: Colour = "gold",
    emblem_col: Colour | None = None,
    rough: float = 0.75,
    trim: float = 0.045,
) -> bpy.types.Material:
    """Banner cloth with woven trim lines and a procedural 24-petal sun emblem, driven by UV."""
    m, nt, o = new_mat(name)
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    put(b.inputs["Roughness"], rough)
    with contextlib.suppress(KeyError):
        put(b.inputs["Sheen Weight"], 0.35)
    place = add_node(nt, "ShaderNodeUVMap")
    sp = add_node(nt, "ShaderNodeSeparateXYZ")
    connect(nt, place.outputs[0], sp.inputs[0])

    def math_node(op: str, *a: float | bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        n = add_node(nt, "ShaderNodeMath", operation=op)
        for i, x in enumerate(a):
            if isinstance(x, bpy.types.NodeSocket):
                connect(nt, x, n.inputs[i])
            else:
                put(n.inputs[i], x)
        return n.outputs[0]

    u, v = sp.outputs[0], sp.outputs[1]
    edge = math_node("MINIMUM", u, math_node("SUBTRACT", 1.0, u))
    l1 = math_node("MULTIPLY", math_node("GREATER_THAN", edge, trim), math_node("LESS_THAN", edge, trim * 1.9))
    l2 = math_node("MULTIPLY", math_node("GREATER_THAN", edge, trim * 2.5), math_node("LESS_THAN", edge, trim * 2.9))
    mask = math_node("MAXIMUM", l1, l2)
    if emblem_col:
        x = math_node("MULTIPLY", math_node("SUBTRACT", u, 0.5), 1.0)
        low = math_node("SUBTRACT", v, 0.62)
        asp = add_node(nt, "ShaderNodeValue")
        y = math_node("MULTIPLY", low, asp.outputs[0])
        put(asp.outputs[0], 4.4)
        asp.label = "aspect"
        r = math_node("SQRT", math_node("ADD", math_node("MULTIPLY", x, x), math_node("MULTIPLY", y, y)))
        an = math_node("ARCTAN2", y, x)
        pet = math_node("ABSOLUTE", math_node("COSINE", math_node("MULTIPLY", an, 12.0)))
        lim = math_node("ADD", 0.15, math_node("MULTIPLY", math_node("POWER", pet, 0.6), 0.17))
        s = math_node("MULTIPLY", math_node("LESS_THAN", r, lim), math_node("GREATER_THAN", r, 0.125))
        core = math_node("LESS_THAN", r, 0.095)
        mask = math_node("MAXIMUM", mask, math_node("MAXIMUM", s, core))
    mx = add_node(nt, "ShaderNodeMix", data_type="RGBA")
    put(mx.inputs[6], lin(color))
    put(mx.inputs[7], lin(trimcol))
    connect(nt, mask, mx.inputs[0])
    connect(nt, mx.outputs[2], b.inputs["Base Color"])
    connect(nt, math_node("MULTIPLY", mask, 0.85), b.inputs["Metallic"])
    connect(nt, math_node("SUBTRACT", rough, math_node("MULTIPLY", mask, rough - 0.32)), b.inputs["Roughness"])
    tr = add_node(nt, "ShaderNodeBsdfTranslucent")
    connect(nt, mx.outputs[2], tr.inputs[0])
    ms = add_node(nt, "ShaderNodeMixShader")
    put(ms.inputs[0], 0.28)
    connect(nt, b.outputs[0], ms.inputs[1])
    connect(nt, tr.outputs[0], ms.inputs[2])
    connect(nt, ms.outputs[0], o.inputs["Surface"])
    return m

# rays of the sun, petals of the flower: 24 x 15 degrees, the twenty-four solar terms; 24 frames a second. NEVER 16 (see
# FILM_BIBLE 'The number 24')
SUN_N: Final[int] = 24
RAYLEN: Final[list[float]] = [
    (1.0 if i % 2 == 0 else 0.76) + 0.10 * math.sin(i * 2.4) + 0.05 * math.cos(i * 5.1) for i in range(SUN_N)
]

def cursor_sun(
    loc: Vec = (0, 900, 150),
    h: float = 300,
    w: float = 26,
    depth: float = 5,
    mat: bpy.types.Material | None = None,
    core_r: float = 32,
) -> tuple[bpy.types.Object, list[bpy.types.Object], bpy.types.Object]:
    """The light of the film: 12 full bars through one centre. Returns (empty, bars, core). Pose it with
    pose_sun(bars,core,u): u=0 the upright cursor, u=1 the 24-ray sun, thin bars of unequal length."""
    cs = empty("SUN", loc)
    bars: list[bpy.types.Object] = []
    for i in range(SUN_N // 2):
        for sgn in (1, -1):
            b = box(f"sun{i}{'a' if sgn > 0 else 'b'}", (1, 1, 1), mat, origin="bottom")
            b.parent = cs
            b["i"] = i
            b["sgn"] = sgn
            b["H"] = h / 2
            b["w"] = w
            b["d"] = depth
            bars.append(b)
    _ = bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=1, depth=depth * 1.1, rotation=(math.pi / 2, 0, 0))
    c = picked()
    c.name = "sun_core"
    c.parent = cs
    c["r"] = core_r
    if mat:
        mesh(c).materials.append(mat)
    pose_sun(bars, c, 0.0)
    return cs, bars, c

def pose_sun(
    bars: Sequence[bpy.types.Object],
    core: bpy.types.Object,
    u: float,
    width: float | None = None,
    frame: float | None = None,
    stretch: float = 1.0,
) -> None:
    """u 0..1 opens the fan; width scales the bar width (rays get slimmer when open); frame keyframes the pose."""
    k = 1 - 0.69 * u if width is None else width
    for b in bars:
        i, sg = int(noted(b, "i")), int(noted(b, "sgn"))
        j = (i + (0 if sg > 0 else SUN_N // 2)) % SUN_N
        b.rotation_euler = (0, 2 * math.pi * i / SUN_N * u + (0 if sg > 0 else math.pi), 0)
        b.scale = (noted(b, "w") * k, noted(b, "d"), noted(b, "H") * (1 + (RAYLEN[j] - 1) * u) * stretch)
        if frame is not None:
            _ = b.keyframe_insert("rotation_euler", frame=frame)
            _ = b.keyframe_insert("scale", frame=frame)
    r = max(0.001, noted(core, "r") * max(0, (u - 0.15) / 0.85))
    core.scale = (r, r, 1)
    if frame is not None:
        _ = core.keyframe_insert("scale", frame=frame)
