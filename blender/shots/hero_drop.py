from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import new_mat
from common.bl import fill, mesh, put, scene
from common.kinds import Vec, xyz

import bmesh
import bpy
import numpy as np

F_MID: Final[float] = 2340.5
DIST: Final[float] = 1.42
R0: Final[float] = 0.222  # frame at which it stands exactly between the lens and her, metres before the lens, radius
# where the picture inside it seems to be: a ball of water throws it nearly one diameter towards the lens
F_IMG: Final[float] = DIST - 1.75 * R0

def _s(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)

def focus(f: int, far: float) -> float:
    """the focus leaves her, stays with the drop, and comes back to her"""
    k = _s((f - 2331) / 6.0) * (1 - _s((f - 2345.5) / 6.0))
    return 1 / ((1 - k) / far + k / F_IMG)

def water() -> bpy.types.Material:
    m, nt, o = new_mat("hero_drop")
    g = nt.nodes.new("ShaderNodeBsdfGlass")
    put(g.inputs["IOR"], 1.333)
    put(g.inputs["Roughness"], 0.0)
    put(g.inputs["Color"], (0.985, 0.995, 1.0, 1))
    _ = nt.links.new(g.outputs[0], o.inputs["Surface"])
    return m

def ball(name: str, r: float, seed: int, sub: int = 6, amp: float = 0.045) -> bpy.types.Mesh:
    """a drop that has not come to rest: a sphere with a slow swell"""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    q = np.random.default_rng(seed)
    ks = [(q.normal(size=3), q.uniform(0, 6.28), k) for k in (1.6, 2.1, 2.9)]
    for v in bm.verts:
        n = v.co.normalized()
        s = 1 + amp * sum(math.sin(float(np.dot(d, xyz(n))) * k + p) / k for d, p, k in ks)
        v.co = n * r * s
    bm.to_mesh(me)
    bm.free()
    fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    return me

def make(name: str, loc: Vec, axis: Vec) -> list[bpy.types.Object]:
    """loc: where the globe hangs (world); axis: unit vector to the right of the picture there. A torn thread of
    smaller drops leads up to it"""
    m = water()
    drops: list[bpy.types.Object] = []
    o = bpy.data.objects.new(name, ball(name, R0, 5))
    o.location = xyz(loc)
    o.scale = (1.02, 1.02, 0.975)
    drops.append(o)
    r = np.random.default_rng(77)
    ax = np.asarray(xyz(axis), float)
    up = np.array((0, 0, 1.0))
    dp = np.cross(up, ax)
    ls = np.asarray(xyz(loc))
    # sizes and gaps as in a jet that has just torn: long gaps after large drops, a few twins, the thread bends
    # upwards and away from the lens; two strays below
    a = 0.36
    k = 0
    while a < 1.75 and k < 17:
        t = (a - 0.36) / 1.39
        s = float(np.clip(r.lognormal(math.log(0.030 * (1 - t) + 0.008), 0.55), 0.006, 0.062))
        p = (
            ls
            + ax * a
            + up * (0.10 + 0.50 * t - 0.24 * t * t + r.normal() * 0.030)
            + dp * (0.32 * t + r.normal() * 0.05)
        )
        q = bpy.data.objects.new(f"{name}_{k}", ball(f"{name}_{k}", s, 20 + k, 4, 0.10))
        q.location = xyz(p)
        drops.append(q)
        a += s * 1.6 + r.uniform(0.03, 0.11)
        k += 1
    for a, b, s in ((-0.31, -0.17, 0.034), (-0.37, -0.27, 0.013), (-0.06, -0.335, 0.019), (0.26, -0.20, 0.011)):
        q = bpy.data.objects.new(f"{name}_{k}", ball(f"{name}_{k}", s, 20 + k, 4, 0.10))
        q.location = xyz(ls + ax * a + up * b + dp * r.normal() * 0.05)
        drops.append(q)
        k += 1
    for q in drops:
        mesh(q).materials.append(m)
        q.visible_shadow = False
        q.visible_diffuse = False
        q.visible_glossy = False
        scene().collection.objects.link(q)
    return drops
