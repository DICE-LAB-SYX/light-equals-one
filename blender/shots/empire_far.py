from __future__ import annotations

import math
from typing import Final, NamedTuple

from blender.shots import empire_base, empire_kit, empire_mats
from blender.shots.empire_kit import Tpl
from blender.shots.ndsl import Finish, G, X, shader
from common.bl import material_cycles, scene
from common.kinds import Point

import bpy
import numpy as np


class Isle(NamedTuple):
    """direction from north in degrees (+ = east), distance from the centre of the city, height of the highest tower,
    how many towers, seed"""

    azimuth: float
    far: float
    high: float
    towers: int
    seed: int

class Sheet(NamedTuple):
    """mist standing round the city: radius, height (of the upper edge, or of the middle), how dense"""

    radius: float
    z: float
    dense: float

ISLES: Final[tuple[Isle, ...]] = (
    Isle(-13.0, 3650, 306, 8, 1),
    Isle(-20.5, 5250, 268, 7, 2),
    Isle(17.3, 3900, 300, 8, 3),
    Isle(24.0, 5400, 272, 7, 4),
    Isle(-30.5, 3700, 288, 7, 5),
    Isle(35.5, 4100, 290, 7, 6),
    Isle(-43.0, 4900, 274, 6, 7),
    Isle(50.0, 4700, 270, 6, 8),
    Isle(8.5, 5900, 256, 6, 9),
    Isle(-4.5, 5700, 250, 5, 10),
    Isle(-58.0, 4200, 272, 6, 11),
    Isle(64.0, 4500, 266, 6, 12),
)
# banks of low mist
SHELLS: Final[tuple[Sheet, ...]] = (
    Sheet(1750, 60, 0.20),
    Sheet(2250, 78, 0.30),
    Sheet(2800, 98, 0.48),
    Sheet(3380, 116, 0.74),
    Sheet(4000, 126, 0.86),
    Sheet(4750, 132, 0.90),
    Sheet(5650, 140, 0.93),
    Sheet(7200, 150, 0.96),
    Sheet(9600, 160, 1.0),
)
# torn clouds at the height of the terrace
SHREDS: Final[tuple[Sheet, ...]] = (Sheet(3050, 352, 0.60), Sheet(5000, 392, 0.75))

def towers() -> dict[str, Tpl]:
    """a few towers of the city, tall and plain; from here only their outlines count"""
    ts = {
        "n0": empire_kit.needle(911, 12.5, 7.4, 236, False),
        "n1": empire_kit.needle(912, 10.0, 6.0, 196, False),
        "n2": empire_kit.needle(913, 14.0, 8.4, 214, False),
        "b0": empire_kit.belfry_tower(914, 13.5, 142, False, 62),
        "b1": empire_kit.belfry_tower(915, 11.5, 118, False, 70),
    }
    b = empire_kit.MB(916)
    empire_kit.prism(b, empire_kit.ngon(8, 17, 0.2), -5, 118, empire_kit.W, top=empire_kit.TR)
    empire_kit.cornice(b, empire_kit.ngon(8, 17, 0.2), 116, 3.0, 2.2)
    empire_kit.prism(b, empire_kit.ngon(8, 11.5, 0.2), 118, 158, empire_kit.W, top=empire_kit.TR)
    empire_kit.cornice(b, empire_kit.ngon(8, 11.5, 0.2), 156, 2.4, 1.8)
    for k in range(8):
        a = 0.2 + 2 * math.pi * k / 8
        empire_kit.pinnacle(b, math.cos(a) * 15, math.sin(a) * 15, 118, 2.2, 17)
    empire_kit.spire(b, empire_kit.ngon(8, 10.4, 0.2), 158, 72)
    ts["s0"] = b.freeze()
    return ts

def isles(coll: bpy.types.Collection) -> list[bpy.types.Object]:
    ms = empire_mats.mats()
    me = {k: empire_mats.mesh_from(t, "far_" + k, ms) for k, t in towers().items()}
    h = {"n0": 262, "n1": 218, "n2": 238, "b0": 226, "b1": 206, "s0": 230}
    os: list[bpy.types.Object] = []
    for az, rs, h_all, n, seed in ISLES:
        r = np.random.default_rng(300 + seed)
        a = math.radians(az)
        c = np.array([math.sin(a) * rs, math.cos(a) * rs])
        s = np.array([math.cos(a), -math.sin(a)])
        order = ["n0", "b0", "s0", "n2", "b1", "n1", "b0", "s0"]
        hs = [h_all, h_all * 0.80, h_all * 0.88, h_all * 0.73, h_all * 0.67, h_all * 0.62, h_all * 0.57, h_all * 0.60]
        side = [0, 1, -1, 1, -1, 1, -1, 1]
        d = [0, 34, 42, 80, 92, 128, 146, 176]
        for i in range(n):
            k = order[(i + seed) % 6] if i else ("n0" if seed % 3 else "s0")
            q = (
                c
                + s * side[i] * (d[i] * r.uniform(0.8, 1.25)) * (1 if seed % 2 else -1)
                + np.array([0, 1.0]) * r.uniform(-70, 90)
            )
            sc = hs[i] * r.uniform(0.95, 1.05) / h[k]
            o = empire_base.put(
                name=f"far{seed}_{i}",
                me=me[k],
                loc=(empire_base.CC[0] + q[0], empire_base.CC[1] + q[1], empire_base.CC[2]),
                rz=r.uniform(-0.5, 0.5) + a,
                sc=(sc * 0.94, sc * 0.94, sc),
                parent=None,
                coll=coll,
            )
            os.append(o)
    return os

def shell(
    name: str,
    r: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    z0: float = -15.0,
    z1: float = 520.0,
    a0: float = -78.0,
    a1: float = 78.0,
) -> bpy.types.Object:
    a = np.radians(np.linspace(a0, a1, 97))
    vs = [
        (empire_base.CC[0] + math.sin(q) * r, empire_base.CC[1] + math.cos(q) * r, empire_base.CC[2] + z)
        for z in (z0, z1)
        for q in a
    ]
    n = len(a)
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)])
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    coll.objects.link(o)
    for k in ("visible_diffuse", "visible_shadow", "visible_transmission", "visible_volume_scatter"):
        setattr(o, k, False)
    return o

# sunlit and shaded side of the mist, linear, in the measure of the sky picture
LIT: Final[Point] = (1.17, 1.01, 0.81)
SHADE: Final[Point] = (0.41, 0.535, 0.735)

def _tree(name: str) -> tuple[bpy.types.Material, G, Finish, X, X]:
    m, g, done = shader(name)
    p = g.geo("Position") - tuple(float(q) for q in empire_base.CC)
    t = g.node("ShaderNodeValue")
    empire_base.follow(t.outputs[0], "wt")
    material_cycles(m).emission_sampling = "NONE"
    return m, g, done, p + g.xyz(X(g, t.outputs[0]) * -7.0, X(g, t.outputs[0]) * -2.0, 0.0), p

def _end(g: G, done: Finish, p: X, col: X, al: X, r: float) -> bpy.types.Material:
    """far things take the colour of the horizon; the sheets run out softly at both ends"""
    az = g.abs(g.atan2(p.x, p.y)) * (180 / math.pi)
    al = al * g.step(77.0, 58.0, az)
    c = g.mix(col, (0.80, 0.835, 0.815), min(0.62, max(0.0, (r - 2500) / 9500.0)))
    return done(
        g.mixsh(
            f=g.sat(al) * g.max(g.path("Is Camera Ray"), g.path("Is Glossy Ray")),
            a=g.transparent(),
            b=g.emission(c, 1.0),
        )
    )

def mist_mat(i: int, r: float, top: float, dens: float) -> bpy.types.Material:
    """a bank of low mist: its upper edge heaves and frays, it is bright where the light comes through little of it.
    The density is read twice, here and fifty metres nearer to the sun"""
    _m, g, done, qs, p = _tree(f"far_mist{i}")
    ss = np.array(empire_base.SUN)

    def rho(q: X) -> X:
        w = (g.noise(q * (1 / 620.0, 1 / 620.0, 1 / 200.0), 1.0, detail=2, out=1) - (0.5, 0.5, 0.5)) * g.xyz(
            x=170.0, y=170.0, z=26.0
        )
        big = g.noise(q * (1 / 980.0, 1 / 980.0, 1 / 700.0) + (i * 3.7, 1.1, 0.3), 1.0, detail=2)
        mid = g.noise((q + w) * (1 / 300.0, 1 / 300.0, 1 / 62.0) + (i * 1.3, 2.7, 0.9), 1.0, detail=5, rough=0.60)
        return (top + (big - 0.5) * 96.0 - q.z) / 42.0 + (mid - 0.5) * 2.9

    a = rho(qs)
    b = rho(qs + tuple(ss * 46.0))
    # over the water it thins out again: no sheet may end in a line
    al = g.step(-0.10, 1.25, a) * dens * g.step(-8.0, 52.0, p.z)
    li = g.step(1.55, -0.35, b)
    return _end(g, done, p, g.mix(SHADE, LIT, li), al, r)

def shred_mat(i: int, r: float, z: float, dens: float) -> bpy.types.Material:
    """torn cloud drifting past at the height of the terrace"""
    _m, g, done, qs, p = _tree(f"far_shred{i}")
    ss = np.array(empire_base.SUN)

    def rho(q: X) -> X:
        w = (g.noise(q * (1 / 420.0, 1 / 420.0, 1 / 130.0), 1.0, detail=2, out=1) - (0.5, 0.5, 0.5)) * g.xyz(
            x=210.0, y=210.0, z=34.0
        )
        n = g.noise((q + w) * (1 / 560.0, 1 / 560.0, 1 / 58.0) + (i * 5.1, 4.4, 1.7), 1.0, detail=5, rough=0.62)
        e = g.exp(g.pow((q.z - z) / 46.0, 2.0) * -1.0)
        return (n - 0.5) * 4.6 + e * 1.55 - 1.62

    a = rho(qs)
    b = rho(qs + tuple(ss * 38.0))
    al = g.step(0.0, 1.35, a) * dens
    li = g.step(1.10, -0.40, b)
    return _end(g, done, p, g.mix(SHADE, LIT, li), al, r * 0.8)

def far(show: int | None = None) -> list[bpy.types.Object]:
    coll = bpy.data.collections.new("FAR")
    scene().collection.children.link(coll)
    os = (
        isles(coll)
        + [shell(f"far_mist{i}", r, mist_mat(i, r, z, d), coll, z1=320.0) for i, (r, z, d) in enumerate(SHELLS)]
        + [
            shell(f"far_shred{i}", r, shred_mat(i, r, z, d), coll, z - 150.0, z + 150.0)
            for i, (r, z, d) in enumerate(SHREDS)
        ]
    )
    if show is not None:
        for o in os:
            o.hide_render = True
            _ = o.keyframe_insert("hide_render", frame=show - 1)
            o.hide_render = False
            _ = o.keyframe_insert("hide_render", frame=show)
    return os
