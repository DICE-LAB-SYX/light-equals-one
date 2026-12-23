from __future__ import annotations

from dataclasses import replace
from typing import Final, NamedTuple

from blender.lib.shot import Shot
from blender.shots import S25, empire_act, empire_answers
from common import bl
from common.bl import mesh, skeleton
from common.kinds import F32, F64, Bools, Floats
from common.say import say

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S26", 2319, 2363, full=True, spp=80, mblur=True, shutter=0.12)

class Drops(NamedTuple):
    """A cloud of drops: where each of them is on every frame from `start` on, and which are to be left out."""

    owner: bpy.types.Object
    way: F32
    start: float
    out: Bools

def clear_face(shot: Shot, rig: bpy.types.Object, f0: int = 2319, f1: int = 2363) -> None:
    """no drop hangs between the lens and her face: the few that would cross it (seven of fourteen thousand) are left
    out. A dark one, two pixels wide, would wander over her cheek and lips like a mole"""
    sc = shot.scene
    ds: list[Drops] = []
    for o in sc.objects:
        m = bl.find(o.modifiers, "cache") if o.type == "MESH" else None
        if isinstance(m, bpy.types.MeshCacheModifier) and "rad" in mesh(o).attributes:
            v = len(mesh(o).vertices)
            way: F32 = np.memmap(m.filepath, "<f4", "r", 32).reshape(-1, v, 3)
            ds.append(Drops(o, way, m.frame_start, np.zeros(v, bool)))
    keep = sc.frame_current
    hid = [
        o
        for o in sc.objects
        if o is not rig and o.type in ("MESH", "CURVE", "CURVES", "POINTCLOUD") and not o.hide_viewport
    ]
    hr = skeleton(rig).bones["head"].matrix_local.inverted()
    for o in hid:
        o.hide_viewport = True
    try:
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            c = bl.eye().matrix_world.translation
            h = rig.matrix_world @ bl.pose(rig).bones["head"].matrix @ hr @ Vector((0, -0.085, 1.555))
            a: Floats = np.array(h - c)
            ls = np.linalg.norm(a)
            a /= ls
            side: F64 = np.cross(a, (0, 0, 1.0))
            side /= np.linalg.norm(side)
            up: F64 = np.cross(side, a)
            for o, x, s0, out in ds:
                d: F64 = np.asarray(x[round(f - s0)], float) - np.array(c)
                z: F64 = d @ a
                k = ls / np.maximum(z, 1e-3)
                out |= (z > 0.05) & (z < ls - 0.03) & (((d @ side * k) / 0.075) ** 2 + ((d @ up * k) / 0.095) ** 2 < 1)
    finally:
        for o in hid:
            o.hide_viewport = False
        sc.frame_set(keep)
    for o, _way, _start, out in ds:
        q = bl.layer_of(mesh(o), "rad").data
        for i in np.flatnonzero(out):
            q[int(i)].value = 0.0
        if out.any():
            say("BUILD left out of", o.name, [int(i) for i in np.flatnonzero(out)])

def build(shot: Shot) -> None:
    rig, _ = empire_act.act(shot)
    h = S25.world(shot, t=empire_act.tau)
    cuts = [replace(S25.CUTS[-1], start=2319)]
    S25.lights(cuts)
    S25.cameras(cuts, 2363)
    empire_answers.aim_stars(h.stars, 0, 13.5, from_=None, dist=3600)
    clear_face(shot, rig)

if __name__ == "__main__":
    S.run(build)
