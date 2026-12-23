from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, Literal, final

from blender.lib import lean
from blender.shots import peel
from char.lib import toon
from common.bl import eye, fill, find, layer, layer_of, material_cycles, mesh, put, scene
from common.kinds import F64, Vec, xyz

import bpy
import numpy as np

SHARE: Final[F64] = np.array((0.70, 0.68, 0.57))
# in the middle of the glow: how much of what lies behind comes through, and what is added (on the white paper
# together the colour of peel.LightLine)
LIGHT: Final[F64] = np.array((0.32, 0.085, 0.015))

@final
class Round:
    def __init__(
        self,
        name: str,
        pts: Callable[[float], Sequence[Vec]],
        level: Callable[[float], float],
        f0: float,
        f1: float,
        r: float = 0.027,
        core: float = 0.0045,
        leave: Sequence[bpy.types.Object] = (),
        at: float = 0.30,
        most: float = 1.2,
    ) -> None:
        """a glow round the line between two points: pts(f) = its ends, level(f) = how strong it is. leave: meshes that
        stay clear before it"""
        self.pts: Callable[[float], Sequence[Vec]] = pts
        self.level: Callable[[float], float] = level
        self.f0: float = f0
        self.f1: float = f1
        self.r: float = r
        self.at: float = at
        self.most: float = most
        self.cam: list[bpy.types.FCurve | Literal[False] | None] | None = None
        me = bpy.data.meshes.new(name)
        me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        for k in ("end_a", "end_b", "eye"):
            _ = layer(me, k, "FLOAT_VECTOR", "POINT")
        _ = layer(me, "lv", "FLOAT", "POINT")
        me.materials.append(self.mat(name, core / r))
        o = bpy.data.objects.new(name, me)
        scene().collection.objects.link(o)
        self.obs: list[bpy.types.Object] = [o]
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        o.visible_volume_scatter = False
        for q in leave:
            hers = mesh(q)
            known = find(hers.attributes, "inhand")
            a = layer_of(hers, "inhand") if known else layer(hers, "inhand", "FLOAT", "POINT")
            a.data.foreach_set("value", np.ones(len(hers.vertices), "f4"))
        bpy.app.handlers.frame_change_pre.append(self.update)

    def lens(self, f: float) -> F64:
        """where the camera stands, read off its curves"""
        cam = eye()
        if self.cam is None:
            self.cam = [lean.curve_of(cam, f"location[{i}]") for i in range(3)]
        return np.array([c.evaluate(f) if c else cam.location[i] for i, c in enumerate(self.cam)])

    def update(self, sc: bpy.types.Scene, *_: bpy.types.Depsgraph | None) -> None:
        f = min(max(sc.frame_current_final, self.f0), self.f1)
        low, high = (np.array(xyz(q), float) for q in self.pts(f))
        cs = self.lens(f)
        w = 0.5 * (low + high) - cs
        w /= np.linalg.norm(w)
        h = np.cross(w, (0, 0, 1.0))
        h /= np.linalg.norm(h)
        v = np.cross(h, w)
        q: list[tuple[float, float, float]] = []
        for p in (low, high):
            z = float((p - cs) @ w)
            across, along = float((p - cs) @ h), float((p - cs) @ v)
            q.append((across * self.at / z, along * self.at / z, 1.15 * self.r * self.at / z))
        x0, x1 = min(a - c for a, _, c in q), max(a + c for a, _, c in q)
        y0, y1 = min(b - c for _, b, c in q), max(b + c for _, b, c in q)
        me = mesh(self.obs[0])
        corners = [cs + w * self.at + h * a + v * b for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        fill(me.vertices, "co", np.concatenate(corners).astype("f4"))
        for k, p in (("end_a", low), ("end_b", high), ("eye", cs)):
            layer_of(me, k).data.foreach_set("vector", np.tile(p, 4).astype("f4"))
        layer_of(me, "lv").data.foreach_set("value", np.full(4, min(float(self.level(f)), self.most), "f4"))
        me.update()

    def mat(self, name: str, core: float) -> bpy.types.Material:
        m, t, o = peel.smat(name)
        xs = t.n("ShaderNodeNewGeometry").outputs["Position"]
        low, high, c = (t.attr(k, "FLOAT_VECTOR") for k in ("end_a", "end_b", "eye"))
        d = t.v("NORMALIZE", t.v("SUBTRACT", xs, c))
        u = t.v("SUBTRACT", high, low)
        w = t.v("SUBTRACT", low, c)

        def dot(p: bpy.types.NodeSocket, q: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
            return t.v("DOT_PRODUCT", p, q)

        # the place on the stroke that lies nearest to this line of sight, and how far apart they are, in radii of the
        # glow
        b = dot(u, d)
        k = t.m(
            op="DIVIDE",
            a=t.sub(t.mul(b, dot(d, w)), dot(u, w)),
            b=t.m("MAXIMUM", t.sub(dot(u, u), t.mul(b, b)), 1e-9),
            clamp=True,
        )
        q = t.v("ADD", w, t.v("SCALE", u, scale=k))
        x = t.mul(t.v("LENGTH", t.v("SUBTRACT", q, t.v("SCALE", d, scale=dot(q, d)))), 1 / self.r)
        soft = t.mul(t.m("POWER", t.m("MAXIMUM", t.sub(1.0, t.mul(x, x)), 0.0), 1.3), t.ramp(x, core, core * 2.06))
        ray = t.n("ShaderNodeRaycast")
        toon.sample(ray, "inhand")
        t.set(ray.inputs["Position"], t.v("ADD", xs, t.v("SCALE", d, scale=0.002)))
        t.set(ray.inputs["Direction"], d)
        put(ray.inputs["Length"], 20.0)
        free = t.sub(1.0, t.m("GREATER_THAN", t.mul(ray.outputs["Is Hit"], ray.outputs["inhand"]), 0.5))
        a = t.mul(soft, free, t.attr("lv"), t.n("ShaderNodeLightPath").outputs["Is Camera Ray"])
        tr = t.n("ShaderNodeBsdfTransparent")
        t.set(tr.inputs[0], t.v("SUBTRACT", (1.0, 1.0, 1.0), t.v("SCALE", xyz(1 - SHARE), scale=a)))
        e = t.n("ShaderNodeEmission")
        put(e.inputs[0], (*xyz(LIGHT / LIGHT.max()), 1))
        t.set(e.inputs[1], t.mul(a, float(LIGHT.max())))
        ad = t.n("ShaderNodeAddShader")
        _ = t.nt.links.new(tr.outputs[0], ad.inputs[0])
        _ = t.nt.links.new(e.outputs[0], ad.inputs[1])
        _ = t.nt.links.new(ad.outputs[0], o.inputs["Surface"])
        material_cycles(m).emission_sampling = "NONE"
        return m
