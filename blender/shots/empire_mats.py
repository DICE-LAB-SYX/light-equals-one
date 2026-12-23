from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, final

from blender.lib.opus_lib import new_mat
from blender.shots import empire_door, empire_kit
from blender.shots.empire_base import G, finish, follow
from blender.shots.nx import NX, V
from common import bl
from common.bl import material_cycles, put, setup
from common.kinds import Point

import bpy
import numpy as np

# what bounced light sees is this much brighter than what the lens sees: streets in the shade get the warm light back
# that sunny walls and paving throw into them
FILL: Final[float] = 1.45

@final
class S:
    """one material under construction: coordinates, panel numbers, seeds and the helpers every surface needs"""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.m, self.nt, self.o = new_mat("emp_" + name)
        x = self.x = NX(self.nt)
        n = self.nt.nodes
        tc = n.new("ShaderNodeTexCoord")
        self.at: V = x(tc.outputs["Object"], True)
        self.normal: V = x(tc.outputs["Normal"], True)
        self.xs, self.y, self.z = x.xyz(self.at)
        self.nx, self.ny, self.nz = x.xyz(self.normal)
        a = n.new("ShaderNodeAttribute")
        _ = setup(a, attribute_name="q")
        self.qx, self.qy, self.qz = x.xyz(x(a.outputs["Color"], True))
        self.qw: V = x(a.outputs["Alpha"])
        self.tint: V = self.attr("tint")
        self.rnd: V = self.attr("rnd")
        self.seed: V = x(n.new("ShaderNodeObjectInfo").outputs["Random"])
        v = n.new("ShaderNodeValue")
        follow(v.outputs[0], "pix")
        self.cd: V = x(n.new("ShaderNodeCameraData").outputs["View Distance"])
        self.px: V = self.cd * x(v.outputs[0])
        self.flat: V = self.qz > -5.0
        self.panel: V = self.qz > 0.01
        self.patch: V = (self.qz < -0.5) * self.flat
        self.tangent: V = x.norm(x.cross((0, 0, 1), self.normal))
        self.house: V = x.fract(self.tint * 7.31 + self.seed * 3.7)

    def attr(self, k: str) -> V:
        a = self.nt.nodes.new("ShaderNodeAttribute")
        _ = setup(a, attribute_name=k)
        return self.x(a.outputs["Fac"])

    def high(self) -> V:
        """1 when the camera looks straight down from kilometres above (S30): there the city is one flower on the sea,
        and clay and paving take the clear colours of its petals"""
        g = self.nt.nodes.new("ShaderNodeNewGeometry")
        return self.x.smooth(250.0, 1500.0, self.cd) * self.x.smooth(
            0.72, 0.86, self.x.xyz(self.x(g.outputs["Incoming"], True))[2]
        )

    def u(self) -> V:
        # way along the wall: from the panel numbers on round bodies, from the position on flat ones
        return self.x.mix(self.qx, self.x.dot(self.at, self.tangent), self.flat)

    def moved(self, by: Point) -> V:
        """the position somewhere else in the noise, for a pattern that has nothing to do with the others"""
        return self.at + by

    def lod(self, size: float) -> V:
        return self.x.smooth(1.5, 3.0, size / self.px)

    def line(self, d: V, w: float) -> V:
        """filtered line: d = distance from its middle in metres, w = half its width. Narrower than a pixel it gets
        wider and paler"""
        x = self.x
        a = x.max(self.px * 0.62, w)
        return x.smooth(1.0, 0.45, x.abs(d) / a) * x.min(1.0, self.px**-1 * (w * 1.62))

    def white(self, a: V, b: float | V, c: float | V) -> list[V]:
        n = self.nt.nodes.new("ShaderNodeTexWhiteNoise")
        _ = setup(n, noise_dimensions="3D")
        self.x.put(n.inputs["Vector"], self.x.vec(a, b, c))
        return self.x.xyz(self.x(n.outputs["Color"], True))

    def ramp(self, f: V, stops: list[tuple[float, tuple[float, float, float]]], kind: str = "CONSTANT") -> V:
        n = self.nt.nodes.new("ShaderNodeValToRGB")
        if (r := bl.exact(n, bpy.types.ShaderNodeValToRGB).color_ramp) is None:
            raise ValueError("a colour ramp without colours")
        _ = setup(r, interpolation=kind)
        while len(r.elements) < len(stops):
            _ = r.elements.new(1.0)
        for e, (p, c) in zip(r.elements, stops):
            e.position = p
            e.color = (*c, 1)
        self.x.put(n.inputs[0], f)
        return self.x(n.outputs[0], True)

    def mul(
        self, c: V | tuple[float, float, float, int], k: float | V | tuple[float, float, float], f: float | V = 1.0
    ) -> V:
        return self.x.col(
            a=c,
            b=k
            if isinstance(k, V) and k.v
            else (
                (k, k, k, 1)
                if not isinstance(k, (tuple, list, V))
                else ((*k, 1) if not isinstance(k, V) else self.x.vec(k, k, k))
            ),
            t=f,
            mode="MULTIPLY",
        )

    def mix(self, a: V | tuple[float, float, float], b: V | tuple[float, float, float], f: float | V) -> V:
        def g(q: V | tuple[float, float, float]) -> V | tuple[float, float, float, int]:
            return q if isinstance(q, V) else (*q, 1)

        return self.x.col(g(a), g(b), f)

    def bent(self, *terms: tuple[V | tuple[int, int, int], V]) -> V:
        """normal pushed along object space directions: (direction, amount), back in world space"""
        x = self.x
        n = self.normal
        for d, k in terms:
            n = n + x.scale(d if isinstance(d, V) else x.vec(*d), k)
        t = self.nt.nodes.new("ShaderNodeVectorTransform")
        _ = setup(t, vector_type="NORMAL")
        _ = setup(t, convert_from="OBJECT")
        _ = setup(t, convert_to="WORLD")
        x.put(t.inputs[0], x.norm(n))
        return x(t.outputs[0], True)

    def done(
        self,
        col: V,
        rough: float | V,
        mean: tuple[float, float, float],
        nrm: V | None = None,
        spec: float | V = 0.35,
        metal: float = 0.0,
        emit: V | tuple[float, float, float] | None = None,
        estr: float | V = 0.0,
        sheer: float = 0.0,
        coat: float = 0.0,
        ior: float | None = None,
    ) -> bpy.types.Material:
        """mean = the plain colour for bounced light; sheer = share of light that comes through (cloth, leaves)"""
        x = self.x
        b = self.nt.nodes.new("ShaderNodeBsdfPrincipled")

        def p(k: str, v: float | V | tuple[float, float, float]) -> None:
            return x.put(b.inputs[k], (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v)

        p("Base Color", col)
        p("Roughness", rough)
        p("Specular IOR Level", spec)
        p("Metallic", metal)
        if nrm is not None:
            p("Normal", nrm)
        if emit is not None:
            p("Emission Color", emit)
            p("Emission Strength", estr)
        if coat:
            p("Coat Weight", coat)
            p("Coat Roughness", 0.12)
        if ior:
            p("IOR", ior)
        sh = b.outputs[0]

        def ms(
            f: float | bpy.types.NodeSocket, a: bpy.types.NodeSocket, c: bpy.types.NodeSocket
        ) -> bpy.types.NodeSocket:
            n = self.nt.nodes.new("ShaderNodeMixShader")
            x.put(n.inputs[0], f)
            _ = self.nt.links.new(a, n.inputs[1])
            _ = self.nt.links.new(c, n.inputs[2])
            return n.outputs[0]

        if sheer:
            t = self.nt.nodes.new("ShaderNodeBsdfTranslucent")
            x.put(t.inputs[0], col)
            sh = ms(sheer, sh, t.outputs[0])
        d = self.nt.nodes.new("ShaderNodeBsdfDiffuse")
        put(d.inputs[0], (*(min(0.86, q * FILL) for q in mean), 1))
        lp = self.nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
        finish(self.nt, self.o, ms(lp, d.outputs[0], sh))
        material_cycles(self.m).emission_sampling = "NONE"
        return self.m

# ================================================================= masonry
def ashlar(
    s: S, u: V, z: V, hs: float, l0: float, l1: float, jw: float, wob: float = 0.15, seed: float = 0.0
) -> tuple[list[V], V, V, V, V]:
    """courses of varying height, blocks of varying length. -> three random numbers of the block, joint, and the
    slopes of its dressed edges (along, up)"""
    x = s.x
    zz = z / hs + x.sin(z * (1.05 / hs)) * wob
    row = x.floor(zz)
    fz = zz - row
    h = s.white(row, seed + 3.3, x.floor(s.tint * 61))
    ls = h[0] * l1 + l0
    uu = u / ls + h[1] * 9.0
    ci = x.floor(uu)
    fu = uu - ci
    r = s.white(ci, row, x.floor(s.tint * 61) + seed)
    dz = x.min(fz, 1.0 - fz) * hs
    du = x.min(fu, 1.0 - fu) * ls
    k = s.lod(hs * 0.8)
    j = x.max(s.line(dz, jw), s.line(du, jw)) * k
    e = s.lod(0.09)
    up = (x.smooth(hs - 0.07, hs, fz * hs) - x.smooth(0.07, 0.0, fz * hs)) * e
    al = (x.smooth(-0.07, 0.0, (fu - 1.0) * ls) - x.smooth(0.07, 0.0, fu * ls)) * e
    return r, j, k, al, up

def rain(s: S, u: V, fine: float = 4.4, reach: float = 1.5) -> tuple[V, V, V, V, V]:
    """how much soot the rain has left here: tongues below the ledge that ends this panel, broad old runs from far
    above, a damp foot"""
    x = s.x
    a = x.noise(x.vec(u * fine, s.z * 0.16, s.tint * 31.0), 1.0, 2, 0.55)
    b = x.noise(x.vec(u * 0.95, s.z * 0.035, s.tint * 17.0), 1.0, 3, 0.6)
    d = s.qw - s.qy
    near = x.exp(d * (-1.0 / reach)) * x.smooth(-0.02, 0.03, d)
    ls = -s.qz - 1.0
    lat = x.mix(1.0, x.smooth(0.0, 0.22, ls) * x.smooth(1.0, 0.78, ls), s.patch)
    rnd_ = 1.0 - s.flat
    has = x.max(x.max(s.panel, s.patch), rnd_)
    t = near * (0.16 + x.smooth(0.38, 0.70, a) * 0.95) * lat * has
    run = x.smooth(0.52, 0.74, b) * (0.35 + x.smooth(0.3, 0.7, a) * 0.65) * 0.55
    foot = x.exp(x.max(s.qy, 0.0) * -1.15) * x.max(s.panel, rnd_)
    return t, run, foot, a, b

def aloft(s: S, c: V, low: tuple[float, float, float] = (1.05, 1.035, 1.005)) -> V:
    """stone gets paler and cooler with the height: rain washes it, the sky lights it, the smoke of the streets does
    not reach it"""
    x = s.x
    h = x.smooth(14.0, 120.0, s.z)
    return s.mul(c, s.mix(low, (1.18, 1.195, 1.215), h))

def edge(s: S, w: float = 0.10) -> V:
    """1 on the rubbed corners of a panel"""
    x = s.x
    e = x.min(s.qx, s.qz - s.qx)
    return x.smooth(w, w * 0.12, x.max(e, s.px * 0.3)) * s.panel * s.lod(w * 1.5)

def wall() -> bpy.types.Material:
    s = S("wall")
    x = s.x
    u = s.u()
    r, j, k, al, up = ashlar(s, u, s.z, 0.56, 0.62, 0.95, 0.013)
    m1 = x.noise(s.at, 0.40, 3, 0.55)
    m2 = x.noise(s.at, 0.055, 2)
    t, run, foot, a, _b = rain(s, u)
    ed = edge(s)
    c = s.ramp(
        f=x.fract(s.tint * 5.7 + s.seed),
        stops=[
            (0, (0.745, 0.680, 0.580)),
            (0.35, (0.700, 0.620, 0.505)),
            (0.62, (0.730, 0.685, 0.605)),
            (0.85, (0.685, 0.610, 0.500)),
        ],
        kind="LINEAR",
    )
    v = 1.0 + (r[0] - 0.5) * 0.24 * k
    v = v * x.mix(1.0, 0.78, (r[2] > 0.94) * k) * x.mix(1.0, 1.08, (r[2] < 0.07) * k)
    c = s.mul(c, v)
    c = s.mul(c, x.vec(1.0 + (r[1] - 0.5) * 0.07, 1.0, 1.0 - (r[1] - 0.5) * 0.16), k)
    c = s.mul(c, s.mix((0.88, 0.86, 0.84), (1.05, 1.045, 1.03), x.smooth(0.30, 0.70, m1)))
    c = s.mul(c, s.mix((1.035, 1.0, 0.93), (0.96, 0.99, 1.03), x.smooth(0.34, 0.66, m2)))
    dirt = x.min(t * 0.72 + run * 0.55, 0.80)
    c = s.mix(c, s.mul(c, (0.52, 0.475, 0.445)), dirt)
    c = s.mix(c, s.mul(c, (0.56, 0.53, 0.44)), x.min(foot * (0.40 + m1 * 0.7), 0.75))
    c = aloft(s, c)
    c = s.mix(c, (0.80, 0.755, 0.675), ed * (0.35 + a * 0.6))
    c = s.mul(c, (0.40, 0.335, 0.285), j * 0.78)
    g = x.noise(s.at, 6.5, 2, 0.6, color=True)
    gs = x.xyz(g)
    e = s.lod(0.14)
    nrm = s.bent(
        (s.tangent, (r[1] - 0.5) * 0.10 * k + al * 0.42 + (gs[0] - 0.5) * 0.34 * e),
        ((0, 0, 1), (r[2] - 0.5) * 0.09 * k + up * 0.42 + (gs[1] - 0.5) * 0.34 * e),
    )
    return s.done(c, 0.80 + (m1 - 0.5) * 0.25 - foot * 0.15, (0.640, 0.570, 0.470), nrm, 0.28)

def quay() -> bpy.types.Material:
    s = S("quay")
    x = s.x
    u = s.u()
    r, j, k, al, up = ashlar(s, u, s.z, 0.68, 0.95, 1.25, 0.018, seed=7.0)
    m1 = x.noise(s.at, 0.5, 4, 0.6)
    t, run, _foot, a, _b = rain(s, u, 3.2, 1.2)
    z = s.z + (m1 - 0.5) * 1.1 + (a - 0.5) * 0.45
    c = s.mul(s.mix((0.60, 0.530, 0.435), (0.69, 0.630, 0.540), r[1]), 1.0 + (r[0] - 0.5) * 0.34 * k)
    c = s.mul(c, s.mix((0.80, 0.77, 0.74), (1.07, 1.06, 1.04), x.smooth(0.3, 0.7, m1)))
    c = s.mix(c, s.mul(c, (0.42, 0.385, 0.36)), x.min(t * 0.8 + run * 0.7, 0.85))
    salt = x.smooth(0.85, 1.25, z) * x.smooth(2.0, 1.35, z)
    c = s.mix(c, (0.66, 0.63, 0.57), salt * 0.42)
    wet = x.smooth(1.02, 0.72, z)
    c = s.mix(c, s.mul(c, (0.34, 0.315, 0.27)), wet)
    alg = x.smooth(0.70, 0.30, z + (a - 0.5) * 0.5)
    c = s.mix(c, s.mix((0.030, 0.050, 0.016), (0.085, 0.105, 0.030), x.smooth(0.35, 0.65, a)), alg * 0.88)
    c = s.mul(c, (0.30, 0.26, 0.23), j * 0.85)
    e = s.lod(0.16)
    g = x.xyz(x.noise(s.at, 5.0, 3, 0.6, color=True))
    return s.done(
        col=c,
        rough=x.mix(0.80, 0.24, wet),
        mean=(0.50, 0.44, 0.36),
        nrm=s.bent(
            (s.tangent, (r[1] - 0.5) * 0.12 * k + al * 0.5 + (g[0] - 0.5) * 0.5 * e),
            ((0, 0, 1), (r[2] - 0.5) * 0.11 * k + up * 0.5 + (g[1] - 0.5) * 0.5 * e),
        ),
        spec=x.mix(0.28, 0.6, wet),
    )

def trim() -> bpy.types.Material:
    s = S("trim")
    x = s.x
    u = s.u()
    r0 = s.rnd
    tall = s.panel * ((s.qw - s.qx * 0.0) > 1.6)
    r = s.white(x.floor(x.mix(u / 1.45, s.z / 1.18, tall) + r0 * 7.0), x.floor(r0 * 41), 1.0)
    f = x.mix(u / 1.45, s.z / 1.18, tall) + r0 * 7.0
    f = x.fract(f)
    dj = x.min(f, 1.0 - f) * 1.2
    vert = x.smooth(0.75, 0.35, x.abs(s.nz))
    j = s.line(dj, 0.009) * vert * s.lod(0.5)
    m1 = x.noise(s.at, 0.9, 4, 0.6)
    a = x.noise(x.vec(u * 3.6, s.z * 0.22, r0 * 9.0), 1.0, 2, 0.55)
    c = s.ramp(
        f=x.fract(s.tint * 3.9 + s.seed),
        stops=[
            (0, (0.780, 0.725, 0.630)),
            (0.4, (0.740, 0.670, 0.565)),
            (0.75, (0.765, 0.725, 0.655)),
            (1.0, (0.720, 0.650, 0.545)),
        ],
        kind="LINEAR",
    )
    c = s.mul(c, 1.0 + (r[0] - 0.5) * 0.22)
    c = s.mul(c, x.vec(1.0 + (r[1] - 0.5) * 0.05, 1.0, 1.0 - (r[1] - 0.5) * 0.10))
    c = s.mul(c, s.mix((0.89, 0.875, 0.855), (1.04, 1.035, 1.025), x.smooth(0.32, 0.68, m1)))
    under = x.smooth(-0.15, -0.85, s.nz)
    top = x.smooth(0.55, 0.95, s.nz)
    c = s.mix(c, s.mul(c, (0.50, 0.455, 0.425)), under * 0.85)
    lich = x.smooth(0.40, 0.66, m1 + (a - 0.5) * 0.4)
    c = s.mix(c, s.mix((0.43, 0.415, 0.35), (0.56, 0.52, 0.43), r[2]), top * (0.22 + lich * 0.58))
    c = s.mix(c, s.mul(c, (0.58, 0.535, 0.505)), x.smooth(0.48, 0.74, a) * vert * 0.46)
    foot = x.exp(x.max(s.qy, 0.0) * -1.6) * s.panel
    c = s.mix(c, s.mul(c, (0.55, 0.51, 0.43)), foot * 0.55)
    ed = edge(s, 0.07)
    c = aloft(s, c, (0.955, 0.940, 0.915))
    c = s.mix(c, (0.80, 0.755, 0.675), ed * 0.6)
    c = s.mul(c, (0.42, 0.36, 0.31), j * 0.75)
    # from close by: pores, shells and the marks of the claw chisel
    n1 = s.lod(0.022)
    p = x.noise(s.at, 46.0, 3, 0.62)
    q = x.noise(s.at, 210.0, 2, 0.6)
    c = s.mul(c, 1.0 - x.smooth(0.60, 0.74, p) * 0.34 * n1)
    c = s.mul(c, 1.0 + (q - 0.5) * 0.26 * s.lod(0.005))
    g = x.xyz(x.noise(s.at, 17.0, 3, 0.6, color=True))
    e = s.lod(0.055)
    return s.done(
        col=c,
        rough=0.72 + (m1 - 0.5) * 0.28 + (p - 0.5) * 0.2 * n1,
        mean=(0.68, 0.62, 0.53),
        nrm=s.bent(
            (s.tangent, (g[0] - 0.5) * 0.26 * e),
            ((0, 0, 1), (g[1] - 0.5) * 0.26 * e),
            ((1, 0, 0), (g[2] - 0.5) * 0.16 * e),
        ),
        spec=0.30,
    )

def plaster() -> bpy.types.Material:
    s = S("plaster")
    x = s.x
    u = s.u()
    h = s.house
    h2 = x.fract(h * 17.0 + 0.31)
    n1 = x.noise(s.at, 0.75, 4, 0.62)
    n2 = x.noise(s.at, 0.17, 3, 0.55)
    t, run, _foot, a, _b = rain(s, u, 3.4, 1.9)
    c = s.ramp(
        f=h,
        stops=[
            (0, (0.720, 0.650, 0.540)),
            (0.22, (0.765, 0.715, 0.625)),
            (0.42, (0.680, 0.540, 0.360)),
            (0.54, (0.690, 0.530, 0.435)),
            (0.64, (0.630, 0.460, 0.275)),
            (0.71, (0.530, 0.555, 0.455)),
            (0.79, (0.500, 0.550, 0.585)),
            (0.86, (0.560, 0.325, 0.235)),
            (0.91, (0.745, 0.690, 0.590)),
        ],
    )
    c = s.mul(c, 0.95 + h2 * 0.21)
    c = s.mul(c, s.mix((0.885, 0.87, 0.85), (1.05, 1.045, 1.035), x.smooth(0.30, 0.70, n1)))
    c = s.mul(c, s.mix((1.04, 1.0, 0.94), (0.94, 0.97, 1.01), x.smooth(0.32, 0.68, n2)))
    rep = x.smooth(0.615, 0.63, x.noise(s.moved((31.0, 7.0, 3.0)), 0.42, 2, 0.5))
    c = s.mix(c, s.mul(c, s.mix((1.14, 1.12, 1.08), (0.84, 0.84, 0.85), h2)), rep * 0.75)
    up = x.max(s.qw - s.qy, 0.0)
    c = s.mul(c, x.mix(0.93, 1.03, x.smooth(6.5, 0.0, up)), x.max(s.panel, 1.0 - s.flat))
    c = s.mix(c, s.mul(c, (0.52, 0.485, 0.455)), x.min(t * 0.72 + run * 0.50, 0.78))
    damp = x.smooth(1.55, 0.25, s.qy + (n1 - 0.5) * 2.0 + (a - 0.5) * 0.7) * x.max(s.panel, 1.0 - s.flat)
    c = s.mix(c, s.mul(c, (0.56, 0.535, 0.47)), damp * 0.78)
    # where the plaster has come off: brick, with a pale broken lip and its shadow
    e = x.min(s.qx, s.qz - s.qx)
    w = (
        x.noise(s.moved((5.0, 11.0, 2.0)), 0.62, 5, 0.62)
        + x.exp(x.max(s.qy, 0.0) * -0.55) * 0.115 * s.panel
        + x.smooth(1.3, 0.0, e) * 0.05 * s.panel
        + (h2 - 0.5) * 0.07
    )
    bare = x.smooth(0.665, 0.680, w)
    rim = x.smooth(0.645, 0.662, w) * (1.0 - bare)
    u = u * 1.0
    br = x.floor(s.z / 0.078)
    bu = u / 0.255 + x.fract(br * 0.5)
    bc = s.white(x.floor(bu), br, 2.0)
    fb = x.fract(s.z / 0.078)
    fu = x.fract(bu)
    jb = x.max(s.line(x.min(fb, 1.0 - fb) * 0.078, 0.006), s.line(x.min(fu, 1.0 - fu) * 0.255, 0.006))
    kb = s.lod(0.075)
    bk = s.mul(s.mix((0.335, 0.150, 0.085), (0.245, 0.115, 0.075), bc[0]), 1.0 + (bc[1] - 0.5) * 0.5 * kb)
    bk = s.mix(bk, (0.40, 0.35, 0.285), jb * kb * 0.8)
    bk = s.mix((0.33, 0.175, 0.115), bk, kb)
    bk = s.mul(bk, 0.82)
    c = s.mix(c, bk, bare)
    c = s.mix(c, (0.74, 0.69, 0.60), rim * 0.55)
    g = x.xyz(x.noise(s.at, 3.4, 3, 0.6, color=True))
    k = s.lod(0.25)
    lip = x.smooth(0.655, 0.672, w) * x.smooth(0.69, 0.672, w) * s.lod(0.06)
    return s.done(
        col=c,
        rough=0.86,
        mean=(0.62, 0.535, 0.43),
        nrm=s.bent((s.tangent, (g[0] - 0.5) * 0.26 * k), ((0, 0, 1), (g[1] - 0.5) * 0.26 * k - lip * 0.55)),
        spec=0.18,
    )

# ================================================================= roofs
NEW: Final[list[tuple[float, tuple[float, float, float]]]] = [
    (0, (0.520, 0.195, 0.092)),
    (0.24, (0.450, 0.160, 0.076)),
    (0.44, (0.570, 0.250, 0.125)),
    (0.62, (0.375, 0.145, 0.078)),
    (0.78, (0.500, 0.270, 0.170)),
    (0.90, (0.265, 0.110, 0.066)),
    (0.96, (0.600, 0.370, 0.230)),
]
OLD: Final[list[tuple[float, tuple[float, float, float]]]] = [
    (0, (0.390, 0.195, 0.120)),
    (0.20, (0.460, 0.290, 0.185)),
    (0.38, (0.290, 0.140, 0.088)),
    (0.54, (0.520, 0.375, 0.255)),
    (0.68, (0.390, 0.255, 0.190)),
    (0.80, (0.160, 0.090, 0.064)),
    (0.88, (0.470, 0.180, 0.090)),
    (0.96, (0.32, 0.295, 0.245)),
]

def _mean(rs: list[tuple[float, tuple[float, float, float]]]) -> tuple[float, float, float]:
    ends = [*[p for p, _ in rs[1:]], 1.0]

    def share(i: int) -> float:
        return sum(c[i] * (b - a) for (a, c), b in zip(rs, ends))

    return share(0), share(1), share(2)

def roof(name: str = "roof") -> bpy.types.Material:
    """columns of half-round clay tiles, cover over pan. Every tile has its own colour out of what kilns and weather
    make of clay (measured on Dubrovnik, Siena and Venice: lightness +-12, half of the tiles far from orange); each
    roof has its age, each roof some mended places"""
    s = S(name)
    x = s.x
    cap = s.qz < 0.0
    tq = s.x.norm(x.cross((0, 0, 1), s.normal))
    sd = x.cross(s.normal, tq)
    w0 = x.noise(x.vec(s.qx * 0.5, s.qy * 0.35, s.rnd * 50.0), 1.0, 1) - 0.5
    u = s.qx / empire_kit.TP + w0 * 0.55 * s.flat
    ci = x.floor(u)
    fx = x.fract(u) - 0.5
    hc = s.white(ci, x.floor(s.rnd * 89), x.floor(s.tint * 97))
    ry = s.qy / 0.405 + hc[0] * 0.55
    ri = x.floor(ry)
    fy = ry - ri
    r = s.white(ci, ri, x.floor(s.rnd * 89) + x.floor(s.tint * 97) * 1.7)
    kc = s.lod(empire_kit.TP)
    kr = s.lod(0.40)
    end = s.qy < -1e-4
    # age of the roof, mended patches, weather
    h = x.fract(s.house * 5.3 + x.floor(s.rnd * 7) * 0.012)
    g = x.noise(s.at, 0.30, 3, 0.55)
    g2 = x.noise(s.moved((9.0, 2.0, 5.0)), 1.25, 3, 0.6)
    g3 = x.noise(s.at, 0.07, 2)
    age = x.sat(x.smooth(0.22, 0.98, h) * (1.0 if name == "roof" else 0.25) + (g - 0.5) * 1.4 + (g3 - 0.5) * 0.8)
    pt = s.white(
        a=x.floor((s.qx + g2 * 0.8) / 2.3),
        b=x.floor((s.qy + g2 * 0.5) / 1.7),
        c=x.floor(s.rnd * 89) + x.floor(s.tint * 97),
    )
    fix = (pt[0] > 0.90) * s.flat
    age = x.mix(age, x.mix(0.02, 0.96, pt[1] > 0.45), fix)
    t = x.fract(r[0] + hc[1] * 0.22)
    cn, co = s.ramp(t, NEW), s.ramp(t, OLD)
    pick = x.smooth(-0.10, 0.10, age - (0.10 + r[1] * 0.80))
    near = s.mix(cn, co, pick)
    near = s.mul(near, 0.70 + r[2] * 0.60)
    far = s.mix(_mean(NEW), _mean(OLD), x.smooth(0.08, 0.92, age))
    c = s.mix(far, near, x.max(kc, 0.0))
    c = s.mul(
        c=c,
        k=s.ramp(
            f=x.fract(h * 23.0),
            stops=[
                (0, (1.10, 1.08, 1.06)),
                (0.30, (1.24, 1.10, 0.98)),
                (0.46, (1.14, 1.36, 1.55)),
                (0.62, (1.26, 1.34, 1.08)),
                (0.76, (0.84, 0.90, 0.98)),
                (0.88, (1.26, 1.32, 1.28)),
            ],
        )
        if name == "roof"
        else 1.14,
    )
    c = s.mul(c, s.mix((0.80, 0.78, 0.77), (1.13, 1.10, 1.06), x.smooth(0.30, 0.72, g2)))
    # moss sits in the pans and near the eaves, lichen on the covers, soot runs down from ridge and chimney
    cv = x.abs(fx)
    pan = x.smooth(0.325, 0.40, cv) * (1.0 - cap)
    wet = x.exp(x.max(s.qy, 0.0) * -0.55) * s.flat
    ms = x.smooth(
        a=0.56,
        b=0.74,
        x=x.noise(s.moved((3.0, 17.0, 1.0)), 0.85, 4, 0.62) + wet * 0.12 + (age - 0.5) * 0.16 + pan * kc * 0.10,
    )
    c = s.mix(
        a=c,
        b=s.mix((0.105, 0.095, 0.045), (0.36, 0.285, 0.115), x.smooth(0.35, 0.65, r[1])),
        f=ms * x.mix(0.55, 0.72, pan),
    )
    ey = x.min(x.min(x.max(s.qy, 0.0), s.qw - s.qy), x.min(s.qx, s.qz - s.qx))
    li = (
        x.smooth(1.5, 0.05, ey)
        * s.flat
        * (1.0 - cap)
        * x.smooth(0.42, 0.62, x.noise(s.moved((8.0, 1.0, 2.0)), 1.15, 4, 0.65) + (age - 0.5) * 0.25)
    )
    c = s.mix(c, s.mix((0.40, 0.285, 0.075), (0.52, 0.42, 0.17), r[0]), li * 0.55)
    st = x.smooth(0.54, 0.76, x.noise(x.vec(s.qx * 1.3, s.qy * 0.13, s.rnd * 30.0), 1.0, 3, 0.6))
    c = s.mul(c, (0.50, 0.46, 0.45), st * 0.70)
    c = s.mul(c, x.mix(1.0, 0.25, pan * kc))
    c = s.mul(c, x.mix(0.865, 1.0, x.max(kc, cap)))
    lip = x.smooth(0.16, 0.05, fy)
    sh = x.smooth(0.80, 0.97, fy)
    c = s.mul(c, x.mix(1.0, 0.30, sh * kr))
    c = s.mul(c, x.mix(1.0, 1.22, lip * kr))
    c = s.mul(c, x.mix(0.93, 1.0, kr))
    hole = end * x.smooth(0.36, 0.28, cv) * kc
    c = s.mix(c, (0.020, 0.013, 0.010), hole * 0.92)
    mort = cap * x.smooth(0.40, 0.48, cv) * s.lod(0.08)
    c = s.mix(c, (0.45, 0.41, 0.35), mort * 0.8)
    c = s.mix(c, (0.78, 0.235, 0.080), s.high() * 0.72)
    curve = x.max(x.min(fx * 2.9, 1.0), -1.0)
    across = x.mix(curve * 0.95, fx * -3.0, pan) * kc * (1.0 - cap) * (1.0 - end)
    nrm = s.bent(
        (tq, across + (hc[2] - 0.5) * 0.10 * kc + (r[2] - 0.5) * 0.16 * kc),
        (sd, (lip * -0.95 + 0.10) * kr * (1.0 - end) + (r[0] - 0.5) * 0.14 * kr),
    )
    return s.done(c, 0.74 + (r[1] - 0.5) * 0.25 * kc - ms * 0.05, (0.36, 0.185, 0.110), nrm, 0.26)

# ================================================================= openings
def glass() -> bpy.types.Material:
    """old window glass: every small pane lies a little differently in its lead, so the sky breaks up in it; behind it
    dark rooms, curtains, a few lamps"""
    s = S("glass")
    x = s.x
    a, b, w, h = s.qx, s.qy, s.qz, s.qw
    big = h > 4.6
    cw, ch = x.mix(0.29, 0.34, big), x.mix(0.44, 0.50, big)
    ia, ib = x.floor(a / cw + 0.5 * x.floor(w * 3.0)), x.floor(b / ch)
    r = s.white(ia, ib, x.floor(s.rnd * 211))
    fa = x.fract(a / cw + 0.5 * x.floor(w * 3.0))
    fb = x.fract(b / ch)
    la = x.min(fa, 1.0 - fa) * cw
    lb = x.min(fb, 1.0 - fb) * ch
    lead = x.max(s.line(la, 0.012), s.line(lb, 0.012))
    tall = x.mix(s.line(a, 0.050) * (w > 1.15), s.line(x.abs(a) - w * 0.17, 0.055), w > 2.1)
    bar = x.max(
        s.line(a, 0.040) * (w > 0.72) * (1.0 - big),
        x.max(s.line(x.min(x.fract(b / 1.52), 1.0 - x.fract(b / 1.52)) * 1.52, 0.034), tall) * big,
    )
    fr = x.max(s.line(x.max(w * 0.5 - x.abs(a), 0.0), 0.075), s.line(b, 0.075))
    wood = x.max(bar, fr) * (w > 0.05)
    v = x.sat(b / x.max(h, 0.1))
    q = s.white(x.floor(s.rnd * 211), 3.0, 1.0)
    k0 = s.lod(0.30)
    inn = s.mix((0.030, 0.033, 0.040), (0.007, 0.008, 0.012), x.smooth(0.0, 0.55, v))
    dr = x.smooth(0.02, -0.03, w * (0.20 + q[1] * 0.22) - x.abs(a) + (x.sin(b * 3.1 + s.rnd * 20) * 0.02))
    fold = 0.55 + x.abs(x.sin(a * 31.0)) * 0.45
    inn = s.mix(
        a=inn,
        b=s.mul(s.mix((0.30, 0.265, 0.21), (0.22, 0.145, 0.105), q[2]), fold),
        f=dr * (q[0] < 0.42) * (1.0 - big) * 0.75,
    )
    inn = inn + x.scale(x.vec(0.030, 0.050, 0.078), r[2] * x.mix(0.35, 1.0, k0) * 0.9)
    c = s.mix(inn, (0.018, 0.018, 0.020), lead * 0.75)
    c = s.mix(c, s.mix((0.26, 0.215, 0.165), (0.105, 0.095, 0.080), q[1]), wood)
    c = s.mix(c, (0.46, 0.42, 0.35), wood * big * 0.75)
    k = s.lod(0.30)
    wob = x.xyz(x.noise(s.at, 1.7, 2, color=True))
    tx = (r[0] - 0.5) * 0.085 * k + (q[0] - 0.5) * 0.05 + (wob[0] - 0.5) * 0.06
    tz = (r[1] - 0.5) * 0.085 * k + (q[1] - 0.5) * 0.05 + (wob[1] - 0.5) * 0.06
    on = (q[2] > 0.965) * (1.0 - big) * x.smooth(1.0, 0.2, v)
    lv = s.nt.nodes.new("ShaderNodeValue")
    follow(lv.outputs[0], "lights")
    return s.done(
        col=c,
        rough=x.mix(x.mix(0.17, 0.055, k) + r[2] * 0.05, 0.62, x.max(wood, lead * 0.6)),
        mean=(0.025, 0.030, 0.040),
        nrm=s.bent((s.tangent, tx), ((0, 0, 1), tz)),
        spec=x.mix(0.62, 0.12, wood),
        emit=(1.0, 0.46, 0.13),
        estr=on * x(lv.outputs[0]) * (1.0 - wood) * 0.55,
        ior=2.1,
    )

def dark() -> bpy.types.Material:
    """a room seen through an open arch: a little light falls in on the floor, some have a lamp"""
    s = S("dark")
    x = s.x
    v = x.sat(s.qy / x.max(s.qw, 0.3))
    has = s.qw > 0.05
    r = s.white(x.floor(s.rnd * 211), 1.0, 5.0)
    c = s.mix((0.105, 0.082, 0.060), (0.016, 0.013, 0.014), x.smooth(0.0, 0.42, v))
    c = s.mix((0.020, 0.017, 0.019), c, has)
    g = x.smooth(0.75, 0.0, x.abs(s.qx) / x.max(s.qz, 0.1) * 2.0) * x.smooth(1.0, 0.45, v)
    return s.done(
        col=c,
        rough=0.92,
        mean=(0.030, 0.025, 0.024),
        nrm=None,
        spec=0.05,
        emit=(1.0, 0.42, 0.12),
        estr=(r[0] > 0.72) * has * g * 0.032,
    )

def shutter() -> bpy.types.Material:
    s = S("shutter")
    x = s.x
    h = x.fract(s.house * 11.0 + 0.37)
    c = s.ramp(
        f=h,
        stops=[
            (0, (0.055, 0.090, 0.062)),
            (0.22, (0.145, 0.185, 0.150)),
            (0.40, (0.115, 0.165, 0.205)),
            (0.56, (0.135, 0.080, 0.048)),
            (0.70, (0.085, 0.150, 0.150)),
            (0.84, (0.165, 0.055, 0.045)),
            (0.92, (0.30, 0.275, 0.225)),
        ],
    )
    door = s.qw > 2.65
    f = x.fract(s.qy / 0.085)
    g = x.fract(s.qx / 0.17 + 0.5)
    k = s.lod(0.085)
    n = x.noise(x.vec(s.qx * 6.0, s.qy * 1.1, s.rnd * 40.0), 1.0, 3, 0.6)
    n2 = x.noise(s.at, 1.1, 3)
    c = s.mul(c, s.mix((0.70, 0.70, 0.70), (1.35, 1.30, 1.22), x.smooth(0.30, 0.72, n)))
    c = s.mix(c, (0.30, 0.255, 0.20), x.smooth(0.60, 0.74, n + (n2 - 0.5) * 0.4) * 0.6)
    c = s.mul(c, x.mix(1.0, 0.35, x.smooth(0.72, 0.98, f) * k * (1.0 - door)))
    c = s.mul(c, x.mix(0.84, 1.0, k))
    c = s.mul(c, (0.30, 0.28, 0.27), s.line(x.min(g, 1.0 - g) * 0.17, 0.007) * door)
    fr = x.max(s.line(s.qx, 0.05), s.line(x.min(s.qy, s.qw - s.qy), 0.05))
    c = s.mul(c, 1.0 + fr * 0.18 * (1.0 - door))
    return s.done(
        col=c,
        rough=0.62 + (n - 0.5) * 0.4,
        mean=(0.11, 0.11, 0.09),
        nrm=s.bent(((0, 0, 1), (f - 0.5) * -0.9 * k * (1.0 - door)), (s.tangent, (n - 0.5) * 0.18)),
        spec=0.30,
    )

# ================================================================= ground
def _slabs(
    s: S, u: V, v: V, hs: float, l0: float, l1: float, jw: float, seed: float = 0.0
) -> tuple[list[V], V, V, V, V]:
    x = s.x
    vv = v / hs
    row = x.floor(vv)
    fz = vv - row
    h = s.white(row, seed + 1.7, 4.0)
    ls = h[0] * l1 + l0
    uu = u / ls + h[1] * 7.0
    ci = x.floor(uu)
    fu = uu - ci
    r = s.white(ci, row, seed)
    dz = x.min(fz, 1.0 - fz) * hs
    du = x.min(fu, 1.0 - fu) * ls
    k = s.lod(hs * 0.75)
    return r, x.max(s.line(dz, jw), s.line(du, jw)), k, dz, du

def pave() -> bpy.types.Material:
    """floors, steps and bridge decks: pale limestone slabs, hollowed and polished by feet, dirt in the joints; close
    by it shows veins, shells and pores"""
    s = S("pave")
    x = s.x
    r, j, k, dz, du = _slabs(s, s.xs, s.y, 0.62, 0.72, 0.62, 0.0045)
    m1 = x.noise(s.at, 0.8, 4, 0.6)
    m2 = x.noise(s.at, 0.14, 3, 0.55)
    up = x.smooth(0.5, 0.9, s.nz)
    c = s.mix((0.665, 0.595, 0.495), (0.590, 0.515, 0.415), r[1])
    c = s.mul(c, 1.0 + (r[0] - 0.5) * 0.30 * k)
    c = s.mix(c, (0.54, 0.485, 0.42), (r[2] > 0.90) * k * 0.7)
    c = s.mul(c, s.mix((0.82, 0.80, 0.78), (1.10, 1.09, 1.07), x.smooth(0.30, 0.70, m1)))
    c = s.mul(c, s.mix((1.05, 1.0, 0.93), (0.90, 0.93, 0.97), x.smooth(0.35, 0.65, m2)))
    ve = x.noise(s.at + x.scale(x.vec(r[0], r[1], r[2]), 20.0), 2.6, 6, 0.66, dist=1.6)
    vein = x.smooth(0.030, 0.0, x.abs(ve - 0.5)) * s.lod(0.03)
    c = s.mix(c, (0.36, 0.29, 0.215), vein * 0.38)
    q = x.noise(s.at, 58.0, 3, 0.64)
    f = x.noise(s.at, 240.0, 2, 0.6)
    n1 = s.lod(0.018)
    c = s.mul(c, 1.0 - x.smooth(0.61, 0.73, q) * 0.40 * n1)
    c = s.mul(c, 1.0 + (f - 0.5) * 0.24 * s.lod(0.0045))
    jd = x.max(j * x.mix(0.35, 1.0, k), x.smooth(0.05, 0.0, x.min(dz, du)) * 0.35 * s.lod(0.05))
    c = s.mul(c, (0.34, 0.285, 0.235), jd * up)
    c = s.mul(c, (0.55, 0.51, 0.46), x.min(s.qx, 1.0) * (1.0 - s.panel) * 0.8)
    c = s.mul(c, 0.86, 1.0 - up)
    wear = x.smooth(0.35, 0.65, m1) * (1.0 - j)
    g = x.xyz(x.noise(s.at, 9.0, 3, 0.6, color=True))
    e = s.lod(0.09)

    def d(i: int) -> V:
        return (r[i] - 0.5) * 0.020 * k + (g[i] - 0.5) * 0.055 * e

    return s.done(
        col=c,
        rough=x.mix(0.62, 0.34, wear * up) + (q - 0.5) * 0.22 * n1 + j * 0.25,
        mean=(0.57, 0.505, 0.415),
        nrm=s.bent(((1, 0, 0), d(0)), ((0, 1, 0), d(1))),
        spec=0.38,
    )

def marble() -> bpy.types.Material:
    """her terrace: rings of pale stone round the middle, a joint every fifteen degrees"""
    s = S("marble")
    x = s.x
    rs = x.sqrt(s.xs * s.xs + s.y * s.y)
    a = x.atan2(s.y, s.xs)
    ring = x.floor(rs / 1.08 + 0.2)
    fr = x.fract(rs / 1.08 + 0.2)
    n = x.mix(24.0, 48.0, rs > 7.0)
    aa = a / 6.2831853 * n + x.fract(ring * 0.5)
    ci = x.floor(aa)
    fa = aa - ci
    r = s.white(ci, ring, 3.0)
    dr = x.min(fr, 1.0 - fr) * 1.08
    da = x.min(fa, 1.0 - fa) / n * 6.2831853 * rs
    up = x.smooth(0.5, 0.9, s.nz)
    k = s.lod(0.7)
    j = x.max(s.line(dr, 0.0035), s.line(da, 0.0035))
    m1 = x.noise(s.at, 0.9, 4, 0.6)
    c = s.mix((0.715, 0.655, 0.560), (0.645, 0.575, 0.475), r[1])
    c = s.mul(c, 1.0 + (r[0] - 0.5) * 0.24 * k)
    c = s.mul(c, s.mix((0.86, 0.845, 0.83), (1.08, 1.075, 1.06), x.smooth(0.3, 0.7, m1)))
    ve = x.noise(s.at + x.scale(x.vec(r[0], r[1], r[2]), 20.0), 1.9, 7, 0.68, dist=2.2)
    vein = x.smooth(0.034, 0.0, x.abs(ve - 0.5)) * s.lod(0.03)
    c = s.mix(c, (0.40, 0.325, 0.245), vein * 0.42)
    q = x.noise(s.at, 62.0, 3, 0.64)
    c = s.mul(c, 1.0 - x.smooth(0.62, 0.74, q) * 0.26 * s.lod(0.017))
    c = s.mul(c, (0.36, 0.30, 0.25), x.max(j, x.smooth(0.045, 0.0, x.min(dr, da)) * 0.30 * s.lod(0.05)) * up)
    g = x.xyz(x.noise(s.at, 7.0, 3, 0.6, color=True))
    e = s.lod(0.1)

    def d(i: int) -> V:
        return (r[i] - 0.5) * 0.014 * k + (g[i] - 0.5) * 0.035 * e

    return s.done(
        col=c,
        rough=x.mix(0.50, 0.20, x.smooth(0.35, 0.68, m1) * up) + j * 0.3 + x.smooth(0.6, 0.75, q) * 0.15,
        mean=(0.63, 0.57, 0.48),
        nrm=s.bent(((1, 0, 0), d(0)), ((0, 1, 0), d(1))),
        spec=0.45,
    )

def street() -> bpy.types.Material:
    """quays and lanes: grey trachyte laid across the way, pale kerbs, a drain along the houses, a brighter trodden
    middle. Kerb and threshold stones (q.z = 2) are big and pale"""
    s = S("street")
    x = s.x
    kb = s.qz > 1.5
    r, j, k, _dz, _du = _slabs(s, s.qy, s.qx, 0.44, 0.70, 0.62, 0.007, 3.0)
    r2, j2, k2, _, _ = _slabs(s, s.qx, s.qy + 0.12, 0.62, 1.05, 0.75, 0.008, 9.0)
    m1 = x.noise(s.at, 0.55, 4, 0.6)
    m2 = x.noise(s.at, 0.09, 3)
    c = s.mix((0.515, 0.465, 0.395), (0.430, 0.392, 0.342), r[1])
    c = s.mul(c, 1.0 + (r[0] - 0.5) * 0.40 * k)
    c = s.mix(c, (0.58, 0.505, 0.405), (r[2] > 0.86) * k * 0.7)
    tr = x.smooth(2.6, 0.0, x.abs(s.qy - 4.4))
    c = s.mul(c, x.mix(0.96, 1.30, tr * x.smooth(0.3, 0.7, m1)))
    c = s.mul(c, (0.36, 0.32, 0.28), j * 0.8 * x.mix(0.4, 1.0, k))
    gut = s.line(s.qy - 7.45, 0.17)
    c = s.mix(c, (0.085, 0.078, 0.070), gut * 0.75)
    p = s.mul(s.mix((0.70, 0.640, 0.545), (0.63, 0.560, 0.460), r2[1]), 1.0 + (r2[0] - 0.5) * 0.34 * k2)
    p = s.mul(p, (0.36, 0.31, 0.27), j2 * 0.85)
    c = s.mix(c, p, kb)
    c = s.mul(c, s.mix((0.74, 0.72, 0.71), (1.14, 1.13, 1.10), x.smooth(0.28, 0.72, m1)))
    c = s.mul(c, s.mix((0.90, 0.94, 1.0), (1.07, 1.0, 0.92), x.smooth(0.35, 0.65, m2)))
    st = x.smooth(0.63, 0.70, x.noise(s.moved((4.0, 1.0, 0.0)), 0.9, 3, 0.6))
    c = s.mul(c, (0.55, 0.53, 0.52), st * 0.7)
    c = s.mix(c, (0.74, 0.66, 0.54), s.high() * 0.75)
    g = x.xyz(x.noise(s.at, 7.0, 2, 0.6, color=True))
    e = s.lod(0.12)

    def d(i: int) -> V:
        return (r[i] - 0.5) * 0.07 * k + (g[i] - 0.5) * 0.10 * e

    return s.done(
        col=c,
        rough=x.mix(0.66, 0.42, tr) - st * 0.18,
        mean=(0.46, 0.415, 0.355),
        nrm=s.bent(((1, 0, 0), d(0)), ((0, 1, 0), d(1))),
        spec=0.40,
    )

def square() -> bpy.types.Material:
    """the high squares: grey slabs in a net of pale bands, like the floor of a great piazza; a runner down the axis"""
    s = S("square")
    x = s.x
    ax = x.abs(s.xs)
    r, j, k, _dz, _du = _slabs(s, s.xs, s.y, 0.52, 0.80, 0.60, 0.007, 5.0)
    m1 = x.noise(s.at, 0.5, 4, 0.6)
    m2 = x.noise(s.at, 0.075, 3)
    fy = x.fract(s.y / 12.6)
    fx = x.fract((s.xs + 3.6) / 9.4)
    ey = x.min(fy, 1.0 - fy) * 12.6
    ex = x.min(fx, 1.0 - fx) * 9.4
    bd = x.max(s.line(ey, 0.30), s.line(ex, 0.30))
    in_ = x.min(x.abs(ey - 1.55) + (ex < 1.55) * 9.0, x.abs(ex - 1.55) + (ey < 1.55) * 9.0)
    di = s.line(in_, 0.11) * (1.0 - bd)
    run = ax < 3.3
    c = s.mix((0.500, 0.450, 0.382), (0.425, 0.385, 0.335), r[1])
    c = s.mix(c, (0.540, 0.440, 0.340), run * 0.75)
    c = s.mul(c, 1.0 + (r[0] - 0.5) * 0.40 * k)
    c = s.mul(c, (0.36, 0.32, 0.28), j * 0.8 * x.mix(0.4, 1.0, k))
    p = s.mul(
        c=s.mix((0.640, 0.580, 0.490), (0.560, 0.500, 0.415), x.smooth(0.3, 0.7, m1)), k=1.0 + (r[0] - 0.5) * 0.22 * k
    )
    c = s.mix(c, p, bd)
    c = s.mix(c, p, di * 0.75)
    c = s.mul(c, s.mix((0.84, 0.82, 0.80), (1.24, 1.22, 1.18), x.smooth(0.28, 0.72, m1)))
    c = s.mul(c, s.mix((0.90, 0.94, 1.0), (1.07, 1.0, 0.92), x.smooth(0.35, 0.65, m2)))
    st = x.smooth(0.62, 0.70, x.noise(s.moved((4.0, 1.0, 0.0)), 0.8, 3, 0.6))
    c = s.mul(c, (0.56, 0.54, 0.53), st * 0.65)
    c = s.mix(c, (0.74, 0.66, 0.54), s.high() * 0.75)
    g = x.xyz(x.noise(s.at, 7.0, 2, 0.6, color=True))
    e = s.lod(0.12)

    def d(i: int) -> V:
        return (r[i] - 0.5) * 0.07 * k + (g[i] - 0.5) * 0.10 * e

    return s.done(c, 0.60 - st * 0.14, (0.46, 0.415, 0.355), s.bent(((1, 0, 0), d(0)), ((0, 1, 0), d(1))), 0.36)

# ================================================================= metal, wood, cloth, leaves, people
def gold(name: str = "gold") -> bpy.types.Material:
    s = S(name)
    x = s.x
    n = x.noise(s.at, 1.6, 4, 0.62)
    f = x.noise(s.at, 14.0, 3, 0.6)
    g = name == "gold"
    c = s.mix(
        a=(0.93, 0.60, 0.235) if g else (0.80, 0.45, 0.17),
        b=(0.60, 0.335, 0.115) if g else (0.40, 0.235, 0.115),
        f=x.smooth(0.42, 0.72, n),
    )
    c = s.mix(c, (0.27, 0.16, 0.075), x.smooth(-0.2, -0.8, s.nz) * 0.5)
    k = s.lod(0.07)
    gs = x.xyz(x.noise(s.at, 5.0, 2, color=True))
    return s.done(
        col=c,
        rough=0.24 + x.smooth(0.35, 0.75, n) * 0.26 + (f - 0.5) * 0.18 * k,
        mean=(0.62, 0.40, 0.17),
        nrm=s.bent((s.tangent, (gs[0] - 0.5) * 0.16 * k), ((0, 0, 1), (gs[1] - 0.5) * 0.16 * k)),
        spec=0.5,
        metal=0.92,
        emit=(1, 0.55, 0.18),
        estr=0.045,
    )

def iron() -> bpy.types.Material:
    s = S("iron")
    x = s.x
    n = x.noise(s.at, 3.0, 3)
    return s.done(
        col=s.mix((0.030, 0.032, 0.036), (0.085, 0.060, 0.045), x.smooth(0.5, 0.75, n)),
        rough=0.52,
        mean=(0.045, 0.042, 0.042),
        nrm=None,
        spec=0.45,
        metal=0.35,
    )

def wood() -> bpy.types.Material:
    s = S("wood")
    x = s.x
    n = x.noise(x.scale(s.at, 1.0), 7.0, 3, 0.6)
    c = s.mul(
        c=s.ramp(
            f=s.rnd,
            stops=[
                (0, (0.150, 0.088, 0.050)),
                (0.3, (0.205, 0.135, 0.085)),
                (0.55, (0.115, 0.070, 0.045)),
                (0.8, (0.225, 0.170, 0.120)),
            ],
        ),
        k=0.62 + n * 0.80,
    )
    return s.done(c, 0.74, (0.15, 0.10, 0.065), None, 0.22)

def cloth(name: str, col: tuple[float, float, float], sheer: float = 0.38, em: float = 0.10) -> bpy.types.Material:
    s = S(name)
    x = s.x
    n = x.noise(s.at, 0.9, 3)
    v = x.noise(x.vec(s.xs * 7.0, s.y * 7.0, s.z * 0.35), 1.0, 2)
    c = s.mul(s.mul((*col, 1), 0.80 + x.smooth(0.25, 0.75, v) * 0.32), 0.92 + n * 0.16)
    return s.done(c, 0.86, (col[0] * 0.9, col[1] * 0.9, col[2] * 0.9), None, 0.12, emit=c, estr=em, sheer=sheer)

def awning() -> bpy.types.Material:
    s = S("awning")
    x = s.x
    b = s.ramp(
        f=x.fract(s.rnd * 3.17),
        stops=[
            (0, (0.345, 0.120, 0.075)),
            (0.26, (0.470, 0.300, 0.115)),
            (0.46, (0.175, 0.225, 0.165)),
            (0.62, (0.120, 0.180, 0.260)),
            (0.78, (0.300, 0.235, 0.170)),
            (0.90, (0.26, 0.09, 0.085)),
        ],
    )
    f = x.fract(s.qx / 0.52 + 0.25)
    k = s.lod(0.26)
    a = x.mix(0.5, x.smooth(0.47, 0.53, f) * (f < 0.985), k)
    n = x.noise(s.at, 1.6, 4, 0.6)
    c = s.mix((0.60, 0.53, 0.42), b, a)
    c = s.mul(c, s.mix((0.68, 0.66, 0.63), (1.10, 1.08, 1.05), x.smooth(0.28, 0.70, n)))
    return s.done(c, 0.88, (0.42, 0.32, 0.22), None, 0.10, sheer=0.32)

def linen() -> bpy.types.Material:
    s = S("linen")
    x = s.x
    c = s.ramp(
        f=x.fract(s.rnd * 5.31),
        stops=[
            (0, (0.64, 0.615, 0.565)),
            (0.36, (0.58, 0.52, 0.42)),
            (0.54, (0.34, 0.42, 0.50)),
            (0.68, (0.62, 0.60, 0.56)),
            (0.80, (0.47, 0.27, 0.225)),
            (0.88, (0.26, 0.30, 0.235)),
            (0.94, (0.55, 0.44, 0.24)),
        ],
    )
    st = x.smooth(0.45, 0.55, x.fract(s.qx / 0.14)) * (x.fract(s.rnd * 17.0) > 0.72) * s.lod(0.07)
    c = s.mix(c, (0.24, 0.27, 0.33), st * 0.7)
    v = x.noise(x.vec(s.qx * 5.0, s.qy * 0.8, s.rnd * 30.0), 1.0, 2)
    return s.done(s.mul(c, 0.72 + v * 0.52), 0.9, (0.52, 0.48, 0.42), None, 0.08, sheer=0.35)

def folk() -> bpy.types.Material:
    s = S("folk")
    x = s.x
    c = s.ramp(
        f=x.fract(s.rnd * 7.77),
        stops=[
            (0, (0.52, 0.455, 0.36)),
            (0.16, (0.135, 0.080, 0.052)),
            (0.30, (0.045, 0.060, 0.110)),
            (0.42, (0.155, 0.175, 0.115)),
            (0.54, (0.36, 0.225, 0.090)),
            (0.64, (0.205, 0.052, 0.048)),
            (0.73, (0.055, 0.052, 0.056)),
            (0.82, (0.36, 0.215, 0.175)),
            (0.90, (0.58, 0.545, 0.48)),
        ],
    )
    v = x.noise(x.vec(s.xs * 9.0, s.y * 9.0, s.z * 1.2), 1.0, 2)
    return s.done(s.mul(c, 0.62 + v * 0.74), 0.86, (0.22, 0.17, 0.13), None, 0.12)

def sail() -> bpy.types.Material:
    s = S("sail")
    x = s.x
    c = s.ramp(
        f=x.fract(s.rnd * 3.3 + s.seed * 2.0),
        stops=[
            (0, (0.68, 0.615, 0.505)),
            (0.36, (0.735, 0.700, 0.630)),
            (0.66, (0.545, 0.330, 0.150)),
            (0.82, (0.430, 0.180, 0.105)),
            (0.90, (0.60, 0.50, 0.35)),
        ],
    )
    f = x.fract(s.qy / 0.72)
    seam = s.line(x.min(f, 1.0 - f) * 0.72, 0.022)
    h = s.white(x.floor(s.qy / 0.72), x.floor(s.rnd * 89), 0.0)
    n = x.noise(s.at, 0.7, 4, 0.6)
    c = s.mul(c, 0.86 + h[0] * 0.24)
    c = s.mul(c, s.mix((0.74, 0.72, 0.70), (1.08, 1.07, 1.05), x.smooth(0.3, 0.7, n)))
    c = s.mul(c, (0.55, 0.50, 0.45), seam * 0.7)
    return s.done(c, 0.88, (0.60, 0.52, 0.40), None, 0.10, sheer=0.40)

def green() -> bpy.types.Material:
    s = S("green")
    x = s.x
    n = x.noise(s.at, 1.3, 3, 0.65)
    big = x.noise(s.at, 0.06, 2)
    h = x.fract(s.tint * 9.1 + s.seed)
    c = s.mix((0.022, 0.042, 0.016), (0.092, 0.118, 0.036), x.smooth(0.25, 0.75, n * 0.5 + s.rnd * 0.5))
    c = s.mix(c, s.mix((0.105, 0.105, 0.040), (0.032, 0.060, 0.034), h), 0.42)
    c = s.mul(c, 0.70 + big * 0.6)
    g = x.xyz(x.noise(s.at, 4.2, 2, color=True))
    return s.done(
        col=c,
        rough=0.66,
        mean=(0.050, 0.066, 0.024),
        nrm=s.bent(((1, 0, 0), (g[0] - 0.5) * 1.1), ((0, 1, 0), (g[1] - 0.5) * 1.1), ((0, 0, 1), (g[2] - 0.5) * 1.1)),
        spec=0.25,
        sheer=0.30,
    )

def light() -> bpy.types.Material:
    """the upright stroke of light on every tower: not a white board but a lit crystal, paler on top, amber at its
    foot, its flanks quieter than its face"""
    s = S("light")
    x = s.x
    g = s.nt.nodes.new("ShaderNodeNewGeometry").outputs
    f = x.abs(x.dot(x(g["Normal"], True), x(g["Incoming"], True)))
    d = x.max(s.qw - s.qy, 0.0)
    e = x.min(s.qx, s.qz - s.qx)
    rim = x.smooth(0.16, 0.02, e) * s.panel * s.lod(0.16)
    c = s.mix((1.0, 0.87, 0.66), (1.0, 0.56, 0.22), x.smooth(3.0, 16.0, d))
    c = s.mix(c, (1.0, 0.50, 0.16), rim * 0.7)
    em = s.nt.nodes.new("ShaderNodeEmission")
    x.put(em.inputs[0], c)
    x.put(
        inp=em.inputs[1],
        val=x.mix(0.62, 1.75, x.smooth(0.25, 0.95, f)) * x.mix(1.0, 0.55, x.smooth(5.0, 17.0, d)) * (1.0 - rim * 0.45),
    )
    finish(s.nt, s.o, em.outputs[0])
    material_cycles(s.m).emission_sampling = "NONE"
    return s.m

def blossom() -> bpy.types.Material:
    s = S("blossom")
    x = s.x
    c = s.ramp(
        f=x.fract(s.rnd * 4.4 + s.tint * 2.0),
        stops=[
            (0, (0.62, 0.57, 0.52)),
            (0.34, (0.60, 0.33, 0.36)),
            (0.56, (0.33, 0.20, 0.40)),
            (0.72, (0.62, 0.50, 0.20)),
            (0.88, (0.46, 0.10, 0.14)),
        ],
    )
    return s.done(c, 0.7, (0.45, 0.30, 0.28), None, 0.15, sheer=0.35)

# ================================================================= the list
def plain(name: str) -> bpy.types.Material:
    """what is simple stays simple: foam, paper, skin, her stroke of light, the polished inlay of her terrace"""
    m, nt, o = new_mat("emp_" + name)
    a = G(nt)
    from_ = nt.nodes
    b = from_.new("ShaderNodeBsdfPrincipled")
    sh = b.outputs[0]
    i = b.inputs
    p = a.geo()["Position"]
    ln = nt.links.new

    def sheer(c: tuple[float, float, float, int], f: float) -> bpy.types.NodeSocket:
        tr = from_.new("ShaderNodeBsdfTranslucent")
        put(tr.inputs[0], c)
        ms = from_.new("ShaderNodeMixShader")
        put(ms.inputs[0], f)
        _ = ln(b.outputs[0], ms.inputs[1])
        _ = ln(tr.outputs[0], ms.inputs[2])
        return ms.outputs[0]

    if name == "cursor":
        sh = empire_door.surface(nt)  # her stroke of light in the daylight: a body of light, not a cloth (S24-S26, S30)
    elif name == "skin":
        put(i["Base Color"], (0.40, 0.215, 0.135, 1))
        put(i["Roughness"], 0.7)
    elif name in ("paper", "paper_o"):
        c = (0.93, 0.86, 0.74, 1) if name == "paper" else (0.90, 0.27, 0.07, 1)
        put(i["Base Color"], c)
        put(i["Roughness"], 0.9)
        put(i["Specular IOR Level"], 0.1)
        put(i["Emission Color"], c)
        put(i["Emission Strength"], 0.34)
        sh = sheer(c, 0.35)
    elif name == "foam":
        put(i["Base Color"], (0.86, 0.90, 0.90, 1))
        put(i["Roughness"], 0.9)
    elif name == "apricot":
        n = a.noise(p, 1.7, 4, 0.6)
        _ = ln(a.mix(a.ss(n, 0.35, 0.70), (0.90, 0.46, 0.17), (0.98, 0.60, 0.27)), i["Base Color"])
        put(i["Roughness"], 0.42)
        put(i["Specular IOR Level"], 0.35)
    elif name == "slate":
        n = a.noise(p, 0.55, 5, 0.62)
        _ = ln(a.mix(a.ss(n, 0.35, 0.70), (0.026, 0.030, 0.050), (0.052, 0.058, 0.088)), i["Base Color"])
        put(i["Roughness"], 0.17)
        put(i["Specular IOR Level"], 0.55)
    finish(nt, o, sh)
    material_cycles(m).emission_sampling = "NONE"
    return m

# materials with a painter of their own; the others are plain
MAKE: Final[dict[str, Callable[[], bpy.types.Material]]] = {
    "wall": wall,
    "trim": trim,
    "roof": roof,
    "dome": lambda: roof("dome"),
    "gold": gold,
    "glass": glass,
    "dark": dark,
    "green": green,
    "cloth_o": lambda: cloth("cloth_o", (0.84, 0.200, 0.045)),
    "cloth_i": lambda: cloth("cloth_i", (0.80, 0.72, 0.60)),
    "cloth_b": lambda: cloth("cloth_b", (0.030, 0.024, 0.026)),
    "pave": pave,
    "bronze": lambda: gold("bronze"),
    "wood": wood,
    "plaster": plaster,
    "shutter": shutter,
    "awning": awning,
    "linen": linen,
    "folk": folk,
    "sail": sail,
    "iron": iron,
    "quay": quay,
    "blossom": blossom,
    "light": light,
    "marble": marble,
    "street": street,
    "square": square,
}

def mats() -> list[bpy.types.Material]:
    """all materials of the city in the order of empire_kit.MATS (made once per scene)"""
    return [bl.find(bpy.data.materials, "emp_" + n) or (MAKE[n]() if n in MAKE else plain(n)) for n in empire_kit.MATS]

def mesh_from(t: empire_kit.Tpl, name: str, ms: Sequence[bpy.types.Material] | None = None) -> bpy.types.Mesh:
    """Tpl -> bpy mesh (fast path)"""
    me = bpy.data.meshes.new(name)
    nv, nl, nf = len(t.verts), len(t.loops), len(t.counts)
    me.vertices.add(nv)
    bl.fill(me.vertices, "co", t.verts.astype(np.float32).ravel())
    me.loops.add(nl)
    bl.fill(me.loops, "vertex_index", t.loops.astype(np.int32))
    me.polygons.add(nf)
    st = np.r_[0, np.cumsum(t.counts)[:-1]].astype(np.int32) if nf else np.zeros(0, np.int32)
    bl.fill(me.polygons, "loop_start", st)
    used = np.unique(t.mats)
    lut = np.zeros(len(empire_kit.MATS), np.int32)
    lut[used] = np.arange(len(used))
    chosen = ms or mats()
    for i in used:
        me.materials.append(chosen[int(i)])
    bl.fill(me.polygons, "material_index", lut[t.mats])
    bl.fill(me.polygons, "use_smooth", t.smooth)
    for n, a in (("tint", t.tint), ("rnd", t.rnd)):
        bl.layer(me, n, "FLOAT", "POINT").data.foreach_set("value", a.astype(np.float32))
    if t.panel is not None:
        bl.layer(me, "q", "FLOAT_COLOR", "POINT").data.foreach_set("color", t.panel.astype(np.float32).ravel())
    me.update(calc_edges=True)
    return me
