from __future__ import annotations

from typing import Final, final

from blender.lib.opus_lib import connect
from blender.shots import empire_sky
from common import bl
from common.bl import driver, scene, setup
from common.kinds import F64, Point
from common.paths import ROOT

import bpy
import numpy as np

# the centre of the city; settle() moves it
CC: Final[F64] = np.array([0.0, 2200.0, 0.0])
SUN: Final[F64] = np.array(empire_sky.sun())
CACHE: Final[str] = ROOT + "/blender/shots/_cache"

def settle(x: float, y: float, z: float) -> None:
    """Choose another centre before the city is built: the pull back into space needs her terrace at the origin."""
    CC[:] = (x, y, z)

# ================================================================= the dials
def ctl() -> bpy.types.Object:
    """one empty holds the dials: haze (multiplier), amb (sky light multiplier), lights, cursor, wt - keyframe them
    through ctl()['haze'] etc."""
    if made := bl.find(bpy.data.objects, "EMPIRE_CTL"):
        return made
    o = bpy.data.objects.new("EMPIRE_CTL", None)
    scene().collection.objects.link(o)
    # pix: width of a pixel one metre away, the materials drop what is smaller
    pix = 36 / 24 / max(1, scene().render.resolution_x)
    for k, v in (("haze", 1.0), ("amb", 1.0), ("lights", 1.0), ("cursor", 2.6), ("pix", pix)):
        o[k] = float(v)
    o["wt"] = 0.0
    d = driver(o, '["wt"]')
    d.expression = "frame/24"  # world time in seconds for everything that flows; key it to stop the world
    return o

def follow(sock: bpy.types.NodeSocket, dial: str, expression: str = "v") -> None:
    """Let the value of a socket follow a dial of ctl(); `expression` may bend it, v is the dial."""
    d = driver(sock, "default_value")
    v = d.variables.new()
    v.name = "v"
    v.type = "SINGLE_PROP"
    v.targets[0].id = ctl()
    v.targets[0].data_path = f'["{dial}"]'
    d.expression = expression

# ================================================================= shading
type Term = float | bpy.types.NodeSocket
type Tint = bpy.types.NodeSocket | tuple[float, ...]

@final
class G:
    """tiny expression helper for node trees"""

    def __init__(self, nt: bpy.types.NodeTree) -> None:
        self.nt: bpy.types.NodeTree = nt

    def _feed(self, sock: bpy.types.NodeSocket, x: Term | tuple[float, ...]) -> None:
        if isinstance(x, bpy.types.NodeSocket):
            _ = self.nt.links.new(x, sock)
        else:
            bl.put(sock, x)

    def m(self, op: str, *a: Term, clamp: bool = False) -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeMath"), operation=op, use_clamp=clamp)
        for i, x in enumerate(a):
            self._feed(n.inputs[i], x)
        return n.outputs[0]

    def v(self, op: str, *a: Term | tuple[float, ...], out: int = 0) -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeVectorMath"), operation=op)
        for i, x in enumerate(a):
            self._feed(n.inputs[3 if op == "SCALE" and i == 1 else i], x)
        return n.outputs[out]

    def ss(
        self, x: Term, a: Term, b: Term, lo: Term = 0.0, hi: Term = 1.0, kind: str = "SMOOTHSTEP"
    ) -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeMapRange"), interpolation_type=kind)
        for i, q in enumerate((x, a, b, lo, hi)):
            self._feed(n.inputs[i], q)
        return n.outputs[0]

    def mix(self, f: Term, a: Tint, b: Tint, mode: str = "MIX") -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeMix"), data_type="RGBA")
        _ = setup(n, blend_type=mode, clamp_result=False)
        self._feed(n.inputs[0], f)
        for i, x in ((6, a), (7, b)):
            self._feed(n.inputs[i], (*x, 1) if isinstance(x, tuple) and len(x) == 3 else x)
        return n.outputs[2]

    def noise(
        self,
        vec: bpy.types.NodeSocket | None,
        scale: float,
        detail: float = 3,
        rough: float = 0.5,
        dim: str = "3D",
        w: Term | None = None,
    ) -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeTexNoise"), noise_dimensions=dim)
        bl.put(n.inputs["Scale"], scale)
        bl.put(n.inputs["Detail"], detail)
        bl.put(n.inputs["Roughness"], rough)
        if vec is not None:
            _ = self.nt.links.new(vec, n.inputs["Vector"])
        if w is not None:
            self._feed(n.inputs["W"], w)
        return n.outputs[0]

    def white(self, vec: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        n = setup(self.nt.nodes.new("ShaderNodeTexWhiteNoise"), noise_dimensions="3D")
        _ = self.nt.links.new(vec, n.inputs["Vector"])
        return n.outputs["Value"]

    def xyz(self, vec: bpy.types.NodeSocket) -> bpy.types.NodeOutputs:
        n = self.nt.nodes.new("ShaderNodeSeparateXYZ")
        _ = self.nt.links.new(vec, n.inputs[0])
        return n.outputs

    def comb(self, x: Term, y: Term, z: Term) -> bpy.types.NodeSocket:
        n = self.nt.nodes.new("ShaderNodeCombineXYZ")
        for i, q in enumerate((x, y, z)):
            self._feed(n.inputs[i], q)
        return n.outputs[0]

    def attr(self, name: str) -> bpy.types.NodeSocket:
        return setup(self.nt.nodes.new("ShaderNodeAttribute"), attribute_name=name).outputs["Fac"]

    def geo(self) -> bpy.types.NodeOutputs:
        return self.nt.nodes.new("ShaderNodeNewGeometry").outputs

# the haze near the horizon, near the sun, and close by
HZ_H: Final[Point] = (0.72, 0.80, 0.80)
HZ_W: Final[Point] = (1.10, 0.86, 0.58)
HZ_B: Final[Point] = (0.230, 0.455, 0.780)

def air() -> bpy.types.ShaderNodeTree:
    """node group: aerial perspective. Two layers: thin blue air everywhere, and a bank of sea mist about forty metres
    deep, summed up along the way of the ray (feet of far towers dissolve, their heads stay clear).
    Dark things turn blue first, far things take the colour of the horizon, warmer towards the sun."""
    if made := bl.find(bpy.data.node_groups, "EmpireAir"):
        return bl.exact(made, bpy.types.ShaderNodeTree)
    g = bl.shader_group("EmpireAir")
    _ = bl.plug(g, "Shader", "NodeSocketShader")
    _ = bl.plug(g, "Shader", "NodeSocketShader", "OUTPUT")
    a = G(g)
    gi = g.nodes.new("NodeGroupInput")
    go = g.nodes.new("NodeGroupOutput")
    ge = a.geo()
    cd = g.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    z = a.xyz(ge["Position"])[2]
    hz = g.nodes.new("ShaderNodeValue")
    follow(hz.outputs[0], "haze")
    h_ = 38.0
    e0 = a.m("EXPONENT", a.m("MULTIPLY", a.m("MAXIMUM", z, 0.0), -1 / h_))
    dz = a.m("MULTIPLY", a.xyz(a.v("SCALE", ge["Incoming"], 1.0))[2], cd)
    e1 = a.m("EXPONENT", a.m("MULTIPLY", a.m("MAXIMUM", a.m("ADD", z, dz), 0.0), -1 / h_))
    ad = a.m("ABSOLUTE", dz)
    mist = a.ss(ad, 0.5, 3.0)
    av = a.m(
        "ADD",
        a.m(
            "MULTIPLY",
            mist,
            a.m("DIVIDE", a.m("MULTIPLY", a.m("ABSOLUTE", a.m("SUBTRACT", e0, e1)), h_), a.m("MAXIMUM", ad, 0.5)),
        ),
        a.m("MULTIPLY", a.m("SUBTRACT", 1.0, mist), e0),
    )
    pt = a.ss(a.noise(ge["Position"], 0.0052, 2, 0.5), 0.30, 0.70, 0.50, 1.50)
    # mean density of the mist along the ray, in drifts of two hundred metres (not on the far sea)
    pt = a.m("ADD", 1.0, a.m("MULTIPLY", a.m("SUBTRACT", pt, 1.0), a.ss(cd, 1900, 3300, 1.0, 0.0)))
    # hardly any air within 200 m, so that the darks close by stay clean; full strength from a kilometre on
    far = a.m("MULTIPLY", cd, a.m("DIVIDE", a.m("MULTIPLY", cd, 1.2), a.m("ADD", cd, 550.0)))
    f = a.m(
        "SUBTRACT",
        1.0,
        a.m(
            "EXPONENT",
            a.m(
                "MULTIPLY",
                a.m("MULTIPLY", a.m("MULTIPLY", far, -1.0), hz.outputs[0]),
                a.m("ADD", 0.78 / 8200, a.m("MULTIPLY", a.m("MULTIPLY", av, pt), 1 / 1500)),
            ),
        ),
    )
    v = a.v("SCALE", ge["Incoming"], -1.0)
    vv = a.xyz(v)
    vh = a.v("NORMALIZE", a.comb(vv[0], vv[1], 0.0))
    s2 = SUN[:2] / np.linalg.norm(SUN[:2])
    az = a.v("DOT_PRODUCT", vh, (s2[0], s2[1], 0), out=1)
    w = a.ss(az, -0.4, 1.0, 0.16, 0.71)
    h = a.mix(w, HZ_H, HZ_W)
    glow = a.m("POWER", a.m("MAXIMUM", a.v("DOT_PRODUCT", v, tuple(SUN), out=1), 0.0), 6.0)
    h = a.mix(a.m("MULTIPLY", glow, 0.35), h, (1.5, 1.1, 0.70))
    col = a.mix(a.ss(f, 0.28, 0.94), a.mix(a.m("MULTIPLY", w, 0.6), HZ_B, HZ_W), h)
    lp = g.nodes.new("ShaderNodeLightPath").outputs
    vis = a.m("MAXIMUM", lp["Is Camera Ray"], lp["Is Glossy Ray"])
    em = g.nodes.new("ShaderNodeEmission")
    connect(g, col, em.inputs[0])
    ms = g.nodes.new("ShaderNodeMixShader")
    connect(g, a.m("MULTIPLY", a.m("MINIMUM", f, 0.985), vis), ms.inputs[0])
    connect(g, gi.outputs[0], ms.inputs[1])
    connect(g, em.outputs[0], ms.inputs[2])
    connect(g, ms.outputs[0], go.inputs[0])
    return g

def finish(nt: bpy.types.ShaderNodeTree, o: bpy.types.Node, sh: bpy.types.NodeSocket) -> None:
    n = nt.nodes.new("ShaderNodeGroup")
    _ = setup(n, node_tree=air())
    connect(nt, sh, n.inputs[0])
    connect(nt, n.outputs[0], o.inputs["Surface"])

def put(
    name: str,
    me: bpy.types.Mesh,
    loc: tuple[float, float, float] = (0, 0, 0),
    rz: float = 0.0,
    sc: float | tuple[float, float, float] = 1.0,
    parent: bpy.types.Object | None = None,
    coll: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    o = bpy.data.objects.new(name, me)
    _ = (coll or scene().collection).objects.link(o)
    o.location = loc
    o.rotation_euler = (0, 0, rz)
    o.scale = (sc, sc, sc) if isinstance(sc, (int, float)) else sc
    if parent:
        o.parent = parent
    return o
