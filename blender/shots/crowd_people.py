from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
import hashlib
import math
import os
import subprocess
from typing import Final, Literal, Protocol, final

from blender.lib.opus_lib import new_mat
from blender.shots import empire_life
from blender.shots.crowd_body import Stuff
from blender.shots.ndsl import G, X
from common import bl
from common.bl import driver, exact, fill, material_cycles, put, scene, scene_cycles, setup
from common.kinds import F32, F64, U8, Bools, Floats, Ints, Point, xyz
from common.paths import ROOT

import bpy
from mathutils import Matrix, kdtree
import numpy as np

type Tone = Point
type Stops = Sequence[tuple[float, Tone]]

HERE: Final[str] = ROOT + "/blender/shots"
PY: Final[str] = ROOT + "/.venv/Scripts/python.exe"
# which of the materials of mats() a triangle gets
SLOT: Final[dict[Stuff, int]] = {
    Stuff.CLOTH: 0,
    Stuff.LINING: 1,
    Stuff.SKIN: 2,
    Stuff.HAIR: 3,
    Stuff.EYE: 4,
    Stuff.BOOT: 5,
    Stuff.WOOD: 6,
    Stuff.STAFF: 6,
    Stuff.METAL: 7,
    Stuff.CAPS: 7,
    Stuff.ROPE: 8,
    Stuff.SACK: 9,
    Stuff.STRAW: 10,
    Stuff.PAPER: 11,
}
NAMES: Final[list[str]] = ["wayfarer", "mantle", "scarf", "old", "pack", "mother", "broad", "child", "hat", "shawl"]
WARM: Final[Tone] = (1.0, 0.645, 0.335)  # light of a lamp, linear
# the same light after it has gone through mist and off wet sand and other people's clothes
SOFT: Final[Tone] = (1.0, 0.735, 0.485)
# watts per steradian towards the side, so to speak: radiance of the light source x its width x its height
POWER: Final[float] = 2.9

def folder() -> str:
    if os.environ.get("CROWD_DIR"):
        return os.environ["CROWD_DIR"]
    h = hashlib.md5()
    for n in ("crowd_sim", "crowd_body", "crowd_cloth", "crowd_wardrobe", "crowd_parts"):
        h.update(open(f"{HERE}/{n}.py", "rb").read())
    return f"{HERE}/_cache/crowd_{h.hexdigest()[:10]}"

# ================================================================= dials
# rise 1: the ground climbs like S27d_lances.hill, the mist climbs with it
DIALS: Final[dict[str, float]] = {
    "fog": 0.0,
    "sky": 0.2,
    "lamp": 1.0,
    "fpx": 2000.0,
    "glow": 1.0,
    "wet": 1.0,
    "drift": 0.0,
    "rise": 0.0,
    "ring": 0.0,
}
TINTS: Final[dict[str, Tone]] = {
    "fogc": (0.20, 0.165, 0.14),
    "skyc": (0.50, 0.60, 0.80),
    "fogt": (0.10, 0.11, 0.14),
}

def ctl() -> bpy.types.Object:
    o = bl.find(bpy.data.objects, "CROWD_CTL")
    if o is None:
        o = bpy.data.objects.new("CROWD_CTL", None)
        scene().collection.objects.link(o)
        for k, v in DIALS.items():
            o[k] = float(v)
        for k, v in TINTS.items():
            o[k] = [float(q) for q in v]
    return o

def dial(g: G, name: str, idx: int = -1) -> X:
    """value node that follows a dial of ctl()"""
    n = g.nt.nodes.new("ShaderNodeValue")
    d = driver(n.outputs[0], "default_value")
    v = d.variables.new()
    v.name = "v"
    v.type = "SINGLE_PROP"
    v.targets[0].id = ctl()
    v.targets[0].data_path = f'["{name}"]' + (f"[{idx}]" if idx >= 0 else "")
    d.expression = "v"
    return X(g, n.outputs[0])

def colour(g: G, name: str) -> X:
    return g.xyz(dial(g, name, 0), dial(g, name, 1), dial(g, name, 2))

def noise(g: G, p: X, scale: float, detail: float = 2.0, rough: float = 0.5, dim: str = "3D") -> X:
    return g.call(
        t="ShaderNodeTexNoise",
        ins={"Vector": p, "Scale": scale, "Detail": detail, "Roughness": rough},
        out=0,
        noise_dimensions=dim,
    )

def white(g: G, p: X) -> X:
    return g.call("ShaderNodeTexWhiteNoise", {"Vector": p}, out="Value", noise_dimensions="3D")

def step(g: G, x: X, a: float | X, b: float | X) -> X:
    return g.call("ShaderNodeMapRange", {0: x, 1: a, 2: b, 3: 0.0, 4: 1.0}, out=0, interpolation_type="SMOOTHSTEP")

def lerp(g: G, a: X | Tone, b: X | Tone, f: float | X) -> X:
    n = g.node("ShaderNodeMix", data_type="RGBA")
    _ = setup(n, clamp_factor=True)
    _ = setup(n, clamp_result=False)
    g.put(n.inputs[0], f)
    g.put(n.inputs[6], a)
    g.put(n.inputs[7], b)
    return X(g, n.outputs[2])

def mul(g: G, a: X | Tone, b: X | Tone) -> X:
    n = g.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    _ = setup(n, clamp_result=False)
    g.put(n.inputs[0], 1.0)
    g.put(n.inputs[6], a)
    g.put(n.inputs[7], b)
    return X(g, n.outputs[2])

def grey(g: G, x: float | X) -> X:
    return g.xyz(x, x, x)

def ramp(g: G, x: X, cols: Stops, kind: Literal["CONSTANT", "LINEAR"] = "CONSTANT") -> X:
    n = g.node("ShaderNodeValToRGB")
    if (r := exact(n, bpy.types.ShaderNodeValToRGB).color_ramp) is None:
        raise ValueError("a ramp without colours")
    r.interpolation = kind
    while len(r.elements) < len(cols):
        _ = r.elements.new(0.5)
    for e, (p, c) in zip(r.elements, cols):
        e.position = p
        e.color = (*c, 1)
    g.put(n.inputs[0], x)
    return X(g, n.outputs[0])

# ================================================================= air
def air() -> bpy.types.ShaderNodeTree:
    """node group: haze between the lens and everything. Its density changes with place (banks of mist 20-60 m wide)
    and falls off above the heads; its colour is amber low down, where ten thousand lamps light it, and the blue grey
    of the dusk above"""
    if made := bl.find(bpy.data.node_groups, "CrowdAir"):
        return exact(made, bpy.types.ShaderNodeTree)
    t = bl.shader_group("CrowdAir")
    _ = bl.plug(t, "Shader", "NodeSocketShader")
    exact(bl.plug(t, "Through", "NodeSocketFloat"), bpy.types.NodeTreeInterfaceSocketFloat).default_value = 1.0
    _ = bl.plug(t, "Shader", "NodeSocketShader", "OUTPUT")
    g = G(t)
    gi = t.nodes.new("NodeGroupInput")
    go = t.nodes.new("NodeGroupOutput")
    geo = t.nodes.new("ShaderNodeNewGeometry").outputs
    lp = t.nodes.new("ShaderNodeLightPath").outputs
    p = X(g, geo["Position"])
    cd = X(g, t.nodes.new("ShaderNodeCameraData").outputs["View Distance"])
    seen = g.max(X(g, lp["Is Camera Ray"]), X(g, lp["Is Glossy Ray"]))
    d = g.max(g.max(cd, X(g, lp["Ray Length"]) * X(g, lp["Is Glossy Ray"])) - 5.0, 0.0)
    z = p.z - dial(g, "rise") * (1.0 - g.exp(g.pow(g.max(p.y - 3.0, 0.0) * (1 / 62.0), 1.35) * -1.0)) * 15.0
    bank = noise(g, g.xyz(p.x * 0.35 + dial(g, "drift") * 0.6, p.y, 0.0), 0.034, 2.0, 0.55)
    low = g.exp(g.max(z, 0.0) * -0.36)
    dens = dial(g, "fog") * (low * 1.15 + 0.35) * (step(g, bank, 0.30, 0.68) * 1.35 + 0.35)
    f = 1.0 - g.exp(d * -1.0 * dens)
    f = g.min(f, 0.97) * seen * X(g, gi.outputs["Through"])
    warm = g.exp(g.max(z, 0.0) * -0.26) * step(g, d, 0.0, 34.0)
    col = lerp(g, colour(g, "fogt"), colour(g, "fogc"), warm)
    em = g.call("ShaderNodeEmission", {0: col, 1: 1.0})
    ms = g.node("ShaderNodeMixShader")
    g.put(ms.inputs[0], f)
    _ = t.links.new(gi.outputs["Shader"], ms.inputs[1])
    _ = t.links.new(em.s, ms.inputs[2])
    _ = t.links.new(ms.outputs[0], go.inputs[0])
    return t

def through_air(
    nt: bpy.types.ShaderNodeTree,
    out: bpy.types.Node,
    sh: bpy.types.NodeSocket,
    through: float = 1.0,
) -> None:
    n = setup(nt.nodes.new("ShaderNodeGroup"), node_tree=air())
    _ = nt.links.new(sh, n.inputs["Shader"])
    put(n.inputs["Through"], through)
    _ = nt.links.new(n.outputs[0], out.inputs["Surface"])

# ================================================================= wool
# old dyes, linear reflectance: taupe, indigo, walnut, moss green, ochre, madder red, charcoal, undyed
MAIN: Final[list[tuple[float, Tone]]] = [
    (0, (0.104, 0.084, 0.068)),
    (0.17, (0.030, 0.043, 0.074)),
    (0.34, (0.052, 0.034, 0.023)),
    (0.47, (0.040, 0.053, 0.038)),
    (0.57, (0.160, 0.108, 0.060)),
    (0.68, (0.105, 0.030, 0.022)),
    (0.80, (0.022, 0.021, 0.024)),
    (0.90, (0.330, 0.275, 0.205)),
]
ROBE: Final[list[tuple[float, Tone]]] = [
    (0, (0.180, 0.140, 0.098)),
    (0.24, (0.080, 0.060, 0.045)),
    (0.42, (0.270, 0.225, 0.165)),
    (0.58, (0.055, 0.050, 0.052)),
    (0.72, (0.120, 0.075, 0.045)),
    (0.86, (0.060, 0.070, 0.066)),
]
ACC: Final[list[tuple[float, Tone]]] = [
    (0, (0.180, 0.062, 0.036)),
    (0.20, (0.300, 0.245, 0.175)),
    (0.40, (0.045, 0.062, 0.095)),
    (0.55, (0.225, 0.135, 0.050)),
    (0.70, (0.075, 0.058, 0.044)),
    (0.85, (0.062, 0.078, 0.052)),
]

def person(g: G, kind: str, name: str) -> X:
    n = g.node("ShaderNodeAttribute", attribute_type=kind)
    _ = setup(n, attribute_name=name)
    return X(g, n.outputs["Fac"])

def point(g: G, name: str, vec: bool = False) -> X:
    n = g.node("ShaderNodeAttribute", attribute_type="GEOMETRY")
    _ = setup(n, attribute_name=name)
    return X(g, n.outputs["Vector" if vec else "Fac"])

def around(g: G, z: X, ao: X, far: bool = False) -> X:
    """what ten thousand lamps a little above the heads add up to: strong on hoods and shoulders, weak near the ground
    and in the folds. irradiance / pi"""
    nz = X(g, g.nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]).z
    return (
        ao
        * dial(g, "glow")
        * dial(g, "lamp")
        * (step(g, z, -0.1, 1.9) * 0.62 + 0.14)
        * (g.max(nz, -0.5) * 0.46 + 0.66)
        * (1.75 if far else 0.46)
    )

def dye(g: G, tone: X, slot: X) -> tuple[X, Callable[[float], X]]:
    """colour of a piece: every person draws from the old dyes, each piece on its own; brightness, fading and hue
    differ"""

    def h(k: float) -> X:
        return g.fract(tone * k + slot * 0.377)

    own = g.fract(tone * 7.13)
    a = ramp(g, own, MAIN)
    b = ramp(g, h(17.7), MAIN)
    c = ramp(g, h(23.9), ROBE)
    d = ramp(g, h(31.3), ACC)
    k = g.fract(slot / 4.0) * 4.0
    col = lerp(g, lerp(g, a, b, k > 0.5), lerp(g, c, d, k > 2.5), k > 1.5)
    v = g.pow(2.0, (h(41.7) - 0.5) * 1.25)
    return col * v, h

def wool(kind: str, level: int, lining: bool = False) -> bpy.types.Material:
    """coarse fulled wool. kind: OBJECT for single people, INSTANCER for the crowd; level 0 near .. 2 far (light baked
    into the vertices)"""
    m, nt, out = new_mat(f"c_{'lining' if lining else 'wool'}_{kind[:3]}{level}")
    g = G(nt)
    tone = person(g, kind, "tone")
    slot = point(g, "dye")
    cuv = point(g, "cuv", True)
    ob = X(g, nt.nodes.new("ShaderNodeTexCoord").outputs["Object"])
    z = ob.z
    ao = point(g, "ao")
    col, _h = dye(g, tone, slot)
    q = g.xyz(cuv.x, cuv.y, cuv.z * 3.1 + tone * 57.0)
    big = noise(g, q, 2.6, 2.0, 0.55)
    edge = point(g, "edge")
    if lining:
        col = lerp(g, mul(g, col, grey(g, 1.25)), (0.20, 0.155, 0.11), g.fract(tone * 53.1) * 0.55 + 0.15)
    # large patches: sun, washing
    col = mul(g, col, lerp(g, (0.70, 0.70, 0.72), (1.38, 1.32, 1.22), step(g, big, 0.30, 0.72)))
    if level == 2:
        lum = point(g, "lamp")
        on = person(g, kind, "on")
        wet = step(g, z, 0.30, 0.10)
        col = mul(g, col, grey(g, 1.0 - wet * 0.38))
        shade = lerp(g, mul(g, col, (0.55, 0.58, 0.70)), col, step(g, z, -0.2, 1.5))
        amb = mul(g, shade, colour(g, "skyc") * (dial(g, "sky") * ao))
        warm = mul(g, shade, WARM) * (on * dial(g, "lamp") * lum * (POWER / math.pi)) + mul(g, shade, SOFT) * around(
            g=g, z=z, ao=ao, far=True
        )
        e = g.call("ShaderNodeEmission", {0: amb * 1.0 + warm, 1: 1.0})
        material_cycles(m).emission_sampling = "NONE"
        through_air(nt, out, e.s)
        return m
    cam = X(g, nt.nodes.new("ShaderNodeCameraData").outputs["View Distance"])
    px = cam / dial(g, "fpx")  # size of a pixel on the cloth, metres
    slub = noise(g, g.xyz(cuv.x * 150.0, cuv.y * 11.0, cuv.z * 7.0 + tone * 31.0), 1.0, 2.0, 0.6)
    slub2 = noise(g, g.xyz(cuv.x * 11.0, cuv.y * 150.0, cuv.z * 5.0 + tone * 13.0), 1.0, 2.0, 0.6)
    nap = noise(g, q, 62.0, 3.0, 0.62)
    felt = noise(g, q, 16.0, 3.0, 0.6)
    s_fade = step(g, 0.0066 / px, 1.2, 2.6)
    col = mul(
        g=g,
        a=col,
        b=grey(
            g=g,
            x=1.0
            + (felt - 0.5) * 0.62
            + ((slub - 0.5) + (slub2 - 0.5)) * s_fade * 1.15
            + (nap - 0.5) * step(g, 0.016 / px, 1.2, 2.6) * 0.55,
        ),
    )
    # yarn is never one colour
    col = lerp(g, col, mul(g, col, (1.22, 1.02, 0.84)), step(g, noise(g, q, 7.0, 2.0), 0.50, 0.75) * 0.55)
    hgt = (felt - 0.5) * 0.0042 + (nap - 0.5) * 0.0016
    if level == 0:
        pitch = 0.0052
        wob = noise(g, q, 24.0, 1.0) * 0.0050
        a = (cuv.x + wob) * (2 * math.pi / pitch)
        b = (cuv.y - wob) * (2 * math.pi / pitch)
        weave = g.sin(a) * g.sin(b)
        wf = step(g, pitch / px, 1.7, 3.6)
        yarn = (
            white(g, g.xyz(g.floor((cuv.x + wob) / (pitch * 0.5)), 0.0, cuv.z)) * 0.5
            + white(g, g.xyz(0.0, g.floor((cuv.y - wob) / (pitch * 0.5)), cuv.z + 0.5)) * 0.5
        )
        col = mul(g, col, grey(g, 1.0 + wf * (weave * 0.17 + (yarn - 0.5) * 0.42)))
        hgt = hgt + wf * (weave * 0.00075 + (slub + slub2) * 0.0011)
        # two mended places per person: another cloth, sewn on with a pale thread
        for k in (3.7, 9.1):
            cx = (g.fract(tone * k * 11.0) - 0.5) * 1.1
            cy = (g.fract(tone * k * 5.0) * 0.55 + 0.55) * -1.0
            w = g.fract(tone * k * 3.0) * 0.030 + 0.045
            dx = g.abs(cuv.x - cx + (felt - 0.5) * 0.012) - w
            dy = g.abs(cuv.y - cy + (felt - 0.5) * 0.012) - w * 1.25
            bd = g.max(dx, dy)
            ins = (bd < 0.0) * (cuv.z < 8.0) * (g.fract(tone * k * 2.0) > 0.35)
            st = g.max(0.0, 1.0 - g.abs(bd + 0.008) / 0.0016) * step(g, g.sin((cuv.x + cuv.y) * 430.0), -0.1, 0.3)
            col = lerp(
                g=g,
                a=lerp(
                    g=g,
                    a=col,
                    b=mul(g, ramp(g, g.fract(tone * k * 19.0), MAIN), grey(g, 1.0 + (slub - 0.5) * 0.8)),
                    f=ins * 0.82,
                ),
                b=(0.30, 0.25, 0.18),
                f=st * ins * 0.8,
            )
            hgt = hgt + ins * 0.0012 * step(g, bd, -0.002, -0.010)
    # the turned-up hem: a line of stitches, a rubbed rim; some cloaks have a woven border
    _ = step(g, edge, 0.034, 0.022)
    stitch = g.max(0.0, 1.0 - g.abs(edge - 0.0255) / 0.0024)
    col = mul(g, col, grey(g, 1.0 - stitch * 0.42))
    hgt = hgt - stitch * 0.0016
    rubbed = g.bi("ADD", mul(g, col, (1.75, 1.65, 1.45)), (0.012, 0.010, 0.007))
    col = lerp(g, col, rubbed, step(g, edge, 0.0065, 0.0015) * 0.65)
    bord = (g.fract(tone * 61.0) > 0.70) * (slot < 1.5) * step(g, edge, 0.044, 0.046) * step(g, edge, 0.062, 0.060)
    col = lerp(
        g=g,
        a=col,
        b=ramp(
            g=g,
            x=g.fract(tone * 71.0),
            cols=[(0, (0.36, 0.29, 0.19)), (0.55, (0.20, 0.075, 0.040)), (0.8, (0.055, 0.075, 0.115))],
        ),
        f=bord * step(g, edge * 1.0 / px, 1.0, 6.0) * 0.85,
    )
    # wet at the bottom, a tide mark of salt above it, dust higher up; the shoulders are bleached and worn
    rag = noise(g, q, 9.0, 3.0, 0.6) * 0.17 + noise(g, q, 42.0, 2.0) * 0.03
    wl = z - rag
    wet = step(g, wl, 0.115, 0.055)
    salt = step(g, wl, 0.050, 0.105) * step(g, wl, 0.185, 0.115) * step(g, noise(g, q, 55.0, 2.0, 0.6), 0.42, 0.66)
    col = mul(g, col, lerp(g, (1, 1, 1), (0.40, 0.38, 0.38), wet))
    col = lerp(g, col, (0.46, 0.43, 0.38), salt * 0.50)
    col = lerp(g, col, (0.32, 0.28, 0.23), step(g, z, 0.62, 0.10) * step(g, felt, 0.45, 0.70) * 0.26)
    nz = X(g, nt.nodes.new("ShaderNodeTexCoord").outputs["Normal"]).z
    col = lerp(
        g=g,
        a=col,
        b=mul(g, col, (1.45, 1.38, 1.25)),
        f=step(g, nz, 0.25, 0.85) * step(g, z, 0.9, 1.5) * step(g, felt, 0.32, 0.62) * 0.55,
    )
    col = mul(g, col, grey(g, step(g, ao, 0.02, 0.42) * 0.45 + 0.55))  # wool swallows light in deep folds
    bump = g.node("ShaderNodeBump")
    put(bump.inputs["Strength"], 1.0)
    put(bump.inputs["Distance"], 1.0)
    g.put(bump.inputs["Height"], hgt)
    b = g.node("ShaderNodeBsdfPrincipled")
    g.put(b.inputs["Base Color"], col)
    g.put(b.inputs["Roughness"], 0.92 - wet * 0.42)
    put(b.inputs["Specular IOR Level"], 0.22)
    put(b.inputs["Sheen Weight"], 0.55)
    put(b.inputs["Sheen Roughness"], 0.34)
    g.put(b.inputs["Sheen Tint"], lerp(g, col * 3.2, (0.62, 0.56, 0.48), 0.45))
    _ = nt.links.new(bump.outputs[0], b.inputs["Normal"])
    # the nap stands off the cloth: along the outline loose fibres catch the light of the lamps behind the figure, and
    # the outline itself is not a clean cut
    geo = nt.nodes.new("ShaderNodeNewGeometry").outputs
    f = g.abs(g.dot(X(g, geo["Normal"]), X(g, geo["Incoming"])))
    fz = noise(g, g.xyz(cuv.x * 330.0, cuv.y * 330.0, cuv.z * 9.0 + tone * 7.0), 1.0, 2.0, 0.6)
    nap_ = (
        g.pow(1.0 - f, 4.2)
        * (fz * 0.75 + 0.22)
        * (step(g, z, 0.0, 1.3) * 0.75 + 0.25)
        * step(g, ao, 0.05, 0.45)
        * dial(g, "ring")
        * dial(g, "lamp")
    )
    fuzz = mul(g, lerp(g, col * 2.2, (0.46, 0.40, 0.33), 0.42), WARM)
    warm = around(g, z, ao)
    g.put(b.inputs["Emission Color"], mul(g, col, SOFT) * warm + fuzz * nap_)
    put(b.inputs["Emission Strength"], 1.0)
    if level == 0:
        g.put(
            sock=b.inputs["Alpha"],
            v=1.0 - step(g, f, 0.21, 0.03) * step(g, fz, 0.40, 0.60) * step(g, 0.0030 / px, 0.5, 1.4),
        )
    material_cycles(m).emission_sampling = "NONE"
    through_air(nt, out, b.outputs[0])
    return m

# ================================================================= everything else
def plain(
    kind: str,
    level: int,
    name: str,
    col: Tone | Callable[[G, X, X, X], X],
    rough: float = 0.7,
    spec: float = 0.3,
    var: float = 0.25,
    scale: float = 40.0,
    bump: float = 0.0008,
    metal: float = 0.0,
    sss: float = 0.0,
    stretch: Point = (1, 1, 1),
    glow: float = 1.0,
) -> bpy.types.Material:
    m, nt, out = new_mat(f"c_{name}_{kind[:3]}{level}")
    g = G(nt)
    tone = person(g, kind, "tone")
    cuv = point(g, "cuv", True)
    ob = X(g, nt.nodes.new("ShaderNodeTexCoord").outputs["Object"])
    ao = point(g, "ao")
    q = g.xyz(cuv.x * stretch[0], cuv.y * stretch[1], cuv.z * stretch[2] + tone * 0.0)
    n = noise(g, q, scale, 3.0, 0.6)
    pt = point(g, "paint")
    c = col(g, tone, pt, cuv) if callable(col) else col
    c = mul(g, c, grey(g, 1.0 + (n - 0.5) * 2 * var))
    if level == 2:
        lum = point(g, "lamp")
        on = person(g, kind, "on")
        amb = mul(g, c, colour(g, "skyc") * (dial(g, "sky") * ao))
        warm = mul(g, c, WARM) * (on * dial(g, "lamp") * lum * (POWER / math.pi)) + mul(g, c, SOFT) * (
            around(g, ob.z, ao, True) * glow
        )
        e = g.call("ShaderNodeEmission", {0: amb * 1.0 + warm, 1: 1.0})
        material_cycles(m).emission_sampling = "NONE"
        through_air(nt, out, e.s)
        return m
    b = g.node("ShaderNodeBsdfPrincipled")
    g.put(b.inputs["Base Color"], mul(g, c, grey(g, step(g, ao, 0.0, 0.35) * 0.4 + 0.6)))
    put(b.inputs["Roughness"], rough)
    put(b.inputs["Specular IOR Level"], spec)
    put(b.inputs["Metallic"], metal)
    g.put(b.inputs["Emission Color"], mul(g, c, SOFT))
    g.put(b.inputs["Emission Strength"], around(g, ob.z, g.max(ao, 0.42 * min(glow - 1.0, 1.0))) * (1.0 - metal) * glow)
    if bump and level == 0:
        u = g.node("ShaderNodeBump")
        put(u.inputs["Distance"], 1.0)
        g.put(u.inputs["Height"], (n - 0.5) * bump * 2)
        _ = nt.links.new(u.outputs[0], b.inputs["Normal"])
    if sss and level == 0:
        put(b.inputs["Subsurface Weight"], sss)
        put(b.inputs["Subsurface Radius"], (1.0, 0.35, 0.18))
        put(b.inputs["Subsurface Scale"], 0.008)
    through_air(nt, out, b.outputs[0])
    return m

def _hyp(g: G, a: X, b: X) -> X:
    return g.sqrt(a * a + b * b)

def _pixel(g: G) -> X:
    return X(g, g.nt.nodes.new("ShaderNodeCameraData").outputs["View Distance"]) / dial(g, "fpx")

def _face(g: G, cuv: X) -> tuple[X, X]:
    """eyes, brows, nose and mouth, drawn from the place on the head (metres from its middle, -y is the front) and not
    from the points of the mesh: a head of three hundred triangles in the tenth row has the same face as one near the
    lens,
    and nobody looks out of a hood with a bare egg. Lines never get thinner than a pixel; what is drawn wider than it
    is gets paler instead. -> how dark, how much lip"""
    x = g.abs(cuv.x)
    z = cuv.z
    front = step(g, cuv.y, -0.054, -0.066)
    px = _pixel(g)

    def w(t: float) -> X:
        return g.max(px * 0.62, t)

    far = step(g, px, 0.005, 0.014)

    def ink(t: float) -> X:
        return g.pow(t / w(t), 0.42 + far * 0.45)

    def line(d: X, t: float) -> X:
        return step(g, g.abs(d), w(t) * 1.35, w(t) * 0.55)

    u = (x - 0.0305) * (1 / 0.0165)
    arc = 1.0 - u * u
    near = step(g, 0.0030 / px, 0.8, 2.0)
    # the opening of the lids; the eye itself lies in it when we are near
    slit = step(g, g.max(g.abs(z - 0.0038) - g.max(arc, 0.0) * 0.0062, g.abs(u) * 0.004 - 0.004), w(0.0012), 0.0)
    lash = line(z - 0.0040 - arc * 0.0066, 0.0016) * step(g, g.abs(u), 1.16, 0.96)
    brow = (
        line(z - 0.0325 - 0.10 * (x - 0.020) + 3.2 * (x - 0.020) * (x - 0.020), 0.0030)
        * step(g, x, 0.009, 0.013)
        * step(g, x, 0.052, 0.046)
    )
    socket = step(g, _hyp(g, (x - 0.0300) * (1 / 0.021), (z - 0.0085) * (1 / 0.0145)), 1.25, 0.45)
    wing = step(g, _hyp(g, (x - 0.0085) * (1 / 0.0085), (z + 0.0325) * (1 / 0.0050)), 1.2, 0.5)
    side = step(g, _hyp(g, (x - 0.0150) * (1 / 0.0050), (z + 0.006) * (1 / 0.020)), 1.2, 0.4)
    mouth = line(z + 0.0563 - 0.0012 * step(g, x, 0.012, 0.022), 0.0013) * step(g, x, 0.024, 0.018)
    chin = step(g, _hyp(g, x * (1 / 0.016), (z + 0.0755) * (1 / 0.0050)), 1.2, 0.4)
    dark = g.max(
        a=g.max(lash * 0.95 * ink(0.0016), brow * 0.86 * ink(0.0030)),
        b=g.max(mouth * 0.72 * ink(0.0013), slit * (1.0 - near * 0.9) * (0.90 - far * 0.32)),
    )
    soft = g.max(g.max(socket * (0.44 - far * 0.20), wing * (0.46 - far * 0.22)), g.max(side * 0.16, chin * 0.22))
    lips = step(g, g.abs(z + 0.0568), 0.0098, 0.0050) * step(g, x, 0.021, 0.014)
    return g.max(dark, soft) * front, lips * front

def _skin(g: G, tone: X, pt: X, cuv: X) -> X:
    base = ramp(
        g=g,
        x=g.fract(tone * 37.7),
        cols=[
            (0, (0.46, 0.275, 0.185)),
            (0.35, (0.36, 0.205, 0.130)),
            (0.62, (0.55, 0.350, 0.250)),
            (0.84, (0.26, 0.142, 0.088)),
        ],
    )
    lips = mul(g, base, (0.86, 0.46, 0.42))
    chk = mul(g, base, (1.02, 0.70, 0.62))
    dark, lip = _face(g, cuv)
    return lerp(
        g=g,
        a=lerp(g, lerp(g, base, chk, step(g, pt, 0.05, 0.33) * step(g, pt, 0.60, 0.45) * 0.8), lips, lip * 0.85),
        b=(0.034, 0.021, 0.015),
        f=dark,
    )

def _hair(g: G, tone: X, _pt: X, cuv: X) -> X:
    """old dyes of hair; strands run down the head and the beard: dark between the locks, light on them"""
    c = ramp(
        g=g,
        x=g.fract(tone * 47.3),
        cols=[
            (0, (0.022, 0.016, 0.013)),
            (0.40, (0.050, 0.030, 0.019)),
            (0.62, (0.115, 0.070, 0.040)),
            (0.80, (0.150, 0.125, 0.100)),
            (0.93, (0.36, 0.325, 0.28)),
        ],
    )
    a = noise(g, g.xyz(cuv.x * 95.0, cuv.y * 95.0, cuv.z * 9.0 + tone * 7.0), 1.0, 1.0, 0.5)
    b = noise(g, g.xyz(cuv.x * 290.0, cuv.y * 290.0, cuv.z * 15.0 + tone * 3.0), 1.0, 1.0, 0.5) * step(
        g=g, x=0.0035 / _pixel(g), a=0.8, b=2.2
    ) + 0.5 * (1.0 - step(g, 0.0035 / _pixel(g), 0.8, 2.2))
    return mul(g, c, grey(g, g.max(0.22, 1.0 + (a - 0.5) * 2.6 + (b - 0.5) * 1.5)))

def _eye(g: G, tone: X, _pt: X, cuv: X) -> X:
    """white in the shade of the lid, iris, pupil, the edge of the lashes"""
    x = g.abs(cuv.x)
    z = cuv.z
    d = _hyp(g, x - 0.0295, z - 0.0042)
    iris = ramp(
        g=g,
        x=g.fract(tone * 29.3),
        cols=[(0, (0.075, 0.040, 0.020)), (0.55, (0.040, 0.024, 0.016)), (0.80, (0.060, 0.075, 0.070))],
    )
    c = lerp(g, (0.33, 0.29, 0.25), (0.10, 0.075, 0.06), step(g, z, 0.0045, 0.0095))
    return lerp(
        g=g,
        a=lerp(g, c, iris, step(g, d, 0.0074, 0.0062)),
        b=(0.010, 0.007, 0.006),
        f=g.max(step(g, d, 0.0038, 0.0028), step(g, z, 0.0088, 0.0112)),
    )

def _straw(g: G, _tone: X, pt: X, _cuv: X) -> X:
    r = g.fract(pt * 17.0)
    return lerp(g, (0.34, 0.245, 0.130), (0.19, 0.125, 0.062), step(g, r, 0.35, 0.65))

def paper(kind: str, level: int) -> bpy.types.Material:
    """oiled paper round a flame: white-hot in the middle, amber towards both ends, darker and redder where the
    surface turns away; long fibres, clouds in the sheet, a seam"""
    m, nt, out = new_mat(f"c_paper_{kind[:3]}{level}")
    g = G(nt)
    t = point(g, "paint")
    cuv = point(g, "cuv", True)
    on = person(g, kind, "on") * dial(g, "lamp")
    tone = person(g, kind, "tone")
    geo = nt.nodes.new("ShaderNodeNewGeometry").outputs
    f = g.abs(g.dot(X(g, geo["Normal"]), X(g, geo["Incoming"])))
    d = t - 0.50 - (g.fract(tone * 5.3) - 0.5) * 0.08
    core = g.exp(d * d * -1.0 / (2 * 0.205**2))
    body = g.exp(d * d * d * d * -26.0)
    k = core * 1.05 + body * 0.40 + 0.10  # 1 : 6 from the ends to the middle
    if level < 2:
        px = X(g, nt.nodes.new("ShaderNodeCameraData").outputs["View Distance"]) / dial(g, "fpx")
        fib = noise(g, g.xyz(cuv.x * 620.0, cuv.y * 620.0, cuv.z * 34.0 + tone * 9.0), 1.0, 2.0, 0.6)
        cloud = noise(g, g.xyz(cuv.x * 30.0, cuv.y * 30.0, cuv.z * 17.0 + tone * 5.0), 1.0, 3.0, 0.6)
        k = k * (1.0 + (cloud - 0.5) * 0.95 + (fib - 0.5) * step(g, 0.0030 / px, 0.9, 2.2) * 0.75)
        k = k * (g.pow(f, 0.75) * 0.62 + 0.38) + g.pow(f, 9.0) * core * 1.25
    else:
        k = k * (g.pow(f, 0.6) * 0.45 + 0.55) * 1.25
    col = ramp(
        g=g,
        x=k * 0.32,
        cols=[
            (0, (1.0, 0.22, 0.030)),
            (0.10, (1.0, 0.33, 0.070)),
            (0.26, (1.0, 0.50, 0.170)),
            (0.50, (1.0, 0.68, 0.340)),
            (0.85, (1.0, 0.80, 0.520)),
        ],
        kind="LINEAR",
    )
    hue = lerp(g, (1.05, 0.97, 0.86), (1.0, 1.02, 1.10), g.fract(tone * 3.9))
    e = g.call("ShaderNodeEmission", {0: mul(g, col, hue), 1: k * on + 0.004})
    material_cycles(m).emission_sampling = "NONE"
    through_air(nt, out, e.s, 0.80)
    return m

def source(kind: str) -> bpy.types.Material:
    """the light itself: a slim prism round the paper that only light rays see"""
    m, nt, out = new_mat(f"c_source_{kind[:3]}")
    g = G(nt)
    lp = nt.nodes.new("ShaderNodeLightPath").outputs
    on = person(g, kind, "on") * dial(g, "lamp")
    e = g.call("ShaderNodeEmission", {0: WARM, 1: on * (POWER / (0.0560 * 0.57))})
    tr = g.call("ShaderNodeBsdfTransparent")
    ms = g.node("ShaderNodeMixShader")
    g.put(ms.inputs[0], g.max(X(g, lp["Is Camera Ray"]), X(g, lp["Is Glossy Ray"])))
    _ = nt.links.new(e.s, ms.inputs[1])
    _ = nt.links.new(tr.s, ms.inputs[2])
    _ = nt.links.new(ms.outputs[0], out.inputs["Surface"])
    material_cycles(m).emission_sampling = "FRONT"
    return m

def mats(kind: str, level: int) -> list[bpy.types.Material]:
    """the twelve materials of a person. level 0 single people near the lens, 1 the crowd with real light, 2 far away
    with baked light"""
    p = partial(plain, kind, level)
    return [
        wool(kind, level),
        wool(kind, level, True),
        # shade on a face is red-brown, never grey: the hood throws warm light back
        p("skin", _skin, 0.52, 0.35, 0.10, 90.0, 0.0004, sss=0.18, glow=2.3),
        p("hair", _hair, 0.48, 0.45, 0.35, 60.0, 0.0010, stretch=(1, 1, 0.18), glow=1.6),
        p("eye", _eye, 0.12, 0.6, 0.0),
        p("boot", (0.050, 0.031, 0.020), 0.55, 0.4, 0.45, 38.0, 0.0012),
        p("wood", (0.150, 0.082, 0.040), 0.55, 0.35, 0.42, 1.0, 0.0008, stretch=(420, 420, 16)),
        p("metal", (0.62, 0.30, 0.145), 0.34, 0.5, 0.35, 60.0, 0.0004, metal=1.0),
        p("rope", (0.23, 0.165, 0.095), 0.85, 0.2, 0.4, 150.0, 0.0010),
        p("sack", (0.200, 0.150, 0.095), 0.88, 0.2, 0.40, 26.0, 0.0030),
        p("straw", _straw, 0.62, 0.35, 0.35, 70.0, 0.0010),
        paper(kind, level),
        paper(kind, level),
    ]

# ================================================================= drawings
PRISM_F: Final[list[tuple[int, int, int, int]]] = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

def tell(
    me: bpy.types.Mesh, name: str, v: Floats | Ints, kind: Literal["FLOAT", "INT", "FLOAT_VECTOR"] = "FLOAT"
) -> None:
    """write a named value on every point"""
    values = np.asarray(v, np.int32) if kind == "INT" else np.asarray(v, np.float32)
    fill(bl.layer(me, name, kind, "POINT").data, "vector" if kind == "FLOAT_VECTOR" else "value", values.ravel())

@dataclass(frozen=True, slots=True)
class Drawn:
    """One person at one level, all drawings: triangles sorted out by material, points as 16-bit numbers."""

    faces: Ints
    slots: Ints
    uv: F32
    dye: F32
    edge: F32
    paint: F32
    points: Ints  # (drawings, n, 3)
    scale: F64  # lowest corner and size of a step
    sky: U8  # openness (drawings, n)
    own: Ints  # light of the own lamp (drawings, n)
    lamp: F32  # both ends of the lamp (drawings, 2, 3)

@final
class Crowd:
    """drawings of all people for one act"""

    def __init__(self, what: Literal["walk", "raise"], names: Sequence[str] = NAMES) -> None:
        d = folder()
        self.names: list[str] = list(names)
        if any(not os.path.exists(f"{d}/{n}_{what}.npz") for n in names) and not os.environ.get("CROWD_DIR"):
            _ = subprocess.run([PY, "-m", "blender.shots.crowd_sim", "--build", what], check=True)
        self._files: list[np.lib.npyio.NpzFile] = [np.load(f"{d}/{n}_{what}.npz") for n in names]
        self._drawn: dict[tuple[int, int], Drawn] = {}
        self.n: int = len(self._files[0]["P3"])

    def topo(self, k: int, lod: int) -> Drawn:
        """a person at a level"""
        if (k, lod) not in self._drawn:
            z = self._files[k]
            lut = np.zeros(64, np.int32)
            for stuff, slot in SLOT.items():
                lut[stuff] = slot
            self._drawn[k, lod] = Drawn(
                faces=z[f"F{lod}"].astype(np.int32),
                slots=lut[z[f"M{lod}"]],
                uv=z[f"uv{lod}"],
                dye=z[f"dye{lod}"].astype(np.float32),
                edge=z[f"edge{lod}"],
                paint=z[f"paint{lod}"],
                points=z[f"P{lod}"],
                scale=z[f"S{lod}"],
                sky=z[f"A{lod}"],
                own=z[f"E{lod}"],
                lamp=z["lamp"],
            )
        return self._drawn[k, lod]

    def verts(self, k: int, lod: int, i: int) -> F32:
        t = self.topo(k, lod)
        return (t.points[i] * t.scale[3:] + t.scale[:3]).astype(np.float32)

    def prism(self, k: int, i: int, r: float = 0.0315) -> F32:
        a, b = self.topo(k, 3).lamp[i]
        a = a - np.array([0, 0, 0.02])
        b = b + np.array([0, 0, 0.02])
        q = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * r
        return np.concatenate([a + q, b + q]).astype(np.float32)

    def mesh(self, k: int, lod: int, i: int, ms: Sequence[bpy.types.Material], nm: str) -> bpy.types.Mesh:
        t = self.topo(k, lod)
        vs = self.verts(k, lod, i)
        f = t.faces
        me = bpy.data.meshes.new(nm)
        nf = len(f)
        me.vertices.add(len(vs))
        fill(me.vertices, "co", vs.ravel())
        me.loops.add(f.size)
        fill(me.loops, "vertex_index", f.ravel())
        me.polygons.add(nf)
        fill(me.polygons, "loop_start", np.arange(nf, dtype=np.int32) * 3)
        fill(me.polygons, "material_index", t.slots.astype(np.int32))
        fill(me.polygons, "use_smooth", np.ones(nf, bool))
        tell(me, "cuv", t.uv, "FLOAT_VECTOR")
        tell(me, "dye", t.dye)
        tell(me, "edge", t.edge)
        tell(me, "paint", t.paint)
        tell(me, "ao", t.sky[i] / 255.0)
        tell(me, "lamp", (t.own[i] / 65535.0) ** 2 * 16.0)
        for m in ms:
            me.materials.append(m)
        me.update()
        return me

    def collection(self, name: str, lod: int, ms: Sequence[bpy.types.Material]) -> bpy.types.Collection:
        """all drawings of a level as hidden objects, ordered by name: person, drawing"""
        c = bpy.data.collections.new(name)
        for k in range(len(self.names)):
            for i in range(self.n):
                nm = f"{name}{k:02d}_{i:02d}"
                c.objects.link(bpy.data.objects.new(nm, self.mesh(k, lod, i, ms, nm)))
        return c

    def flames(self, name: str = "L_") -> bpy.types.Collection:
        """the light sources alone (a slim prism round every lamp), same order: the renderer finds its few lamps at
        once instead of searching ten million triangles for them"""
        c = bpy.data.collections.new(name)
        m = source("INSTANCER")
        for k in range(len(self.names)):
            for i in range(self.n):
                nm = f"{name}{k:02d}_{i:02d}"
                me = bpy.data.meshes.new(nm)
                me.from_pydata([xyz(list(map(float, q))) for q in self.prism(k, i)], [], PRISM_F)
                me.materials.append(m)
                c.objects.link(bpy.data.objects.new(nm, me))
        return c

def single(
    cr: Crowd,
    name: str,
    k: int,
    seq: Sequence[int],
    f0: int,
    ms: Sequence[bpy.types.Material],
    mat: Matrix | Sequence[Matrix],
    tone: float,
    on: float = 1.0,
    level: int = 0,
) -> bpy.types.Object:
    """one person near the lens: seq[j] = drawing on film frame f0+j; mat = matrix_world or list of them (one per
    frame of seq)"""
    me = cr.mesh(k, level, seq[0], ms, name)
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    if len(set(seq)) > 1:
        ps = np.stack([cr.verts(k, level, i) for i in seq])
        play(o, empire_life.points_file("crowd_" + name, ps, f0, 1.0), f0)
    o["tone"] = float(tone)
    o["on"] = float(on)
    if isinstance(mat, Matrix):
        o.matrix_world = mat
        return o
    o.rotation_mode = "QUATERNION"
    for j, m in enumerate(mat):
        o.matrix_world = m
        _ = o.keyframe_insert("location", frame=f0 + j)
        if j == 0:
            _ = o.keyframe_insert("rotation_quaternion", frame=f0 + j)
            _ = o.keyframe_insert("scale", frame=f0 + j)
    linear(o)
    return o

def play(o: bpy.types.Object, path: str, f0: int) -> None:
    """let the points of an object follow a file of points, one picture per film frame from f0 on"""
    _ = setup(
        node=bl.modifier(o, "cache", "MESH_CACHE"),
        cache_format="PC2",
        filepath=path,
        frame_scale=1.0,
        frame_start=float(f0),
        forward_axis="POS_Y",
        up_axis="POS_Z",
    )

def linear(o: bpy.types.Object) -> None:
    """an even pace between the keys of an object"""
    for fc in bl.fcurves(o):
        for q in fc.keyframe_points:
            q.interpolation = "LINEAR"

def light_setup(normals: bool = True) -> None:
    """few bounces: what comes back from sand and clothes a second time is already in around() and in the ring of
    lamps"""
    c = scene_cycles(scene())
    c.use_light_tree = True
    c.max_bounces = 4
    c.diffuse_bounces = 1
    c.glossy_bounces = 2
    c.transparent_max_bounces = 10
    # the film of water: the usual denoiser leaves a pattern of dots on it, this one does not and keeps hands, hair
    # and stitches sharper. normals=False when her drawn hair is large in the picture: its normals put grain on the
    # water beside it
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_use_gpu = True
    c.denoising_prefilter = "FAST"
    c.denoising_quality = "HIGH"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL" if normals else "RGB_ALBEDO"
    # the lamps are the only light sources: the heroine's shader glows by itself and would be searched as ten thousand
    # small lamps (grain on the water beside her)
    for m in bpy.data.materials:
        if not m.name.startswith("c_source"):
            material_cycles(m).emission_sampling = "NONE"
    for o in bpy.data.objects:
        if o.type == "MESH" and o.parent and o.parent.type == "ARMATURE":
            o.visible_diffuse = False  # she is seen by the lens and by the water, she does not light the sand

@dataclass(frozen=True, slots=True)
class People:
    """Everybody of a crowd: one row for each."""

    at: F64  # (n,3)
    dir: F64  # the way they go, as long as their size (n,3)
    yaw: F64
    kind: Ints  # index into NAMES
    late: Ints  # frames
    tone: F64  # picks the dyes
    size: F64
    sc: F64  # (n,3), mirrored where the light is in the other hand
    amp: F64  # how bright the lamp burns

    def only(self, q: Bools | Ints) -> People:
        return People(
            at=self.at[q],
            dir=self.dir[q],
            yaw=self.yaw[q],
            kind=self.kind[q],
            late=self.late[q],
            tone=self.tone[q],
            size=self.size[q],
            sc=self.sc[q],
            amp=self.amp[q],
        )

class Sum(Protocol):
    """A node of maths."""

    def __call__(self, op: str, *v: float | bpy.types.NodeSocket) -> bpy.types.NodeSocket: ...

class Named(Protocol):
    """A value that every point carries."""

    def __call__(self, nm: str, ty: str = "FLOAT") -> bpy.types.NodeSocket: ...

def field(
    name: str,
    col: bpy.types.Collection,
    a: People,
    index: Callable[[Sum, Named, bpy.types.NodeSocket], bpy.types.NodeSocket],
) -> bpy.types.Object:
    """points -> instances. index: function (m, attr, frame socket) -> socket of the drawing number. Returns the
    object; keys on its properties 'march' and 'on' by the caller"""
    ps = np.asarray(a.at, np.float32)
    n = len(ps)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    fill(me.vertices, "co", ps.ravel())
    tell(me, "dir", a.dir, "FLOAT_VECTOR")
    tell(me, "yaw", np.c_[np.zeros((n, 2)), a.yaw], "FLOAT_VECTOR")
    tell(me, "sc", a.sc, "FLOAT_VECTOR")
    tell(me, "tone", a.tone)
    tell(me, "amp", a.amp)
    tell(me, "kind", a.kind, "INT")
    tell(me, "late", a.late, "INT")
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    t = bl.geometry_group(name)
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry", "OUTPUT")
    nd = t.nodes.new
    lk = t.links.new
    gi = nd("NodeGroupInput")
    go = nd("NodeGroupOutput")

    def attr(nm: str, ty: str = "FLOAT") -> bpy.types.NodeSocket:
        q = setup(nd("GeometryNodeInputNamedAttribute"), data_type=ty)
        put(q.inputs["Name"], nm)
        return q.outputs["Attribute"]

    def m(op: str, *v: float | bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        q = setup(nd("ShaderNodeMath"), operation=op)
        for i, x in enumerate(v):
            if isinstance(x, bpy.types.NodeSocket):
                _ = lk(x, q.inputs[i])
            else:
                put(q.inputs[i], x)
        return q.outputs[0]

    def prop(k: str, v0: float) -> bpy.types.NodeSocket:
        o[k] = float(v0)
        q = nd("ShaderNodeValue")
        d = driver(q.outputs[0], "default_value")
        v = d.variables.new()
        v.name = "v"
        v.type = "SINGLE_PROP"
        v.targets[0].id = o
        v.targets[0].data_path = f'["{k}"]'
        d.expression = "v"
        return q.outputs[0]

    fr = nd("GeometryNodeInputSceneTime").outputs["Frame"]
    vs = setup(nd("ShaderNodeVectorMath"), operation="SCALE")
    _ = lk(attr("dir", "FLOAT_VECTOR"), vs.inputs[0])
    _ = lk(prop("march", 0.0), vs.inputs["Scale"])
    sp = nd("GeometryNodeSetPosition")
    _ = lk(gi.outputs[0], sp.inputs["Geometry"])
    _ = lk(vs.outputs[0], sp.inputs["Offset"])
    st = setup(nd("GeometryNodeStoreNamedAttribute"), data_type="FLOAT", domain="POINT")
    put(st.inputs["Name"], "on")
    _ = lk(sp.outputs[0], st.inputs["Geometry"])
    _ = lk(m("MULTIPLY", prop("on", 1.0), attr("amp")), st.inputs["Value"])
    ci = nd("GeometryNodeCollectionInfo")
    put(ci.inputs["Collection"], col)
    put(ci.inputs["Separate Children"], True)
    put(ci.inputs["Reset Children"], True)
    ip = nd("GeometryNodeInstanceOnPoints")
    _ = lk(st.outputs[0], ip.inputs["Points"])
    _ = lk(ci.outputs[0], ip.inputs["Instance"])
    put(ip.inputs["Pick Instance"], True)
    _ = lk(index(m, attr, fr), ip.inputs["Instance Index"])
    e2r = nd("FunctionNodeEulerToRotation")
    _ = lk(attr("yaw", "FLOAT_VECTOR"), e2r.inputs[0])
    _ = lk(e2r.outputs[0], ip.inputs["Rotation"])
    _ = lk(attr("sc", "FLOAT_VECTOR"), ip.inputs["Scale"])
    _ = lk(ip.outputs[0], go.inputs[0])
    _ = bl.nodes_modifier(o, t, "crowd")
    return o

def motes(
    name: str,
    lamps: F64,
    n: int,
    seed: int,
    f0: int,
    f1: int,
    spread: Tone = (0.55, 0.55, 0.7),
    drift: Tone = (0.10, 0.34, -0.05),
    size: tuple[float, float] = (0.0009, 0.0021),
) -> bpy.types.Object:
    """dust and drops of salt mist that show only where a lamp is near. lamps: their middles (m,3)"""
    r = np.random.default_rng(seed)
    ps = lamps[r.integers(0, len(lamps), n)] + r.normal(size=(n, 3)) * np.array(spread) - np.array([0, 0, 0.35])
    ps = ps[ps[:, 2] > 0.15]
    kd = kdtree.KDTree(len(lamps))
    for i, q in enumerate(lamps):
        kd.insert(xyz(q), i)
    kd.balance()
    b = np.array([sum(1 / (d * d + 0.05) for _, _, d in kd.find_n(xyz(p), 3)) for p in ps])
    s = r.uniform(*size, len(ps))
    o_all = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
    fs = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)])
    v = (ps[:, None] + o_all[None] * s[:, None, None]).reshape(-1, 3)
    t = (fs[None] + np.arange(len(ps))[:, None, None] * 6).reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], t.tolist())
    tell(me, "b", np.repeat(b, 6))
    m, nt, out = new_mat("c_motes")
    g = G(nt)
    e = g.addsh(g.transparent(), g.emission(WARM, point(g, "b") * dial(g, "lamp") * dial(g, "ring") * 0.055))
    material_cycles(m).emission_sampling = "NONE"
    _ = nt.links.new(e.s, out.inputs["Surface"])
    me.materials.append(m)  # it only adds light: never a dark speck
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    o.visible_shadow = False
    o.visible_diffuse = False
    o.visible_glossy = False
    for f in (f0, f1):
        o.location = xyz([d * (f - f0) / 24 for d in drift])
        _ = o.keyframe_insert("location", frame=f)
    return o

def breath(name: str, m_all: F64, face: F64, f0: int, seed: int, cam: F64) -> bpy.types.Object:
    """warm breath in the cold air: m_all mouths (n,3), face directions (n,3). Soft cards that grow, rise and fade, one
    breath in about three seconds, lit by the lamp"""
    r = np.random.default_rng(seed)
    n = len(m_all)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    fill(me.vertices, "co", np.asarray(m_all, np.float32).ravel())
    for k, v in (("ph", r.random(n)), ("rt", r.uniform(62, 84, n)), ("big", r.uniform(0.8, 1.25, n))):
        tell(me, k, v)
    tell(me, "face", face, "FLOAT_VECTOR")
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    q = bpy.data.meshes.new(name + "_card")
    q.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [], [(0, 1, 2, 3)])
    m, nt, out = new_mat("c_breath")
    g = G(nt)
    p = g.tc("Object")
    u = person(g, "INSTANCER", "life")
    h = person(g, "INSTANCER", "ph")
    d = g.len(p) * 2.0
    a = g.max(0.0, 1.0 - d * d)
    w = g.noise(g.xyz(p.x + h * 37.0, p.y - u * 0.7, h * 11.0 + u * 0.8), 3.4, 4.0, 0.62)
    al = a * a * step(g, w, 0.34, 0.70) * step(g, u, 0.0, 0.09) * step(g, u, 0.70, 0.16) * 0.40
    ms = g.mixsh(al, g.transparent(), g.emission((1.0, 0.70, 0.44), dial(g, "lamp") * 0.62))
    material_cycles(m).emission_sampling = "NONE"
    _ = nt.links.new(ms.s, out.inputs["Surface"])
    q.materials.append(m)
    card = bpy.data.objects.new(name + "_card", q)
    c = bpy.data.collections.new(name + "_c")
    c.objects.link(card)
    t = bl.geometry_group(name)
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry", "OUTPUT")
    g = G(t)
    gi = t.nodes.new("NodeGroupInput")
    go = t.nodes.new("NodeGroupOutput")
    life = g.fract((g.frame() - float(f0)) / g.named("rt") + g.named("ph"))
    geo = g.store(X(g, gi.outputs[0]), "life", life)
    face_ = g.named("face", "FLOAT_VECTOR")
    out_ = g.pow(life, 0.6)
    pos = (
        g.pos()
        + face_ * (out_ * 0.36 + 0.06)
        + g.xyz(0.86, 0.30, 0.0) * (out_ * 0.34)
        + g.xyz(0.0, 0.0, 1.0) * (life * life * 0.34 + life * 0.10)
    )
    geo = g.setpos(geo, pos)
    to = g.vm("SUBTRACT", xyz(cam), pos)
    al_ = g.node("FunctionNodeAlignRotationToVector", axis="Z")
    g.put(al_.inputs["Vector"], to)
    ip = g.node("GeometryNodeInstanceOnPoints")
    ci = g.node("GeometryNodeObjectInfo")
    put(ci.inputs[0], card)
    _ = t.links.new(geo.s, ip.inputs["Points"])
    _ = t.links.new(ci.outputs["Geometry"], ip.inputs["Instance"])
    _ = t.links.new(al_.outputs[0], ip.inputs["Rotation"])
    sc = (out_ * 0.34 + 0.07) * g.named("big")
    g.put(ip.inputs["Scale"], g.xyz(sc, sc, sc))
    _ = t.links.new(ip.outputs[0], go.inputs[0])
    _ = bl.nodes_modifier(o, t, "breath")
    o.visible_shadow = False
    o.visible_diffuse = False
    return o
