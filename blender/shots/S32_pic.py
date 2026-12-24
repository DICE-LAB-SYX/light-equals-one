from __future__ import annotations

import math
import os
import subprocess
from typing import Final

from blender.lib import opus_lib
from blender.lib.opus_lib import add_node, connect, new_mat
from blender.lib.shot import R
from blender.shots import S07, peel
from common.bl import eye, mesh, plug, put, scene, setup, shader_group, tree, value, world
from common.opts import opt
from common.paths import PYTHON
from common.say import say

import bpy
from mathutils import Quaternion

D: Final[str] = R + "/shots/S32"
SIZE: Final[tuple[int, int]] = (1920, 804)
WET: Final[tuple[str, ...]] = (
    "splash",
    "spray",
    "drop",
    "fog",
    "haze",
    "mist",
    "foam",
    "veil",
    "crown_",
    "ring_",
    "spark",
    "arcspray",
    "sea",
)

def shoot(name: str, f: int) -> None:
    scene().frame_set(f)
    opus_lib.output(f"{D}/_{name}.exr")
    _ = bpy.ops.render.render(write_still=True)
    say("PIC", name)

def misty(o: bpy.types.Object) -> bool:
    """is it made of haze?"""
    trees = [s.material.node_tree for s in o.material_slots if s.material and s.material.node_tree]
    return any(n.type == "OUTPUT_MATERIAL" and n.inputs["Volume"].links for nt in trees for n in nt.nodes)

def dry() -> None:
    """the set: everything that is a volume, water spray or a lamp leaves; stone, cloth and she become clay"""
    hid: list[str] = []
    for o in list(scene().objects):
        if o.type in ("LIGHT", "VOLUME") or misty(o) or any(k in o.name.lower() for k in WET):
            o.hide_render = True
            hid.append(o.name)
    say("HIDDEN", hid[:40])

def flatlight() -> None:
    w = bpy.data.worlds.new("clay")
    scene().world = w
    w.use_nodes = True
    b = next(n for n in tree(w).nodes if n.type == "BACKGROUND")
    put(b.inputs[0], (0.93, 0.90, 0.86, 1))
    put(b.inputs[1], 0.55)
    s = opus_lib.sun((math.radians(52), 0, math.radians(28)), 2.6, "#FFF4E6", 0.10)
    s.rotation_mode = "QUATERNION"
    d = eye().matrix_world.to_quaternion()
    s.rotation_quaternion = d @ Quaternion((0, 1, 0), math.radians(-36)) @ Quaternion((1, 0, 0), math.radians(-30))

def clay() -> bpy.types.Material:
    m, nt, o = new_mat("CLAY_ALL")
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    put(b.inputs["Base Color"], (0.66, 0.62, 0.58, 1))
    put(b.inputs["Roughness"], 0.72)
    put(b.inputs["Specular IOR Level"], 0.2)
    ao = add_node(nt, "ShaderNodeAmbientOcclusion")
    put(ao.inputs["Distance"], 0.9)
    mx = add_node(nt, "ShaderNodeMix", data_type="RGBA")
    put(mx.inputs[6], (0.34, 0.30, 0.28, 1))
    put(mx.inputs[7], (0.70, 0.66, 0.62, 1))
    connect(nt, ao.outputs["AO"], mx.inputs[0])
    connect(nt, mx.outputs[2], b.inputs["Base Color"])
    connect(nt, b.outputs[0], o.inputs["Surface"])
    return m

def wire() -> bpy.types.Material:
    """ink lines on paper, hidden lines faint. The architecture shows its own edges, she the lines of peel.py"""
    m, nt, o = new_mat("WIRE_ALL")
    wf = add_node(nt, "ShaderNodeWireframe", use_pixel_size=True)
    put(wf.inputs[0], 0.85)
    lw = add_node(nt, "ShaderNodeLayerWeight")
    put(lw.inputs[0], 0.5)
    cd = nt.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    fd = add_node(nt, "ShaderNodeMapRange")
    put(fd.inputs["From Min"], 3)
    put(fd.inputs["From Max"], 120)
    put(fd.inputs["To Min"], 1)
    put(fd.inputs["To Max"], 0.18)
    connect(nt, cd, fd.inputs["Value"])
    e = add_node(nt, "ShaderNodeEmission")
    put(e.inputs[0], (0.02, 0.014, 0.012, 1))
    pa = add_node(nt, "ShaderNodeEmission")
    put(pa.inputs[0], (0.93, 0.89, 0.82, 1))
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    veil = add_node(nt, "ShaderNodeMixShader")
    put(veil.inputs[0], 0.55)
    connect(nt, tr.outputs[0], veil.inputs[1])
    connect(nt, pa.outputs[0], veil.inputs[2])
    mu = add_node(nt, "ShaderNodeMath", operation="MULTIPLY")
    connect(nt, wf.outputs[0], mu.inputs[0])
    connect(nt, fd.outputs[0], mu.inputs[1])
    ms = add_node(nt, "ShaderNodeMixShader")
    connect(nt, mu.outputs[0], ms.inputs[0])
    connect(nt, veil.outputs[0], ms.inputs[1])
    connect(nt, e.outputs[0], ms.inputs[2])
    connect(nt, ms.outputs[0], o.inputs["Surface"])
    return m

def as_group(m: bpy.types.Material) -> bpy.types.ShaderNodeTree:
    """the nodes of a material once more as a group with one output"""
    g = shader_group("WIREG")
    _ = plug(g, "S", "NodeSocketShader", "OUTPUT")
    copies: dict[bpy.types.Node, bpy.types.Node] = {}
    for n in tree(m).nodes:
        if n.type == "OUTPUT_MATERIAL":
            continue
        c = copies[n] = g.nodes.new(n.bl_idname)
        if isinstance(n, bpy.types.ShaderNodeMath):
            _ = setup(c, operation=n.operation)
        elif isinstance(n, bpy.types.ShaderNodeWireframe):
            _ = setup(c, use_pixel_size=n.use_pixel_size)
    for n, c in copies.items():
        for mine, its in zip(c.inputs, n.inputs, strict=True):
            if hasattr(its, "default_value"):
                put(mine, value(its))
    go = g.nodes.new("NodeGroupOutput")
    for link in tree(m).links:
        a, out, b, into = link.from_node, link.from_socket, link.to_node, link.to_socket
        if not (a and out and b and into):
            continue
        source = copies[a].outputs[list(a.outputs).index(out)]
        target = go.inputs[0] if b.type == "OUTPUT_MATERIAL" else copies[b].inputs[list(b.inputs).index(into)]
        _ = g.links.new(source, target)
    return g

def rewire(rig: bpy.types.Object, but: tuple[bpy.types.Material, ...]) -> None:
    """every other material becomes the wire material by rewiring its output (instances and geometry nodes included)"""
    hers = {x.name.split(".")[0] for o in peel.char_meshes(rig) for x in mesh(o).materials if x}
    group: bpy.types.ShaderNodeTree | None = None
    for m in bpy.data.materials:
        if m.name.startswith("PEEL") or m in but or not m.node_tree or m.name.split(".")[0] in hers:
            continue
        t = m.node_tree
        t.nodes.clear()
        out = t.nodes.new("ShaderNodeOutputMaterial")
        g = t.nodes.new("ShaderNodeGroup")
        group = group or as_group(but[0])
        _ = setup(g, node_tree=group)
        _ = t.links.new(g.outputs[0], out.inputs["Surface"])

def main() -> None:
    f = opt(opus_lib.args(), "--f", 626)
    os.makedirs(D, exist_ok=True)
    shot = S07.S
    sc = opus_lib.reset(res=SIZE, spp=128, bounces=5)
    sc.frame_start, sc.frame_end = shot.f0, shot.f1
    shot.scene = sc
    shot.args = []
    S07.build(shot)
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "chains" in o)
    sc.render.use_motion_blur = False
    layer = sc.view_layers[0]
    layer.use_pass_normal = True
    shoot("final", f)

    dry()
    flatlight()
    grey = clay()
    peel.pass_setup(rig)
    peel.pass_set(rig, "clay")
    layer.material_override = grey
    shoot("clay", f)

    lines = wire()
    paper = next(n for n in tree(world()).nodes if n.type == "BACKGROUND")
    put(paper.inputs[0], (0.93, 0.89, 0.82, 1))
    put(paper.inputs[1], 1.0)
    layer.material_override = None
    rewire(rig, (lines, grey))
    peel.pass_set(rig, "wire")
    shoot("wire", f)
    _ = subprocess.run([PYTHON, "-m", "blender.shots.S32_pic_ink", str(f)], check=False)

main()
