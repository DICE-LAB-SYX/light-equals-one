from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import NamedTuple

from blender.lib.opus_lib import new_mat
from blender.shots import crowd_maps, crowd_people as people
from blender.shots.crowd_maps import AZ, E0, E1, RES, SIZE, Track
from blender.shots.crowd_people import colour, dial, grey, lerp, mul, step
from blender.shots.ndsl import G, X
from common.bl import driver, fill, material_cycles, put, scene, scene_cycles, tree, world, world_cycles
from common.kinds import F32, F64, Point, xyz

import bpy
import numpy as np


def sand_mat(flatp: str, x0: float, y0: float, glow: str, ext: float = 256.0) -> bpy.types.Material:
    """one material for the near mesh and the plain behind it. The picture of the sand repeats every 41 m far away,
    where nobody can tell"""
    m, nt, out = new_mat("c_sand")
    g = G(nt)
    p = g.geo("Position")
    s = SIZE * RES
    uv = g.xyz((p.x - x0) / s, (p.y - y0) / s, 0.0)
    px = g.cam("View Distance") / dial(g, "fpx")
    h = g.image(flatp, uv, "Color", interp="Cubic", ext="REPEAT").x
    far = step(g, g.cam("View Distance"), 24.0, 70.0)
    wide = g.noise(g.xyz(p.x * 0.6, p.y, 0.0), 0.045, 2.0, 0.5)
    h = h + (wide - 0.5) * 0.030 * far + (wide - 0.5) * 0.012
    lv = (1.0 - dial(g, "wet")) * -0.03
    w = step(g, h, lv + 0.0010, lv - 0.0012)
    damp = step(g, h, lv + 0.034, lv + 0.004)
    q = g.xyz(p.x, p.y, 0.0)
    n1 = g.noise(q, 2.3, 4.0, 0.6)
    n2 = g.noise(q, 33.0, 3.0, 0.6)
    _ = g.noise(q, 0.42, 3.0, 0.55)
    dry = lerp(g, (0.355, 0.315, 0.262), (0.560, 0.520, 0.452), step(g, n1, 0.36, 0.66))
    dry = mul(g=g, a=dry, b=grey(g, 1.0 + (n2 - 0.5) * 0.55 * step(g, 0.03 / px, 1.0, 3.0)))
    salt = step(g, h, lv + 0.016, lv + 0.032) * step(g, n1 + (n2 - 0.5) * 0.5, 0.40, 0.62)
    dry = lerp(g, dry, (0.74, 0.71, 0.655), salt * 0.80)
    wetc = mul(g, dry, (0.27, 0.250, 0.235))
    bed = lerp(g, (0.085, 0.074, 0.062), (0.150, 0.132, 0.110), n1)
    col = lerp(g, lerp(g, dry, wetc, damp), bed, w)
    line = step(g, h, lv + 0.0002, lv + 0.0022) * step(g, h, lv + 0.0056, lv + 0.0026)
    col = lerp(g, col, (0.62, 0.59, 0.54), line * step(g, n2, 0.44, 0.62) * 0.55)
    # relief: sand from the picture, water nearly flat with long low waves that waver the far end of a reflection
    bs = g.node("ShaderNodeBump")
    put(bs.inputs["Distance"], 1.0)
    put(bs.inputs["Strength"], 1.0)
    fade = step(g, 0.05 / px, 0.8, 3.0)
    g.put(bs.inputs["Height"], g.max(h, lv) * fade + (n2 - 0.5) * 0.0011 * fade * (1.0 - w))
    dr = dial(g, "drift")
    wv = g.noise(g.xyz(p.x * 2.1, p.y * 5.2 + dr * 1.3, dr * 0.9), 1.0, 3.0, 0.5) * 0.0030 + g.noise(
        p=g.xyz(p.x * 7.0 + dr, p.y * 17.0, dr * 1.7), scale=1.0, detail=2.0, rough=0.5
    ) * 0.00045 * step(g, 0.06 / px, 0.8, 3.0)
    bw = g.node("ShaderNodeBump")
    put(bw.inputs["Distance"], 1.0)
    put(bw.inputs["Strength"], 1.0)
    g.put(bw.inputs["Height"], wv)
    geo = nt.nodes.new("ShaderNodeNewGeometry").outputs
    c = g.abs(g.dot(X(g, geo["Normal"]), X(g, geo["Incoming"])))
    mir = g.exp(c * -2.7) * 0.96
    gl = g.node("ShaderNodeBsdfGlossy")
    g.put(gl.inputs["Roughness"], 0.035 + far * 0.05)
    g.put(gl.inputs["Color"], (0.97, 0.98, 1.0))
    _ = nt.links.new(bw.outputs[0], gl.inputs["Normal"])
    gd = g.node("ShaderNodeBsdfGlossy")
    put(gd.inputs["Roughness"], 0.27)
    g.put(gd.inputs["Color"], (1.0, 0.97, 0.93))
    _ = nt.links.new(bs.outputs[0], gd.inputs["Normal"])
    df = g.node("ShaderNodeBsdfDiffuse")
    g.put(df.inputs["Color"], col)
    _ = nt.links.new(bs.outputs[0], df.inputs["Normal"])
    e = (
        g.image(glow, g.xyz(p.x / (2 * ext) + 0.5, p.y / (2 * ext) + 0.5, 0.0), "Color", interp="Cubic", ext="CLIP").x
        * (people.POWER / math.pi)
        * dial(g, "lamp")
        * dial(g, "glow")
    )
    em = g.emission(mul(g, mul(g, col, people.WARM), grey(g, e)), 1.0)
    base = g.addsh(X(g, df.outputs[0]), em)
    s1 = g.mixsh((damp * 0.42 + 0.10) * mir, base, X(g, gd.outputs[0]))
    s2 = g.mixsh(w * mir, s1, X(g, gl.outputs[0]))
    material_cycles(m).emission_sampling = "NONE"
    people.through_air(nt, out, s2.s)
    return m

def ground(
    cam_xy: tuple[float, float],
    x0: float,
    y0: float,
    walkers: Sequence[Track],
    lamps: F64,
    seed: int = 7,
    hill: Callable[[F64, F64], F64] | None = None,
    fov: float = 62.0,
    dmin: float = 1.2,
    dmax: float = 60.0,
    rows: int = 880,
    cols: int = 1150,
    name: str = "FLAT",
) -> list[bpy.types.Object]:
    """near ground as a fan of vertices that is dense where the lens is close, the sand of the height picture on it,
    water where the sand is lower; a wide plain behind. hill(x,y): the shape of the land"""
    p = crowd_maps.flat_file(x0, y0, seed, walkers)
    hs: F32 = np.load(p[:-4] + ".npy", mmap_mode="r")
    gl = crowd_maps.glow_map(lamps)
    mt = sand_mat(p, x0, y0, gl)

    def hz(x: F64, y: F64) -> F64:
        return 0 * x if hill is None else hill(x, y)

    d = 1 / np.linspace(1 / dmin, 1 / dmax, rows)
    a = np.radians(np.linspace(-fov / 2, fov / 2, cols))
    ds, a_all = np.meshgrid(d, np.tan(a), indexing="ij")
    xs = cam_xy[0] + ds * a_all
    ys = cam_xy[1] + ds
    i = np.clip((xs - x0) / RES - 0.5, 0, SIZE - 2)
    j = np.clip((ys - y0) / RES - 0.5, 0, SIZE - 2)
    i0, j0 = i.astype(int), j.astype(int)
    u, v = i - i0, j - j0
    h = (hs[j0, i0] * (1 - u) + hs[j0, i0 + 1] * u) * (1 - v) + (hs[j0 + 1, i0] * (1 - u) + hs[j0 + 1, i0 + 1] * u) * v
    inside = (
        np.clip((SIZE * RES - (xs - x0)) / 1.5, 0, 1)
        * np.clip((xs - x0) / 1.5, 0, 1)
        * np.clip((SIZE * RES - (ys - y0)) / 3, 0, 1)
        * np.clip((dmax - ds) / 6, 0, 1)
    )
    h = np.maximum(h, 0.0) * inside
    vs = np.stack([xs, ys, hz(xs, ys) + h], -1).reshape(-1, 3).astype(np.float32)
    r, c = rows, cols
    k = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None]).ravel()
    fs = np.stack([k, k + 1, k + c + 1, k + c], 1).astype(np.int32)
    me_ = bpy.data.meshes.new(name)
    me_.vertices.add(len(vs))
    fill(me_.vertices, "co", vs.ravel())
    me_.loops.add(fs.size)
    fill(me_.loops, "vertex_index", fs.ravel())
    me_.polygons.add(len(fs))
    fill(me_.polygons, "loop_start", np.arange(len(fs), dtype=np.int32) * 4)
    fill(me_.polygons, "use_smooth", np.ones(len(fs), bool))
    me_.materials.append(mt)
    me_.update()
    o = bpy.data.objects.new(name, me_)
    scene().collection.objects.link(o)
    # the plain: everything outside the fan, a little lower at the seam
    gx: F64 = np.r_[-2600, -900, np.linspace(-320, 320, 161), 900, 2600]
    gy: F64 = np.r_[-1500, -300, np.linspace(-60, 320, 96), 900, 2600]
    xs, ys = np.meshgrid(gx, gy)
    vs = np.stack([xs, ys, hz(xs, ys) - 0.012], -1).reshape(-1, 3)
    w = len(gx)
    k = (np.arange(len(gy) - 1)[:, None] * w + np.arange(w - 1)[None]).ravel()
    fs = np.stack([k, k + 1, k + w + 1, k + w], 1)
    c_ = vs[fs].mean(1)
    dd = c_[:, 1] - cam_xy[1]
    ins = (
        (dd > dmin + 4)
        & (dd < dmax - 6)
        & (np.abs(c_[:, 0] - cam_xy[0]) < np.maximum(0, dd - 4) * math.tan(math.radians(fov / 2)) - 4)
    )
    fs = fs[~ins] if hill is None else fs
    me2 = bpy.data.meshes.new(name + "_wide")
    me2.from_pydata([xyz(q) for q in vs], [], [tuple(int(e) for e in f) for f in fs])
    me2.materials.append(mt)
    fill(me2.polygons, "use_smooth", np.ones(len(fs), bool))
    o2 = bpy.data.objects.new(name + "_wide", me2)
    scene().collection.objects.link(o2)
    return [o, o2]

class Weather(NamedTuple):
    """How the sky is on a frame: how far the dusk has risen, how bright the sky is, fog 1/m, dusk of the air 0..1."""

    f: int
    tide: float
    light: float
    fog: float
    dusk: float

def heaven(
    keys: Sequence[Weather],
    ivory: tuple[Point, Point] = ((0.80, 0.76, 0.70), (0.90, 0.865, 0.80)),
    up: float = 0.0,
    gain: float = 1.0,
) -> bpy.types.ShaderNodeTree:
    """The first beat still has the white of the paper; the
    dusk rises into it from the horizon like ink in water.
    up: degrees by which the bands of the sky are lifted (a hill in front), gain: brightness of the picture of the
    sky. Fills the dials of people.ctl(); lens and reflections see the picture of the sky, all other rays a soft
    light that is stronger from the side of the afterglow"""
    c = people.ctl()
    nt = tree(world())
    nt.nodes.clear()
    g = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    d = g.norm(g.tc("Generated"))
    x, y, z = d.x, d.y, d.z
    t = nt.nodes.new("ShaderNodeValue")
    t.label = "tide"
    ts = X(g, t.outputs[0])
    n = g.noise(g.xyz(x * 1.5, y * 1.5, z * 6.5), 1.7, 8.0, 0.66)
    e = z + (n - 0.5) * 0.62
    dark = step(g, ts + 0.10 - e, 0.0, 0.36)
    az = g.atan2(x, y) * (180 / math.pi)
    el = g.asin(g.max(g.min(z, 1.0), -1.0)) * (180 / math.pi) - up
    uv = g.xyz(
        x=g.max(g.min((az + AZ) / (2 * AZ), 0.9995), 0.0005), y=g.max(g.min((el - E0) / (E1 - E0), 0.999), 0.001), z=0.0
    )
    sk = g.image(crowd_maps.sky_file(), uv, "Color", interp="Cubic", ext="EXTEND") * float(gain)
    # ring: thousands of lamps low on every side, as a soft band of light for everything but the lens and the water
    pap = lerp(g, ivory[0], ivory[1], step(g, z, 0.0, 0.9))
    see = lerp(g, pap, sk, dark * 0.99)
    lp = nt.nodes.new("ShaderNodeLightPath").outputs
    cam = g.max(X(g, lp["Is Camera Ray"]), X(g, lp["Is Glossy Ray"]))
    amb = colour(g, "skyc") * (dial(g, "sky") * (0.72 + 0.75 * step(g, y, -0.2, 1.0) * step(g, z, 0.75, -0.05)))
    ring = g.exp(g.pow((el + up - 2.0) * (1 / 7.5), 2.0) * -1.0)
    amb = amb + g.xyz(*people.SOFT) * (ring * dial(g, "ring") * dial(g, "lamp") * 1.15)
    g.put(bg.inputs[0], lerp(g, amb, see, cam))
    _ = nt.links.new(bg.outputs[0], o.inputs[0])
    world_cycles(world()).sampling_method = "NONE"
    scene_cycles(scene()).sample_clamp_direct = 6.0  # no sparks of the lamps on the film of water

    def between(a: Point, b: Point, u: float) -> list[float]:
        return [p + (q - p) * u for p, q in zip(a, b)]

    for f, tide, light, fog, dk in keys:
        c["ring"] = float(dk)
        _ = c.keyframe_insert('["ring"]', frame=f)
        put(t.outputs[0], tide)
        _ = t.outputs[0].keyframe_insert("default_value", frame=f)
        c["sky"] = float(light)
        c["fog"] = float(fog)
        c["skyc"] = between((0.98, 0.95, 0.88), (0.56, 0.63, 0.80), dk)
        c["fogc"] = between((0.80, 0.76, 0.70), (0.235, 0.165, 0.115), dk)
        c["fogt"] = between((0.82, 0.785, 0.725), (0.092, 0.077, 0.078), dk)
        for k in ("sky", "fog", "skyc", "fogc", "fogt"):
            _ = c.keyframe_insert(f'["{k}"]', frame=f)
    c["drift"] = 0.0
    dv = driver(c, '["drift"]')
    dv.expression = "frame/24"
    return nt
