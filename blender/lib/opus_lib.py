from __future__ import annotations

from collections.abc import Callable, MutableSequence, Sequence
import itertools
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Final, Literal, NamedTuple, cast

from blender.lib import gpuslot, lean
from common import bl
from common.bl import (
    Setting,
    Struct,
    area_lamp,
    cycles_preferences,
    driver,
    mesh,
    picked,
    put,
    scene,
    scene_cycles,
    setup,
    spot_lamp,
    sun_lamp,
    tree,
)
from common.kinds import Point, Vec, xyz
from common.say import say

import bmesh
import bpy
from mathutils import Quaternion, Vector

type Colour = str | Sequence[float]
type Rgba = tuple[float, float, float, float]

# half as many paths under way at a time: .8 GB less on the card, the same speed and the same picture
_ = os.environ.setdefault("CYCLES_CONCURRENT_STATES_FACTOR", ".5")
gpuslot.hook()  # one graphics card, several workers

FPS: Final[int] = 24
BAR: Final[float] = 45.0
BEAT: Final[float] = 11.25
F0: Final[float] = 24.0
FILM_END: Final[int] = 3218

def bar(n: int, beat: float = 1.0) -> float:
    return F0 + BAR * (n - 1) + BEAT * (beat - 1)

PAL: Final[dict[str, str]] = {
    "ivory": "#F6E9E3",
    "paper": "#F0EEE6",
    "cream": "#E8D3C9",
    "clay": "#D97757",
    "orange": "#E05A24",
    "ember": "#D4552A",
    "rust": "#92422A",
    "deep": "#5A1E10",
    "gold": "#D9A860",
    "brass": "#A8742F",
    "ink": "#211514",
    "night": "#0B0807",
    "white": "#FFFFFF",
    "sun": "#FFD9A8",
    "warm": "#FFB27A",
    "cool": "#8FA6C8",
}

def lin(h: Colour, a: float = 1.0) -> Rgba:
    if not isinstance(h, str):
        return h[0], h[1], h[2], h[3] if len(h) == 4 else a
    h = PAL.get(h, h).lstrip("#")
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    red, green, blue = ((x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c)
    return red, green, blue, a

def rgb(h: Colour) -> Point:
    return lin(h)[:3]

def args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

def reset(
    res: tuple[int, int] = (2560, 1440),
    engine: str = "CYCLES",
    spp: int = 96,
    transparent: bool = False,
    bounces: int = 6,
    vol_bounces: int = 0,
    mblur: bool = False,
    shutter: float = 0.5,
    film_exposure: float = 1.0,
    seed: int = 0,
) -> bpy.types.Scene:
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    s = scene()
    r = s.render
    _ = setup(r, engine=engine)
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = 100
    r.fps = FPS
    s.frame_start, s.frame_end = 0, FILM_END
    r.film_transparent = transparent
    r.use_motion_blur = mblur
    r.motion_blur_shutter = shutter
    r.use_persistent_data = True
    if engine == "CYCLES":
        p = cycles_preferences()
        p.compute_device_type = "OPTIX"
        p.get_devices()
        for d in p.devices:
            d.use = d.type == "OPTIX"
        c = scene_cycles(s)
        c.device = "GPU"
        c.samples = spp
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.adaptive_min_samples = int(os.environ.get("ADAPT_MIN", "0"))
        c.use_denoising = True
        c.denoiser = "OPTIX"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.max_bounces = bounces
        c.diffuse_bounces = 3
        c.glossy_bounces = 4
        c.transmission_bounces = 6
        c.transparent_max_bounces = 24
        c.volume_bounces = vol_bounces
        c.sample_clamp_indirect = 6
        c.caustics_reflective = False
        c.caustics_refractive = False
        c.film_exposure = film_exposure
        c.seed = seed
        c.use_animated_seed = True
    w = bpy.data.worlds.new("World")
    s.world = w
    w.use_nodes = True
    bg = next(n for n in tree(w).nodes if n.type == "BACKGROUND")
    put(bg.inputs[0], (0, 0, 0, 1))
    put(bg.inputs[1], 1)
    return s

def world(color: Colour = "night", strength: float = 1.0) -> bpy.types.Node:
    bg = next(n for n in tree(bl.world()).nodes if n.type == "BACKGROUND")
    put(bg.inputs[0], lin(color))
    put(bg.inputs[1], strength)
    return bg

# ---------- node helpers ----------
def new_mat(name: str) -> tuple[bpy.types.Material, bpy.types.ShaderNodeTree, bpy.types.Node]:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, o

def add_node(nt: bpy.types.NodeTree, t: str, **kw: Setting) -> bpy.types.Node:
    n = nt.nodes.new(t)
    for k, v in kw.items():
        if k in n.inputs:
            put(n.inputs[k], v)
        else:
            setattr(n, k, v)
    return n

def connect(nt: bpy.types.NodeTree, a: bpy.types.NodeSocket, b: bpy.types.NodeSocket) -> None:
    _ = nt.links.new(a, b)

def emit(name: str, color: Colour = "sun", strength: float = 5.0) -> bpy.types.Material:
    m, nt, o = new_mat(name)
    e = add_node(nt, "ShaderNodeEmission")
    put(e.inputs["Color"], lin(color))
    put(e.inputs["Strength"], strength)
    connect(nt, e.outputs[0], o.inputs["Surface"])
    m["emit"] = e.name
    return m

def pbr(
    name: str,
    color: Colour = "ivory",
    rough: float = 0.5,
    metal: float = 0.0,
    bump: float = 0.0,
    bump_scale: float = 8.0,
    var: float = 0.0,
    coat: float = 0.0,
    emission: Colour | None = None,
    estr: float = 0.0,
    coords: str = "Object",
) -> bpy.types.Material:
    m, nt, o = new_mat(name)
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    put(b.inputs["Base Color"], lin(color))
    put(b.inputs["Roughness"], rough)
    put(b.inputs["Metallic"], metal)
    if coat:
        put(b.inputs["Coat Weight"], coat)
    if emission:
        put(b.inputs["Emission Color"], lin(emission))
        put(b.inputs["Emission Strength"], estr)
    if bump or var:
        tc = add_node(nt, "ShaderNodeTexCoord")
        no = add_node(nt, "ShaderNodeTexNoise")
        put(no.inputs["Scale"], bump_scale)
        put(no.inputs["Detail"], 9)
        put(no.inputs["Roughness"], 0.62)
        connect(nt, tc.outputs[coords], no.inputs["Vector"])
        if bump:
            bu = add_node(nt, "ShaderNodeBump")
            put(bu.inputs["Strength"], bump)
            connect(nt, no.outputs[0], bu.inputs["Height"])
            connect(nt, bu.outputs[0], b.inputs["Normal"])
        if var:
            mx = add_node(nt, "ShaderNodeMix", data_type="RGBA")
            c = lin(color)
            d = [x * (1 - var) for x in c[:3]] + [1]
            put(mx.inputs[6], d)
            put(mx.inputs[7], c)
            connect(nt, no.outputs[0], mx.inputs[0])
            connect(nt, mx.outputs[2], b.inputs["Base Color"])
    connect(nt, b.outputs[0], o.inputs["Surface"])
    return m

def fog(
    size: Point,
    loc: Point,
    density: float = 0.002,
    aniso: float = 0.5,
    color: Colour = "sun",
    ground: tuple[float, float] | None = None,
    noise_amt: float = 0.0,
    noise_scale: float = 0.01,
) -> bpy.types.Object:
    """Box of haze. ground=(density_bottom,density_top) gives a vertical falloff."""
    _ = bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    f = picked()
    f.scale = size
    f.name = "Fog"
    f.display_type = "WIRE"
    m, nt, o = new_mat("fog")
    v = add_node(nt, "ShaderNodeVolumePrincipled")
    put(v.inputs["Density"], density)
    put(v.inputs["Anisotropy"], aniso)
    put(v.inputs["Color"], lin(color))
    src: bpy.types.NodeSocket | None = None
    tc = add_node(nt, "ShaderNodeTexCoord")
    if ground:
        sp = add_node(nt, "ShaderNodeSeparateXYZ")
        mr = add_node(nt, "ShaderNodeMapRange")
        put(mr.inputs["To Min"], ground[0])
        put(mr.inputs["To Max"], ground[1])
        _ = setup(mr, interpolation_type="SMOOTHERSTEP")
        connect(nt, tc.outputs["Generated"], sp.inputs[0])
        connect(nt, sp.outputs[2], mr.inputs["Value"])
        src = mr.outputs[0]
    if noise_amt:
        no = add_node(nt, "ShaderNodeTexNoise")
        put(no.inputs["Scale"], noise_scale)
        put(no.inputs["Detail"], 5)
        geo = add_node(nt, "ShaderNodeNewGeometry")
        connect(nt, geo.outputs["Position"], no.inputs["Vector"])
        mr2 = add_node(nt, "ShaderNodeMapRange")
        put(mr2.inputs["From Min"], 0.3)
        put(mr2.inputs["From Max"], 0.7)
        put(mr2.inputs["To Min"], 1 - noise_amt)
        put(mr2.inputs["To Max"], 1 + noise_amt)
        connect(nt, no.outputs[0], mr2.inputs["Value"])
        mu = add_node(nt, "ShaderNodeMath", operation="MULTIPLY")
        put(mu.inputs[1], density)
        if src:
            connect(nt, src, mu.inputs[1])
        connect(nt, mr2.outputs[0], mu.inputs[0])
        src = mu.outputs[0]
    if src:
        connect(nt, src, v.inputs["Density"])
    connect(nt, v.outputs[0], o.inputs["Volume"])
    mesh(f).materials.append(m)
    return f

def ocean(
    size: float = 6000,
    strength: float = 0.18,
    scale: Point = (0.35, 0.9, 0.35),
    rough: float = 0.05,
    color: Rgba = (0.002, 0.002, 0.003, 1),
    speed: float = 0.004,
    z: float = 0.0,
) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    w = picked()
    w.name = "Ocean"
    m, nt, o = new_mat("ocean")
    b = add_node(nt, "ShaderNodeBsdfPrincipled")
    put(b.inputs["Base Color"], color)
    put(b.inputs["Roughness"], rough)
    tc = add_node(nt, "ShaderNodeNewGeometry")
    mp = add_node(nt, "ShaderNodeMapping")
    put(mp.inputs["Scale"], scale)
    n1 = add_node(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    put(n1.inputs["Scale"], 0.6)
    put(n1.inputs["Detail"], 8)
    d = driver(n1.inputs["W"], "default_value")
    d.expression = f"frame*{speed}"
    bm = add_node(nt, "ShaderNodeBump")
    put(bm.inputs["Strength"], strength)
    put(bm.inputs["Distance"], 0.6)
    connect(nt, tc.outputs["Position"], mp.inputs[0])
    connect(nt, mp.outputs[0], n1.inputs["Vector"])
    connect(nt, n1.outputs[0], bm.inputs["Height"])
    connect(nt, bm.outputs[0], b.inputs["Normal"])
    connect(nt, b.outputs[0], o.inputs["Surface"])
    mesh(w).materials.append(m)
    return w

# ---------- objects ----------
def obj(
    name: str,
    me: bpy.types.Mesh | bpy.types.Curve,
    mat: bpy.types.Material | None = None,
    loc: Vec = (0, 0, 0),
    rot: Point = (0, 0, 0),
    scale: Point = (1, 1, 1),
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    o.location = xyz(loc)
    o.rotation_euler = rot
    o.scale = scale
    if mat and mat.name not in [m.name for m in me.materials if m]:
        me.materials.append(mat)
    if parent:
        o.parent = parent
    return o

def empty(name: str = "E", loc: Vec = (0, 0, 0)) -> bpy.types.Object:
    o = bpy.data.objects.new(name, None)
    scene().collection.objects.link(o)
    o.location = xyz(loc)
    return o

def box(
    name: str,
    size: Point,
    mat: bpy.types.Material | None = None,
    loc: Vec = (0, 0, 0),
    rot: Point = (0, 0, 0),
    parent: bpy.types.Object | None = None,
    origin: str = "center",
) -> bpy.types.Object:
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=size, verts=list(bm.verts))
    if origin == "bottom":
        bmesh.ops.translate(bm, vec=(0, 0, size[2] / 2), verts=list(bm.verts))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return obj(name, me, mat, loc, rot, parent=parent)

def camera(
    loc: Vec,
    look: Vec | None = None,
    lens: float = 35,
    rot: Point | None = None,
    fstop: float | None = None,
    focus: float | None = None,
    clip: float = 20000,
    roll: float = 0.0,
) -> bpy.types.Object:
    c = bpy.data.cameras.new("Cam")
    o = bpy.data.objects.new("Cam", c)
    s = scene()
    s.collection.objects.link(o)
    s.camera = o
    c.lens = lens
    c.clip_end = clip
    c.clip_start = 0.05
    o.location = xyz(loc)
    if look is not None:
        o.rotation_mode = "QUATERNION"
        _ = aim(o, look, roll)
    elif rot:
        o.rotation_euler = rot
    if fstop:
        c.dof.use_dof = True
        c.dof.aperture_fstop = fstop
        c.dof.focus_distance = focus or 10
    return o

def aim(o: bpy.types.Object, target: Vec, roll: float = 0.0) -> Quaternion:
    d = Vector(xyz(target)) - o.location
    q = d.to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), roll)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = q
    return q

class Framing(NamedTuple):
    """Where the camera stands at frame f and what it looks at; lens None: as the camera has it."""

    f: float
    loc: Vec
    look: Vec
    lens: float | None = None
    roll: float = 0.0

class _Stop(NamedTuple):
    f: float
    loc: Vector
    look: Vector
    lens: float
    roll: float

def cam_path(cam: bpy.types.Object, keys: Sequence[Framing]) -> None:
    """Catmull-Rom through positions & targets, evaluated per frame and baked."""
    ks = sorted(keys, key=lambda k: k.f)
    f0, f1 = int(ks[0].f), math.ceil(ks[-1].f)

    def cr(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
        return 0.5 * (
            (2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u**3
        )

    data = bl.lens(cam)
    ps = [
        _Stop(k.f, Vector(xyz(k.loc)), Vector(xyz(k.look)), data.lens if k.lens is None else k.lens, k.roll) for k in ks
    ]
    prev: Quaternion | None = None
    for f in range(f0, f1 + 1):
        i = max(j for j in range(len(ps)) if ps[j].f <= f or j == 0)
        i = min(i, len(ps) - 2) if len(ps) > 1 else 0
        a, b = ps[i], ps[min(i + 1, len(ps) - 1)]
        z, c = ps[max(i - 1, 0)], ps[min(i + 2, len(ps) - 1)]
        u = 0 if b.f == a.f else max(0, min(1, (f - a.f) / (b.f - a.f)))
        loc = Vector([cr(z.loc[k], a.loc[k], b.loc[k], c.loc[k], u) for k in range(3)])
        tg = Vector([cr(z.look[k], a.look[k], b.look[k], c.look[k], u) for k in range(3)])
        cam.location = loc
        q = aim(cam, tg, cr(z.roll, a.roll, b.roll, c.roll, u))
        if prev and prev.dot(q) < 0:
            q.negate()
            cam.rotation_quaternion = q
        prev = q.copy()
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)
        data.lens = cr(z.lens, a.lens, b.lens, c.lens, u)
        _ = data.keyframe_insert("lens", frame=f)

def key(owner: Struct, path: str, keys: Sequence[tuple[float, Setting]], index: int = -1) -> None:
    for f, v in keys:
        if index >= 0:
            cast(MutableSequence[Setting], getattr(owner, path))[index] = v
        else:
            setattr(owner, path, v)
        _ = owner.keyframe_insert(path, frame=f, index=index)

def area(
    loc: Vec,
    look: Vec,
    size: float,
    power: float,
    color: Colour = "sun",
    shape: Literal["SQUARE", "RECTANGLE", "DISK", "ELLIPSE"] = "DISK",
) -> bpy.types.Object:
    o = bpy.data.objects.new("Area", bpy.data.lights.new("Area", "AREA"))
    ls = area_lamp(o)
    ls.energy = power
    ls.color = rgb(color)
    ls.shape = shape
    ls.size = size
    scene().collection.objects.link(o)
    o.location = xyz(loc)
    _ = aim(o, look)
    return o

def sun(rot: Point, power: float, color: Colour = "sun", angle: float = 0.01) -> bpy.types.Object:
    o = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    ls = sun_lamp(o)
    ls.energy = power
    ls.color = rgb(color)
    ls.angle = angle
    scene().collection.objects.link(o)
    o.rotation_euler = rot
    return o

def spot(
    loc: Vec,
    look: Vec,
    power: float,
    angle: float = 0.6,
    blend: float = 0.4,
    color: Colour = "sun",
    size: float = 0.5,
) -> bpy.types.Object:
    o = bpy.data.objects.new("Spot", bpy.data.lights.new("Spot", "SPOT"))
    ls = spot_lamp(o)
    ls.energy = power
    ls.color = rgb(color)
    ls.spot_size = angle
    ls.spot_blend = blend
    ls.shadow_soft_size = size
    scene().collection.objects.link(o)
    o.location = xyz(loc)
    _ = aim(o, look)
    return o

# ---------- the emblem: sun flower of the character sheet, two layers of 12 petals = 24 ----------
def petal_mesh(
    name: str = "petal",
    length: float = 1.0,
    r0: float = 0.22,
    width: float = 0.13,
    thick: float = 0.05,
    crease: float = 0.55,
    seg: int = 14,
    tip: float = 0.35,
) -> bpy.types.Mesh:
    """One petal lying along +Y from r0 to r0+length, facing +Z."""
    bm = bmesh.new()
    rows: list[list[bmesh.types.BMVert]] = []
    for i in range(seg + 1):
        u = i / seg
        w = (
            width
            * (math.sin(math.pi * min(1, u * 0.93 + 0.07)) ** 0.62)
            * (1 if u < 0.72 else 1 - (u - 0.72) / 0.28 * (1 - tip) * 0.9)
        )
        w = max(w, width * 0.02 if u > 0.98 else w)
        y = r0 + length * u
        ridge = thick * (1 + crease) * math.sin(math.pi * (0.12 + 0.80 * u))
        rows.append(
            [
                bm.verts.new((-w, y, 0)),
                bm.verts.new((-w * 0.55, y, ridge * 0.72)),
                bm.verts.new((0, y, ridge)),
                bm.verts.new((w * 0.55, y, ridge * 0.72)),
                bm.verts.new((w, y, 0)),
                bm.verts.new((0, y, -thick * 0.5)),
            ]
        )
    for a, b in itertools.pairwise(rows):
        for k in range(6):
            _ = bm.faces.new((a[k], a[(k + 1) % 6], b[(k + 1) % 6], b[k]))
    _ = bm.faces.new(rows[0][::-1])
    _ = bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me

def emblem(
    name: str = "Emblem",
    radius: float = 1.0,
    mat: bpy.types.Material | None = None,
    core: bpy.types.Material | None = None,
    n: int = 12,
    layers: int = 2,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """The sun flower facing +Z, returned as an empty with petals as children."""
    e = empty(name)
    me = petal_mesh(name + "_p", length=0.74 * radius, r0=0.24 * radius, width=0.150 * radius, thick=0.045 * radius)
    if mat:
        me.materials.append(mat)
    for item in range(layers):
        for i in range(n):
            o = obj(f"{name}_{item}_{i}", me, parent=e)
            o.rotation_euler = (0, 0, 2 * math.pi * (i + 0.5 * item) / n)
            o.location = (0, 0, -0.05 * radius * item)
            o.scale = (1, 1 if item == 0 else 0.93, 1)
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.25 * radius)
    c = picked()
    c.name = name + "_core"
    c.scale = (1, 1, 0.5)
    c.parent = e
    _ = bpy.ops.object.shade_smooth()
    if core or mat:
        mesh(c).materials.append(core or mat)
    if parent:
        e.parent = parent
    return e

# ---------- render ----------
def output(path: str, exr: bool = True) -> None:
    """exr: multilayer linear EXR with Combined, Depth and the AOV 'char' (1 on the heroine)."""
    sc = scene()
    r = sc.render
    os.makedirs(os.path.dirname(path), exist_ok=True)
    i = r.image_settings
    if exr:
        vl = sc.view_layers[0]
        vl.use_pass_z = True
        if "char" not in [a.name for a in vl.aovs]:
            a = vl.aovs.add()
            a.name = "char"
            a.type = "VALUE"
        i.media_type = "MULTI_LAYER_IMAGE"
        i.file_format = "OPEN_EXR_MULTILAYER"
        i.color_depth = "16"
        i.exr_codec = "DWAA"
    else:
        i.media_type = "IMAGE"
        i.file_format = "PNG"
        i.color_mode = "RGBA" if r.film_transparent else "RGB"
        i.color_depth = "8"
    r.filepath = path

def lod(s: bpy.types.Scene, limit: int = 650) -> list[bpy.types.SubsurfModifier]:
    """The heroine's render-time subdivision costs seconds of processor time per frame and cannot be seen when she is
    small: switched off below `limit` pixels per metre.
    Returns the modifiers it switched off (the caller switches them on again)."""
    c = s.camera
    out: list[bpy.types.SubsurfModifier] = []
    if c is None or bl.lens(c).type != "PERSP" or os.environ.get("NO_LOD"):
        return out
    k = bl.lens(c).lens / bl.lens(c).sensor_width * s.render.resolution_x * s.render.resolution_percentage / 100
    cs = c.matrix_world.translation
    for r in s.objects:
        if r.type != "ARMATURE" or "chains" not in r:
            continue
        bones = bl.pose(r).bones
        ps = [
            r.matrix_world @ bones[n].head
            for n in ("head", "hips", "hand.L", "hand.R", "foot.L", "foot.R")
            if n in bones
        ]
        if ps and k / max(1e-3, min((q - cs).length for q in ps)) < limit:
            for o in s.objects:
                if o.parent is r and o.type == "MESH":
                    for m in o.modifiers:
                        if isinstance(m, bpy.types.SubsurfModifier) and m.show_render:
                            m.show_render = False
                            out.append(m)
    return out

def picture_size(p: str) -> tuple[int, int] | None:
    """(width, height) of an EXR or PNG from its first bytes, None if it cannot be read"""
    try:
        with Path(p).open("rb") as f:
            b = f.read(65536)
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">2I", b[16:24])
            return w, h
        if b[:4] != b"\x76\x2f\x31\x01":
            return None
        i = 8
        while b[i]:  # attributes: name 0, type 0, length, value ; the list ends with an empty name
            e = b.index(0, i)
            t = b.index(0, e + 1)
            n: int = struct.unpack("<i", b[t + 1 : t + 5])[0]
            if b[i:e] == b"dataWindow":
                x0, y0, x1, y1 = struct.unpack("<4i", b[t + 5 : t + 21])
                return x1 - x0 + 1, y1 - y0 + 1
            i = t + 5 + n
    except (OSError, ValueError, IndexError, struct.error):
        pass
    return None

def finished(p: str, size: tuple[int, int] | None = None) -> bool:
    """is this picture there, in the size that is to be rendered now? A half-size preview (--pct 50) in the same folder
    does not count for the full-size render, so the same command without --pct replaces it and can still be resumed.
    size: (width, height), default: what the scene is set to"""
    if not os.path.exists(p) or os.path.getsize(p) <= 1000:
        return False
    r = scene().render
    return picture_size(p) == (
        size or (r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100)
    )

# functions (frame) that must run after the frame change and before the picture
PRE: Final[list[Callable[[int], None]]] = []
# functions (frame) that are told when a picture is on the disk (or was there already): the particle layer follows them
# (layers.py)
DONE: Final[list[Callable[[int], None]]] = []

def render_frames(outdir: str, frames: Sequence[int], exr: bool = True, skip: bool = True) -> None:
    """Render global film frames to outdir/%04d.exr ; resumable: pictures that are there in the right size are left
    alone."""
    s = scene()
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    n = 0
    ext = "exr" if exr else "png"
    for f in frames:
        p = os.path.join(outdir, f"{f:04d}.{ext}")
        if skip and finished(p):
            for d in DONE:
                d(f)
            continue
        s.frame_set(f)
        for h in PRE:
            h(f)
        output(p, exr)
        lean.prepare(s, frames)
        lean.frame(s, f)
        t = time.time()
        coarse = lod(s)
        _ = bpy.ops.render.render(write_still=True)
        lean.done()
        n += 1
        for m in coarse:
            m.show_render = True
        for d in DONE:
            d(f)
        say(f"FRAME {f} {time.time() - t:.2f}s avg {(time.time() - t0) / n:.2f}s")

def shoot() -> None:
    """frame, path and size are set: take the picture, with everything lean.py leaves out (for scripts that have a loop
    of their own)"""
    s = scene()
    f = s.frame_current
    lean.prepare(s, (f,))
    lean.frame(s, f)
    _ = bpy.ops.render.render(write_still=True)
    lean.done()
