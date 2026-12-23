from __future__ import annotations

from collections.abc import Callable
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Final

from blender.lib import opus_lib
from blender.lib.shot import R, Shot
from blender.shots import (
    cosmos,
    cosmos_stars,
    empire,
    empire_base,
    empire_terrace,
    finale,
    offer,
    page,
    page_draw,
    pull,
)
from common import bl
from common.bl import lamp, put, scene, scene_cycles, setup, tree
from common.kinds import Vec, xyz
from common.paths import PYTHON
from common.say import say

import bpy
from mathutils import Quaternion, Vector
import numpy as np

# what runs before a frame is rendered
type Pre = Callable[[int], None]

S: Final[Shot] = Shot("S30", pull.F0, pull.F1, full=True, spp=64)
A_: Final[list[str]] = opus_lib.args()
# width of the picture; FILM_W=2560 or 3840 for a larger one
WIDTH: Final[int] = int(os.environ.get("FILM_W", "1920"))

# ================================================================= level A: the city
# metres, origin = the floor under her feet
def shift_empire(h: empire.City, z: float = -400.0) -> None:
    """the city is built round CC; for the macro start it has to sit with her terrace at the origin (float precision)"""
    h.sea.location.z += z
    h.shade.location.z += z
    g = bpy.data.node_groups["EmpireAir"]
    for n in list(g.nodes):
        if n.type == "SEPXYZ" and (s := bl.source(n.inputs[0])) and bl.node_of(s).type == "NEW_GEOMETRY":
            a = setup(g.nodes.new("ShaderNodeVectorMath"), operation="ADD")
            put(a.inputs[1], (0, 0, -z))
            _ = g.links.new(s, a.inputs[0])
            _ = g.links.new(a.outputs[0], n.inputs[0])

def cam_world(cam: bpy.types.Object, f: int, target: Vec, unit: float = 1.0, up: float = 0.0) -> None:
    d = pull.dist(f) * unit * pull.over(f)
    q = Quaternion((1, 0, 0), math.radians(pull.tilt(f))) @ Quaternion((0, 0, 1), pull.roll(f))
    cam.rotation_mode = "QUATERNION"
    cam.location = Vector(xyz(target)) + Vector((0, 0, up)) + q @ Vector((0, 0, d))
    cam.rotation_quaternion = q

def keycam(cam: bpy.types.Object, f: int, prev: Quaternion | None) -> Quaternion:
    q = cam.rotation_quaternion.copy()
    if prev and prev.dot(q) < 0:
        q.negate()
        cam.rotation_quaternion = q
    bl.lens(cam).lens = pull.lens(f)
    _ = cam.keyframe_insert("location", frame=f)
    _ = cam.keyframe_insert("rotation_quaternion", frame=f)
    _ = bl.lens(cam).keyframe_insert("lens", frame=f)
    return q

def new_cam(lens: float, near: float, far: float) -> bpy.types.Object:
    c = bpy.data.cameras.new("Pull")
    o = bpy.data.objects.new("Pull", c)
    scene().collection.objects.link(o)
    scene().camera = o
    c.lens = lens
    c.clip_start = near
    c.clip_end = far
    return o

def haze(f: int) -> float:
    """optical depth of a layer of air 900 m thick instead of the endless one the flight shot needs"""
    h = pull.dist(f) + 400
    return (0.80 - 0.34 * pull.ss(2846, 2866, f)) * min(1.0, 900 / h)

def city() -> empire.City:
    """the empire in the late sun, her terrace at the origin"""
    empire_base.settle(0.0, 0.0, -400.0)
    h = empire.empire(window=False, front=False)
    h.shade.hide_render = True
    shift_empire(h)
    lamp(h.sun).color = (1.0, 0.70, 0.38)
    lamp(h.sun).energy *= 1.06
    # (the seed head round her podium lies in the floor itself, flora_inlay.heart, the same in every shot)
    # from high above the broad patches in the water would read as camouflage
    for n in tree(bpy.data.materials["emp_sea"]).nodes:
        if (
            n.type == "MIX"
            and bl.exact(n, bpy.types.ShaderNodeMix).data_type == "RGBA"
            and (s := bl.source(n.inputs[0]))
            and bl.node_of(s).type == "MAP_RANGE"
            and not n.inputs[6].links
            and not n.inputs[7].links
        ):
            c = xyz(bl.vector(n.inputs[6]))
            put(n.inputs[7], (*(q * 1.38 for q in c), 1))
            put(n.inputs[6], (*(q * 1.08 for q in c), 1))
            break
    return h

def build_a(sc: bpy.types.Scene, frames: list[int]) -> Pre:
    _ = city()
    if min(frames) <= 2880:
        _ = empire_terrace.silk("s30_pen", min(frames), min(max(frames), 2880))  # from higher up nobody can see them
    near = min(frames) <= 2850
    p = offer.stage(S, min(frames), max(frames)) if near else None
    t0 = p.palm if p else Vector((0, 0, 1.0))
    cam = new_cam(pull.LENS, 0.01, 3e5)
    prev: Quaternion | None = None

    # the petal stays the middle of the picture while she lifts it
    def tgt(f: int) -> Vector:
        return t0.lerp(p.target(f), pull.ss(2776, 2788, f)) if p and f <= 2840 else t0

    for f in range(min(frames) - 1, max(frames) + 2):
        k = pull.ss(2794, 2836, f)
        cam_world(cam, f, tgt(f).lerp(Vector((0, 0, 1.0)), k))
        prev = keycam(cam, f, prev)
        c = empire_base.ctl()
        c["haze"] = float(haze(f))
        _ = c.keyframe_insert('["haze"]', frame=f)
        c["lights"] = float(1 + 3.2 * pull.kick(f) * pull.ss(2818, 2836, f))
        _ = c.keyframe_insert('["lights"]', frame=f)  # the windows of the city pulse with the drum
    if max(frames) >= 2866:
        for d in cosmos.decks(1000.0):
            d.location.z = -400.0
        for f in range(min(frames) - 1, max(frames) + 2):
            cosmos.set_sun(pull.sun(f), frame=f)
        cosmos.ctl()["t"] = 2.0
    # the shallow focus of the macro runs on, from the petal to her face, and dies out with the distance
    if min(frames) < 2822:
        d = bl.lens(cam).dof
        d.use_dof = True
        d.aperture_fstop = 5.0
        face = Vector((0, -0.10, 1.56))
        for f in range(min(frames) - 1, min(max(frames) + 2, 2826)):
            sc.frame_set(f)
            a = pull.dist(f)
            b = (cam.location - face).dot(pull.axis(f))
            d.focus_distance = max(0.02, a + (b - a) * pull.ss(2784, 2797, f))
            _ = d.keyframe_insert("focus_distance", frame=f)
        if max(frames) > 2820:
            _ = d.keyframe_insert("use_dof", frame=2820)
            d.use_dof = False
            _ = d.keyframe_insert("use_dof", frame=2821)
    sc.render.use_motion_blur = True
    scene_cycles(sc).samples = S.spp

    def pre(f: int) -> None:
        # while we can see her face it stays a clean drawing
        sc.render.motion_blur_shutter = pull.shutter(f) - 0.27 * pull.ss(2787, 2794, f) * (1 - pull.ss(2812, 2822, f))

    return pre

# ================================================================= level B: the globe, kilometres
DECAL: Final[str] = R + "/blender/shots/_cache/s30_empire.exr"

def build_b(sc: bpy.types.Scene, frames: list[int]) -> Pre:
    w = bpy.data.worlds.new("space")
    sc.world = w
    w.use_nodes = True
    put(next(n for n in tree(w).nodes if n.type == "BACKGROUND").inputs[1], 0)
    sc.render.film_transparent = True
    _ = cosmos.globe(1.0, DECAL if os.path.exists(DECAL) else None, half=2.4)
    _ = cosmos.decks(1.0)
    _ = cosmos.air(1.0)
    cam = new_cam(pull.LENS, 0.02, 3e8)
    prev: Quaternion | None = None
    for f in range(min(frames) - 1, max(frames) + 2):
        cam_world(cam, f, (0, 0, 0), unit=0.001, up=0.4)
        prev = keycam(cam, f, prev)
        cosmos.set_sun(pull.sun(f), frame=f)
    cosmos.ctl()["t"] = 2.0
    sc.render.use_motion_blur = True
    scene_cycles(sc).samples = S.count("--sppb", max(24, S.spp * 5 // 2))
    scene_cycles(sc).max_bounces = 0
    # everything glows by itself, so a ray costs next to nothing: many of them, for the long exposure
    scene_cycles(sc).use_denoising = False
    c = sc.render.motion_blur_shutter_curve.curves[0]
    # the shutter opens and closes slowly, a bell 1.733 times as wide as the plain exposure it replaces (the same as
    # cosmos_stars.bell)
    ps = [(x, math.exp(-0.5 * ((x - 0.5) / 0.1665) ** 2)) for x in np.linspace(0, 1, 13).tolist()]
    while len(c.points) < len(ps):
        _ = c.points.new(0.5, 0.5)
    for q, (x, y) in zip(c.points, ps, strict=True):
        q.location = (x, y)
        q.handle_type = "AUTO"
    sc.render.motion_blur_shutter_curve.update()

    def pre(f: int) -> None:
        k = 1 - pull.ss(2944, 2956, f)
        sc.render.motion_blur_shutter = pull.shutter(f) * (1 + 0.733 * k)

    return pre

# ================================================================= level C: ink, sheet, desk
def build_c(sc: bpy.types.Scene, frames: list[int]) -> Pre:
    rw, rh = WIDTH, WIDTH * 9 // 16
    p = page.Page(res=(rw, rh), k=1.5 * 2560 / rw)
    _ = p.petal(*page.PETAL)
    e = finale.END
    bl.lens(p.cam).lens = e.lens
    scene_cycles(sc).samples = S.spp
    warm = lamp(p.lamp).color[:]
    for f in frames:
        # in space the stars shine (cosmos_stars.py draws their light) and the lamp is out; while the drawing turns up
        # the lamp takes over and the stars go back to being blank paper
        x, y, on, _ = finale.cursor(3039)
        v = pull.ss(3006, 3022, f)
        p.cursor(x, y, on * v if v > 0.02 else 0, frame=f)
        p.dial["star"] = 0.0
        p.dial["rel"] = pull.ss(2998, 3012, f)
        p.dial["pen"] = float(v)
        for dial in ("star", "rel", "pen"):
            _ = p.dial.keyframe_insert(f'["{dial}"]', frame=f)
        k = cosmos_stars.lamp(f)
        for item in (p.lamp, p.night):
            lamp(item).energy = bl.noted(item, "e") * k
            _ = lamp(item).keyframe_insert("energy", frame=f)
        p.lamp["c"] = warm
        w_ = min(1.0, max(0.0, k)) ** 0.6
        lamp(p.lamp).color = [a + (b - a) * w_ for a, b in zip((1.0, 0.60, 0.27), warm, strict=True)]
        _ = lamp(p.lamp).keyframe_insert("color", frame=f)  # a filament that is still warming up glows orange first
    page.hold(p.cur, p.dial)

    def pre(f: int) -> None:
        # the last metres are rendered at master size, so that nothing changes when S31 takes over the resting picture
        big = f >= 3018
        sc.render.resolution_x, sc.render.resolution_y = (3840, 2160) if big else (rw, rh)
        q = sc.render.resolution_percentage / 100
        p.resize(int(5760 * max(q, 0.34)) if big else 3840, int(3240 * max(q, 0.34)) if big else 2160)
        k = pull.ss(3010, 3038.6, f)
        w = pull.page_width(f) * pull.over(f)
        p.look(
            cx=page_draw.EMB[0] + (e.cx - page_draw.EMB[0]) * k,
            cy=page_draw.EMB[1] + (e.cy - page_draw.EMB[1]) * k,
            width=w,
            tilt=e.tilt * pull.ss(3004, 3038.6, f),
            roll=pull.page_roll(f),
        )
        p.ink()

    return pre

# ================================================================= runner
BUILD: Final[dict[str, Callable[[bpy.types.Scene, list[int]], Pre]]] = {"A": build_a, "B": build_b, "C": build_c}

def size(n: str, f: int, pct: int) -> tuple[int, int]:
    """picture size of level n on frame f, so that a half-size preview is not taken for the finished frame"""
    w, h = (3840, 2160) if n == "C" and f >= 3018 else (WIDTH, WIDTH * 9 // 16)
    return w * pct // 100, h * pct // 100

def level(n: str, frames: list[int], d: str, pct: int, skip: bool) -> None:
    todo = [
        f
        for f in frames
        if n in cosmos_stars.need(f) and not (skip and opus_lib.finished(f"{d}/_{n}/{f:04d}.exr", size(n, f, pct)))
    ]
    if not todo:
        return
    t = time.time()
    sc = opus_lib.reset(res=(WIDTH, WIDTH * 9 // 16), spp=S.spp)
    sc.frame_start, sc.frame_end = pull.F0, pull.F1
    S.scene = sc
    pre = BUILD[n](sc, todo)
    sc.render.resolution_percentage = pct
    say(f"BUILD S30-{n} {time.time() - t:.1f}s, {len(todo)} frames")
    for f in todo:
        t = time.time()
        sc.frame_set(f)
        pre(f)
        opus_lib.output(f"{d}/_{n}/{f:04d}.exr")
        if n == "A":
            opus_lib.shoot()
        else:
            _ = bpy.ops.render.render(write_still=True)
        say(f"LEVEL {n} {f} {time.time() - t:.2f}s")

def compose(frames: list[int], d: str, out: str) -> None:
    """the three levels -> one picture each, with the light of the stars: done by the project's python
    (cosmos_stars.py)"""
    if frames:
        _ = subprocess.run([PYTHON, "-m", "blender.shots.cosmos_stars", d, out, ",".join(map(str, frames))], check=True)

def scale_json() -> None:
    p = f"{R}/shots/S30/scale.json"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    t = p + ".tmp"
    _ = Path(t).write_text(json.dumps({str(f): float(f"{pull.shown(f):.4g}") for f in range(pull.F0, pull.F1 + 1)}))
    os.replace(t, p)

def decal() -> None:
    """bake the empire as it looks from the height at which level B takes over"""
    f = pull.B_FULL
    sc = opus_lib.reset(res=(4096, 4096), spp=96)
    S.scene = sc
    _ = build_a(sc, [f])
    sc.render.use_motion_blur = False
    for o in bpy.data.objects:
        if o.name.startswith("Deck"):
            o.hide_render = True
    h = pull.dist(f)
    c = bl.eye()
    c.animation_data_clear()
    bl.lens(c).animation_data_clear()
    c.location = (0, 0, h)
    c.rotation_quaternion = (1, 0, 0, 0)
    bl.lens(c).lens = 18 / (2400 / (h + 400))
    sc.frame_set(f)
    opus_lib.output(DECAL.replace(".exr", "_ml.exr"))
    _ = bpy.ops.render.render(write_still=True)
    import OpenEXR

    rgb = cosmos_stars.read(DECAL.replace(".exr", "_ml.exr")).rgb
    OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": rgb.astype(np.float16).copy()}
    ).write(DECAL)
    say("DECAL", DECAL, rgb.mean((0, 1)), "edge", rgb[:60].mean((0, 1)))

def main() -> None:
    scale_json()
    o = S.opt
    if "--decal" in A_:
        decal()
    if "--render" in A_:
        a, b = map(int, o("--frames").split("-")) if "--frames" in A_ else (S.f0, S.f1)
        fr = list(range(a, b + 1, S.count("--step", 1)))
        if "--shard" in A_:
            i, n = map(int, o("--shard").split("/"))
            fr = fr[i::n]
        d = f"{R}/shots/S30"
        force = "--force" in A_
        pct = S.count("--pct", 100)

        def missing(f: int) -> bool:
            return not opus_lib.finished(f"{d}/{f:04d}.exr", size(cosmos_stars.need(f)[-1], f, pct))

        fr = [f for f in fr if force or missing(f)]
        for n in "ABC":
            level(n, fr, d, pct, not force)
        compose(fr, d, d)
    for k, pct in (("--still", 50), ("--strip", 25)):
        if k not in A_:
            continue
        v = o(k)
        fr = (
            [int(x) for x in v.split(",")]
            if k == "--still"
            else sorted({round(S.f0 + (S.f1 - S.f0) * i / (int(v) - 1)) for i in range(int(v))})
        )
        d = f"{R}/shots/_prev/S30"
        for n in o("--levels", "ABC"):
            level(n, fr, d, S.count("--pct", pct), "--keep" in A_)
        there = [f for f in fr if all(os.path.exists(f"{d}/_{n}/{f:04d}.exr") for n in cosmos_stars.need(f))]
        compose(there, d, d + "/exr")
        _ = subprocess.run(
            [
                *(PYTHON, "-m", "comp.look", "S30", "--dir", d, "--frames", ",".join(map(str, fr))),
                *(["--sheet"] if k == "--strip" else []),
                *(["--raw"] if "--raw" in A_ else []),
            ],
            check=False,
        )

if __name__ == "__main__":
    main()
