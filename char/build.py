from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib
from pathlib import Path
import sys
import time
from typing import Final, NamedTuple, Protocol, cast, final

from char.lib import expressions
from char.lib.rig import Ctx
from common.bl import mesh, scene, scene_cycles, setup, skeleton
from common.kinds import F64, Bools, Point
from common.paths import ROOT
from common.say import say

from PIL import Image
import bpy
from mathutils import Vector
import numpy as np

type Box = tuple[int, int, int, int]

ORDER: Final[tuple[str, ...]] = ("head", "hair", "top", "hands", "skirt")
SHEET: Final[Path] = Path(ROOT) / "char" / "sheet.png"  # your own copy of a turnaround sheet, for comparison

class _Module(Protocol):
    def build(self, ctx: Ctx) -> None: ...

def build(modules: Sequence[str] = ORDER) -> tuple[Ctx, bpy.types.Object]:
    ctx = Ctx()
    for m in modules:
        t = time.time()
        # only now: a module may make materials as soon as it is loaded
        cast(_Module, cast(object, importlib.import_module(f"char.modules.{m}"))).build(ctx)
        say(f"MODULE {m} {time.time() - t:.1f}s")
    r = ctx.finish()
    return ctx, r

def realtime() -> None:
    """the saved file opens drawn, in real time (EEVEE): engine, colours, light and the 3D views; her shape, materials
    and renders stay as they are. Any view switched to solid shows the bare meshes (rig.two_views)."""
    s = scene()
    s.render.engine = "BLENDER_EEVEE"
    # the colours she was drawn in, as in every tool of the film
    _ = setup(s.view_settings, view_transform="Standard")
    for screen in bpy.data.screens:
        for area in screen.areas:
            space = area.spaces.active
            if isinstance(space, bpy.types.SpaceView3D):
                _show(space, drawn=screen.name in ("Layout", "Animation", "Shading", expressions.NAME))
                if screen.name == expressions.NAME:
                    _close_up(space)
            elif isinstance(space, bpy.types.SpaceProperties) and screen.name == expressions.NAME:
                space.context = "MODIFIER"  # there the menu lies
    for o in s.objects:
        for m in o.modifiers:
            # it moves the ink away from the scene camera; without one it would push ink over the cloth
            if isinstance(m, bpy.types.NodesModifier) and m.node_group and m.node_group.name == "OpusPush":
                m.show_viewport = False

def _show(space: bpy.types.SpaceView3D, drawn: bool) -> None:
    """drawn: the view shows her as she is rendered; modelling, sculpting, UV and painting keep the solid view"""
    shading = space.shading
    shading.color_type = "MATERIAL"  # what is only a line has no colour there
    shading.show_object_outline = False  # it would still go round the ink that one does not see
    space.clip_start = 0.01
    over = space.overlay  # hundreds of bones would lie over the picture
    over.show_bones = over.show_relationship_lines = over.show_object_origins = over.show_extras = False
    if not drawn:
        return
    # Blender turns RENDERED into SOLID when it opens a file. MATERIAL stays, and with light and world of the scene it
    # is the same picture
    shading.type = "MATERIAL"
    shading.use_scene_lights = shading.use_scene_world = True
    if (view := space.region_3d) and view.view_perspective != "CAMERA":
        view.view_perspective = "PERSP"
        view.view_location, view.view_distance = Vector((0, 0, 0.87)), 3.6
        view.view_rotation = Vector((-0.35, -0.93, 0.04)).normalized().to_track_quat("Z", "Y")

def _close_up(space: bpy.types.SpaceView3D) -> None:
    """her face alone, nothing drawn over it"""
    space.overlay.show_overlays = space.show_gizmo = False
    if view := space.region_3d:
        view.view_location, view.view_distance = Vector((0, 0, 1.555)), 0.40
        view.view_rotation = Vector((-0.12, -1, 0.02)).to_track_quat("Z", "Y")

@final
class View(NamedTuple):
    """An orthographic picture: direction of the camera seen from her, middle, height in metres, width by height, and
    the part of the sheet that shows the same."""

    direction: Point
    centre: Point
    height: float
    aspect: float
    crop: Box | None = None

VIEWS: Final[dict[str, View]] = {
    "front": View((0, -1, 0), (0, 0, 0.861), 1.792, 590 / 1024, (-2, 0, 588, 1024)),
    "side": View((1, 0, 0), (0, 0.0, 0.861), 1.792, 400 / 1024, (545, 0, 945, 1024)),
    "back": View((0, 1, 0), (0, 0, 0.861), 1.792, 566 / 1024, (962, 0, 1528, 1024)),
    "q34": View((-0.62, -0.78, 0.06), (0, 0, 0.861), 1.85, 0.62),
    "q34b": View((0.62, 0.78, 0.10), (0, 0, 0.861), 1.85, 0.62),
    "face": View((0, -1, 0), (0, 0, 1.565), 0.36, 1.0, (190, -1, 396, 205)),
    "face34": View((-0.6, -0.8, 0.0), (0, 0, 1.565), 0.36, 1.0),
    "face34L": View((0.6, -0.8, 0.05), (0, 0, 1.565), 0.36, 1.0),
    "faceside": View((1, 0, 0), (0, 0, 1.565), 0.36, 1.0, (642, -1, 848, 205)),
    "facelow": View((-0.35, -0.85, -0.45), (0, 0, 1.565), 0.36, 1.0),
    "torso": View((0, -1, 0), (0, 0, 1.25), 0.62, 1.0),
    "torso34": View((-0.62, -0.78, 0.05), (0, 0, 1.25), 0.62, 1.0),
    "hem": View((-0.3, -0.95, 0.12), (0, 0, 0.42), 0.95, 1.3),
    "handL": View((0.3, -0.95, 0.1), (0.30, 0, 0.865), 0.22, 1.0),
}

def _beside_sheet(name: str, im: Image.Image, base: Image.Image, crop: Box) -> list[Image.Image]:
    """-> the sheet, the picture, and both laid over each other"""
    sh = Image.open(SHEET).convert("RGB")
    cr = Image.new("RGB", (crop[2] - crop[0], crop[3] - crop[1]), "white")
    cr.paste(sh, (-crop[0], -crop[1]))
    cr = cr.resize(im.size, Image.Resampling.LANCZOS)
    a: F64 = np.asarray(base).astype(float)
    b: F64 = np.asarray(cr).astype(float)
    ov = Image.fromarray(np.clip(np.stack([a.mean(2), b.mean(2), b.mean(2)], 2), 0, 255).astype(np.uint8))
    ma: Bools = np.asarray(im)[..., 3] > 127
    mb: Bools = b.min(2) < 238
    say(f"IOU {name} {(ma & mb).sum() / max(1, (ma | mb).sum()):.3f}")
    return [cr, base, ov]

def shoot(
    names: Sequence[str],
    out: str,
    px: int = 900,
    spp: int = 32,
    bg: str = "#FFFFFF",
    key: Point = (0.42, 0.72, -0.62),
) -> list[Image.Image]:
    from char.lib import toon

    s = scene()
    Path(out).mkdir(parents=True, exist_ok=True)
    scene_cycles(s).samples = spp
    scene_cycles(s).use_denoising = False
    s.render.film_transparent = True
    _ = setup(s.view_settings, view_transform="Standard")
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    _ = toon.set_key(key)
    cd = bpy.data.cameras.new("V")
    cd.type = "ORTHO"
    c = bpy.data.objects.new("V", cd)
    s.collection.objects.link(c)
    s.camera = c
    tiles: list[Image.Image] = []
    for n in names:
        view = VIEWS[n]
        d = Vector(view.direction).normalized()
        c.location = Vector(view.centre) + d * 6
        c.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        s.render.resolution_x, s.render.resolution_y = round(px * view.aspect), px
        cd.ortho_scale = view.height * max(1, view.aspect)
        p = f"{out}/{n}.png"
        s.render.filepath = p
        t = time.time()
        _ = bpy.ops.render.render(write_still=True)
        say("VIEW", n, p, f"{time.time() - t:.1f}s")
        im = Image.open(p).convert("RGBA")
        base = Image.new("RGBA", im.size, bg)
        base.alpha_composite(im)
        base = base.convert("RGB")
        row = _beside_sheet(n, im, base, view.crop) if view.crop and SHEET.exists() else [base]
        tile = Image.new("RGB", (sum(i.width for i in row) + 6 * (len(row) - 1), px), (120, 120, 120))
        x = 0
        for i in row:
            tile.paste(i, (x, 0))
            x += i.width + 6
        base.save(f"{out}/{n}_w.png")
        tile.save(f"{out}/{n}_cmp.png")
        tiles.append(tile)
    bpy.data.objects.remove(c)
    return tiles

def _clay(ctx: Ctx) -> None:
    from char.lib import toon

    cl = toon.toon("CLAY", "#D8CFC8", "#9C8F88")
    for o in ctx.objs:
        slots = mesh(o).materials
        for k, m in enumerate(slots):
            if m is not None and not m.name.startswith("LINE"):
                slots[k] = cl

@final
class _Options(argparse.Namespace):
    modules: str = ",".join(ORDER)
    clay: bool = False
    views: str = ""
    out: str = f"{ROOT}/char/out/main"
    px: int = 900
    spp: int = 32
    save: str = ""

def _options() -> _Options:
    p = argparse.ArgumentParser(description="builds the heroine")
    _ = p.add_argument("--modules", help="only these parts, a,b,c")
    _ = p.add_argument("--clay", action="store_true", help="everything in one plain material")
    _ = p.add_argument("--views", help="pictures to take, a,b,c")
    _ = p.add_argument("--out", help="folder for the pictures")
    _ = p.add_argument("--px", type=int)
    _ = p.add_argument("--spp", type=int)
    _ = p.add_argument("--save", help="blend file to write")
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    opt, _rest = p.parse_known_args(args, namespace=_Options())
    return opt

def main() -> None:
    from blender.lib.opus_lib import reset

    opt = _options()
    _ = reset(spp=32)
    ctx, r = build(opt.modules.split(","))
    if opt.clay:
        _clay(ctx)
    n = sum(len(mesh(o).polygons) for o in ctx.objs)
    say(f"BUILT {len(ctx.objs)} objects, {n} faces, {len(ctx.chains)} chains, {len(skeleton(r).bones)} bones")
    if opt.views:
        _ = shoot(opt.views.split(","), opt.out, opt.px, opt.spp)
    if opt.save:
        _ = expressions.install()
        realtime()
        # absolute paths: the file may be copied and still finds its textures
        _ = bpy.ops.file.make_paths_absolute()
        _ = bpy.ops.wm.save_as_mainfile(filepath=opt.save, relative_remap=False)

if __name__ == "__main__":
    main()
