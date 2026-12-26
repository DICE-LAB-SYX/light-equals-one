from __future__ import annotations

import os
from typing import Final

from char.lib import expressions, toon
from common.bl import brought, find, library, scene
from common.paths import ROOT
from common.say import say

import bpy

R: Final[str] = ROOT

def load(kind: str | None = None) -> bpy.types.Object:
    """kind: None = best available, 'proxy' = fast stand-in, 'final' = finished model. Loads before you touch
    toon.set_key()."""
    final, proxy = os.environ.get("CLAUDE_BLEND", R + "/char/claude.blend"), R + "/char/proxy.blend"
    path = proxy if kind == "proxy" or (kind is None and not os.path.exists(final)) else final
    if not os.path.exists(path):
        raise SystemExit("the heroine is not built yet: uv run film her")

    toon.hook()
    if old := find(bpy.data.objects, "TOON_KEY"):
        bpy.data.objects.remove(old)
    with library(path) as (src, dst):
        dst.objects = list(src.objects)
        dst.texts = list(src.texts)
    c = bpy.data.collections.new("HEROINE")
    scene().collection.children.link(c)
    rig: bpy.types.Object | None = None
    for o in brought(dst.objects, bpy.types.Object):
        if o.type in ("CAMERA", "LIGHT"):
            continue
        c.objects.link(o)
        if o.type == "ARMATURE":
            rig = o
    if rig is None:
        raise ValueError(f"{path} holds no heroine")
    expressions.release()  # the menu is for looking at her file, a shot plays its own face
    # shots measure her in the state in which she is rendered (S08: where her soles meet the ground); the file itself
    # keeps what a view without a scene camera must not show switched off (char/build.py realtime)
    for o in c.objects:
        for m in o.modifiers:
            if m.name in ("Drawn", "Push"):
                m.show_viewport = True
    say("CAST", os.path.basename(path), len(c.objects), "objects")
    return rig
