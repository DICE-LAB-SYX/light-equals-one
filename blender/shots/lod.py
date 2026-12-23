from __future__ import annotations

from collections.abc import Sequence

import bpy


def meshes() -> list[bpy.types.Object]:
    return [o for o in bpy.data.collections["HEROINE"].objects if o.type == "MESH"]

def fine(keys: Sequence[tuple[float, bool]]) -> int:
    """keys: [(frame, True|False), ...] switches the fine mesh"""
    n = 0
    for o in meshes():
        for m in o.modifiers:
            if not m.name.startswith("Fine"):
                continue
            for f, v in keys:
                m.show_render = v
                _ = o.keyframe_insert(f'modifiers["{m.name}"].show_render', frame=f)
            n += 1
    return n

def hide(a: float, b: float) -> None:
    """she is not in the picture from frame a to b-1"""
    for o in meshes():
        if o.hide_render:
            continue
        for f, v in ((a - 1000, False), (a, True), (b, False)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)
        o.hide_render = False
