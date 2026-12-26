from __future__ import annotations

from typing import Final

from common.drawing import skia
from common.kinds import U8
from comp import cues, finale_text, type as lettering

EMPTY: Final[list[tuple[int, int]]] = [(2004, 2051), (2679, 2774)]

def has_over(f: int) -> bool:
    return not any(a <= f <= b for a, b in EMPTY)

def has_behind(f: int) -> bool:
    return 744 <= f <= 788 or 1014 <= f <= 1103 or 2364 <= f <= 2678

def draw_over(c: skia.Canvas, f: int) -> None:
    """the lettering in front of the picture in film frame f"""
    for cue in (*cues.OVER, finale_text.ending, lettering.hud):
        cue(c, f)

def draw_behind(c: skia.Canvas, f: int) -> None:
    """the lettering that stands behind the heroine"""
    for cue in cues.BEHIND:
        cue(c, f)

def _layer(draw: cues.Cue, f: int) -> U8:
    sf = lettering.surface()
    c = sf.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))
    draw(c, f)
    return lettering.grab(sf)

def overlay(f: int) -> tuple[U8 | None, U8 | None]:
    """-> (over the picture, behind her): (H, W, 4), premultiplied"""
    return _layer(draw_over, f) if has_over(f) else None, _layer(draw_behind, f) if has_behind(f) else None
