from __future__ import annotations

from collections.abc import Callable
import math
import pickle
import sys
from typing import Final
from unittest.mock import patch

from common.drawing import skia
from comp import script_text, type as lettering
from tests.clock import FRAMES
from tests.records import Glyphs, Piece, Replay

LAYERS: Final[tuple[tuple[str, Callable[[int], bool], Callable[[skia.Canvas, int], None]], ...]] = (
    ("over", script_text.has_over, script_text.draw_over),
    ("behind", script_text.has_behind, script_text.draw_behind),
)

def asked(draw: Callable[[skia.Canvas, int], None], f: int) -> list[Glyphs]:
    """Every glyph that draw asks for in film frame f, and where it would have landed; the canvas has no pixels."""
    ops: list[Glyphs] = []

    def letters(c: skia.Canvas, text: str, x: float, y: float, font: skia.Font, paint: skia.Paint) -> None:
        at, face = c.getTotalMatrix(), font.getTypeface()
        p, q, r = at.mapXY(x, y), at.mapXY(x + font.measureText(text), y), at.mapXY(x, y - font.getSize())
        ops.append(
            Glyphs(
                text=text,
                x=p.x(),
                y=p.y(),
                size=math.hypot(r.x() - p.x(), r.y() - p.y()),
                width=math.hypot(q.x() - p.x(), q.y() - p.y()),
                alpha=paint.getAlphaf(),
                blur=paint.getMaskFilter() is not None,
                ok=all(face.unicharToGlyph(ord(k)) for k in text if not k.isspace()),
                color=paint.getColor(),
            )
        )

    def disc(c: skia.Canvas, x: float, y: float, radius: float, paint: skia.Paint) -> None:
        """a very large one is lettering too: the full stop of the title"""
        p, q = c.getTotalMatrix().mapXY(x, y), c.getTotalMatrix().mapXY(x + radius, y)
        r = math.hypot(q.x() - p.x(), q.y() - p.y())
        if r > 250 and paint.getMaskFilter() is None:
            ops.append(
                Glyphs(
                    text=".",
                    x=p.x() - r,
                    y=p.y() + r,
                    size=2 * r,
                    width=2 * r,
                    alpha=paint.getAlphaf(),
                    blur=False,
                    ok=True,
                    color=paint.getColor(),
                )
            )

    with (
        patch.object(skia.Canvas, "drawString", letters),
        patch.object(skia.Canvas, "drawSimpleText", letters),
        patch.object(skia.Canvas, "drawCircle", disc),
    ):
        draw(skia.Canvas(), f)
    return ops

def pieces(ops: list[Glyphs], layer: str) -> list[Piece]:
    """glyphs that follow each other on the same line, put together"""
    ls: list[Piece] = []
    for g in ops:
        cur = ls[-1] if ls else None
        gap = g.x - cur.x1 if cur else 0.0
        if cur and abs(g.y - cur.y) < 0.5 * max(g.size, cur.size) and -0.3 * g.size < gap < min(g.size, cur.size):
            apart = gap > 0.30 * cur.size and not cur.text.endswith(" ") and ord(g.text[0]) < 0x2E80
            cur.text += (" " if apart else "") + g.text
            cur.x1 = g.x + g.width
            cur.size = max(g.size, cur.size)
            cur.alpha = max(g.alpha, cur.alpha)
            cur.blur = cur.blur and g.blur
            cur.ok = cur.ok and g.ok
        else:
            ls.append(
                Piece(
                    text=g.text,
                    x0=g.x,
                    x1=g.x + g.width,
                    y=g.y,
                    size=g.size,
                    alpha=g.alpha,
                    blur=g.blur,
                    ok=g.ok,
                    layer=layer,
                    color=(g.color >> 16 & 255, g.color >> 8 & 255, g.color & 255),
                )
            )
    return ls

def frame(f: int) -> list[Piece]:
    """the lettering of a film frame, one piece per line"""
    ls: list[Piece] = []
    for layer, there, draw in LAYERS:
        if there(f):
            ls += pieces(asked(draw, f), layer)
    sharp = {(q.text, round(q.x0), round(q.y)) for q in ls if not q.blur}
    # a soft shadow is not a second line
    return [q for q in ls if q.text.strip() and not (q.blur and (q.text, round(q.x0), round(q.y)) in sharp)]

def main(out: str, first: int, step: int) -> None:
    """Run the lettering for every nth film frame, in a process of its own."""
    film = {f: frame(f) for f in range(first, FRAMES, step)}
    with open(out, "wb") as fh:
        pickle.dump(Replay(w=lettering.W, h=lettering.H, bar=lettering.BAR_H, film=film), fh)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
