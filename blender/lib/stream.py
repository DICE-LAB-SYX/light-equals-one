from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import os
import threading
from typing import Final, final

from blender.lib import opus_lib
from common.bl import fill, layer, layer_of, mesh, refresh, scene
from common.kinds import F32, F64, Ints
from common.say import say

import bpy
import numpy as np


@final
@dataclass(slots=True)
class _Sheet:
    """the numbers of one frame: points, and one value per point under every name"""

    co: F32 | F64 | None = None
    values: dict[str, F32] = field(default_factory=dict)

@final
@dataclass(slots=True, frozen=True)
class _Ahead:
    f: int
    thread: threading.Thread
    sheet: _Sheet

def _grid(nx: int, nu: int, cut: int | None = None) -> Ints:
    i = np.arange((nx - 1) * nu).reshape(nx - 1, nu)[:, :-1]
    i = (np.delete(i, cut, 0) if cut is not None else i).ravel()
    return np.stack([i, i + nu, i + nu + 1, i + 1], 1).astype(np.int32)

class Stream:
    def __init__(
        self,
        name: str,
        pattern: str,
        mat: bpy.types.Material,
        attrs: Sequence[str] = (),
        flip: bool = False,
        frames: tuple[int, int] | None = None,
        smooth: bool = True,
        cut: int | None = None,
    ) -> None:
        """pattern: path with {f} ; frames: (first,last) outside of which the mesh is hidden; cut: row of faces left
        out (the mesh falls into two halves there)"""
        self.p: str = pattern
        self.at: Sequence[str] = attrs
        self.fr: tuple[int, int] | None = frames
        self.f: int | None = None
        self.next: _Ahead | None = None
        self.mem: dict[int, _Sheet] = {}
        f = frames[0] if frames else scene().frame_current
        paths = [pattern.format(f=k) for k in (range(frames[0], frames[1] + 1) if frames else (f,))]
        d = np.load(next((q for q in paths if os.path.exists(q)), pattern.format(f=f)))
        nx, nu = (int(x) for x in d["shape"])
        me = bpy.data.meshes.new(name)
        me.vertices.add(nx * nu)
        fs = _grid(nx, nu, cut)
        fs = fs[:, ::-1] if flip else fs
        m = len(fs)
        me.loops.add(m * 4)
        fill(me.loops, "vertex_index", fs.ravel())
        me.polygons.add(m)
        fill(me.polygons, "loop_start", np.arange(0, m * 4, 4, dtype=np.int32))
        fill(me.polygons, "use_smooth", np.full(m, smooth))
        fill(me.vertices, "co", d["co"].ravel())
        me.update(calc_edges=True)
        for a in attrs:
            _ = layer(me, a, "FLOAT", "POINT")
        me.materials.append(mat)
        self.o: bpy.types.Object = bpy.data.objects.new(name, me)
        scene().collection.objects.link(self.o)
        _ALL.append(self)
        self.go(f)

    def read(self, f: int) -> _Sheet:
        """the numbers of frame f. A blurred picture asks for f, f-1 and f again: three frames stay in memory, and the
        next one is read ahead by a second thread while the card is busy with this one"""
        if self.next and self.next.f == f:
            self.next.thread.join()
            self.mem[f] = self.next.sheet
            self.next = None
        if f not in self.mem:
            self.mem[f] = _Sheet()
            _load(self.p.format(f=f), self.mem[f], self.at)
        for k in [k for k in self.mem if abs(k - f) > 1]:
            del self.mem[k]
        return self.mem[f]

    def ahead(self, f: int) -> None:
        if (
            f not in self.mem
            and (self.fr is None or self.fr[0] <= f <= self.fr[1])
            and os.path.exists(self.p.format(f=f))
        ):
            sheet = _Sheet()
            t = threading.Thread(target=_load, args=(self.p.format(f=f), sheet, self.at), daemon=True)
            t.start()
            self.next = _Ahead(f, t, sheet)

    def go(self, f: int) -> None:
        on = self.fr is None or self.fr[0] <= f <= self.fr[1]
        if self.o.hide_render == on:
            self.o.hide_render = not on
        if not self.o.hide_viewport:
            # the render has its own copy of the scene; the second one that Blender keeps for a window nobody looks at
            # would cost the same time again
            self.o.hide_viewport = True
        if not on or f == self.f:
            return
        sheet = self.read(f)
        me = mesh(self.o)
        if sheet.co is None:
            say("STREAM missing", self.p.format(f=f))
            return
        fill(me.vertices, "co", sheet.co)
        for a in self.at:
            layer_of(me, a).data.foreach_set("value", sheet.values[a])
        me.update()
        self.f = f
        self.tag()

    def tag(self) -> None:
        mesh(self.o).update_tag()
        self.o.update_tag(refresh={"DATA"})

_ALL: Final[list[Stream]] = []

def _load(p: str, sheet: _Sheet, at: Sequence[str]) -> None:
    if os.path.exists(p):
        d = np.load(p)
        sheet.values.update({a: d[a].astype("f4").ravel() for a in at})
        sheet.co = d["co"].ravel()

@bpy.app.handlers.persistent
def _tick(sc: bpy.types.Scene, *_a: bpy.types.Depsgraph) -> None:
    for s in _ALL:
        s.go(sc.frame_current)

def sync(f: int) -> None:
    """called by opus_lib.render_frames right before a picture is taken: the meshes must belong to this frame, not to
    the last one"""
    for s in _ALL:
        s.go(f)
        if not s.o.hide_render:
            s.tag()
            s.ahead(f + 1)
    if _ALL:
        refresh()

if _tick not in bpy.app.handlers.frame_change_pre:
    bpy.app.handlers.frame_change_pre.append(_tick)
opus_lib.PRE.append(sync)
