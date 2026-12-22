from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
import contextlib
import json
import os
from pathlib import Path
import time
from typing import cast

from common.bl import eye, lens, scene
from common.say import say

import bpy

type Row = list[float]
type Table = dict[str, Row]

def _which(sc: bpy.types.Scene, f: int) -> bpy.types.Object:
    """the camera of frame f: bound to the time line by markers, as Blender finds it (BKE_scene_camera_switch_find)"""
    ms = [(m.frame, m.camera) for m in sc.timeline_markers if m.camera and not m.camera.hide_render]
    if ls := [m for m in ms if m[0] <= f]:
        return max(ls, key=lambda m: m[0])[1]
    return min(ms, key=lambda m: m[0])[1] if ms else eye()

def row(c: bpy.types.Object) -> Row:
    d = lens(c)
    sharp = d.dof.focus_object
    return [
        *(round(x, 7) for r in c.matrix_world for x in r),
        d.lens,
        d.sensor_width,
        d.shift_x,
        d.shift_y,
        d.dof.aperture_fstop if d.dof.use_dof else 0.0,
        (sharp.matrix_world.translation - c.matrix_world.translation).length if sharp else d.dof.focus_distance,
    ]

@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """the handlers that belong to the picture (streams, samples, faces) keep still meanwhile"""
    h = bpy.app.handlers
    lists = [
        cast(list[Callable[..., None]], part)
        for part in (h.frame_change_pre, h.frame_change_post, h.depsgraph_update_pre, h.depsgraph_update_post)
    ]
    kept = [list(part) for part in lists]
    for part in lists:
        part.clear()
    try:
        yield
    finally:
        for part, handlers in zip(lists, kept, strict=True):
            part.extend(handlers)

def table(frames: Iterable[int]) -> Table:
    """{frame: row}, from a scene that holds the cameras alone"""
    sc = scene()
    t = bpy.data.scenes.new("CAMTAB")
    ts: Table = {}
    try:
        with _quiet():
            t.render.fps = sc.render.fps
            cs = {c for c in [sc.camera] + [m.camera for m in sc.timeline_markers] if c}
            for c in cs:
                t.collection.objects.link(c)
            for c in cs:
                if (sharp := lens(c).dof.focus_object) and sharp.name not in t.collection.objects:
                    t.collection.objects.link(sharp)
            for f in frames:
                t.frame_set(f)
                if (graph := t.view_layers[0].depsgraph) is None:
                    raise RuntimeError("Blender does not work out the scene of the cameras")
                ts[str(f)] = row(_which(sc, f).evaluated_get(graph))
    finally:
        bpy.data.scenes.remove(t)
    return ts

@contextlib.contextmanager
def _alone(path: str) -> Generator[None]:
    """two processes may write rows of the same shot"""
    lock = Path(path + ".lock")
    t = time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except OSError:
            if time.time() - t > 20:
                break  # left over from a process that was killed
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()

def write(path: str, frames: Iterable[int], slow: bool = False) -> Table:
    t = _slow(frames) if slow else table(frames)
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with _alone(path):
        old: Table = {}
        with contextlib.suppress(ValueError, FileNotFoundError):
            old = json.loads(file.read_text())
        new = {**old, **t}
        if new != old:  # a file that says the same stays as it is: what was finished with it stays good
            fresh = Path(f"{path}.{os.getpid()}")
            _ = fresh.write_text(json.dumps(new))
            _ = fresh.replace(file)
    say("CAMTAB", path, len(new), "rows", sum(old.get(k) != v for k, v in t.items()), "new")
    return t

def _slow(frames: Iterable[int]) -> Table:
    sc = scene()
    ts: Table = {}
    for f in frames:
        sc.frame_set(f)
        ts[str(f)] = row(eye())
    return ts

def check(ts: Mapping[str, Row], f: int) -> bool:
    """is the camera of this picture the one in the table? (called after frame_set, right before the picture)"""
    if (a := ts.get(str(f))) is None:
        return True
    b = row(eye())
    bad = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if abs(x - y) > 2e-5 * max(1.0, abs(y))]
    if bad:
        say("CAMTAB differs from the picture", f, bad[:6], [(a[i], b[i]) for i in bad[:3]])
    return not bad
