from __future__ import annotations

import argparse
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
import os
import subprocess
import sys
import threading
import time
from typing import Final, Literal, NamedTuple, final

from blender.lib import layers, sources
from common import programs
from common.paths import PYTHON, ROOT
from comp import film
from tools import journal, prepare

import numpy as np

type Lane = Literal["card", "processor"]

R: Final[str] = ROOT
LOG: Final[str] = R + "/shots/_log"
CARD: Final[Lane] = "card"
PROCESSOR: Final[Lane] = "processor"

@final
@dataclass(frozen=True, slots=True)
class Script:
    """what a shot script supplies"""

    spans: tuple[tuple[int, int], ...]  # frames, from and to
    seconds: float  # for a frame, with two jobs side by side
    brake: Lane  # what it waits for

    @property
    def frames(self) -> list[int]:
        return [f for a, b in self.spans for f in range(a, b + 1)]

T: Final[dict[str, Script]] = {
    "S01": Script(((0, 113),), 1.2, PROCESSOR),
    "S02": Script(((114, 158),), 2.4, PROCESSOR),
    "S03": Script(((159, 248),), 3.1, PROCESSOR),
    "S04": Script(((249, 338),), 2.3, PROCESSOR),
    "S05": Script(((339, 383),), 2.4, CARD),
    "S06": Script(((384, 473),), 2.7, PROCESSOR),
    "S07": Script(((474, 743),), 4.6, CARD),
    "S08": Script(((744, 788),), 4.5, CARD),
    "S09": Script(((789, 833),), 1.7, CARD),
    "S10": Script(((834, 923),), 3.2, PROCESSOR),
    "S11a_wall": Script(((924, 957),), 2.8, CARD),
    "S11b_tube": Script(((958, 979),), 3.5, CARD),
    "S11d_split": Script(((980, 1013),), 4.3, CARD),
    "S12": Script(((1014, 1103),), 2.0, PROCESSOR),
    "S13": Script(((1104, 1148),), 2.5, CARD),
    "S14": Script(((1149, 1193),), 5.0, CARD),
    "S15": Script(((1194, 1283),), 3.0, CARD),
    "S16": Script(((1284, 1418),), 6.0, CARD),
    "S17": Script(((1419, 1553),), 1.6, PROCESSOR),
    "S18": Script(((1554, 1643),), 1.6, PROCESSOR),
    "S19": Script(((1644, 1733),), 3.5, PROCESSOR),
    "S20": Script(((1734, 1823),), 3.1, PROCESSOR),
    "S21": Script(((1824, 1913),), 5.6, CARD),
    "S22": Script(((1914, 1958),), 3.6, CARD),
    "S23": Script(((1959, 2003),), 5.6, CARD),
    "S24": Script(((2004, 2183),), 5.5, PROCESSOR),
    "S25": Script(((2184, 2318),), 5.8, PROCESSOR),
    "S26": Script(((2319, 2363),), 5.2, CARD),
    "S27a_glyph": Script(tuple((2364 + 45 * k, 2374 + 45 * k) for k in (0, 1, 2, 3, 4, 6)), 4.8, PROCESSOR),
    "S27b_cathedral": Script(((2375, 2408),), 6.4, CARD),
    "S27c_flowers": Script(((2420, 2453),), 2.8, PROCESSOR),
    "S27d_empire": Script(((2533, 2543), (2600, 2610), (2623, 2633)), 7.3, PROCESSOR),
    "S27d_lances": Script(((2566, 2577),), 4.4, PROCESSOR),
    "S27e_window": Script(((2578, 2588),), 5.0, PROCESSOR),
    "S27f_spin": Script(((2611, 2622),), 6.0, PROCESSOR),
    "S27g_tube": Script(((2465, 2475),), 6.0, CARD),
    "S27g_wall": Script(((2476, 2487),), 6.9, CARD),
    "S27h_strike": Script(((2656, 2678),), 2.7, PROCESSOR),
    "S27i_flower": Script(((2645, 2655),), 3.5, PROCESSOR),
    "S27i_ink": Script(((2510, 2532),), 4.4, PROCESSOR),
    "S27j_galaxy": Script(((2555, 2565),), 4.0, PROCESSOR),
    "S27k_calm": Script(((2488, 2498),), 6.0, CARD),
    "S27l_six": Script(((2589, 2599),), 4.2, PROCESSOR),
    "S28": Script(((2679, 2723),), 6.4, CARD),
    "S29": Script(((2724, 2768),), 4.4, PROCESSOR),
    "S30": Script(((2769, 3038),), 4.0, PROCESSOR),
    "S31": Script(((3039, 3083),), 2.0, PROCESSOR),
    "S32": Script(((3084, 3218),), 2.0, PROCESSOR),
}
# a process renders at most about that many frames of a long shot, so that both places on the card end at the same
# time and a broken one loses little
MANY: Final[int] = 70
# their water is a simulation from the first frame on: never cut in pieces
WHOLE: Final[frozenset[str]] = frozenset({"S11a_wall", "S11b_tube", "S11d_split", "S27k_calm", "S27g_tube"})

@final
@dataclass(slots=True)
class Options:
    only: set[str] = field(default_factory=set)
    plan: bool = False
    accept: bool = False
    all: bool = False
    her: bool = False
    no_finish: bool = False
    jobs: int = 4
    spp_scale: str = ".75"

    def wants(self, script: str) -> bool:
        return not self.only or script in self.only or script[:3] in self.only

class Todo(NamedTuple):
    frames: list[int]
    why: str

class Piece(NamedTuple):
    """what one process renders"""

    seconds: float
    script: str
    frames: list[int]

def log(*parts: object) -> None:
    journal.write("render.log", *parts)

def check_table() -> None:
    owner: dict[int, str] = {}
    for name, script in T.items():
        for f in script.frames:
            if f in owner:
                raise ValueError(f"frame {f} belongs to {owner[f]} and to {name}")
            owner[f] = name
    if sorted(owner) != list(range(film.END + 1)):
        raise ValueError("the table T does not cover the film exactly once")

def there(p: str) -> bool:
    return os.path.exists(p) and os.path.getsize(p) > 5000

def out_of_date(q: Options) -> dict[str, Todo]:
    her = np.load(R + "/comp/her.npy") > 1.5
    todo: dict[str, Todo] = {}
    for name, script in T.items():
        if not q.wants(name):
            continue
        sid = name[:3]
        whole, without_her = sources.signature(name)
        notes = sources.made(f"{R}/shots/{sid}")
        miss: list[int] = []
        old: list[int] = []
        world: list[int] = []
        for f in script.frames:
            m = notes.get(f)
            if q.all or not there(film.exr(f, sid)):
                miss.append(f)
            elif m and (m.script != name or m.whole != whole):
                (old if her[f] else world).append(f)  # a note of another signature
        # she is not in it: what counts is what is not char/
        w2 = [f for f in world if notes[f].without_her != without_her]
        ls = sorted([*miss, *old, *(() if q.her else w2)])
        why: list[str] = []
        if miss and not q.all:
            why.append(f"{len(miss)} missing")
        if old:
            why.append(f"{len(old)} with her made from other files")
        if w2:
            why.append(f"{len(w2)} without her made from other files" + (" (left alone: --her)" if q.her else ""))
        if len(world) > len(w2):
            why.append(f"{len(world) - len(w2)} without her stay: only char/ has changed")
        if q.her:
            ls = [f for f in ls if her[f]]
        if ls or why:
            todo[name] = Todo(ls, ", ".join(why) or "all")
    return todo

def runs(fs: Iterable[int], most: int) -> list[list[int]]:
    """frames in a row, long rows in even pieces"""
    out: list[list[int]] = []
    for f in fs:
        if out and f - out[-1][-1] <= 12:
            out[-1].append(f)  # small holes stay inside: the process skips what is there
        else:
            out.append([f])
    ls: list[list[int]] = []
    for r in out:
        n = max(1, round(len(r) / most))
        ls += [r[len(r) * i // n : len(r) * (i + 1) // n] for i in range(n)]
    return ls

def layers_left() -> dict[str, list[int]]:
    """scripts whose layer is missing or older than its frame"""
    return {s: ls for s in layers.TABLE if (ls := layers.stale(s, s[:3], T[s].frames))}

def _blender(script: str, frames: str, *more: str, q: Options, log_name: str) -> int:
    """render frames of a shot script, its lines go to shots/_log"""
    env = {**os.environ, "SPP_SCALE": q.spp_scale, "GPU_SLOTS": "2", "GPU_OWN": "1"}
    for k in ("CLAUDE_BLEND", "SHOTS_OUT", "LAYER_FRAMES"):
        _ = env.pop(k, None)
    ask = programs.inside_blender(f"blender.shots.{script}", "--render", "--frames", frames, *more)
    with open(f"{LOG}/{log_name}.log", "a", encoding="utf-8") as out:
        return subprocess.run(ask, check=False, cwd=R, stdout=out, stderr=subprocess.STDOUT, env=env).returncode

def _put_aside(sid: str, frames: Iterable[int], folder: str) -> None:
    """out of the way, not deleted"""
    for f in frames:
        p = film.exr(f, sid)
        if os.path.exists(p):
            os.makedirs(f"{folder}/{sid}", exist_ok=True)
            os.replace(p, f"{folder}/{sid}/{f:04d}.exr")

def render(todo: dict[str, Todo], q: Options) -> bool:
    """two lanes, one that the card slows down and one that the processor slows down; when one is empty it helps the
    other"""
    js: dict[Lane, list[Piece]] = {CARD: [], PROCESSOR: []}
    for s, (frames, _) in todo.items():
        for r in [frames] if s in WHOLE else runs(frames, MANY):
            js[T[s].brake].append(Piece(len(r) * T[s].seconds + 12, s, r))
    pieces = [piece for lane in js.values() for piece in lane]
    if not pieces:
        return True
    for lane in js.values():
        lane.sort(key=lambda piece: -piece.seconds)
    minutes = sum(piece.seconds for piece in pieces) / 2 / 60
    log(f"{sum(len(piece.frames) for piece in pieces)} frames in {len(pieces)} processes, about {minutes:.0f} minutes")
    lock = threading.Lock()
    bad: list[tuple[str, int, int]] = []
    t0 = time.time()
    keep = f"{R}/shots/_before/{time.strftime('%m%d_%H%M')}"

    def work(own: Lane, other: Lane) -> None:
        while True:
            with lock:
                if not (ls := js[own] or js[other]):
                    return
                _, s, r = ls.pop(0)
            sid = s[:3]
            t = time.time()
            _put_aside(sid, r, keep)
            # before the process reads the files: if they change while it runs, the note does not match them and the
            # frames count as out of date
            g = sources.signature(s)
            rc = 1
            for _ in range(3):
                if (rc := _blender(s, f"{r[0]}-{r[-1]}", q=q, log_name=f"{s}_{r[0]}-{r[-1]}")) == 0:
                    break
                time.sleep(5)
            with lock:
                # one after the other: two pieces of a shot may end at the same time
                sources.note(f"{R}/shots/{sid}", s, [f for f in r if there(film.exr(f, sid))], g)
            log(s, f"{r[0]}-{r[-1]}", "rc", rc, f"{time.time() - t:.0f} s")
            if rc:
                bad.append((s, r[0], r[-1]))

    ws = [threading.Thread(target=work, args=(PROCESSOR, CARD) if k % 2 else (CARD, PROCESSOR)) for k in range(q.jobs)]
    for w in ws:
        w.start()
        time.sleep(4)
    for w in ws:
        w.join()
    log(f"rendered in {(time.time() - t0) / 60:.1f} minutes", f"FAILED: {bad}" if bad else "")
    return not bad

# water that is drawn by a program of its own when the frames of its shot are there; the other layers come out of
# Blender (blender/lib/layers.py)
WATER: Final[dict[str, tuple[str, ...]]] = {
    "S11a_wall": ("fx.s11", "spray", "A"),
    "S11b_tube": ("fx.s11", "spray", "B"),
    "S24": ("fx.s24",),
    "S25": ("fx.s25", "spray", "--frames", "2184-2318"),
    "S27g_tube": ("fx.s27", "spray", "T"),
}
# frames that have such a layer, where it is not the whole shot
AT: Final[dict[str, range]] = {"S24": range(2083, 2137)}

def water() -> bool:
    """draw the layers that are missing or older than their frame"""
    ok = True

    def age(p: str) -> float:
        return os.path.getmtime(p) if os.path.exists(p) else 0.0

    for s, module in WATER.items():
        sid = s[:3]
        folder = f"{R}/shots/{sid}/fx"
        if any(
            there(film.exr(f, sid)) and age(f"{folder}/{f:04d}.exr") < age(film.exr(f, sid))
            for f in AT.get(s, T[s].frames)
        ):
            os.makedirs(folder, exist_ok=True)
            t = time.time()
            with open(f"{LOG}/water_{s}.log", "w", encoding="utf-8") as out:
                ask = [PYTHON, "-m", *module]
                rc = subprocess.run(ask, check=False, cwd=R, stdout=out, stderr=subprocess.STDOUT).returncode
            log(f"water of {s}", "rc", rc, f"{time.time() - t:.0f} s")
            ok &= rc == 0
    return ok

def _accept(q: Options) -> None:
    """note that the frames that are there belong to the files as they are"""
    for s, script in T.items():
        ls: list[int] = []
        if q.wants(s):
            g = sources.signature(s)
            if ls := [f for f in script.frames if there(film.exr(f, s[:3]))]:
                sources.note(f"{R}/shots/{s[:3]}", s, ls, g)
            log(s, len(ls), "frames noted")

def _without_note() -> list[str]:
    """scripts whose frames were rendered by hand"""
    out: list[str] = []
    for s, script in T.items():
        notes = sources.made(f"{R}/shots/{s[:3]}")
        if any(there(film.exr(f, s[:3])) for f in script.frames) and not any(f in notes for f in script.frames):
            out.append(s)
    return out

def _tell(todo: dict[str, Todo], wet: dict[str, list[int]]) -> int:
    """the plan -> how many frames"""
    if blank := _without_note():
        log(
            f"{len(blank)} scripts have frames without a note (rendered by hand): changes to their files are not "
            + "noticed until --accept"
        )
    n = sum(len(what.frames) for what in todo.values())
    for s, (ls, why) in todo.items():
        log(f"{s:16s}{len(ls):5d} frames  {ls[0] if ls else ''}-{ls[-1] if ls else ''}   {why}")
    for s, ls in wet.items():
        if s not in todo:
            log(f"{s:16s}{len(ls):5d} layers are missing or older than their frame")
    minutes = sum(len(what.frames) * T[s].seconds for s, what in todo.items()) / 2 / 60
    log(f"{n} frames, about {minutes:.0f} minutes with two places on the card")
    for step in prepare.missing():
        log(f"{step.name:20s} has to be prepared: {step.makes}")
    return n

def _small_pictures(q: Options) -> None:
    """the small picture in the credits (four drawings of S07 626) and the cover: one note each, as frame 0"""
    for s, folder, frame in (("S32_pic", "S32", 626), ("cover", "COVER", 442)):
        g = sources.signature(s)
        note = sources.made(f"{R}/shots/{folder}").get(0)
        if note and note.whole == g[0] and not q.all:
            continue
        t = time.time()
        rc = _blender(s, f"{frame}-{frame}", "--force", q=q, log_name=s)
        log(s, "rc", rc, f"{time.time() - t:.0f} s")
        if rc == 0:
            os.makedirs(f"{R}/shots/{folder}", exist_ok=True)
            sources.note(f"{R}/shots/{folder}", s, [0], g)

def _names(text: str) -> set[str]:
    return set(text.split(",")) - {""}

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(prog="film render", description="prepare, render, finish, encode, test")
    _ = parser.add_argument("--only", type=_names, metavar="S07,S16", help="only these shots or scripts")
    _ = parser.add_argument("--plan", action="store_true", help="list what is out of date, start nothing")
    _ = parser.add_argument("--accept", action="store_true", help="the frames that are there count as up to date")
    _ = parser.add_argument("--all", action="store_true", help="every frame, also those that are up to date")
    _ = parser.add_argument("--her", action="store_true", help="only frames in which she is")
    _ = parser.add_argument("--no-finish", action="store_true", help="only render")
    _ = parser.add_argument("--jobs", type=int, help="processes side by side")
    _ = parser.add_argument("--spp-scale", metavar=".75", help="share of the samples")
    return parser.parse_args(args, Options())

def _has_horizon(frames: Collection[int]) -> bool:
    """was one of the frames rendered anew that tools/horizon.py repairs?"""
    return not {1791, 1792, 1793}.isdisjoint(frames)

def main(q: Options) -> int:
    programs.make_folders()
    os.chdir(R)
    check_table()
    if q.accept:
        _accept(q)
        return 0
    # first of all, because the age of a frame is also measured against the heroine
    if not q.plan and not prepare.run():
        log("something that has to be there first is missing, see above")
        return 1
    todo = out_of_date(q)
    wet = layers_left()
    n = _tell(todo, wet)
    if q.plan:
        return 0
    for s, ls in wet.items():
        # the shot script makes a missing layer without rendering the frame again
        _ = todo.setdefault(s, Todo(ls, "layer"))
    ok = render({s: what for s, what in todo.items() if what.frames}, q)
    again = {} if q.all else out_of_date(q)
    if not ok or any(what.frames for what in again.values()):
        log("not everything is there:", {s: len(f) for s, (f, _) in again.items() if f}, "start me again")
        return 1
    if not water():
        return 1
    if "S20" in todo and _has_horizon(todo["S20"].frames):
        t = time.time()
        rc = subprocess.run([PYTHON, "-m", "tools.horizon"], check=False).returncode
        log("S20 horizon", "rc", rc, f"{time.time() - t:.0f} s")
    _small_pictures(q)
    if q.no_finish:
        return 0
    return subprocess.run([PYTHON, "-m", "tools.finish", *(["--gentle"] if n > 600 else [])], check=False).returncode

if __name__ == "__main__":
    sys.exit(main(_options(sys.argv[1:])))
