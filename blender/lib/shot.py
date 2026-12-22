from __future__ import annotations

from collections.abc import Callable, Sequence
import os
import subprocess
import sys
import time
import traceback
from typing import Final, final

from blender.lib import camtab, cast, layers, opus_lib
from common.bl import Animated, eye, fcurves, find, lens, scene_cycles, tree, world
from common.paths import ROOT
from common.say import say

import bpy

R: Final[str] = ROOT
# SHOTS_OUT=folder: a trial of the real render that leaves the film's frames alone
SHOTS: Final[str] = os.environ.get("SHOTS_OUT") or R + "/shots"

@final
class Shot:
    def __init__(
        self,
        id: str,
        f0: int,
        f1: int,
        full: bool = False,
        spp: int = 64,
        bounces: int = 6,
        vol_bounces: int = 0,
        mblur: bool = False,
        shutter: float = 0.5,
    ) -> None:
        self.id: str = id
        self.f0: int = f0
        self.f1: int = f1
        self.full: bool = full
        self.args: list[str] = opus_lib.args()
        # SPP_SCALE: share of the samples, .75 in tools/render_film.py; down to 0.62 no difference can be seen after the
        # denoiser (tested on S07)
        self.spp: int = self.count("--spp", max(16, round(spp * float(os.environ.get("SPP_SCALE", "1")))))
        self.proxy: bool = "--proxy" in self.args
        # film frames this script supplies (several scripts may share one shot id)
        self.only: set[int] | None = None
        self.bounces: int = bounces
        self.vol_bounces: int = vol_bounces
        self.mblur: bool = mblur
        self.shutter: float = shutter
        self._scene: bpy.types.Scene | None = None

    @property
    def scene(self) -> bpy.types.Scene:
        if self._scene is None:
            raise RuntimeError(f"{self.id} has no scene before run()")
        return self._scene

    @scene.setter
    def scene(self, now: bpy.types.Scene) -> None:
        self._scene = now

    @property
    def frames(self) -> range:
        return range(self.f0, self.f1 + 1)

    def opt(self, k: str, d: str = "") -> str:
        """what follows k on the command line"""
        return self.args[self.args.index(k) + 1] if k in self.args else d

    def count(self, k: str, d: int) -> int:
        """the whole number that follows k on the command line"""
        return int(self.opt(k)) if k in self.args else d

    def cast(self) -> bpy.types.Object:
        return cast.load("proxy" if self.proxy else None)

    def script(self) -> str:
        """name of the file this shot is made by (S11a_wall for the first part of S11)"""
        file: str | None = getattr(sys.modules["__main__"], "__file__", None)
        return os.path.basename(file or self.id).rsplit(".", 1)[0]

    def asked(self) -> list[int]:
        """the film frames of --frames a-b, --step, --shard that belong to this script"""
        a, b = map(int, self.opt("--frames").split("-")) if "--frames" in self.args else (self.f0, self.f1)
        fr = list(range(a, b + 1, self.count("--step", 1)))
        if self.only:
            fr = [f for f in fr if f in self.only]
        if "--shard" in self.args:
            i, n = map(int, self.opt("--shard").split("/"))
            fr = fr[i::n]
        return fr

    def _own(self) -> Sequence[int]:
        return sorted(self.only) if self.only else self.frames

    def table(self, fr: Sequence[int]) -> None:
        """the camera of the frames that are rendered now, for water, steadied stone and finish: only for shots that
        have such a table"""
        p = f"{SHOTS}/{self.id}/cam.json"
        if not fr or not os.path.exists(p) or not (self.only or self.id != "S27"):
            return
        near = {g for f in fr for g in range(f - 2, f + 3)}
        own = [f for f in self._own() if f in near]
        t = camtab.write(p, own)
        for f in {fr[0], fr[len(fr) // 2], fr[-1]}:  # the quick way against the real one
            self.scene.frame_set(f)
            if not camtab.check(t, f):
                _ = camtab.write(p, own, slow=True)
                break

    def _complete(self, name: str, size: tuple[int, int]) -> bool:
        """broken off and started again: what is complete needs no scene"""
        a = self.args
        if "--render" not in a or "--force" in a or {"--save", "--cam", "--still", "--strip"} & set(a) or "--pct" in a:
            return False
        fr = self.asked()
        if not all(opus_lib.finished(f"{SHOTS}/{self.id}/{f:04d}.exr", size) for f in fr):
            return False
        if os.environ.get("LAYERS") != "0" and layers.stale(name, self.id, fr):
            return False
        say(f"SHOT {name}: all {len(fr)} frames are there")
        return True

    def _render(self, name: str) -> None:
        a = self.args
        r = self.scene.render
        fr = self.asked()
        r.resolution_percentage = self.count("--pct", 100)
        d = f"{SHOTS}/{self.id}"
        self.table(fr)
        if r.resolution_percentage == 100:
            layers.start(
                script=name,
                sid=self.id,
                frames=fr,
                todo=[f for f in fr if "--force" in a or not opus_lib.finished(f"{d}/{f:04d}.exr")],
            )
            opus_lib.DONE.append(layers.done)  # the water of this shot, frame by frame behind the pictures
        try:
            opus_lib.render_frames(d, fr, skip="--force" not in a)
            layers.finish()
        except BaseException:
            traceback.print_exc()
            _ = sys.stdout.flush()
            os._exit(1)  # the second thread must not keep a broken process alive

    def _look(self, k: str, pct: int) -> None:
        """--still f,f,.. or --strip n: a few pictures at once, finished, for the eye"""
        v = self.opt(k)
        fr = (
            [int(x) for x in v.split(",")]
            if k == "--still"
            else sorted({round(self.f0 + (self.f1 - self.f0) * i / (int(v) - 1)) for i in range(int(v))})
        )
        self.scene.render.resolution_percentage = self.count("--pct", pct)
        d = f"{R}/shots/_prev/{self.id}"
        opus_lib.render_frames(d + "/exr", fr, skip=False)
        python = R + "/.venv/Scripts/python.exe"
        _ = subprocess.run(
            [
                *(python, "-m", "comp.look", self.id, "--dir", d, "--frames", ",".join(map(str, fr))),
                *(["--sheet"] if k == "--strip" else []),
                *(["--raw"] if "--raw" in self.args else []),
            ],
            check=False,
        )

    def run(self, build: Callable[[Shot], object]) -> None:
        a = self.args
        w = int(os.environ.get("FILM_W", "1920"))  # 1080p; FILM_W=2560 or 3840 for a larger picture
        size = (w, w * 9 // 16 if self.full else round(w * 1072 / 2560))
        name = self.script()
        if self._complete(name, size):
            return
        sc = opus_lib.reset(
            res=size,
            spp=self.spp,
            bounces=self.bounces,
            vol_bounces=self.vol_bounces,
            mblur=self.mblur,
            shutter=self.shutter,
        )
        sc.frame_start, sc.frame_end = self.f0, self.f1
        sc["shot"] = name
        self.scene = sc
        t = time.time()
        _ = build(self)
        scene_cycles(sc).samples = self.spp
        say(f"BUILD {self.id} {time.time() - t:.1f}s")
        if "--save" in a:
            _ = bpy.ops.wm.save_as_mainfile(filepath=self.opt("--save"))
        if "--cam" in a and (self.only or self.id != "S27"):
            _ = camtab.write(f"{R}/shots/{self.id}/cam.json", self._own())
        if "--render" in a:
            self._render(name)
        if "--border" in a:
            # only this part of the picture (fractions, from the upper left): a close look at full size costs a tenth
            x0, y0, x1, y1 = map(float, self.opt("--border").split(","))
            r = sc.render
            r.use_border = True
            r.use_crop_to_border = False
            r.border_min_x, r.border_max_x = x0, x1
            r.border_min_y, r.border_max_y = 1 - y1, 1 - y0
        for k, pct in (("--still", 50), ("--strip", 25)):
            if k in a:
                self._look(k, pct)

def ease(u: float) -> float:
    u = max(0, min(1, u))
    return u * u * (3 - 2 * u)

def expo_out(u: float) -> float:
    u = max(0, min(1, u))
    return 1 - 2 ** (-10 * u) if u < 1 else 1.0

def back_out(u: float, s: float = 1.4) -> float:
    u = max(0, min(1, u)) - 1
    return 1 + (s + 1) * u**3 + s * u * u

def kicks(b0: int, b1: int) -> list[float]:
    return [opus_lib.bar(b) + 11.25 * k for b in range(b0, b1 + 1) for k in range(4)]

def riffs(b: int) -> list[int]:
    return [int(opus_lib.bar(b)) + k for k in (0, 8, 17, 22, 34, 39)]

def _stage() -> list[Animated]:
    """what usually jumps at a cut: camera, world and light"""
    key = find(bpy.data.objects, "TOON_KEY")
    return [eye(), lens(eye()), world(), tree(world()), *([key] if key else [])]

def hold_cuts(frames: Sequence[int], owners: Sequence[Animated] = ()) -> int:
    """Keys on these frames hold until the next key, so that motion blur never smears across a cut. frames: last frame
    of each picture. owners: IDs to treat (default: active camera, its data, world, TOON_KEY)."""
    n = 0
    for o in owners or _stage():
        for fc in fcurves(o):
            for k in fc.keyframe_points:
                if round(k.co.x) in frames:
                    k.interpolation = "CONSTANT"
                    n += 1
    return n
