from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys
import time
from typing import Final, final

from blender.lib import sources
from common import paths, programs
from common.say import say
from common.size import WIDTH

ROOT: Final[Path] = Path(paths.ROOT)

@final
@dataclass(frozen=True, slots=True)
class Step:
    name: str
    makes: str
    script: str
    args: tuple[str, ...] = ()
    in_blender: bool = False

MODEL: Final[Path] = ROOT / "char" / "claude.blend"
NOTES: Final[Path] = ROOT / "cache" / "prepared"
HER_SOURCES: Final[tuple[str, ...]] = (
    "char/*.py",
    "char/lib/*.py",
    "char/lib/*.npz",
    "char/modules/*.py",
    "char/tex/skirt/*.py",
)
SHOTS_WITH_CAMERA: Final[tuple[str, ...]] = (
    *("S05", "S06", "S07", "S08", "S11a_wall", "S11b_tube", "S11d_split"),
    *("S15", "S16", "S20", "S21", "S22", "S23", "S24", "S25", "S26"),
    *("S27a_glyph", "S27b_cathedral", "S27c_flowers", "S27d_empire", "S27d_lances", "S27f_spin", "S27g_tube"),
    *("S27g_wall", "S27h_strike", "S27i_flower", "S27i_ink", "S27k_calm", "S27l_six"),
)
FIRST: Final[tuple[Step, ...]] = (
    Step("her", "the heroine, built from char/", "char.build", ("--save", MODEL.as_posix()), in_blender=True),
    Step("eye", "the eye of S02, painted frame by frame", "blender.shots.S02_face"),
    Step("ink", "the painted mountains, the first stroke and the seal of S12", "blender.shots.inkpaint"),
    Step("sky", "the sky over the city", "blender.shots.empire_sky"),
    Step("clouds", "the weather of the pull-back in S30", "blender.shots.cosmos_clouds"),
    Step("ocean", "the open sea", "fx.ocean"),
    Step("ring", "the ring wave of S06", "fx.s06", ("sheets",)),
    Step("wave_A", "the breaker of S11, first cut", "fx.s11", ("sheets", "A")),
    Step("wave_B", "the breaker of S11, second cut", "fx.s11", ("sheets", "B")),
    Step("wave_D", "the breaker of S11, last cut", "fx.s11", ("sheets", "D")),
    Step("wave_S27", "the breakers of the montage", "fx.s27", ("sheets",)),
)
CAMERAS: Final[tuple[Step, ...]] = tuple(
    Step(f"cam_{shot}", f"camera table of {shot}", f"blender.shots.{shot}", ("--cam",), in_blender=True)
    for shot in SHOTS_WITH_CAMERA
)
LAST: Final[tuple[Step, ...]] = (
    Step("swell", "the great wave of S25 as the mirrors see it", "fx.crown", ("proxy",)),
    Step("crown", "the great wave of S25 and S26, one plate per frame", "fx.crown", ("--frames", "2184-2363")),
    Step("decal", "the city as seen from space in S30", "blender.shots.S30", ("--decal",), in_blender=True),
)
STEPS: Final[tuple[Step, ...]] = FIRST + CAMERAS + LAST

def signature(step: Step) -> str:
    """Return one short word that changes when a source file of the step changes, or the size of its pictures."""
    her = [path for pattern in HER_SOURCES for path in sorted(ROOT.glob(pattern))]
    files = her if step.name == "her" or step in CAMERAS else []
    if step.name != "her":
        files = [Path(path) for path in sources.files(step.script.rsplit(".", 1)[-1])] + files
    digest = hashlib.md5()
    for path in files:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    if WIDTH != 1920 and step.name in {"clouds", "crown"}:
        digest.update(str(WIDTH).encode())
    return digest.hexdigest()[:12]

def accept(step: Step) -> None:
    """Note that the step is done with the source files as they are."""
    NOTES.mkdir(parents=True, exist_ok=True)
    _ = (NOTES / f"{step.name}.txt").write_text(signature(step))

def is_done(step: Step) -> bool:
    note = NOTES / f"{step.name}.txt"
    if step.name == "her" and not MODEL.exists():
        return False
    return note.exists() and note.read_text().strip() == signature(step)

def missing(only: tuple[str, ...] = ()) -> list[Step]:
    return [step for step in STEPS if (not only or step.name in only) and not is_done(step)]

def do(step: Step) -> bool:
    start = time.time()
    log = ROOT / "shots" / "_log" / f"prepare_{step.name}.log"
    command = [paths.PYTHON, "-m", step.script, *step.args]
    if step.in_blender:
        command = programs.inside_blender(step.script, *step.args)
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(command, check=False, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    result = "ready" if code == 0 else f"FAILED, see {log}"
    say(f"{step.name:20s} {result}  {time.time() - start:.0f} s   {step.makes}")
    if code == 0:
        accept(step)
    return code == 0

def do_all(steps: list[Step]) -> bool:
    """Do every step, also when one before it has failed."""
    results = [do(step) for step in steps]
    return all(results)

def run(only: tuple[str, ...] = ()) -> bool:
    """Do what is missing. Camera tables need no graphics card: three at a time, but one after the other within a
    shot."""
    todo = missing(only)
    if not do_all([step for step in todo if step in FIRST]):
        return False
    shots: dict[str, list[Step]] = {}
    for step in todo:
        if step in CAMERAS:
            shots.setdefault(step.name[4:7], []).append(step)
    with ThreadPoolExecutor(3) as pool:
        if not all(pool.map(do_all, shots.values())):
            return False
    return do_all([step for step in todo if step in LAST])

def main(args: list[str]) -> int:
    programs.make_folders()
    only = tuple(args[args.index("--only") + 1].split(",")) if "--only" in args else ()
    if "--plan" in args:
        for step in missing(only):
            say(f"{step.name:20s} {step.makes}")
        return 0
    return 0 if run(only) else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
