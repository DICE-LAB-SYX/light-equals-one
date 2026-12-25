from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Final, final

from common import paths, programs
from common.say import say

ROOT: Final[Path] = Path(paths.ROOT)

@final
@dataclass(frozen=True, slots=True)
class Command:
    name: str
    usage: str
    description: str
    run: Callable[[list[str]], int]

def _call(*args: str) -> int:
    """--4k is no word of the scripts: they read the width of the picture from the environment"""
    env = {**os.environ, "FILM_W": "3840"} if "--4k" in args else None
    return subprocess.run([a for a in args if a != "--4k"], check=False, cwd=ROOT, env=env).returncode

def _script(module: str) -> Callable[[list[str]], int]:
    return lambda args: _call(paths.PYTHON, "-m", module, *args)

def _setup(_: list[str]) -> int:
    """Install the packages of the group `blender` for the Python inside Blender, in the versions of uv.lock."""
    if (uv := shutil.which("uv")) is None:
        raise SystemExit("uv was not found: https://docs.astral.sh/uv/")
    export = [
        uv,
        "export",
        "--only-group",
        "blender",
        "--no-hashes",
        "--no-emit-project",
        "--no-header",
        "--no-annotate",
    ]
    listed = subprocess.run(export, check=True, cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    # Blender has its own numpy
    wanted = [line for line in listed if line and not line.startswith(("numpy", "pybind11"))]
    target = ["--target", str(ROOT / "tools" / "bpylibs"), "--python-version", programs.BLENDER_PYTHON]
    return _call(uv, "pip", "install", "--no-deps", "--only-binary", ":all:", *target, *wanted)

def _doctor(_: list[str]) -> int:
    """Check what the film needs; nothing is installed or started."""
    checks: list[tuple[str, bool, str]] = []
    for name, find in (("Blender 5.3", programs.blender), ("ffmpeg", programs.ffmpeg), ("ffprobe", programs.ffprobe)):
        try:
            checks.append((name, True, find()))
        except SystemExit as reason:
            checks.append((name, False, str(reason)))
    libs = ROOT / "tools" / "bpylibs" / "moderngl"
    checks.append(
        ("packages for Blender", libs.exists(), str(libs.parent) if libs.exists() else "run: uv run film setup")
    )
    checks.append(
        ("NVIDIA card", programs.free_memory() > 0, f"{programs.free_memory()} MB free, 14000 are needed to render")
    )
    music = Path(programs.MUSIC)
    checks.append(("music", music.exists(), str(music) if music.exists() else f"put your copy at {music}"))
    for name, good, note in checks:
        say(f"{'ok     ' if good else 'MISSING'}  {name:22s} {note}")
    return 0 if all(good for _, good, _ in checks) else 1

def _shot(args: list[str]) -> int:
    if not args or not (ROOT / "blender" / "shots" / f"{args[0]}.py").exists():
        raise SystemExit(
            "usage: film shot S07 --still 520,600 | --strip 12 | --save S07.blend | --render --frames 474-500"
        )
    return _call(*programs.inside_blender(f"blender.shots.{args[0]}", *args[1:]))

def _her(args: list[str]) -> int:
    return _call(*programs.inside_blender("char.build", *(args or ["--save", str(ROOT / "char" / "claude.blend")])))

COMMANDS: Final[tuple[Command, ...]] = (
    Command("setup", "", "install the packages Blender's own Python needs", _setup),
    Command("doctor", "", "check Blender, ffmpeg, graphics card and music", _doctor),
    Command(
        "plan",
        "",
        "list what is out of date, start nothing",
        lambda args: _script("tools.render_film")(["--plan", *args]),
    ),
    Command(
        "render",
        "[--4k] [--only S07,S16] [--no-finish]",
        "prepare, render, finish, encode, test",
        _script("tools.render_film"),
    ),
    Command(
        "prepare",
        "[--plan] [--only sky,clouds]",
        "one-time data: heroine, sky, sea, camera tables",
        _script("tools.prepare"),
    ),
    Command("finish", "[--no-tests]", "compositing, encoding and tests from finished frames", _script("tools.finish")),
    Command("shot", "S07 --still 520,600", "look at a single shot", _shot),
    Command("her", "[--save FILE] [--views front,side]", "build the heroine from char/", _her),
    Command("test", "[FILM.mp4]", "measure a finished film with the 128 tests", _script("tests.run")),
)

def main() -> int:
    programs.make_folders()
    args = sys.argv[1:]
    if command := next((c for c in COMMANDS if args and c.name == args[0]), None):
        return command.run(args[1:])
    lines = [f"  {c.name + ' ' + c.usage:44s} {c.description}" for c in COMMANDS]
    say("\n".join(["Op. 5.6", "", "uv run film <command>", *lines]))
    return 0 if not args or args[0] in {"-h", "--help"} else 1

def lint() -> int:
    """Run ruff, then the rules of CODE_STYLE.md that ruff does not know."""
    return max(_call("ruff", "check", "."), _call(paths.PYTHON, "-m", "tools.style"))

def fix() -> int:
    return _call("ruff", "check", "--fix", ".")

if __name__ == "__main__":
    sys.exit(main())
