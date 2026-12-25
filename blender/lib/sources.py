from __future__ import annotations

from collections.abc import Iterable, Iterator
import functools
import hashlib
import os
from pathlib import Path
import re
import sys
import time
from typing import Final, NamedTuple

from common.paths import ROOT
from common.say import say
from common.size import WIDTH

R: Final[str] = ROOT
PACKAGES: Final[tuple[str, ...]] = (
    "blender/shots",
    "blender/lib",
    "char/lib",
    "char/modules",
    "char",
    "fx",
    "common",
)
# a frame does not change with them: they save time, hold types or write lines
FAST: Final[frozenset[str]] = frozenset(
    {
        *("lean", "gpuslot", "layers", "camtab", "sources", "gate", "shot", "opus_lib", "stream", "once"),
        *("kinds", "npz", "opts", "paths", "say"),
    }
)
HER: Final[str] = R + "/char/claude.blend"
# a block that only the type checker reads
TYPES: Final[re.Pattern[str]] = re.compile(r"^if TYPE_CHECKING:\n(?:(?:[ \t]+[^\n]*)?\n)+", re.M)
IMPORT: Final[re.Pattern[str]] = re.compile(r"^\s*from ([\w.]+) import (\([^)]*\)|.+)$", re.M)

class Made(NamedTuple):
    """What a frame was made of: the script, everything, everything without her."""

    script: str
    whole: str
    without_her: str

@functools.cache
def _read(p: str) -> bytes:
    return Path(p).read_bytes().replace(b"\r\n", b"\n")

@functools.cache
def _names(package: str) -> frozenset[str]:
    """the files as they are spelled: S24.py is not s24.py"""
    folder = Path(R) / package
    return frozenset(os.listdir(folder)) if folder.is_dir() else frozenset()

def _script(name: str) -> str | None:
    return next((f"{R}/{d}/{name}.py" for d in PACKAGES if name + ".py" in _names(d)), None)

def _imported(text: str) -> Iterator[str]:
    """the files of this project that a script takes something from"""
    for m in IMPORT.finditer(TYPES.sub("", text)):
        package, _, module = m[1].replace(".", "/").rpartition("/")
        if module + ".py" in _names(package) and package in PACKAGES:
            yield f"{R}/{package}/{module}.py"
        inside = f"{package}/{module}".strip("/")
        if inside in PACKAGES:
            for name in re.findall(r"\w+", re.sub(r" as \w+|#.*", "", m[2])):
                if name + ".py" in _names(inside):
                    yield f"{R}/{inside}/{name}.py"

def files(script: str) -> list[str]:
    """all files the shot script `script` (its name without .py) is made of"""
    if (first := _script(script)) is None:
        raise FileNotFoundError(script)
    todo = [first]
    seen: set[str] = set()
    data: set[str] = set()
    while todo:
        if (p := todo.pop()) in seen:
            continue
        seen.add(p)
        s = _read(p).decode("utf-8", "replace")
        started = re.findall(r"S\d\d\w*(?=\.py)|(?<=blender\.shots\.)S\d\d\w*", s)  # by name, as a process of its own
        found = {q for n in started if (q := _script(n))} | set(_imported(s))
        todo += sorted(q for q in found if Path(q).stem not in FAST)
        d = os.path.dirname(p)
        data |= {f"{d}/{x}" for x in re.findall(r"[\w-]+\.(?:npz|npy|json)", s) if os.path.exists(f"{d}/{x}")}
    return sorted(seen | data)

@functools.cache
def _of(p: str) -> str:
    return hashlib.md5(_read(p)).hexdigest()

def signature(script: str) -> tuple[str, str]:
    """(whole, without her): the second leaves out char/ and is what a frame hangs on in which she is not"""
    f = files(script)

    def h(paths: Iterable[str]) -> str:
        # no hash: the heroine before she is built
        lines = [f"{p[len(R) :]}={_of(p) if os.path.exists(p) else ''}" for p in paths]
        if WIDTH != 1920:
            lines.append(f"width={WIDTH}")
        return hashlib.md5("|".join(lines).encode()).hexdigest()[:12]

    return h([*f, HER]), h([p for p in f if "/char/" not in p])

def note(folder: str, script: str, frames: Iterable[int], sig: tuple[str, str]) -> None:
    """these frames are on the disk. Only one at a time may write to the file of a shot: under Windows two that append
    at once overwrite each other's lines"""
    with Path(folder + "/made.txt").open("a") as g:
        _ = g.write("".join(f"{f} {script} {sig[0]} {sig[1]}\n" for f in frames))

def made(folder: str) -> dict[int, Made]:
    """the last word about every frame"""
    try:
        lines = Path(folder + "/made.txt").read_text().splitlines()
    except OSError:
        return {}
    return {int(x[0]): Made(x[1], x[2], x[3]) for x in (line.split() for line in lines) if len(x) == 4}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        t = time.time()
        paths = files(name)
        say(name, signature(name), len(paths), "files", f"{time.time() - t:.2f}s")
        say("   ", " ".join(os.path.basename(p) for p in paths))
