from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
import concurrent.futures as cf
from dataclasses import dataclass, field, fields, replace
import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Final, Literal, NamedTuple, Protocol, cast, final, overload

from common import exr, size
from common.kinds import F32, F64, U8, Bools, Complexes, Floats, Ints, f32, like
from common.untyped import module
from tests.clock import BEAT, FPS, FRAMES, OFFSET
from tests.records import (
    Areas,
    Box,
    Edge,
    FileKey,
    Film,
    Flashes,
    Formulas,
    Header,
    Lag,
    Landing,
    Letters,
    Levels,
    Line,
    Loudness,
    Memo,
    Patch,
    Piece,
    Pixels,
    Place,
    Probe,
    Reading,
    Renders,
    Replay,
    Said,
    Script,
    Sight,
    Sound,
    Stream,
    Tags,
    Track,
    Worlds,
)

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, fftconvolve, sosfiltfilt

TESTS: Final[Path] = Path(__file__).resolve().parent
ROOT: Final[Path] = Path(os.environ.get("OPUS_ROOT") or TESTS.parent).resolve()
FILM: Final[Path] = (ROOT / size.FILM).resolve()
BGM: Final[Path] = Path(os.environ.get("BGM") or ROOT / "audio" / "bgm.m4a").resolve()
CACHE: Final[Path] = Path(os.environ.get("OPUS_CACHE") or TESTS / ".cache")
CACHE.mkdir(parents=True, exist_ok=True)

SCOPE_ROWS: Final[slice[int, int, None]] = slice(8, 46)  # rows of the 96x54 picture that lie safely inside 2.39:1
LUMA: Final[F32] = np.array([0.2126, 0.7152, 0.0722], "f4")

@final
class Missing(AssertionError):
    """the film, or a file that proves something about it, is not there"""

# ------------------------------------------------------------------------------------------------ once, and kept
TIMES: Final[dict[str, float]] = {}
# new instruments, new measurements
SOURCE: Final[str] = hashlib.sha256(
    b"".join((TESTS / f"{n}.py").read_bytes() for n in ("evidence", "records", "clock", "replay", "worlds"))
).hexdigest()[:8]

def once[T](fn: Callable[[], T]) -> Callable[[], T]:
    """Run fn a single time, whoever asks first. Everybody else waits for the same answer, or the same complaint."""
    lock, name = threading.Lock(), fn.__name__
    asked: list[cf.Future[T]] = []

    @functools.wraps(fn)
    def get() -> T:
        with lock:
            first = not asked
            if first:
                asked.append(cf.Future())
        answer = asked[0]
        if first:
            t = time.time()
            try:
                answer.set_result(fn())
            except BaseException as e:
                answer.set_exception(e)
            TIMES[name] = round(time.time() - t, 2)
        try:
            return answer.result()
        except Missing as e:
            raise Missing(str(e)) from None
        except Exception as e:
            raise Missing(f"{name}() could not measure: {type(e).__name__}: {e}") from None

    return get

def digest(*things: Path | str) -> str:
    h = hashlib.sha256(SOURCE.encode())
    for t in things:
        if isinstance(t, Path):
            with open(t, "rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
        else:
            h.update(t.encode())
    return h.hexdigest()[:20]

def store(p: Path, v: object) -> None:
    """all of it or nothing: another run may be reading"""
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(v, f, protocol=5)
    os.replace(tmp, p)

def kept[T](kind: str, key: str, make: Callable[[], T]) -> T:
    """make() once per key, then read it back from the cache"""
    p = CACHE / f"{kind}-{key}.pkl"
    if p.exists():
        try:
            with open(p, "rb") as f:
                return pickle.load(f)
        except Exception:
            p.unlink(missing_ok=True)
    v = make()
    for old in sorted(CACHE.glob(f"{kind}-*.pkl"), key=os.path.getmtime)[:-2]:
        old.unlink(missing_ok=True)  # three generations are enough
    store(p, v)
    return v

NOTES: Final[list[str]] = []  # what the running test has measured; conftest.py puts it into the report

def note(*words: object) -> None:
    NOTES.append(" ".join(str(w) for w in words))

# ------------------------------------------------------------------------------------------------ programs and files
def tool(name: str) -> str:
    if p := shutil.which(name):
        return p
    if not (own := Path(os.environ.get("FFMPEG", ".")) / f"{name}.exe").exists():
        raise Missing(f"{name} is not installed")
    return str(own)

def run(
    cmd: Sequence[int | str | Path], env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, capture_output=True, env=env, cwd=cwd)

def own_process(script: str, *args: int | Path, env: dict[str, str]) -> subprocess.CompletedProcess[bytes]:
    """run a script of this folder on the code of ROOT"""
    base = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    return run([sys.executable, TESTS / script, *args], env={**base, **env}, cwd=TESTS)

def last_words(r: subprocess.CompletedProcess[bytes]) -> str:
    return r.stderr.decode(errors="replace").strip()[-400:]

def read(*parts: str) -> str:
    p = ROOT.joinpath(*parts)
    if not p.exists():
        raise Missing(f"{p.relative_to(ROOT).as_posix()} does not exist")
    return p.read_text(encoding="utf-8", errors="replace")

@once
def film_file() -> Film:
    if not FILM.exists():
        raise Missing(f"there is no film yet: {FILM}")
    return Film(path=FILM, size=FILM.stat().st_size, key=digest(FILM))

# ------------------------------------------------------------------------------------------------ the bible
@once
def shots() -> dict[str, tuple[int, int]]:
    """{id: (first frame, last frame)} from the shot table of the bible, which is authoritative"""
    row = re.compile(r"^\|\s*\*\*(S\d+)\*\*[^|]*\|\s*(\d+)\s*-\s*(\d+)\s*\|", re.M)
    if t := {m[1]: (int(m[2]), int(m[3])) for m in row.finditer(read("docs", "FILM_BIBLE.md"))}:
        return t
    raise Missing("docs/FILM_BIBLE.md has no shot table")

def shot(sid: str, lead: int = 0, tail: int = 0) -> slice[int, int, None]:
    """slice of film frames of a shot, optionally without its first and last frames"""
    a, b = shots()[sid]
    return slice(a + lead, b + 1 - tail)

# ------------------------------------------------------------------------------------------------ container
# boxes that hold other boxes, and how many bytes of their own come first
INSIDE: Final[dict[str, int]] = {
    **dict.fromkeys(("moov", "trak", "mdia", "minf", "stbl", "edts"), 0),
    "stsd": 8,
    **dict.fromkeys(("avc1", "avc3", "hvc1", "hev1", "av01"), 78),
}

def mp4_boxes(path: Path) -> list[Box]:
    """the boxes that matter; big payloads are skipped, not read"""
    out: list[Box] = []
    with open(path, "rb") as f:

        def walk(off: int, end: int, up: str) -> None:
            while off + 8 <= end:
                _ = f.seek(off)
                head = f.read(48)
                n, kind = struct.unpack(">I4s", head[:8])
                h = 8
                if n == 1:
                    n, h = struct.unpack(">Q", head[8:16])[0], 16
                n = n or end - off
                if n < h:
                    return
                t = kind.decode("latin1")
                out.append(Box(path=f"{up}/{t}", offset=off, size=n, head=head[h:]))
                if t in INSIDE:
                    walk(off + h + INSIDE[t], off + n, f"{up}/{t}")
                off += n

        walk(0, os.path.getsize(path), "")
    return out

def _packets(path: Path) -> list[tuple[float, int, bool]]:
    """(time, bytes, does it hold a key frame) of every picture"""
    cmd = [tool("ffprobe"), "-v", "error", "-select_streams", "v:0"]
    cmd += ["-show_entries", "packet=pts_time,size,flags", "-of", "csv=p=0"]
    rows = [q.split(",") for q in run([*cmd, path]).stdout.decode().split()]
    return sorted((float(r[0]), int(r[1]), "K" in r[2]) for r in rows if r[0] != "N/A")

def _bitstream(path: Path) -> Tags:
    """the colours as the first frame itself declares them"""
    cmd = [tool("ffmpeg"), "-hide_banner", "-i", path, "-map", "0:v:0", "-c", "copy", "-bsf:v", "trace_headers"]
    told = run([*cmd, "-frames:v", "1", "-f", "null", "-"]).stderr.decode(errors="replace")

    def value(name: str) -> int | None:
        m = re.search(rf"\d+\s+{name}\s+\S+ = (\d+)", told)
        return int(m[1]) if m else None

    return Tags(
        primaries=value("colour_primaries"),
        transfer=value("transfer_characteristics"),
        matrix=value(r"matrix_coeff\w*"),
        full_range=value("video_full_range_flag"),
    )

def _colr(boxes: list[Box]) -> Tags | None:
    d = next((b.head for b in boxes if b.path.endswith("/colr")), None)
    if d is None or d[:4] not in (b"nclx", b"nclc"):
        return None
    primaries, transfer, matrix = struct.unpack(">HHH", d[4:10])
    return Tags(primaries, transfer, matrix, d[10] >> 7 if d[:4] == b"nclx" else 0)

@once
def probe() -> Probe:
    f = film_file()

    def make() -> Probe:
        cmd = [tool("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", f.path]
        info = json.loads(run(cmd).stdout or b"{}")
        names = [q.name for q in fields(Stream)]
        streams = [Stream(**{k: s[k] for k in names if k in s}) for s in info.get("streams", [])]
        if not streams:
            raise Missing(f"{f.path.name} has no streams")
        v = next((s for s in streams if s.codec_type == "video"), None)
        if v is None:
            raise Missing("the film has no picture stream")
        ps, boxes = _packets(f.path), mp4_boxes(f.path)
        return Probe(
            streams=streams,
            format_name=info["format"]["format_name"],
            v=v,
            a=next((s for s in streams if s.codec_type == "audio"), None),
            pts=np.array([p[0] for p in ps], float),
            size=np.array([p[1] for p in ps]),
            key=np.array([p[2] for p in ps], bool),
            inside=_bitstream(f.path),
            colr=_colr(boxes),
            boxes=boxes,
        )

    return kept("probe", f.key, make)

# ------------------------------------------------------------------------------------------------ picture
# working size of the decoded picture
SW: Final[int] = 480
SH: Final[int] = 270
INNER: Final[slice[int, int, None]] = slice(38, 232)  # rows inside 2.39:1; the clock and the captions sit outside
# the line that she changes
LINE_AT: Final[tuple[int, ...]] = (*range(1826, 1890, 8), *range(1890, 1908, 2), 1901, 1903, 1905)
# frames where the burned-in counter is read
CLOCK_AT: Final[tuple[int, ...]] = (30, 134, 222, 333, 444, 612, 777, 888, 1122, 1333, 1555, 1777, 1888, 1990)
# frames kept at 480x270
KEEP: Final[list[int]] = sorted(
    {
        *range(20, 32),
        *range(249, 339),
        *range(436, 468, 6),
        *range(789, 834),
        *range(1936, 1959, 6),
        *range(2720, 2790),
        *range(3186, 3219),
    }
)

def yuv2rgb(y: F32, u: F32, v: F32) -> Floats:
    """BT.709, studio range in, 0..255 display values out (float, not clipped)"""
    light, blue, red = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
    parts = [light + 1.5748 * red, light - 0.1873 * blue - 0.4681 * red, light + 1.8556 * blue]
    return np.stack(parts, -1) * 255

def wanted(n: int) -> list[int]:
    """frames that are kept at full size: darkness, light, the clock, every caption, the changed line, the credits and
    a regular sample"""
    s = {0, 6, 12, 18, 469, 471, 473, 1909, 1911, 1913, 1914}
    s |= {*CLOCK_AT, *LINE_AT, *range(40, n, 64), *range(3086, n, 12)}
    try:
        s |= {t.mid for t in letters().lines if not t.running}
    except AssertionError:
        pass
    return sorted(f for f in s if 0 <= f < n)

@once
def sight() -> Sight:
    p, film = probe(), film_file()
    pick = wanted(len(p.pts))

    def make() -> Sight:
        with tempfile.TemporaryDirectory(dir=CACHE, ignore_cleanup_errors=True) as tmp:
            return _look(film=film.path, tmp=Path(tmp), pick=pick, w=p.v.width, h=p.v.height)

    return kept("sight", digest(film.key, json.dumps(pick)), make)

def _look(film: Path, tmp: Path, pick: list[int], w: int, h: int) -> Sight:
    """Decode the film once, in four sizes at the same time, and measure every frame. The decoded pictures are files in
    tmp; when this function returns nothing holds them open any more."""
    sel = "+".join(f"eq(n\\,{f})" for f in pick)
    views = {
        "small": f"scale={SW}:{SH}:flags=area:out_range=tv,format=yuv444p",
        "rows": f"scale=48:{h}:flags=area:out_range=tv,format=yuv420p,extractplanes=y",
        "cols": f"select='not(mod(n\\,6))',scale={w}:28:flags=area:out_range=tv,format=yuv420p,extractplanes=y",
        "full": f"select='{sel}',format=yuv420p",
    }
    cmd: list[str | Path] = [tool("ffmpeg"), "-hide_banner", "-nostats", "-v", "error", "-y", "-i", film]
    for k, vf in views.items():
        cmd += ["-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", tmp / k]
    errors = run(cmd).stderr.decode(errors="replace").strip()

    def raw(view: str, *shape: int) -> U8:
        """what was decoded: as many pictures of this shape as there are"""
        p, one = tmp / view, math.prod(shape)
        n = p.stat().st_size // one if p.exists() else 0
        if not n:
            return np.empty((0, *shape), "u1")
        return np.memmap(p, "u1", "r", shape=(n, *shape))

    small, rows_, cols_ = raw("small", 3, SH, SW), raw("rows", h, 48), raw("cols", 28, w)
    if not (n := len(small)):
        raise Missing("not one frame could be decoded: " + errors[-300:])
    rgb, luma = np.empty((n, 54, 96, 3), "u1"), np.empty((n, 54, 96), "f4")
    hist, edge, step = np.zeros((n, 64), "f4"), np.zeros(n, "f4"), np.zeros(n, "f4")
    same = np.zeros(n, bool)
    rows, cols = np.empty((n, h), "u1"), np.empty((len(cols_), w), "u1")

    def chunk(a: int) -> None:
        b = min(a + 32, n)
        q = np.asarray(small[a:b])
        m: F32 = q.reshape(b - a, 3, 54, 5, 96, 5).mean((3, 5), dtype="f4")
        luma[a:b] = (m[:, 0] - 16) * (255 / 219)
        rgb[a:b] = np.clip(yuv2rgb(m[:, 0], m[:, 1], m[:, 2]) + 0.5, 0, 255)
        last: U8 | None = np.asarray(small[a - 1, 0, INNER]) if a else None
        for i in range(a, b):
            y: U8 = q[i - a, 0, INNER]
            hist[i] = np.bincount(y.ravel() >> 2, minlength=64) / y.size
            gx, gy = cv2.Sobel(y, cv2.CV_16S, 1, 0), cv2.Sobel(y, cv2.CV_16S, 0, 1)
            edge[i] = np.abs(gx).mean(dtype="f8") + np.abs(gy).mean(dtype="f8")
            if last is not None:
                d = cv2.absdiff(y, last)
                step[i] = d.mean()
                same[i] = not d.any() and np.array_equal(q[i - a, 1:, INNER], small[i - 1, 1:, INNER])
            last = y
        # 30th percentile across the row: text in the bars does not count
        rows[a:b] = np.partition(rows_[a:b], 14, axis=2)[:, :, 14]

    def column(i: int) -> None:
        cols[i] = np.partition(cols_[i, 5:23], 12, axis=0)[12]

    with cf.ThreadPoolExecutor(12) as ex:
        _ = list(ex.map(chunk, range(0, n, 32)))
        _ = list(ex.map(column, range(len(cols_))))

    change, motion, like = np.zeros(n, "f4"), np.zeros(n, "f4"), np.ones(n, "f4")
    for a in range(1, n, 256):
        b = min(n, a + 256)
        c = rgb[a - 1 : b, SCOPE_ROWS].astype("f4")
        change[a:b] = np.abs(c[1:] - c[:-1]).mean((1, 2, 3))
        motion[a:b] = np.abs(np.diff(luma[a - 1 : b, SCOPE_ROWS], axis=0)).mean((1, 2))
        x: F32 = luma[a - 1 : b, SCOPE_ROWS].reshape(b - a + 1, -1)
        x = x - x.mean(1, keepdims=True)
        e: F32 = np.linalg.norm(x, axis=1) / math.sqrt(x.shape[1])
        r = (x[1:] * x[:-1]).mean(1) / np.maximum(e[1:] * e[:-1], 1e-6)
        like[a:b] = np.where(np.minimum(e[1:], e[:-1]) > 2, r, 1)

    full = raw("full", w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2))
    at = {f: i for i, f in enumerate(pick[: len(full)])}

    def plane(f: int) -> U8 | None:
        """brightness of a frame at full size"""
        return np.asarray(full[at[f]][: w * h]).reshape(h, w) if f in at else None

    def histograms(i: int) -> Levels:
        one: U8 = full[i]
        return levels(np.asarray(one), w, h)

    with cf.ThreadPoolExecutor(8) as ex:
        at_full = {f: q for f, q in zip(at, ex.map(histograms, at.values()), strict=True) if f < n}
    return Sight(
        n=n,
        w=w,
        h=h,
        errors=errors,
        rgb=rgb,
        luma=luma,
        hist=hist,
        edge=edge,
        step=step,
        same=same,
        rows=rows,
        cols=cols,
        mid={f: np.array(small[f]) for f in KEEP if f < n},
        change=change,
        motion=motion,
        like=like,
        full=at_full,
        read=read_film(plane, w),
    )

def levels(q: U8, w: int, h: int) -> Levels:
    """code values of one full-size frame: histograms of the picture and of the bars, and how much of the dark sky has
    lost its grain"""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    y, u, v = q[: w * h].reshape(h, w), q[w * h : w * h + cw * ch].reshape(ch, cw), q[w * h + cw * ch :].reshape(ch, cw)
    e = round((h - w / 2.39) / 2)

    def count(a: U8) -> Ints:
        return np.bincount(a.ravel(), minlength=256)

    inner, cin = slice(e + 6, h - e - 6), slice(e // 2 + 3, ch - e // 2 - 3)
    p: U8 = y[inner]
    p = p[: p.shape[0] // 8 * 8, : w // 8 * 8].reshape(p.shape[0] // 8, 8, w // 8, 8)
    lo, hi, m = p.min((1, 3)), p.max((1, 3)), p.mean((1, 3), dtype="f4")
    near = np.ones(m.shape, bool)  # smooth: the neighbouring 8x8 blocks are almost the same tone
    for ax in (0, 1):
        for s in (1, -1):
            near &= np.abs(m - np.roll(m, s, ax)) < 1.5
    sky = near & (m > 22) & (m < 100)
    # interlaced material: neighbour lines come from two moments and differ more than every second line
    z = y[inner][:, ::7].astype("i2")
    return Levels(
        comb=float((np.abs(z[2:] - z[1:-1]).mean() + 0.05) / (np.abs(z[2:] - z[:-2]).mean() + 0.05)),
        y=count(y),
        u=count(u),
        v=count(v),
        py=count(y[inner]),
        pu=count(u[cin]),
        pv=count(v[cin]),
        top=count(y[: max(1, e - 6)]),
        sky=int(sky.sum()),
        flat=int((sky & (hi == lo)).sum()),
    )

# ------------------------------------------------------------------------------------------------ words: replayed
def han(s: str) -> int:
    return sum(0x3400 <= ord(c) <= 0x9FFF for c in s)

def latin(s: str) -> int:
    return sum(ord(c) < 0x2E80 for c in re.sub(r"\s+", " ", s).strip())

def need(text: str) -> float:
    """frames a line must stay: at most 9 Han characters or 20 Latin letters per second, never under 5/6 s (Netflix
    timed-text rules)"""
    return max(20.0, FPS * (han(text) / 9 + latin(text) / 20))

@once
def letters() -> Letters:
    """Every line of lettering in the film, from the film's own code (replay.py)."""
    comp = ROOT / "comp"
    if not (comp / "type.py").exists():
        raise Missing("comp/type.py does not exist, so nothing is known about the lettering")
    dep = [*sorted(comp.glob("*.py")), *sorted(ROOT.glob("blender/shots/finale.py"))]
    dep += sorted(ROOT.glob("shots/*/*.json"))

    def make() -> Letters:
        rs = _replayed(8)
        by_frame = {f: q for r in rs for f, q in r.film.items()}
        film = [by_frame[f] for f in sorted(by_frame)]
        lines = _lines(film, tiny=0.011 * rs[0].h)
        return Letters(
            w=rs[0].w,
            h=rs[0].h,
            bar=rs[0].bar,
            lines=sorted(lines, key=lambda t: (t.first, t.box[1])),
            frames=film,
        )

    return kept("letters", digest(*[p.name for p in dep], *dep), make)

def glyph_shape(f: int) -> F32:
    """how much of every pixel of the smallest picture (Sight.rgb) the giant glyph behind her covers in frame f"""
    from comp import script_text

    behind = script_text.overlay(f)[1]
    if behind is None:
        raise Missing(f"there is no lettering behind her in frame {f}")
    h, w = sight().rgb.shape[1:3]
    return np.asarray(cv2.resize(behind[..., 3], (w, h), interpolation=cv2.INTER_AREA) / 255, "f4")

def _replayed(n: int) -> list[Replay]:
    """run the lettering in n processes at once"""
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        outs = [Path(tmp) / str(k) for k in range(n)]
        with cf.ThreadPoolExecutor(n) as ex:
            env = {"OMP_NUM_THREADS": "2"}
            jobs = [ex.submit(own_process, "replay.py", p, k, n, env=env) for k, p in enumerate(outs)]
        rs: list[Replay] = []
        for p, job in zip(outs, jobs, strict=True):
            if not p.exists():
                raise Missing("the lettering code does not run: " + last_words(job.result()))
            with open(p, "rb") as f:
                rs.append(pickle.load(f))
    return rs

def _track(live: list[Track], q: Piece) -> Track | None:
    """the line of the frame before that this piece continues"""
    s = q.text.strip()

    def same(t: Track) -> bool:
        dx, dy = abs(t.x - q.x0), abs(t.y - q.y)
        grown = (t.text.startswith(s) or s.startswith(t.text)) and dx < 4 and dy < 4
        return t.layer == q.layer and (t.text == s or grown) and dy < 300 and dx < 300

    return min(filter(same, live), key=lambda t: abs(t.x - q.x0) + abs(t.y - q.y), default=None)

def _tracks(film: list[list[Piece]]) -> list[Track]:
    done: list[Track] = []
    live: list[Track] = []
    for f, item in enumerate(film):
        now: list[Track] = []
        free = live.copy()
        for q in item:
            s = q.text.strip()
            if t := _track(free, q):
                free.remove(t)
            else:
                t = Track(text=s, layer=q.layer, color=q.color, x=q.x0, y=q.y)
            if len(s) > len(t.text):
                t.text = s
            t.x, t.y, t.ok = q.x0, q.y, t.ok and q.ok
            t.at.append(Place(frame=f, x0=q.x0, x1=q.x1, y=q.y, size=q.size, alpha=q.alpha))
            now.append(t)
        done += [t for t in live if t not in now]
        live = now
    return done + live

def _lines(film: list[list[Piece]], tiny: float) -> list[Line]:
    out: list[Line] = []
    for t in _tracks(film):
        top = max(a.alpha for a in t.at)
        v = [a for a in t.at if a.alpha >= max(0.2, 0.5 * top)]
        if not v:
            continue
        # complete, and as far from its beginning as from its end
        middle = (v[0].frame + v[-1].frame) / 2
        m = max(v, key=lambda a: (round(a.x1 - a.x0), -abs(a.frame - middle)))
        out.append(
            Line(
                text=t.text,
                layer=t.layer,
                ok=t.ok,
                color=t.color,
                first=v[0].frame,
                last=v[-1].frame,
                mid=m.frame,
                box=(m.x0, m.y - m.size, m.x1, m.y + 0.3 * m.size),
                y=m.y,
                size=m.size,
                alpha=top,
                path=v,
                tiny=m.size < tiny,
            )
        )
    place = np.array(
        [(t.first, t.path[0].x0, t.path[0].x1, t.path[0].y, t.size, t.layer == "over") for t in out], "f8"
    ).reshape(-1, 6)
    # a place whose words change at least four times within two seconds is a display, not a caption
    for t, q in zip(out, place, strict=True):
        d = np.abs(place - q)
        near = (
            (d[:, 0] <= 48)
            & ((d[:, 1] < 12) | (d[:, 2] < 12))
            & (d[:, 3] < 6)
            & (d[:, 4] < 0.1 * q[4])
            & (d[:, 5] == 0)
        )
        t.running = len({out[i].text for i in np.flatnonzero(near)}) >= 5
    return out

# ------------------------------------------------------------------------------ words: read from the finished picture
# a piece of text with its place in the picture: four corners, the words, how sure it is
type Found = tuple[list[list[float]], str, float]

class Reader(Protocol):
    """What it read, None if nothing, and the seconds each step took."""

    @overload
    def __call__(self, img_content: U8) -> tuple[list[Found] | None, list[float] | None]: ...
    @overload
    def __call__(
        self, img_content: U8, *, use_det: Literal[False], use_cls: bool, use_rec: bool
    ) -> tuple[list[tuple[str, float]] | None, list[float] | None]: ...

class _Readers(Protocol):
    def RapidOCR(self, *, intra_op_num_threads: int, inter_op_num_threads: int) -> Reader: ...

@final
class Eyes(threading.local):
    """every thread has its own"""

    reader: Reader | None = None

EYES: Final[Eyes] = Eyes()

def eyes() -> Reader:
    if EYES.reader is None:
        _ = os.environ.setdefault("OMP_NUM_THREADS", "3")
        library = cast(_Readers, module("rapidocr_onnxruntime"))
        EYES.reader = library.RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
    return EYES.reader

def read_line(img: U8 | None) -> str:
    """recognise one line of type; the box is already known"""
    if img is None or min(img.shape[:2]) < 6:
        return ""
    a = img.astype("f4")
    lo, hi = np.percentile(a, 1), max(np.percentile(a, 99.7), np.percentile(a, 1) + 8)
    a = np.asarray(np.clip((a - lo) / (hi - lo) * 255, 0, 255), np.uint8)
    k = 64 / a.shape[0]
    a = like(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), a)
    a = like(cv2.copyMakeBorder(a, 6, 6, 24, 24, cv2.BORDER_REPLICATE), a)
    r, _seconds = eyes()(np.repeat(a[..., None], 3, 2), use_det=False, use_cls=False, use_rec=True)
    return " ".join(x[0] for x in r) if r else ""

def _found(img: U8) -> tuple[U8, list[Found]]:
    """the picture at the size it is read in, and every piece of text in it"""
    k = 1920 / img.shape[1]
    a = like(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), img) if k < 0.99 else img
    r, _seconds = eyes()(np.repeat(a[..., None], 3, 2))
    return a, r or []

def read_page(img: U8 | None) -> list[str]:
    """find and recognise all text of a picture"""
    return [] if img is None else [q[1] for q in _found(img)[1] if float(q[2]) > 0.5]

def read_beside(img: U8 | None, word: str) -> str:
    """read again the whole line that starts with this word"""
    if img is None:
        return ""
    a, found = _found(img)
    for q in found:
        if word in q[1].lower():
            (x0, y0), (x1, y1) = np.min(q[0], 0), np.max(q[0], 0)
            h = y1 - y0
            return read_line(a[max(0, int(y0)) : int(y1), max(0, int(x0 - 0.3 * h)) : int(max(x1, x0 + 6.5 * h))])
    return ""

def read_film(plane: Callable[[int], U8 | None], w: int) -> Reading:
    """read the lettering back from the finished frames; plane: brightness of a frame at full size"""
    try:
        ls = letters()
    except AssertionError:
        ls = None
    k = w / ls.w if ls else 1.0

    def cut(f: int, box: tuple[float, float, float, float], size: float) -> str:
        """one line of lettering, with a little air around it"""
        x0, y0, x1, y1 = box
        pad = 0.22 * size
        if (y := plane(f)) is None:
            return ""
        rows = slice(max(0, int((y0 - pad) * k)), int((y1 + pad) * k))
        return read_line(y[rows, max(0, int((x0 - 2 * pad) * k)) : int((x1 + 2 * pad) * k)].copy())

    def page(f: int) -> list[str]:
        return read_page(plane(f))

    def code_line(f: int) -> str:
        return read_beside(plane(f), "light")

    look_at = (*LINE_AT, *range(3086, FRAMES, 36))
    with cf.ThreadPoolExecutor(8) as ex:
        lines = {
            i: ex.submit(cut, t.mid, t.box, t.size)
            for i, t in enumerate(ls.lines if ls else ())
            if not t.running and not t.tiny and len(t.text) > 1
        }
        clocks = {
            (f, q.text): ex.submit(cut, f, (q.x0, q.y - q.size, q.x1, q.y + 0.3 * q.size), q.size)
            for f in CLOCK_AT
            if ls and f < len(ls.frames)
            for q in ls.frames[f]
            if re.search(r"\d\d:\d\d\.\d\d", q.text) or re.match(r"\d{4} / ", q.text)
        }
        pages = {f: ex.submit(page, f) for f in look_at}
        codes = {f: ex.submit(code_line, f) for f in look_at if f < 1908}
    return Reading(
        lines={i: q.result() for i, q in lines.items()},
        clocks={k: q.result() for k, q in clocks.items()},
        pages={f: q.result() for f, q in pages.items()},
        codes={f: q.result() for f, q in codes.items()},
    )

# ------------------------------------------------------------------------------------------------ sound
SR: Final[int] = 48000
# where the film is compared with the music, in seconds
SPOTS: Final[dict[str, tuple[int, int]]] = {"start": (1, 13), "middle": (60, 72), "end": (112, 124)}
BANDS: Final[tuple[tuple[int, int], ...]] = (
    (40, 160),
    (160, 640),
    (640, 2500),
    (2500, 5000),
    (5000, 8000),
    (8000, 11000),
    (11000, 15000),
)

def pcm(path: Path) -> F32:
    cmd = [tool("ffmpeg"), "-v", "error", "-i", path, "-map", "0:a:0", "-af", f"aresample={SR}:resampler=soxr"]
    r = run([*cmd, "-ac", "2", "-f", "f32le", "-"])
    a = np.frombuffer(r.stdout, "f4")
    if not a.size:
        raise Missing(f"no sound could be decoded from {path.name}: " + r.stderr.decode(errors="replace")[-200:])
    return a.reshape(-1, 2)

def r128(path: Path) -> Loudness:
    """EBU R 128 by ffmpeg"""
    meter = "ebur128=peak=true:framelog=quiet:metadata=1,ametadata=print:key=lavfi.r128.M:file=-"
    r = run([tool("ffmpeg"), "-hide_banner", "-nostats", "-i", path, "-map", "0:a:0", "-af", meter, "-f", "null", "-"])
    s = r.stderr.decode(errors="replace")
    s = s[s.rfind("Summary:") :]

    def said(name: str) -> float:
        return float(re.findall(rf"{name}:\s+(-?[\d.]+|-inf|nan)", s)[-1])

    t = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stdout.decode())]
    m = [float(x) for x in re.findall(r"lavfi\.r128\.M=(\S+)", r.stdout.decode())]
    return Loudness(
        integrated=said("I"),
        span=said("LRA"),
        peak=said("Peak"),
        t=np.array(t[: len(m)]),
        momentary=np.array(m[: len(t)]),
    )

def lag_of(film: F32, music: F32, t0: float, t1: float, reach: float = 0.35) -> Lag:
    """seconds by which the film's sound runs behind the music around [t0,t1] of film time, and the correlation at
    that point"""
    a: F64 = film[int(t0 * SR) : int(t1 * SR)].mean(1).astype("f8")
    r, s = int(reach * SR), int(t0 * SR)
    b = np.zeros(len(a) + 2 * r)
    lo = max(0, s - r)
    seg = music[lo : s + len(a) + r].mean(1)
    b[lo - (s - r) : lo - (s - r) + len(seg)] = seg
    a, b = a - a.mean(), b - b.mean()
    c: F64 = fftconvolve(b, a[::-1], "valid")  # c[i] = sum a[n] b[n+i]
    e = np.r_[0, np.cumsum(b**2)]
    c = c / (np.sqrt(np.maximum(1e-12, e[len(a) :] - e[: -len(a)])) * np.linalg.norm(a) + 1e-12)
    i = int(np.argmax(c))
    d = 0.0
    if 0 < i < len(c) - 1:
        before, here, after = c[i - 1 : i + 2]
        d = 0.5 * (before - after) / (before - 2 * here + after - 1e-15)
    return Lag(seconds=(r - i - d) / SR, likeness=float(c[i]))

def runs(hit: Bools) -> tuple[Ints, Ints]:
    """where a condition begins and where it ends"""
    e = np.flatnonzero(np.diff(np.r_[0, hit.astype("i1"), 0]))
    return e[::2], e[1::2]

def envelope[D: np.floating](x: NDArray[D]) -> NDArray[D]:
    """200 per second"""
    hop = SR // 200
    return np.sqrt(np.maximum(1e-14, (x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)))

def spectrum(x: F32) -> F64:
    parts = [
        np.abs(np.fft.rfft(x[i : i + 8192].mean(1) * np.hanning(8192))) ** 2 for i in range(0, len(x) - 8192, 48000)
    ]
    return np.mean(parts, 0)

def in_place(music: F32, delay: float, n: int) -> F32:
    """the music alone, n samples long, as late as the film plays it, to a fraction of a sample"""
    k0, frac = math.floor(delay * SR), delay * SR - math.floor(delay * SR)
    src = music
    if min(frac, 1 - frac) > 0.02:
        size = 1 << math.ceil(math.log2(len(music) + 64))
        turn = np.exp(-2j * np.pi * np.fft.rfftfreq(size)[:, None] * frac)
        src = np.fft.irfft(np.fft.rfft(music, size, axis=0) * turn, size, axis=0)[: len(music)].astype("f4")
    elif frac > 0.5:
        k0 += 1
    out = np.zeros((n, 2), "f4")
    j0, j1 = max(0, k0), min(n, k0 + len(src))
    out[j0:j1] = src[j0 - k0 : j1 - k0]
    return out

@once
def sound() -> Sound:
    film = film_file()
    if probe().a is None:
        raise Missing("the film has no sound")
    if not BGM.exists():
        raise Missing(f"the music is not there: {BGM}")
    return kept("sound", digest(film.key, BGM), lambda: _listen(film.path))

def _listen(path: Path) -> Sound:
    with cf.ThreadPoolExecutor(6) as ex:
        samples = ex.submit(pcm, path), ex.submit(pcm, BGM)
        meters = ex.submit(r128, path), ex.submit(r128, BGM)
        a, m = (q.result() for q in samples)
        loudness, music = (q.result() for q in meters)
    seconds = len(a) / SR
    grid = [(t, t + 4.0) for t in np.arange(1, min(seconds, 128) - 4, 3.0)]
    drift = np.array([(t0 + 2, *lag_of(a, m, t0, t1, 0.2)) for t0, t1 in grid], float).reshape(-1, 3)
    # null test: shift the music by the measured delay, fit one gain per second, look at what is left over
    ref = in_place(m, float(np.median(drift[:, 1])) if len(drift) else OFFSET, len(a))
    w = int(seconds)
    x, y = (q[: w * SR].reshape(w, SR, 2).astype("f8") for q in (a, ref))
    power: F64 = (y**2).sum((1, 2)) + 1e-9
    gain = float(np.sum(x * y) / np.sum(y * y))

    def like(p: F64, q: F64) -> float:
        return float(np.corrcoef(p.ravel(), q.ravel())[0, 1])

    # spectrum of the film against the music, in octaves
    f = np.fft.rfftfreq(8192, 1 / SR)
    sa, sb = spectrum(a), spectrum(ref)
    bands: dict[tuple[int, int], float] = {}
    for lo, hi in BANDS:
        at = (f >= lo) & (f < hi)
        bands[lo, hi] = float(10 * np.log10(sa[at].sum() / (gain * gain * sb[at].sum() + 1e-20) + 1e-20))
    mono = a.mean(1)
    peak = np.abs(a).max()
    pinned = [runs(np.abs(a[:, c]) >= peak * 0.9999) for c in (0, 1)]  # samples at the ceiling
    # milliseconds of digital silence
    silent = runs(np.abs(a).max(1)[: len(a) // 48 * 48].reshape(-1, 48).max(1) < 1e-5)
    return Sound(
        seconds=seconds,
        loudness=loudness,
        music=music,
        music_seconds=len(m) / SR,
        lag={k: lag_of(a, m, *v) for k, v in SPOTS.items() if v[1] <= seconds},
        drift=drift,
        gain=(x * y).sum((1, 2)) / power,
        level=10 * np.log10(power / SR / 2 + 1e-12),
        rest=10 * np.log10(((x - gain * y) ** 2).sum((1, 2)) / (gain * gain * power) + 1e-12),
        chan=[[like(x[..., i], y[..., j]) for j in (0, 1)] for i in (0, 1)],
        side=like(x[..., 0] - x[..., 1], y[..., 0] - y[..., 1]),
        bands=bands,
        env=envelope(mono),
        low=envelope(sosfiltfilt(butter(4, [35, 110], "bandpass", fs=SR, output="sos"), mono)),
        quiet_head=float(20 * np.log10(np.sqrt((a[: int(0.055 * SR)] ** 2).mean()) + 1e-9)),
        peak=float(peak),
        flat=max(int((end - start).max(initial=0)) for start, end in pinned),
        holes=[(float(s) / 1000, int(t - s)) for s, t in zip(*silent, strict=True) if t - s >= 10],
    )

def beat_period(env: F64, lo: float = 0.40, hi: float = 0.55, rate: int = 200) -> float:
    """Period of the beat in seconds, from the strongest attacks alone: the period whose phases agree best (no tempo
    is assumed)."""
    d = np.maximum(0, np.diff(env, prepend=env[0]))
    d[d < np.percentile(d, 97)] = 0
    i = np.flatnonzero(d)
    t, w = i / rate, d[i]

    def score(period: F64) -> F64:
        return np.abs((w[None] * np.exp(2j * np.pi * t[None] / period[:, None])).sum(1))

    ts = np.arange(lo, hi, 2e-4)
    b = ts[np.argmax(score(ts))]
    for s in (2e-5, 1e-6):
        ts = np.arange(b - 12 * s, b + 12 * s, s)
        b = ts[np.argmax(score(ts))]
    return float(b)

# ------------------------------------------------------------------------------------------------ renders
# how many rows one block holds, by the number of the compression
ROWS: Final[dict[int, int]] = {0: 1, 1: 1, 2: 1, 3: 16, 4: 32, 5: 16, 6: 32, 7: 32, 8: 32, 9: 256}

@final
@dataclass(slots=True)
class Attributes:
    """what an EXR header says about one part"""

    texts: dict[str, str] = field(default_factory=dict)
    numbers: dict[str, int] = field(default_factory=dict)
    windows: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    channels: list[str] = field(default_factory=list)

    def take(self, name: str, kind: bytes, v: bytes) -> None:
        match kind:
            case b"string":
                self.texts[name] = v.decode("utf8", "replace")
            case b"int":
                self.numbers[name] = struct.unpack("<i", v)[0]
            case b"box2i":
                self.windows[name] = struct.unpack("<4i", v)
            case b"compression":
                self.numbers[name] = v[0]
            case b"chlist":  # name, type, linear flag, sampling x and y; an empty name ends the list
                q = 0
                while v[q] != 0:
                    e = v.index(b"\0", q)
                    self.channels.append(v[q:e].decode("latin1"))
                    q = e + 17
            case _:
                pass

    def size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.windows["dataWindow"]
        return x1 - x0 + 1, y1 - y0 + 1

    def chunks(self) -> int:
        return self.numbers.get("chunkCount") or math.ceil(self.size()[1] / ROWS[self.numbers["compression"]])

def _parts_of(b: bytes, several: bool) -> tuple[list[Attributes], int]:
    """the parts an EXR file describes at its beginning, and where the description ends"""
    p = 8
    parts: list[Attributes] = []

    def word() -> bytes:
        nonlocal p
        start, p = p, b.index(b"\0", p) + 1
        return b[start : p - 1]

    while True:
        at = Attributes()
        while b[p] != 0:
            name, kind = word().decode("latin1"), word()
            n = struct.unpack("<i", b[p : p + 4])[0]
            at.take(name, kind, b[p + 4 : p + 4 + n])
            p += 4 + n
        p += 1
        parts.append(at)
        if not several:
            return parts, p
        if b[p] == 0:
            return parts, p + 1

def exr_header(path: Path) -> Header:
    """Read an EXR header ourselves: fast enough for every file, and it notices files that were cut short."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        b = f.read(65536)
        magic, version = struct.unpack("<II", b[:8]) if len(b) >= 8 else (0, 0)
        if magic != 20000630:
            return Header(why="not an EXR file")
        several = bool(version & 0x1000)
        try:
            parts, p = _parts_of(b, several)
            w, h = parts[0].size()
            m = sum(q.chunks() for q in parts)
            _ = f.seek(p)
            off = np.frombuffer(f.read(8 * m), "<u8")
            end = 0
            if len(off) == m and off.min() > 0 and off.max() < size - 8:
                last = int(off.max()) + 4 * several
                _ = f.seek(last)
                end = last + 8 + struct.unpack("<ii", f.read(8))[1]
        except (ValueError, IndexError, KeyError, struct.error) as e:
            return Header(why=f"broken header ({type(e).__name__})")
    texts = {k: v for q in parts for k, v in q.texts.items()}
    spaces = (q.texts.get("colorInteropID", "data") for q in parts)
    return Header(
        why="" if len(off) == m and 0 < end <= size else "cut short",
        w=w,
        h=h,
        channels=[f"{q.texts.get('name', '')}:{c}" for q in parts for c in q.channels],
        frame=texts.get("Frame"),
        software=texts.get("Software"),
        space=next((s for s in spaces if s != "data"), None),
        samples=next((v for k, v in texts.items() if k.endswith(".samples")), None),
    )

def exr_pixels(path: Path) -> Pixels:
    """is every number finite, how bright does it get, and a thumbnail to compare with the finished film"""
    bad = 0
    rgb: dict[str, NDArray[np.float16 | np.float32 | np.uint32]] = {}
    for name, a in exr.separate(str(path)).items():
        if "Noisy" in name:
            continue
        bad += int(a.size - np.isfinite(a).sum())
        if name.split(".")[-1] in "RGB" and ("Combined" in name or "." not in name):
            rgb[name[-1]] = a
    if len(rgb) < 3:
        return Pixels(bad=bad)
    r, g, b = (k * rgb[c].astype("f4") for c, k in zip("RGB", LUMA, strict=True))
    y = np.nan_to_num(0 + r + g + b, nan=0, posinf=0, neginf=0)
    size = 96, max(1, round(96 * y.shape[0] / y.shape[1]))
    thumb = f32(cv2.resize(f32(np.log1p(8 * np.clip(y, 0, 1e4))), size, interpolation=cv2.INTER_AREA))
    top = max(np.nanmax(np.where(np.isfinite(c), c, 0)) for c in rgb.values())
    return Pixels(bad=bad, top=float(top), thumb=thumb)

def where_is(f: int) -> Path | None:
    """file that supplies film frame f: shots/<shot>/<frame>.exr, or a part of the shot such as shots/S27a/"""
    sid = next(s for s, (a, b) in shots().items() if a <= f <= b)
    places = (ROOT / "shots" / sid, *_parts(sid))
    return next((q for d in places if (q := d / f"{f:04d}.exr").exists()), None)

@functools.cache
def _parts(sid: str) -> list[Path]:
    d = ROOT / "shots"
    return sorted(p for p in d.iterdir() if p.is_dir() and re.match(sid + r"(?!\d)", p.name)) if d.exists() else []

def _memo(p: Path) -> Memo:
    """what earlier runs have found out, if they had the same instruments"""
    try:
        with open(p, "rb") as f:
            memo: Memo = pickle.load(f)
        return memo if memo.version == SOURCE else Memo(SOURCE)
    except Exception:
        return Memo(SOURCE)

def _signed(p: Path) -> Header:
    """Header of a render. One that is composed of several (S30) inherits the signature of its parts, shots/S30/_A, _B,
    _C."""
    h = exr_header(p)
    if h.software:
        return h
    own = [exr_header(o) for o in sorted(p.parent.glob(f"_*/{p.name}"))]
    if not own or not all(o.software for o in own):
        return h
    o = own[0]
    return replace(h, software=o.software, frame=o.frame, space=o.space, samples=o.samples, parts=len(own))

@once
def renders() -> Renders:
    """a header for every render that exists, and the pixels of a sample"""
    t = shots()
    p = CACHE / "renders.pkl"
    memo = _memo(p)
    step = int(os.environ.get("EXR_STEP", "24"))
    frames = [f for a, b in t.values() for f in range(a, b + 1)]
    deep = {f for a, b in t.values() for f in (a, (a + b) // 2, b, *range(a + step // 2, b, step))}

    def one(f: int) -> tuple[Header, Pixels | None] | None:
        if (q := where_is(f)) is None:
            return None
        st = q.stat()
        k: FileKey = str(q), st.st_size, st.st_mtime_ns
        if (h := memo.heads.get(k)) is None:
            h = _signed(q)
            if h.software or h.why:
                memo.heads[k] = h
        if (x := memo.pixels.get(k)) is None and f in deep:
            try:
                x = memo.pixels[k] = exr_pixels(q)
            except Exception as e:
                x = Pixels(bad=-1, why=str(e)[:120])
        return h, x

    with cf.ThreadPoolExecutor(16) as ex:
        found = dict(zip(frames, ex.map(one, frames), strict=True))
    if memo.heads or memo.pixels:
        store(p, memo)
    return Renders(
        head={f: q[0] for f, q in found.items() if q},
        pix={f: q[1] for f, q in found.items() if q and q[1]},
        missing=[f for f, q in found.items() if not q],
        total=len(frames),
    )

# ------------------------------------------------------------------------------------------------ scripts
BROKEN: Final[dict[str, str]] = {}  # {relative path: complaint} of scripts that are not valid Python; filled by code()

def _script(text: str) -> Script:
    tree = ast.parse(text)
    doc = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Module | ast.FunctionDef | ast.ClassDef)
        and n.body
        and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }
    words = [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc
    ]
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    return Script(text=text, tree=tree, strings=words, imports={m.split(".")[0] for m in mods})

@once
def code() -> dict[str, Script]:
    """{relative path: script} of every script that draws the film: shots, their library, her materials and rig, the
    finishing"""
    out: dict[str, Script] = {}
    for pat in (
        "blender/shots/*.py",
        "blender/lib/*.py",
        "char/lib/*.py",
        "char/modules/*.py",
        "char/build.py",
        "comp/*.py",
    ):
        for p in sorted(ROOT.glob(pat)):
            name = p.relative_to(ROOT).as_posix()
            try:
                out[name] = _script(p.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError as e:
                BROKEN[name] = f"line {e.lineno}: {e.msg}"
    if not out:
        raise Missing("there are no scripts under blender/ and comp/")
    return out

def constant(tree: ast.Module, name: str) -> ast.expr | None:
    """what a script assigns to one of its constants"""
    for n in tree.body:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and isinstance(n, ast.Assign | ast.AnnAssign):
            return n.value
    return None

def _number(node: ast.expr | None, p: str, deep: int = 4) -> int | None:
    """the value of a small constant expression in script p: 24, SUN_N, W2.N, SUN_N // 2 ... or None"""
    match node:
        case ast.Constant(value=int(v)) if type(v) is int:
            return v
        case ast.BinOp(left=left, op=op, right=right):
            a, b = _number(left, p, deep), _number(right, p, deep)
            if a is None or not b:
                return None
            match op:
                case ast.Mult():
                    return a * b
                case ast.Add():
                    return a + b
                case ast.Sub():
                    return a - b
                case ast.FloorDiv() | ast.Div():
                    return a // b
                case _:
                    return None
        case ast.Attribute(value=ast.Name(id=owner), attr=name) if deep:  # W2.N: a constant of another script
            q = _imported(p).get(owner)
            return _number(ast.Name(name), q, deep - 1) if q else None
        case ast.Name(id=name) if deep:
            if own := constant(code()[p].tree, name):
                return _number(own, p, deep - 1)
            for n in code()[p].tree.body:
                if not isinstance(n, ast.ImportFrom) or not (q := _file(n.module or "")):
                    continue
                there = next((a.name for a in n.names if a.name == "*" or (a.asname or a.name) == name), None)
                if there and (v := _number(ast.Name(name if there == "*" else there), q, deep - 1)) is not None:
                    return v
            return None
        case _:
            return None

def _file(module: str) -> str | None:
    """blender.shots.worlds: its script, if it belongs to the film"""
    p = module.replace(".", "/") + ".py"
    return p if p in code() else None

def _imported(p: str) -> dict[str, str]:
    """{name: script} of the modules that script p calls by a name"""
    out: dict[str, str] = {}
    for n in ast.walk(code()[p].tree):
        if isinstance(n, ast.Import):
            named = [(a.asname or a.name, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            named = [(a.asname or a.name, f"{n.module}.{a.name}") for a in n.names]
        else:
            continue
        out |= {name: q for name, module in named if (q := _file(module))}
    return out

def _round(fns: list[ast.FunctionDef], p: str) -> int:
    """16, 24 or 12, if the loops of these functions go round so often, alone or together with those around them; or
    0"""
    single: set[int] = set()
    rounds: set[int] = set()

    def walk(node: ast.AST, times: int) -> None:
        for q in ast.iter_child_nodes(node):
            k = 1
            if isinstance(q, ast.For | ast.comprehension):
                match q.iter:
                    case ast.Call(func=ast.Name(id="range"), args=[last]):
                        k = _number(last, p) or 1
                    case ast.Tuple(elts=items) | ast.List(elts=items):
                        k = len(items)
                    case _:
                        pass
                single.add(k)
                rounds.update((k, k * times))
            walk(q, times * k)

    for fn in fns:
        walk(fn, 1)
    return 16 if 16 in single else 24 if 24 in rounds else 12 if 12 in rounds else 0

def _methods(fn: ast.FunctionDef, tree: ast.Module) -> list[ast.FunctionDef]:
    """the methods of this script that a function calls"""
    called = {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    return [f for c in classes for f in c.body if isinstance(f, ast.FunctionDef) and f.name in called]

def petals() -> dict[str, int]:
    """{script.function: how many petals or rays it draws} for every sun, flower and rose of the film: its own n
    (times its layers), otherwise the round it walks"""
    out: dict[str, int] = {}
    for p, c in code().items():
        for fn in ast.walk(c.tree):
            if not isinstance(fn, ast.FunctionDef) or not (
                re.search("emblem|starburst|cursor_sun|rose_window|flower_mesh|sunflower", fn.name)
                or ("emblem" in (ast.get_docstring(fn) or "") and "flower" in fn.name)
            ):
                continue
            name = f"{Path(p).stem}.{fn.name}"
            own = {a.arg: _number(d, p) for a, d in zip(fn.args.args[::-1], fn.args.defaults[::-1])}
            if n := own.get("n"):
                out[name] = n * (own.get("layers") or 1)
                continue
            if k := _round([fn], p) or _round(_methods(fn, c.tree), p):
                out[name] = k
    return out

# ------------------------------------------------------------------------------------------------ the four worlds
# what decides the formulas, apart from the engine of the water
DRAWN_WITH: Final[frozenset[str]] = frozenset(
    {
        "worlds.py",
        "inkpaint.py",
        "seq.py",
        "S10.py",
        "ndsl.py",
        "kit.py",
        "opus_lib.py",
        "shot.py",
        "window2d.py",
    }
)

@once
def formulas() -> Formulas:
    """The four worlds, measured by running their own code (worlds.py), and what docs/worlds.md says about each of
    them. Also the names that the code of the window engraves."""
    doc = read("docs", "worlds.md")
    _ = read("blender", "shots", "worlds.py")
    dep = [p for d in ("shots", "lib") for p in sorted((ROOT / "blender" / d).glob("*.py")) if p.name in DRAWN_WITH]
    dep += [p for n in ("core.py", "wave.py", "wave_shape.py", "plan11.py") if (p := ROOT / "fx" / n).exists()]
    dep += [p for p in [ROOT / "tests/names.txt"] if p.exists()]

    def make() -> Worlds:
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            out = Path(tmp) / "worlds.pkl"
            # the engine that made the pictures runs on the processor, so that the graphics card stays free
            r = own_process("worlds.py", out, env={"NUMBA_CACHE_DIR": str(CACHE / "numba"), "FX_DEVICE": "cpu"})
            if not out.exists():
                raise Missing("the code of the worlds does not run: " + last_words(r))
            with open(out, "rb") as f:
                return pickle.load(f)

    parts = re.split(r"^(?=#{1,4} )", doc, flags=re.M)

    def pick(*w: str) -> str:
        return "\n".join(p for p in parts if re.search("|".join(w), p.split("\n")[0], re.I)) or doc

    said = Said(
        flowers=pick("flower", "phyllo", "花"),
        waves=pick("wave", r"\bsea\b", "gerstner", "海"),
        mountains=pick("mountain", "ridge", "multifractal", "山"),
        galaxy=pick("galax", "spiral", "star", "星"),
    )
    return Formulas(doc=said, code=kept("formulas", digest(*dep), make))

def undocumented(text: str, *values: float) -> list[float]:
    """which of these numbers does the document not mention?"""
    known = [float(x) for x in re.findall(r"(?<![\w.])\d*\.?\d+", text)]
    return [v for v in values if not any(abs(v - k) <= 0.0051 * max(1.0, abs(v)) for k in known)]

# ----------------------------------------------------------------------------------- measures shared by several panes
def frames(sl: slice[int, int, None]) -> Ints:
    """the frames of a slice that exist in the finished film"""
    f = np.arange(sl.start, min(sl.stop, sight().n))
    if not len(f):
        raise Missing(f"the film ends before frame {sl.start}")
    return f

def around(d: F32, f: int, near: int, far: int) -> float:
    """typical size of a signal on both sides of frame f, leaving out the frames next to it"""
    q = np.r_[d[max(1, f - far) : max(1, f - near)], d[f + near + 1 : f + far + 1]]
    return float(np.median(q)) if len(q) else 0.0

def landing(f: int, look: int = 4) -> Landing:
    """Where does the picture change first, and hardest, around frame f?"""
    d = sight().change
    if f + look >= len(d):
        raise Missing(f"the film ends before frame {f}")
    w = d[f - look : f + look + 1]
    g = f - look + int(np.argmax(w >= 0.5 * w.max()))
    return Landing(frame=g, levels=float(d[g]), calm=float(d[g] / max(0.2, around(d, f, look, look + 10))))

def cuts(a: int, b: int, ratio: float, level: float, lasting: bool = False) -> list[int]:
    """Frames in a..b where one picture replaces another: a jump far larger than the motion on both sides of it.
    lasting: only if the new picture is built differently, or stays. A flash of light keeps the picture and goes away;
    a cut, or a jump inside a take, does neither."""
    d, r, c = sight().change, sight().like, sight().rgb[:, SCOPE_ROWS]

    def mean(first: int, end: int) -> F32:
        return c[first:end].mean(0, dtype="f4")

    def stays(f: int) -> bool:
        return float(np.abs(mean(f + 2, f + 5) - mean(max(0, f - 3), f)).mean()) > 0.7 * d[f]

    def new(f: int) -> bool:
        return r[f] < 0.55 or r[f] < min(r[f - 1], r[f + 1]) - 0.12 or stays(f)

    return [
        f
        for f in range(max(2, a), min(b + 1, len(d) - 1))
        if d[f] >= level and d[f] >= ratio * max(d[f - 1], d[f + 1]) and (not lasting or new(f))
    ]

def pulse(x: F32, a: int, b: int) -> tuple[float, float]:
    """Does x pulse with the beat between frames a and b?  -> (strength, best period)
    strength: power at 11.25 frames and its next two harmonics over the power beside them, chance gives about 1.
    best period: the one between 8 and 16 frames that explains the signal best, whatever we hoped for."""
    y = np.asarray(x[a : b + 1], "f8")
    n, t = len(y), np.arange(len(y))
    w = np.lib.stride_tricks.sliding_window_view(np.pad(y, 12, "reflect"), 25)
    # measured against its surroundings, so that a few loud moments do not drown the rhythm
    y = np.clip(y / (np.median(w, 1) + 1e-3 + 0.05 * np.median(y)), 0, 3)
    y = (y - np.convolve(np.pad(y, 12, "reflect"), np.ones(25) / 25, "valid")) * np.hanning(n)

    def power(k: float) -> float:
        return abs((y * np.exp(-2j * np.pi * k * t / n)).sum()) ** 2

    def at(period: float) -> float:
        return sum(power(h * n / period) for h in (1, 2, 3))

    side = np.mean([power(h * n / BEAT + s) for h in (1, 2, 3) for s in (-3.5, -2.5, 2.5, 3.5)])
    ts = np.arange(8, 16, 0.05)
    return float(at(BEAT) / (3 * side + 1e-12)), float(ts[int(np.argmax([at(q) for q in ts]))])

def attacks(x: F32, a: int, b: int, least: float = 0.35) -> list[int]:
    """frames between a and b where a signal jumps up suddenly, at least so strongly compared with its greatest jump"""
    d = np.r_[0, np.diff(np.asarray(x, "f8"))]
    top = d[a : b + 1].max()
    return [f for f in range(a, min(b + 1, len(d) - 1)) if d[f] >= least * top and d[f] >= d[f - 1] and d[f] > d[f + 1]]

def lab(rgb: Floats | U8) -> tuple[Floats, Floats, Floats]:
    """display RGB 0..255 -> lightness, chroma, hue in degrees (CIE Lab)"""
    q = rgb.reshape(-1, rgb.shape[-2], 3).astype("f4") / 255
    v = f32(cv2.cvtColor(q, cv2.COLOR_RGB2LAB)).reshape(rgb.shape)
    return v[..., 0], np.hypot(v[..., 1], v[..., 2]), np.degrees(np.arctan2(v[..., 2], v[..., 1])) % 360

def tint(sl: slice[int, int, None], step: int = 1) -> tuple[Floats, Floats, Floats]:
    """colour of every frame of a slice: L, C, h arrays (frames, rows, columns) inside the picture"""
    f = frames(sl)[::step]
    return lab(sight().rgb[f][:, SCOPE_ROWS])

def share(chroma: Floats, hue: Floats, lo: float, hi: float, least: float = 4) -> Floats:
    """how much of the colour of each frame has a hue between lo and hi (weighted by its strength)"""
    w = np.where(chroma > least, chroma, 0)
    m = (hue >= lo) & (hue < hi)
    return (w * m).sum((1, 2)) / np.maximum(w.sum((1, 2)), 1e-6)

# Lab hue: hair #E3692F is 51, gold 75; indigo #16233F is 275
WARM: Final[tuple[int, int]] = (25, 100)
BLUE: Final[tuple[int, int]] = (225, 305)

def linear(rgb: Floats) -> Floats:
    s = rgb / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

def _cells() -> Floats:
    """linear light on a 32x18 grid"""
    s = sight()
    return linear(s.rgb.reshape(s.n, 18, 3, 32, 3, 3).mean((2, 4), dtype="f4"))

def turns(v: Floats) -> Ints:
    """+1/-1 where the brightness of a cell turns by 10 % or more while the darker side is below 0.80 (WCAG 2.2)"""
    turn = np.zeros(v.shape, "i1")
    ext, d = v[0].copy(), np.zeros(v[0].shape, int)  # the last extreme of every cell, and the way it has gone since
    for i in range(1, len(v)):
        x = v[i]
        grow = ((d > 0) & (x > ext)) | ((d < 0) & (x < ext))
        ext[grow] = x[grow]
        t = (np.abs(x - ext) >= 0.10) & (np.minimum(x, ext) < 0.80) & ~grow
        s = np.where(x > ext, 1, -1)
        turn[i] = np.where(t, s, 0)
        d = np.where(t, s, d)
        ext[t] = x[t]
    return turn

def _reddenings(c: Floats, y: Floats) -> Bools:
    """changes into or out of saturated red (R/(R+G+B) >= 0.8, chromaticity moves by more than 0.2); y: brightness"""
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    x, z = 0.4124 * r + 0.3576 * g + 0.1805 * b, 0.0193 * r + 0.1192 * g + 0.9505 * b
    q = x + 15 * y + 3 * z + 1e-6
    u, v = 4 * x / q, 9 * y / q
    sat = (r / (r + g + b + 1e-6) >= 0.8) & (r > 0.02)
    red = np.zeros(y.shape, bool)
    u0, v0, s0 = u[0].copy(), v[0].copy(), sat[0].copy()
    for i in range(1, len(y)):
        t = (np.hypot(u[i] - u0, v[i] - v0) > 0.2) & (sat[i] | s0) & (np.maximum(y[i], y[i - 1]) > 0.005)
        red[i] = t
        u0[t], v0[t], s0[t] = u[i][t], v[i][t], sat[i][t]
    return red

@once
def flashes() -> Flashes:
    """WCAG 2.2, on a 32x18 grid"""
    c = _cells()
    v: Floats = c @ LUMA
    return Flashes(turn=turns(v), red=_reddenings(c, v), lum=v)

def crowded(turned: Bools | Ints, a: int = 0, b: int | None = None) -> Bools:
    """For every second that starts between a and b: which cells turn seven times or more, that is, flash more than
    three times. (seconds, 18, 32)"""
    c = np.cumsum(np.r_[np.zeros((1, 18, 32), "i4"), (turned[a:b] != 0).astype("i4")], 0)
    return (c[FPS:] - c[:-FPS]) >= 7 if len(c) > FPS else np.zeros((1, 18, 32), bool)

def pulses(longest: int, area: float = 0.25) -> list[int]:
    """Flashes of a large part of the screen: at least a quarter of it turns, and turns back within so many frames.
    [first frame of each]"""
    t = flashes().turn != 0
    n, soon = len(t), np.zeros(t.shape, bool)
    # turns alternate between up and down by construction, so the next turn of a cell is always the way back
    for k in range(1, longest + 1):
        soon[: n - k] |= t[k:]
    q = (t & soon).mean((1, 2))
    hit = np.flatnonzero(q + np.r_[0, q[:-1]] >= area)  # the edge of a flash may take two frames
    return [int(f) for f in hit if f - 1 not in hit and f - 2 not in hit]

@once
def areas() -> Areas:
    """Flashes of connected areas (WCAG 2.2: flashes count when they happen together over a quarter of a 10 degree
    field). What moves through a picture makes single spots brighter and
    darker, that is not a flash; an area flashes when its MEAN brightness turns by 10 % or more while the darker side
    is below 0.80.
    The tiles are 16 to 18 of the 32 x 18 fields large, a quarter of a 10 degree field; 0/1 for every frame and field"""
    v: Floats = _cells() @ LUMA

    def tile(size: tuple[int, int]) -> Ints:
        smooth = [f32(cv2.blur(f32(q), size, borderType=cv2.BORDER_REFLECT)) for q in v]
        return np.abs(turns(np.stack(smooth)))

    return Areas(
        screen=np.abs(turns(v.mean((1, 2), keepdims=True))),
        tiles={size: tile(size) for size in ((6, 3), (4, 4), (3, 6))},
    )

def busiest(t: Ints) -> tuple[int, int]:
    """most turns of one area within a second, and the frame where that second starts"""
    c = np.cumsum(np.concatenate([np.zeros((1, *t.shape[1:]), "i4"), t.astype("i4")]), 0)
    m = (c[FPS:] - c[:-FPS]).max((1, 2))
    return int(m.max()), int(m.argmax())

def blinks(longest: int) -> list[tuple[int, int]]:
    """[(frame, frame)] the whole screen turns bright and dark again, or the other way, within so many frames"""
    i = np.flatnonzero(areas().screen[:, 0, 0])
    return [(int(a), int(b)) for a, b in itertools.pairwise(i) if b - a <= longest]

def scope_edges() -> list[Edge]:
    """height of the black above and below the picture, in rows of the film, in the frames before the second drop that
    are bright enough at the edge to be measured"""
    s = sight()
    e = round((s.h - s.w / 2.39) / 2)
    f = np.arange(0, min(2004, s.n))
    k = max(2, s.h // 400)
    ok = (s.rows[f, e + k] > 45) & (s.rows[f, s.h - 1 - e - k] > 45)

    def edge(i: int) -> Edge:
        lit = s.rows[i] > 30
        return Edge(frame=i, top=int(np.argmax(lit)), bottom=int(np.argmax(lit[::-1])))

    return [edge(int(i)) for i in f[ok]]

def mid(f: int) -> U8:
    """frame f at 480x270, Y'CbCr (only the frames in KEEP)"""
    if f not in sight().mid:
        raise Missing(f"the film ends before frame {f}")
    return sight().mid[f]

def matte(f: int) -> F32:
    """where the heroine herself stands in film frame f, 0..1 at 480x270: the matte that her render carries along
    (channel char)"""
    if (q := where_is(f)) is None:
        raise Missing(f"there is no render for frame {f}")
    for n, c in exr.separate(str(q)).items():
        if ".char" in n:
            m = np.nan_to_num(np.asarray(c, "f4")).clip(0, 1)
            h = round(480 * m.shape[0] / m.shape[1])
            out = np.zeros((270, 480), "f4")
            out[(270 - h) // 2 : (270 - h) // 2 + h] = cv2.resize(m, (480, h), interpolation=cv2.INTER_AREA)
            return out
    raise Missing(f"the render of frame {f} does not know where she stands")

def oranges(f: int) -> list[Patch]:
    """every strongly orange patch of frame f"""
    y, u, v = mid(f).astype("f4")
    _light, c, h = lab(np.clip(yuv2rgb(y, u, v), 0, 255)[None])
    m = (c[0] > max(45, 0.62 * np.percentile(c[0], 99.9))) & (h[0] > 20) & (h[0] < 80)
    n, _labels, stats, centres = cv2.connectedComponentsWithStats(np.asarray(m, np.uint8))
    st, at = np.asarray(stats, np.int32), np.asarray(centres, np.float64)
    return [Patch(at[k][0] / SH, at[k][1] / SH, st[k][4] / m.size) for k in range(1, n) if st[k][4] > 1e-4 * m.size]

def petal_path(a: int, land: int, b: int) -> dict[int, Patch | None]:
    """Follow the one orange petal: while it falls it is the largest orange thing in the picture; once it has landed,
    it is the thing that stays where it was
    (the camera pulls back, and her orange dress comes into view)."""

    def nearest(f: int, was: Patch) -> Patch | None:
        def far(q: Patch) -> float:
            return math.hypot(q.x - was.x, q.y - was.y)

        q = min(oranges(f), key=far, default=None)
        return q if q and far(q) < 0.15 else None

    at = {f: max(oranges(f), key=lambda q: q.area, default=None) for f in range(a, land + 1)}
    was = at[land]
    for f in range(land + 1, b + 1):
        was = at[f] = nearest(f, was) if was else None
    return at

# ------------------------------------------------------------------------------------------------ rays, counted
CIRCLE: Final[F32] = np.linspace(0, 2 * np.pi, 720, endpoint=False).astype("f4")

class Heart(NamedTuple):
    """a place that may be the middle of a figure of rays; the best has the highest score"""

    score: float
    x: float
    y: float
    reach: float

class Circles(NamedTuple):
    v: Floats  # brightness along the circles
    spectrum: Complexes
    order: Ints  # how often the pattern repeats that dominates each of them
    share: Floats  # how much of the pattern repeats so often

def rays(f: int) -> tuple[int, float]:
    """Count the rays of the brightest figure in the picture. -> (how many, how evenly they stand, 0..1)
    It finds the heart of the figure, draws circles around it one pixel apart, and asks each of them: how often does
    the pattern repeat, and in how many of these places
    does a ray really stand? Far from the heart a circle meets only the long rays, so the circles that meet the most
    count. No number is preferred."""
    return count_rays((mid(f)[0, 36:234].astype("f4") - 16) * 255 / 219)

def _circles(s: Floats, at: Heart, step: int = 1) -> Circles:
    r = np.arange(4, at.reach, dtype="f4")[:, None]
    x = np.float32(at.x) + r * np.sin(CIRCLE[::step])
    y = np.float32(at.y) - r * np.cos(CIRCLE[::step])
    v = like(cv2.remap(s, x, y, cv2.INTER_LINEAR, borderValue=0), s)
    fs: Complexes = np.fft.rfft(v, axis=1) * 2 / v.shape[1]
    fs[:, :5] = 0
    p = np.abs(fs) ** 2
    k = 5 + p[:, 5:41].argmax(1)
    q = np.sqrt([p[i, n::n].sum() / (p[i].sum() + 1e-6) for i, n in enumerate(k)])
    return Circles(v, fs, k, q * (p.max(1) > 100))  # a circle with hardly any contrast says nothing

def _heart(s: Floats) -> Heart | None:
    """The heart is where the light is thickest; its reflection is another candidate."""
    hot = (s > min(235, np.percentile(s, 99.5) * 0.92)).astype("u1")
    thick = cv2.distanceTransform(hot, cv2.DIST_L2, 5)
    found: list[Heart] = []
    for _ in range(4):
        _least, d, _where, (x, y) = cv2.minMaxLoc(thick)
        if d < 2:
            break
        _ = cv2.circle(thick, (x, y), int(2 * d) + 2, 0, -1)
        here = Heart(0.0, x, y, max(16, 5 * d))
        for w in (2, 1, 0.5):
            near = [here._replace(x=here.x + i * w, y=here.y + j * w) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            near = [q._replace(score=float(np.sort(_circles(s, q, 4).share)[-8:].mean())) for q in near]
            here = max([here, *near])
        found.append(here)
    return max(found, default=None)

def _standing(v: Floats, k: int, phase: float) -> int:
    """in how many of the k places where a ray should stand on this circle there is one; v: brightness along it"""
    at = (2 * np.pi * np.arange(k) - phase) / k
    wide = np.linspace(-0.15, 0.15, 7) * 2 * np.pi / k

    def near(a: F64) -> Floats:
        return v[np.round((a[:, None] + wide) * 360 / np.pi).astype(int) % 720]

    ray, gap = near(at).max(1), near(at + np.pi / k).min(1)
    high = ray - np.maximum(gap, np.roll(gap, 1))
    return int((high > 0.3 * np.median(high)).sum())

def count_rays(s: Floats) -> tuple[int, float]:
    best = _heart(s)
    if best is None or not best.score:
        return 0, 0.0
    v, f, ks, q = _circles(s, best)
    seen: dict[int, list[float]] = {}
    for i in range(1, len(ks) - 1):
        k = int(ks[i])
        if ks[i - 1] == k == ks[i + 1] and q[i - 1 : i + 2].min() > 0.6:  # three neighbours agree
            seen.setdefault(_standing(v[i], k, float(np.angle(f[i, k]))), []).append(float(q[i]))
    n = max((n for n, c in seen.items() if len(c) >= 3), default=0)
    return n, float(np.median(seen[n])) if n else best.score

# ------------------------------------------------------------------------------------------- start everything at once
def prefetch() -> None:
    """measure everything at the same time while the first tests are already waiting"""
    for d in CACHE.glob("tmp*"):  # frames left behind by a run that was interrupted
        if d.is_dir() and time.time() - d.stat().st_mtime > 3600:
            shutil.rmtree(d, ignore_errors=True)
    for job in (film_file, probe, letters, sight, sound, renders, code, formulas):
        threading.Thread(target=_quiet, args=(job,), daemon=True).start()

def _quiet(job: Callable[[], object]) -> None:
    try:
        _ = job()
    except AssertionError:
        pass  # the test that needs it will say so
