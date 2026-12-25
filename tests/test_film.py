from __future__ import annotations

import ast
from collections.abc import Callable
import difflib
import itertools
import json
from pathlib import Path
import re
import sys
from typing import Final

from common.kinds import F32, F64, Floats
from tests.clock import BAR, BEAT, BPM, FPS, FRAMES, OFFSET, RIFF, bar
from tests.evidence import (
    BLUE,
    BROKEN,
    ROOT,
    SCOPE_ROWS,
    TESTS,
    WARM,
    Missing,
    areas,
    attacks,
    beat_period,
    blinks,
    busiest,
    code,
    constant,
    crowded,
    cuts,
    flashes,
    formulas,
    glyph_shape,
    han,
    landing,
    letters,
    matte,
    mid,
    need,
    note,
    petal_path,
    petals,
    probe,
    pulses,
    rays,
    read,
    renders,
    scope_edges,
    share,
    shot,
    shots,
    sight,
    sound,
    tint,
    undocumented,
)
from tests.records import Header, Line, Place, Sea, Stream

import cv2
import numpy as np

# ============================================================================================== group 1 · 容器 · Vessel


def test_one_picture_one_sound() -> None:
    """一条画面，一条声音，别无他物。
    One stream of pictures, one stream of sound, and nothing hidden beside them."""
    kinds = sorted(s.codec_type for s in probe().streams)
    note("streams:", " + ".join(kinds))
    assert kinds == ["audio", "video"]

def test_four_k_and_every_pixel_square() -> None:
    """3840 × 2160，每个像素都是正方形。
    3840 by 2160, and every pixel is a true square."""
    v = probe().v
    note(f"{v.width}x{v.height}, pixel {v.sample_aspect_ratio}")
    assert (v.width, v.height) == (3840, 2160)
    assert v.sample_aspect_ratio in ("1:1", "0:1")

def test_any_browser_can_open_it() -> None:
    """H.264 加 AAC，任何浏览器都打得开。
    H.264 and AAC in an mp4 that any browser can open."""
    p = probe()
    v, a = p.v, p.a or Stream("audio")
    picture = v.codec_name, v.profile, v.pix_fmt, f"level {v.level / 10}"
    note(*picture, "+", a.codec_name, a.sample_rate, f"{a.channels} ch")
    assert "mp4" in p.format_name
    assert v.codec_name == "h264"
    assert v.pix_fmt == "yuv420p"
    assert v.profile in ("Main", "High")
    assert v.level <= 52
    assert a.codec_name == "aac"
    assert a.channels == 2
    assert a.sample_rate in ("44100", "48000")

def test_plays_before_it_arrives() -> None:
    """目录写在最前面，没下载完就能开始播。
    The index comes before the pictures, so the film can start while it is still loading."""
    order = [b.path.strip("/") for b in probe().boxes if b.path.count("/") == 1]
    note(" > ".join(order))
    assert "moov" in order
    assert "mdat" in order
    assert order.index("moov") < order.index("mdat")

def test_every_line_drawn_at_once() -> None:
    """逐行扫描：没有一行画面来自另一瞬间。
    Progressive: no line of any frame belongs to another moment."""
    comb = float(np.median([q.comb for q in sight().full.values()]))
    field = probe().v.field_order
    note(f"{field}, neighbour lines differ {comb:.2f} times as much as every second line")
    assert field in ("progressive", "unknown")
    assert comb < 1.15

def test_enough_bits_for_the_grain() -> None:
    """码率够高，颗粒不会被压成色块。
    Enough data that the grain is not crushed into blocks."""
    p = probe()
    rate: float = p.size.sum() * 8 / (len(p.size) / FPS) / 1e6
    note(f"{rate:.1f} Mbit/s, {rate * 1e6 / FPS / (3840 * 2160):.3f} bit per pixel")
    assert rate >= 12

def test_jump_anywhere_and_it_plays() -> None:
    """随便跳到哪里，四秒之内必有关键帧。
    Jump anywhere: a complete frame is never more than four seconds away."""
    key = np.flatnonzero(probe().key)
    gap = int(np.diff(np.r_[key, len(probe().key)]).max()) if len(key) else 10**6
    note(f"{len(key)} key frames, longest gap {gap} frames")
    assert len(key)
    assert key[0] == 0
    assert gap <= 4 * FPS

def test_decodes_without_one_error() -> None:
    """从头解码到尾，一个错误也没有。
    Decoded from the first frame to the last without a single complaint."""
    s = sight()
    note(f"{s.n} of {len(probe().pts)} frames decoded, {len(s.errors.splitlines())} complaints")
    assert s.errors == ""
    assert s.n == len(probe().pts)

# ============================================================================================= group 2 · 颜料 · Pigment

def test_colours_are_rec_709() -> None:
    """原色、曲线、矩阵都标着 BT.709。
    Primaries, curve and matrix are all tagged BT.709."""
    v = probe().v
    tags = [v.color_primaries, v.color_transfer, v.color_space]
    note(" / ".join(tags))
    assert tags == ["bt709"] * 3

def test_range_is_tagged_limited() -> None:
    """写明是有限范围，黑不会发灰。
    Tagged as studio range, so no player turns black into grey."""
    r = probe().v.color_range
    note(r)
    assert r == "tv"

def test_container_and_stream_agree() -> None:
    """文件盒子和码流里写的颜色一模一样。
    The box and the bitstream tell every player the same colours."""
    p = probe()
    note("bitstream", tuple(p.inside), "· mp4 box", tuple(p.colr) if p.colr else "none")
    assert p.inside == (1, 1, 1, 0)
    assert p.colr in (None, (1, 1, 1, 0))

def test_deepest_black_is_16() -> None:
    """最深的黑，码值正好是 16。
    The deepest black has code value 16, not 0 and not grey."""
    full = sight().full
    dark = [f for f in (469, 471, 473, 1909, 1911, 1913) if f in full]
    assert dark, "the black frames do not exist"
    mode = [int(np.argmax(full[f].py)) for f in dark]
    bars = [float(q.top[15:18].sum() / q.top.sum()) for f, q in full.items() if f < 2004 and not 1912 < f < 1932]
    note("commonest code in the black frames", sorted(set(mode)), f"· upper bar at 16: {100 * min(bars):.2f} % or more")
    assert set(mode) == {16}
    assert min(bars) > 0.995

def test_brightest_white_is_235() -> None:
    """最亮的白，码值正好是 235。
    The brightest white has code value 235, not 255."""
    q = sight().full.get(1914)
    assert q, "frame 1914 does not exist"
    y = q.py
    note(f"commonest code of frame 1914: {int(np.argmax(y))}; at 234..236: {100 * y[234:237].sum() / y.sum():.2f} %")
    assert abs(int(np.argmax(y)) - 235) <= 1
    assert y[234:237].sum() / y.sum() > 0.98

def test_no_sample_leaves_the_range() -> None:
    """没有像素越出广播安全范围（EBU R 103）。
    No picture leaves the legal range of video levels (EBU R 103)."""
    worst, far, where = 0.0, 0.0, 0
    for f, q in sight().full.items():
        y, c = q.y, q.u + q.v
        # one code of rounding is allowed
        out = max((y[:15].sum() + y[237:].sum()) / y.sum(), (c[:15].sum() + c[242:].sum()) / c.sum())
        far = max(far, (y[:14].sum() + y[242:].sum()) / y.sum())
        if out > worst:
            worst, where = out, f
    note(f"worst frame {where}: {100 * worst:.3f} % outside, {100 * far:.4f} % far outside")
    assert worst < 0.01
    assert far < 0.001

def test_white_light_has_no_tint() -> None:
    """那一帧的白光不偏任何颜色。
    The white of frame 1914 leans towards no colour at all."""
    q = sight().full.get(1914)
    assert q, "frame 1914 does not exist"
    y, u, v = (float((np.arange(256) * n).sum() / n.sum()) for n in (q.py, q.pu, q.pv))
    note(f"mean code {y:.1f}, mean chroma {u:.2f} / {v:.2f}; neutral is 128")
    assert y > 230, "there is no white light to judge"
    assert abs(u - 128) < 1
    assert abs(v - 128) < 1

def test_dark_skies_show_no_bands() -> None:
    """暗部渐变里颗粒还在，所以看不到色带。
    Dark gradients keep their grain, so they never break into bands."""
    q = [v for f, v in sight().full.items() if f < 2004]
    sky, flat = sum(v.sky for v in q), sum(v.flat for v in q)
    note(f"{flat} of {sky} smooth dark 8x8 blocks have lost every trace of grain")
    assert sky > 5000, "there is no dark sky to judge"
    assert flat / sky < 0.35

# =============================================================================================== group 3 · 时钟 · Clock

def test_film_has_3219_frames() -> None:
    """全片正好 3219 帧，从 0 数到 3218。
    Exactly 3219 frames, counted one by one, from 0 to 3218."""
    note(sight().n, "decoded")
    assert sight().n == FRAMES

def test_24_frames_in_every_second() -> None:
    """每一秒都是 24 帧。
    Twenty-four frames in every single second."""
    v, t = probe().v, probe().pts
    per = np.bincount(np.floor(t + 1e-6).astype(int))[:-1]
    assert len(per), "the film is shorter than a second"
    note(f"{v.r_frame_rate} fps, {per.min()}..{per.max()} frames in every second")
    assert v.r_frame_rate == v.avg_frame_rate == "24/1"
    assert per.min() == per.max() == FPS

def test_no_frame_arrives_late() -> None:
    """每一帧都准时到场，误差不到一毫秒。
    Every frame arrives on time, to within a millisecond."""
    t = probe().pts
    off = np.abs(t - np.arange(len(t)) / FPS)
    note(f"worst frame {int(off.argmax())}: {1000 * off.max():.3f} ms from its place")
    assert off.max() < 0.001

def test_sound_and_picture_end_together() -> None:
    """声音和画面同时开始，也同时结束。
    Sound and picture begin together and end together."""
    p = probe()
    assert p.a, "the film has no sound"
    start = [float(s.start_time) for s in (p.v, p.a)]
    end = [a + float(s.duration) for a, s in zip(start, (p.v, p.a))]
    note(f"start {start[0]:.4f} / {start[1]:.4f} s, end {end[0]:.4f} / {end[1]:.4f} s")
    assert max(map(abs, start)) < 0.002
    assert abs(end[0] - end[1]) <= 1 / FPS + 0.001

def test_one_bar_is_45_frames() -> None:
    """从声音里量出来：一小节正好 45 帧。
    Measured from the sound alone: one bar lasts exactly 45 frames."""
    t = beat_period(sound().low)
    note(f"{60 / t:.3f} beats per minute, {4 * t * FPS:.3f} frames per bar")
    assert abs(4 * t * FPS - BAR) < 0.02
    assert abs(60 / t - BPM) < 0.06

def test_first_note_falls_on_frame_24() -> None:
    """第一个音落在第 24 帧，也就是第 1 秒。
    The first note falls on frame 24, one second in."""
    e = sound().env
    t = np.argmax(e > 0.1 * np.percentile(e, 99)) / 200
    note(f"first note at {t:.3f} s, frame {t * FPS:.2f}")
    assert abs(t * FPS - 24) <= 1

def test_32_shots_leave_no_gap() -> None:
    """32 个镜头首尾相接，没有缝隙，也不重叠。
    Thirty-two shots, end to end, with no gap and no overlap."""
    t = shots()
    edge = [0, *(b + 1 for _, b in t.values())]
    gaps = [s for s, (a, _), e in zip(t, t.values(), edge) if a != e]
    table = constant(ast.parse(read("comp", "film.py")), "SHOTS")
    cut = {s: (a, b) for s, a, b in ast.literal_eval(table)} if table else {}
    note(f"{len(t)} shots, {edge[-1]} frames; the cut list", "agrees" if cut == t else "disagrees")
    assert len(t) == 32
    assert not gaps
    assert edge[-1] == FRAMES
    assert cut == t, f"comp/film.py differs from the bible: {[s for s in t if cut.get(s) != t[s]]}"

def test_clock_on_screen_never_lies() -> None:
    """画面里的计时器和真实帧号完全一致。
    The counter burned into the picture shows the true frame and the true time."""
    seen: dict[int, str] = {}
    right: list[int] = []
    wrong: list[int] = []
    for (f, _), s in sight().read.clocks.items():
        seen[f] = seen.get(f, "") + " " + s
    for f in sorted(seen):
        s = seen[f].replace(" ", "").replace("O", "0").replace("o", "0").replace(",", ".")
        t = (f + 0.5) / FPS
        ok = f"{f:04d}" in s and f"{int(t // 60):02d}:{t % 60:05.2f}" in s
        (right if ok else wrong).append(f)
    note(f"{len(right)} of {len(seen)} readings true;", f"frame 134 reads '{seen.get(134, '').strip()}'")
    assert len(seen) >= 10, "the counter was read on fewer than ten frames"
    assert 134 in right
    assert len(right) >= 0.9 * len(seen), f"false at {wrong}"

# ================================================================================================ group 4 · 剪切 · Cuts

def sound_lands(f: int) -> float:
    """film frame, near f, at which the sound makes its steepest attack"""
    x, c = sound().env, round(f / FPS * 200)
    if c + 48 > len(x):
        raise Missing(f"the sound ends before frame {f}")
    up = [float(x[i : i + 6].mean() - x[i - 6 : i].mean()) for i in range(c - 40, c + 40)]
    i = c - 40 + int(np.argmax(up))
    before, after = x[i - 20 : i - 8].mean(), x[i : i + 12].max()
    while i > c - 60 and x[i] > before + 0.25 * (after - before):  # back to where the attack begins
        i -= 1
    return i / 200 * FPS

def test_first_boom_lands_on_384() -> None:
    """第一声轰响，画面和声音同时落在第 384 帧。
    The first boom: picture and sound both land on frame 384."""
    g, d, k = landing(384)
    s = sound_lands(384)
    note(f"picture jumps at {g} ({d:.0f} levels, {k:.0f} times the calm), sound at {s:.1f}")
    assert abs(g - 384) <= 1
    assert d > 8
    assert k > 3
    assert abs(s - 384) <= 1

def test_first_drop_lands_on_474() -> None:
    """第一次爆发落在第 474 帧。
    The first drop lands on frame 474: out of black, with the drums."""
    g, d, k = landing(474)
    s = sound_lands(474)
    note(f"picture jumps at {g} ({d:.0f} levels, {k:.0f} times the calm), sound at {s:.1f}")
    assert abs(g - 474) <= 1
    assert d > 8
    assert k > 3
    assert abs(s - 474) <= 1

def test_four_worlds_change_on_the_bar() -> None:
    """花、海、山、星，四个世界都在小节线上换。
    Flowers, sea, mountains, stars: four worlds, each entering on a bar line."""
    hit = {f: landing(f) for f in (834, 924, 1014, 1104)}
    note(", ".join(f"{f}: {g} ({d:.0f} levels)" for f, (g, d, _) in hit.items()))
    assert all(abs(g - f) <= 1 for f, (g, _, _) in hit.items())
    assert sum(d > 6 and k > 3 for _, d, k in hit.values()) >= 3

def kick(a: float, b: float) -> float:
    """strength of the attacks in the kick band between two film frames"""
    e = sound().low[int(a / FPS * 200) : int(b / FPS * 200)]
    if len(e) < 40:
        raise Missing(f"the sound ends before frame {b}")
    return float(np.percentile(np.maximum(0, e[4:] - e[:-4]), 97))

def test_silence_falls_at_frame_1194() -> None:
    """第 1194 帧，鼓停，画面也切。
    At frame 1194 the drums stop and the picture cuts to the broken window."""
    g, d, k = landing(1194)
    q = kick(1194, 1284) / kick(834, 1104)
    note(f"cut at {g} ({d:.0f} levels), kick falls to {100 * q:.0f} % of the drop")
    assert abs(g - 1194) <= 1
    assert k > 2.5
    assert q < 0.5

def test_help_arrives_at_frame_1644() -> None:
    """第 1644 帧，千万盏灯从地平线走来。
    At frame 1644 help comes over the horizon."""
    g, d, k = landing(1644)
    note(f"cut at {g} ({d:.0f} levels, {k:.0f} times the calm)")
    assert abs(g - 1644) <= 1
    assert d > 5
    assert k > 3

def test_second_drop_lands_on_2004() -> None:
    """第二次爆发落在第 2004 帧。
    The second drop lands on frame 2004, with the drums."""
    g, d, k = landing(2004)
    s = sound_lands(2004)
    note(f"picture jumps at {g} ({d:.0f} levels, {k:.0f} times the calm), sound at {s:.1f}")
    assert abs(g - 2004) <= 1
    assert d > 8
    assert abs(s - 2004) <= 1

def test_montage_cuts_on_every_beat() -> None:
    """蒙太奇 28 拍，每一拍都换一幅画。
    Twenty-eight beats of montage, and a new picture on every one."""
    beat = [2364 + int(np.floor(BEAT * k + 0.5)) for k in range(28)]
    seen = cuts(2362, 2679, 1.7, 6)
    hit = [f for f in beat if any(abs(f - g) <= 1 for g in seen)]
    stray = [g for g in seen if 2366 < g < 2677 and not any(abs(f - g) <= 1 for f in beat)]
    note(f"{len(hit)} of 28 beats cut, {len(stray)} cuts off the beat", stray[:5] or "")
    assert len(hit) >= 26, f"no cut on {[f for f in beat if f not in hit]}"
    assert len(stray) <= 2

def test_last_hit_lands_on_3084() -> None:
    """最后一击，片名锁定在第 3084 帧。
    The last hit: the title locks on frame 3084."""
    g, d, k = landing(3084)
    note(f"title locks at {g} ({d:.2f} levels, {k:.0f} times the calm)")
    assert abs(g - 3084) <= 1
    assert k > 2.5

# =============================================================================================== group 5 · 六连击 · Riff

def test_six_steles_light_on_the_riff() -> None:
    """六座光碑，踩着六个重音依次点亮。
    Six steles of light ignite one after another on the six accents of the riff."""
    b = sight().luma[:, SCOPE_ROWS].mean((1, 2))
    up: F64 = np.r_[0, np.diff(b)]
    hits = [249 + r for r in RIFF]
    calm = float(np.median([abs(up[f]) for f in range(252, 294) if all(abs(f - h) > 2 for h in hits)]))
    rise = {h: float(up[h - 1 : h + 2].max()) for h in hits[1:]}
    note("light jumps by", ", ".join(f"{v:.2f} at {h}" for h, v in rise.items()), f"· calm {calm:.2f}")
    assert sight().luma[251, SCOPE_ROWS].max() > 150, "the first stele is not burning"
    assert all(v > max(3 * calm, 0.15) for v in rise.values())

def test_last_stele_is_the_tallest() -> None:
    """最后一座碑 5.6，高过前面所有的碑。
    The last stele, 5.6, rises far above all the others."""

    def height(f: int) -> int:
        y = mid(f)[0, 38:232] > 190
        run, best = np.zeros(y.shape[1], int), np.zeros(y.shape[1], int)
        for row in y:
            run = np.where(row, run + 1, 0)
            best = np.maximum(best, run)
        return int(np.sort(best)[-3])

    others, last = max(height(f) for f in range(251, 288)), max(height(f) for f in range(330, 339))
    note(f"tallest light before the last: {others} rows, the last: {last} rows of 194")
    assert last >= 1.3 * others

def test_six_details_strike_on_the_riff() -> None:
    """六个特写，刀刀切在六个重音上。
    Six close details, each cut exactly on one accent of the riff."""
    want, seen = [744 + r for r in RIFF], cuts(742, 787, 1.45, 5)
    hit = [f for f in want if any(abs(f - g) <= 1 for g in seen)]
    note("cuts at", seen)
    assert len(hit) == 6, f"missing {[f for f in want if f not in hit]}"
    assert len([g for g in seen if all(abs(f - g) > 1 for f in want)]) <= 1

def herself(f: int) -> F32:
    """frame f with nothing on the paper but her. The ways of drawing that are over stay beside her as afterimages;
    they are not the gesture"""
    q = mid(f).astype("f4").copy()
    away = cv2.dilate(matte(f), np.ones((9, 9), "u1")) < 0.1
    for c in q:
        c[away] = np.median(np.r_[c[38:232, :6].ravel(), c[38:232, -6:].ravel()])
    return q

def drawing_style(f: int) -> tuple[F64, float]:
    """what a drawing looks like regardless of the pose: colour, line, ink, tone, texture; and where in the picture
    its lines are"""
    y, u, v = herself(f)[:, 38:232]
    c = np.hypot(u - 128, v - 128)
    gx, gy = np.abs(np.diff(y, axis=1))[:-1], np.abs(np.diff(y, axis=0))[:, :-1]
    ground = np.median(np.r_[y[:, :6].ravel(), y[:, -6:].ravel()])
    line = gx + gy
    w: F32 = np.maximum(0, line - max(4, np.percentile(line, 92)))
    look = [
        c.mean(),
        np.percentile(c, 97),
        line.mean(),
        np.percentile(gx, 98),
        (y < 70).mean() * 100,
        (y > ground + 6).mean() * 100,
        y.mean(),
        (np.abs(y - ground) + c > 12).mean() * 100,
    ]
    wide = len(w.T)
    return np.array(look), float((w.sum(0) * np.arange(wide)).sum() / max(1e-6, w.sum())) / wide

def test_seven_styles_one_gesture() -> None:
    """七种画法，一个动作，中间从不断开。
    Seven styles of drawing, one single gesture, never broken."""
    q = [drawing_style(f) for f in range(789, 834)]
    d = np.abs(np.diff(np.array([a for a, _ in q]), axis=0))
    # how much the look changes, in units of an ordinary frame
    z = np.r_[0, (d / (np.median(d, axis=0) + 0.15)).clip(0, 40).mean(1), 0]
    peak = sorted((i for i in range(1, 45) if z[i] >= z[i - 1] and z[i] > z[i + 1]), key=lambda i: -z[i])
    seen, gap = sorted(789 + i for i in peak[:6]), z[peak[5]] / max(z[peak[6]], 1e-6)
    x = np.array([c for _, c in q])
    jump = float(np.abs(np.diff(x)).max())
    want = [789 + r for r in RIFF[1:]]
    note(
        f"the six strongest changes of style are at {seen}, {gap:.1f} times stronger than the next; the figure never",
        f"jumps more than {100 * jump:.1f} % of the width",
    )
    assert gap > 1.4, "these are not seven styles"
    assert all(any(abs(f - g) <= 1 for g in seen) for f in want), (
        f"no change on {[f for f in want if all(abs(f - g) > 1 for g in seen)]}",
    )
    assert jump < 0.06, "the gesture is broken"

def test_every_step_rings_on_the_beat() -> None:
    """她每一步都踩在拍上，水面随之亮一圈。
    Every step falls on the beat and sends a ring of light over the water."""
    a, b = shots()["S03"]
    if sight().n <= b:
        raise Missing(f"the film ends before frame {b}")
    ring = attacks(sight().luma[:, 26:46].mean((1, 2)), a + 2, b)

    def beat(f: int) -> float:
        return abs((f - a) / BEAT - round((f - a) / BEAT)) * BEAT

    note("the water lights up on frames", ", ".join(f"{f} ({beat(f):.1f} off the beat)" for f in ring))
    assert len({round((f - a) / BEAT) for f in ring}) >= 3, "hardly any ring of light"
    assert all(beat(f) <= 1.3 for f in ring)

def timetable() -> list[float]:
    """when the pairs of columns break out, from the table by which the scene was built"""
    table = constant(ast.parse(read("blender", "shots", "cathedral.py")), "TIMELINE")
    col = next((k.value for k in table.keywords if k.arg == "col"), None) if isinstance(table, ast.Call) else None
    if col is None:
        raise Missing("blender/shots/cathedral.py has no timetable of its columns")
    return list(ast.literal_eval(col).values())

def test_columns_rise_with_the_kick() -> None:
    """每一声底鼓，都有石柱破海而出。
    With every kick, stone breaks out of the sea."""
    f = sorted(timetable())
    # columns of one volley follow each other within a few frames
    volley = [a for i, a in enumerate(f) if i == 0 or a - f[i - 1] > 4]
    off = [abs((a - 474) / BEAT - round((a - 474) / BEAT)) * BEAT for a in volley]
    note(
        f"{len(f)} pairs of columns in {len(volley)} volleys at",
        volley,
        f"· at most {max(off):.2f} frames beside the beat",
    )
    assert len(f) == 13
    assert len(volley) >= 6
    assert max(off) <= 1
    assert all(474 <= a <= 743 for a in f)

def test_seven_glyphs_on_seven_downbeats() -> None:
    """七个重拍，七个大字：作品第 5.6 号。
    Seven downbeats, seven giant glyphs: 作 品 第 5 . 6 号."""
    big = [t for t in letters().lines if t.size > 600 and 2360 <= t.first <= 2678]
    if sight().n < 2679:
        raise Missing("the film ends inside the montage")
    seen: list[float] = []
    for t in big:  # its own colour fills its shape, as far as she leaves it free, and not the place around it
        shape = glyph_shape(t.first + 4)
        x0, y0, x1, y1 = (round(v / (letters().w / shape.shape[1])) for v in t.box)
        box = np.s_[max(y0 - 2, 0) : y1 + 2, max(x0 - 2, 0) : x1 + 2]
        off = sight().rgb[t.first + 4].astype("f4") - np.array(t.color, "f4")
        near = np.sqrt((off**2).sum(-1)) < 70
        seen.append(float(near[shape > 0.9].mean() - near[box][shape[box] < 0.1].mean()))
    word = "".join(t.text for t in big)
    note(word, "at", [t.first for t in big], "· more of its colour inside than beside it:", [round(q, 2) for q in seen])
    assert word == "作品第5.6号"
    assert all(abs(t.first - bar(53 + i)) <= 1 for i, t in enumerate(big))
    assert min(seen) > 0.35  # another glyph in its place stays below 0.25

def test_petal_lands_on_frame_2769() -> None:
    """一片花瓣飘落，在第 2769 帧停住。
    One petal comes falling down and is at rest on frame 2769."""
    at = petal_path(2728, 2769, 2783)
    step = {f: float(np.hypot(q.x - p.x, q.y - p.y)) for f, q in at.items() if q and (p := at.get(f - 1))}
    way = sum(v for f, v in step.items() if f <= 2769)
    fall = float(np.median([step.get(f, 0) for f in range(2759, 2769)]))
    rest = float(np.median([step.get(f, 0) for f in range(2771, 2781)]))
    last = max((f for f in range(2759, 2782) if step.get(f, 0) > max(0.35 * fall, 1.5 * rest)), default=None)
    note(
        f"the petal is in the picture for {sum(1 for f, q in at.items() if q and f < 2769)} frames and travels",
        f"{way:.2f} picture heights; {100 * fall:.2f} % per frame while falling, {100 * rest:.2f} % after; last step",
        f"on frame {last}",
    )
    assert way > 0.3, "no petal is falling"
    assert rest < 0.35 * fall, "it does not come to rest"
    assert last is not None
    assert abs(last - 2769) <= 1

# =============================================================================================== group 6 · 音乐 · Music

def in_step(where: str) -> None:
    if not (lag := sound().lag.get(where)):
        raise Missing(f"the film is too short to listen to its {where}")
    d, c = lag
    note(f"{1000 * d:.3f} ms behind the music, correlation {c:.4f}")
    assert c > 0.95, "this is not our music"
    assert abs(d - OFFSET) < 0.001

def test_music_waits_a_sixteenth_of_a_second() -> None:
    """音乐晚 1/16 秒进来，小节线才落在整帧上。
    The music waits 1/16 of a second, so that every bar starts on a whole frame."""
    in_step("start")

def test_still_in_step_at_the_middle() -> None:
    """片子过半，音画依然对得上。
    Halfway through, sound and picture are still in step."""
    in_step("middle")

def test_still_in_step_at_the_end() -> None:
    """到了片尾，音画还是分毫不差。
    At the very end they are still in step."""
    in_step("end")

def test_music_never_drifts() -> None:
    """全曲每三秒量一次，没有一处漂移。
    Measured every three seconds, the music never drifts."""
    d = sound().drift
    d = d[d[:, 2] > 0.5]
    assert len(d) >= 30, "too little music to judge"
    off = np.abs(d[:, 1] - np.median(d[:, 1]))
    note(f"{len(d)} places, never more than {1e6 * off.max():.0f} microseconds apart")
    assert off.max() < 0.0005

def test_nothing_is_added_to_the_music() -> None:
    """减去原曲，几乎什么都不剩。
    Take the original music away, and almost nothing is left."""
    s = sound()
    loud = s.level > -40
    note(
        f"what remains is {np.median(s.rest[loud]):.1f} dB below the music, {s.rest[loud].max():.1f} dB in the worst",
        "second",
    )
    assert loud.sum() > 100, "the music is missing"
    assert np.median(s.rest[loud]) < -20
    assert s.rest[loud].max() < -12

def test_one_gain_from_first_to_last() -> None:
    """从头到尾一个音量，没有被人推过。
    One volume from first to last: nobody has ridden the fader."""
    s = sound()
    g = 20 * np.log10(np.maximum(1e-6, s.gain[s.level > -40]))
    assert len(g) > 100, "the music is missing"
    note(f"gain {np.median(g):.2f} dB, never off by more than {np.abs(g - np.median(g)).max():.2f} dB")
    assert np.abs(g - np.median(g)).max() < 0.3

def test_left_stays_left() -> None:
    """左声道还是左，右声道还是右。
    What was left is still left, and what was right is still right."""
    s = sound()
    note(f"left {s.chan[0][0]:.4f}, right {s.chan[1][1]:.4f}, difference signal {s.side:.4f}")
    assert s.chan[0][0] > 0.98
    assert s.chan[1][1] > 0.98
    assert s.side > 0.9

def test_high_notes_survive_the_encode() -> None:
    """压缩之后，一万五千赫兹以下的高音都还在。
    After compression, every note up to 15 kHz is still there."""
    b = sound().bands
    note(", ".join(f"{lo / 1000:g}-{hi / 1000:g} kHz {v:+.2f} dB" for (lo, hi), v in b.items()))
    assert max(abs(v) for v in b.values()) < 1.5

# ============================================================================================ group 7 · 响度 · Loudness

def loud(a: int, b: int) -> float:
    """average loudness (LUFS) between two film frames"""
    r = sound().loudness
    m = r.momentary[(r.t >= a / FPS + 0.4) & (r.t <= b / FPS)]
    if len(m) < 5:
        raise Missing(f"the sound ends before frame {b}")
    return float(10 * np.log10(np.mean(10 ** (m / 10))))

def test_true_peak_leaves_headroom() -> None:
    """真峰值不超过 −1 dBTP，再压一次也不破音。
    True peak stays below -1 dBTP, so nothing clips when it is compressed again."""
    note(f"{sound().loudness.peak:.1f} dBTP; the music itself reaches {sound().music.peak:.1f}")
    assert sound().loudness.peak <= -1

def test_loud_but_never_shouting() -> None:
    """响度适中：不用调音量，也不会吓人一跳。
    Loud enough for a phone, never so loud that a player turns it down."""
    note(f"{sound().loudness.integrated:.1f} LUFS; the music itself is {sound().music.integrated:.1f}")
    assert -16.5 <= sound().loudness.integrated <= -11

def test_no_wave_is_cut_flat() -> None:
    """没有一个波峰被削平。
    Not one wave is cut flat at the ceiling."""
    note(f"peak {20 * np.log10(sound().peak):.2f} dBFS, longest run at the ceiling {sound().flat} samples")
    assert sound().peak < 1
    assert sound().flat <= 3

def test_both_drops_hit_equally_hard() -> None:
    """两次爆发一样响，第二次更大靠的是画面。
    Both drops are equally loud. The second feels bigger because of the picture."""
    a, b = loud(474, 744), loud(2004, 2274)
    note(f"{a:.1f} and {b:.1f} LUFS")
    assert abs(a - b) < 0.7

def test_adagio_is_softer_than_the_drops() -> None:
    """慢板比高潮轻得多。
    The adagio is far softer than the drops."""
    a, b = loud(1194, 1554), loud(474, 744)
    note(f"{b - a:.1f} LU softer")
    assert b - a > 3

def test_empty_bars_really_breathe() -> None:
    """五个空小节里，底鼓真的停了。
    In the five empty bars the kick is really gone."""
    q = {n: kick(bar(n), bar(n + 1)) / kick(bar(n - 2), bar(n)) for n in (18, 26, 52, 60, 68)}
    note(", ".join(f"bar {n}: {100 * v:.0f} %" for n, v in q.items()))
    assert max(q.values()) < 0.6

def test_silence_before_the_first_note() -> None:
    """音乐开始之前，是真正的寂静。
    Before the music begins there is true silence."""
    note(f"first 55 ms: {sound().quiet_head:.0f} dBFS")
    assert sound().quiet_head < -70

def test_last_note_fades_to_nothing() -> None:
    """最后一个音慢慢散去，归于寂静。
    The last note fades until nothing is left, and is not cut off."""
    e = 20 * np.log10(sound().env + 1e-7)
    if len(e) < 26700:
        raise Missing("the sound ends too early")
    hit, tail = float(e[int(128.5 * 200) : int(128.8 * 200)].max()), float(e[int(133.5 * 200) : int(134.0 * 200)].max())
    hole = [h for h in sound().holes if 1.1 < h[0] < 128]
    note(f"{hit:.0f} dB at the last hit, {tail:.0f} dB at the end, {len(hole)} holes in between")
    assert tail < -45
    assert tail < hit - 20
    assert not hole

# ============================================================================================ group 8 · 闪光安全 · Safety

def test_never_four_flashes_in_a_second() -> None:
    """任何一秒内，大面积闪光都不超过三次。
    In no second does a large part of the screen flash more than three times (WCAG 2.2)."""
    n, f = busiest(areas().screen)
    note(
        f"the whole screen turns bright or dark at most {n} times in a second (from frame {f}); three flashes are",
        "six turns",
    )
    assert n <= 6

def test_no_corner_flashes_in_secret() -> None:
    """哪怕只看画面一角，也没有危险的闪烁。
    Not even one corner of the picture flashes dangerously (25 % of any 10 degree field)."""
    n, f = max(busiest(t) for t in areas().tiles.values())
    note(f"the busiest area turns {n} times in a second (from frame {f}); three flashes are six turns")
    assert n <= 6

def test_red_never_flashes() -> None:
    """深红色从不连续闪烁。
    Saturated red never flashes."""
    n = crowded(flashes().red).mean((1, 2))
    note(
        f"changes into or out of deep red: at most {100 * flashes().red.mean((1, 2)).max():.0f} % of the screen at",
        f"once; {100 * n.max():.1f} % flashes too often",
    )
    assert n.max() < 0.01

def eyes_rest(f: int) -> None:
    if sight().n < f + 34:
        raise Missing(f"the film ends before frame {f + 34}")
    q = [g for g in pulses(12) if f + 6 <= g <= f + 22]
    note("flashes after the impact:", q or "none")
    assert not q

def test_first_drop_lets_eyes_rest() -> None:
    """第一次爆发之后，两拍之内不再闪。
    After the first drop, no flash for two beats."""
    eyes_rest(474)

def test_second_drop_lets_eyes_rest() -> None:
    """第二次爆发之后，也让眼睛歇两拍。
    After the second drop, two beats of rest for the eyes as well."""
    eyes_rest(2004)

def test_great_flashes_are_rare() -> None:
    """全屏闪光很少，所以每一次都有分量。
    Flashes of the whole screen are rare, and therefore each one counts."""
    q = blinks(4)
    note(f"{len(q)} in the whole film, at", [a for a, _ in q])
    assert sight().n > 2678
    assert len(q) <= 8

def test_adagio_never_flashes() -> None:
    """慢板全段没有一次闪光。
    Through the whole adagio there is not a single flash."""
    q = [f for f, _ in blinks(8) if 1196 <= f <= 1733]
    note("flashes:", q or "none")
    assert sight().n > 1733
    assert not q

def test_cursor_blinks_gently() -> None:
    """光标的闪烁，慢于每秒三次。
    The cursor blinks more slowly than three times a second."""
    q = {
        k: float(crowded(flashes().turn, a, b).any((1, 2)).mean())
        for k, a, b in (("first", 0, 114), ("last", 3130, 3219))
    }
    note(", ".join(f"{k} blink: {100 * v:.0f} % of the seconds too fast" for k, v in q.items()))
    assert sight().n == FRAMES
    assert max(q.values()) == 0

# =============================================================================================== group 9 · 画幅 · Frame

def test_scope_is_2_39_to_one() -> None:
    """前半部的画幅是 2.39 : 1。
    The first half of the film is 2.39 : 1."""
    e, s = scope_edges(), sight()
    assert len(e) >= 100, "black where the picture should be"
    r = s.w / (s.h - float(np.median([q.top + q.bottom for q in e])))
    note(f"{r:.4f} : 1 on {len(e)} frames")
    assert abs(r - 2.39) < 0.01

def test_black_bars_stay_black() -> None:
    """两条黑边始终是纯黑。
    The black bars are black from the first frame to the second drop."""
    s = sight()
    e = round((s.h - s.w / 2.39) / 2) - 4
    f = np.r_[0 : min(1913, s.n), 1932 : min(2004, s.n)]
    q = np.maximum(s.rows[f, :e].max(1), s.rows[f, s.h - e :].max(1))
    note(f"brightest code in the bars: {int(q.max())} (black is 16)")
    assert s.n >= 2004
    assert q.max() <= 18

def test_both_bars_are_equal() -> None:
    """上下黑边一样高，一像素都不差。
    The upper and the lower bar are equal, to the pixel."""
    e = scope_edges()
    assert len(e) >= 100, "black where the picture should be"
    t, b = np.array([q.top for q in e]), np.array([q.bottom for q in e])
    note(
        f"{np.median(t):.0f} above, {np.median(b):.0f} below, moving by",
        f"{max(np.ptp(np.percentile(t, (2, 98))), np.ptp(np.percentile(b, (2, 98)))):.0f}",
    )
    assert np.median(t) > 0.05 * sight().h, "there are no bars"
    assert np.abs(t - b).max() <= 2
    assert np.ptp(np.percentile(t, (2, 98))) <= 1

def opened(f: int) -> float:
    """how far the frame has opened: 0 = 2.39 : 1, 1 = the whole screen"""
    s = sight()
    e = (s.h - s.w / 2.39) / 2
    lit = np.r_[s.rows[f, : int(e) - 2][::-1] > 30, True], np.r_[s.rows[f, s.h - int(e) + 2 :] > 30, True]
    full = [int(np.argmin(np.r_[k[:-1], False])) / (len(k) - 1) for k in lit]
    return min(full)

def test_frame_2004_opens_the_sky() -> None:
    """第 2004 帧，黑边退开，天空打开。
    On frame 2004 the black bars part and the sky opens."""
    if sight().n < 2020:
        raise Missing("the film ends before the second drop")
    o = {f: opened(f) for f in range(1996, 2020)}
    first = next((f for f in o if o[f] > 0.05), None)
    note(f"the bars first move on frame {first}")
    assert first is not None
    assert abs(first - 2004) <= 1

def test_sky_opens_in_six_frames() -> None:
    """六帧之内，天空完全打开。
    Within six frames the sky is open all the way."""
    if sight().n < 2020:
        raise Missing("the film ends before the second drop")
    o = [opened(f) for f in range(2003, 2012)]
    done = next((i for i, v in enumerate(o) if v > 0.97), None)
    note("open to", ", ".join(f"{100 * v:.0f} %" for v in o))
    assert o[0] < 0.05, "it was open before the drop"
    assert done is not None
    assert done <= 7
    assert all(b >= a - 0.02 for a, b in itertools.pairwise(o))

def test_empire_has_no_bars() -> None:
    """帝国铺满整个屏幕，没有黑边。
    The empire fills the whole screen, without bars."""
    s = sight()
    f = np.arange(2010, min(2769, s.n))
    if len(f) < 700:
        raise Missing("the film ends inside the empire")
    m = np.minimum(s.rows[f, 2:10].mean(1), s.rows[f, s.h - 10 : s.h - 2].mean(1))
    note(f"picture reaches the upper and lower edge on {100 * (m > 30).mean():.1f} % of the frames")
    assert (m > 30).mean() > 0.85

def test_picture_touches_both_sides() -> None:
    """画面左右都顶到边，没有竖黑条。
    The picture touches the left and the right edge: no pillars."""
    s = sight()
    inner = np.minimum(s.cols[:, 24:40].mean(1), s.cols[:, -40:-24].mean(1))
    edge = np.minimum(s.cols[:, 1:5].mean(1), s.cols[:, -5:-1].mean(1))
    ok = inner > 40
    q = edge[ok] - 16 > 0.5 * (inner[ok] - 16)
    note(f"{int(q.sum())} of {int(ok.sum())} bright frames reach both edges")
    assert ok.sum() > 100, "the picture is dark at both sides"
    assert q.mean() > 0.97

def test_empire_is_rendered_taller() -> None:
    """帝国是按完整画幅渲染的，不是裁剪放大。
    The open picture was rendered in full height, not cropped and enlarged."""
    hs = renders().head
    a = {(h.w, h.h) for f, h in hs.items() if f < 2004 and not h.why}
    b = {(h.w, h.h) for f, h in hs.items() if 2004 <= f < 3039 and not h.why}
    note("before the drop", sorted(a) or "nothing", "· after it", sorted(b) or "nothing")
    assert len(a) == 1
    assert b
    ws, h0 = next(iter(a))
    assert ws >= 1920
    assert abs(ws / h0 - 2560 / 1072) < 0.01
    assert all(w >= ws and h > 1.3 * h0 and abs(w / h - 16 / 9) < 0.01 for w, h in b)

# ============================================================================================= group 10 · 色彩 · Colour

def test_her_hair_is_the_only_fire() -> None:
    """第一幕只有墨和光，唯一的颜色是她的头发。
    In act one there is only ink and light. The one colour is her hair."""
    q = [tint(shot(s), 3) for s in ("S01", "S03", "S04", "S05")]
    c, h = np.concatenate([a[1] for a in q]), np.concatenate([a[2] for a in q])
    hot = c > 20
    fire = float((hot & (h > 15) & (h < 85)).sum() / max(1, hot.sum()))
    note(
        f"mean chroma {np.median(c.mean((1, 2))):.1f}; {100 * hot.mean():.1f} % of the picture is coloured,",
        f"{100 * fire:.0f} % of that is the orange of her hair",
    )
    assert np.median(c.mean((1, 2))) < 10
    assert 0.0005 < hot.mean() < 0.15
    assert fire > 0.85

def test_cathedral_rises_in_amber() -> None:
    """第一座大教堂在琥珀色的光里升起。
    The first cathedral rises in amber light."""
    _ls, c, h = tint(shot("S07", 6), 3)
    q = share(c, h, *WARM)
    note(f"{100 * np.median(q):.0f} % of the colour is amber, mean chroma {np.median(c.mean((1, 2))):.1f}")
    assert np.median(q) > 0.75
    assert np.median(c.mean((1, 2))) > 8

def test_flowers_burn_orange_gold() -> None:
    """花海是橙金色的。
    The sea of flowers burns orange and gold."""
    _ls, c, h = tint(shot("S10", 45))
    q = share(c, h, *WARM)
    note(f"{100 * np.median(q):.0f} % orange and gold, mean chroma {np.median(c.mean((1, 2))):.1f}")
    assert np.median(q) > 0.75
    assert np.median(c.mean((1, 2))) > 12

def test_sea_is_deep_indigo() -> None:
    """海是深靛蓝，浪尖是象牙白。
    The sea is deep indigo, with ivory foam on its crests."""
    ls, c, h = tint(shot("S11", 45))
    q, foam = share(c, h, *BLUE), ((ls > 75) & (c < 18)).mean((1, 2))
    note(
        f"{100 * np.median(q):.0f} % indigo, lightness {np.median(ls):.0f}, foam on {100 * np.median(foam):.1f} % of",
        "the picture",
    )
    assert np.median(q) > 0.6
    assert np.median(ls) < 60
    assert np.median(foam) > 0.005

def test_mountains_are_ink_on_ivory() -> None:
    """群山是象牙纸上的墨。
    The mountains are black ink on ivory paper."""
    ls, c, _h = tint(shot("S12", 45))
    paper, ink = np.median(ls, axis=(1, 2)), (ls < 40).mean((1, 2))
    note(
        f"paper lightness {np.median(paper):.0f}, chroma {np.median(c.mean((1, 2))):.1f}, ink on",
        f"{100 * np.median(ink):.0f} % of the sheet",
    )
    assert np.median(paper) > 65
    assert np.median(c.mean((1, 2))) < 14
    assert 0.02 < np.median(ink) < 0.6

def test_stars_are_gold_on_black() -> None:
    """星河是黑底上的金。
    The galaxy is gold dust on black."""
    ls, c, h = tint(shot("S13", 8, 4))
    q, dark, gold = share(c, h, *WARM), (ls < 22).mean((1, 2)), ((ls > 50) & (h > 40) & (h < 110)).mean((1, 2))
    note(
        f"{100 * np.median(dark):.0f} % black, {100 * np.median(q):.0f} % of the colour is gold, bright gold on",
        f"{100 * np.median(gold):.1f} %",
    )
    assert np.median(dark) > 0.4
    assert np.median(q) > 0.7
    assert np.median(gold) > 0.003

def test_adagio_is_drained_of_colour() -> None:
    """推翻之后，颜色也被抽空了。
    When the cathedral has come down, the colour is gone as well."""
    c = {s: float(np.median(tint(shot(s, k), 3)[1].mean((1, 2)))) for s, k in {"S07": 6, "S16": 100, "S17": 20}.items()}
    note(f"mean chroma: cathedral {c['S07']:.1f}, its last remains {c['S16']:.1f}, white emptiness {c['S17']:.1f}")
    assert c["S17"] < 10
    assert c["S17"] < 0.55 * c["S07"]
    assert c["S16"] < 0.8 * c["S07"]

def test_full_colour_waits_for_drop_two() -> None:
    """全彩直到第二次爆发才第一次出现。
    Full colour, blue and gold together, waits until the second drop."""

    def fullness(s: str, lead: int = 0) -> float:
        _, cs, h = tint(shot(s, lead), 4)
        w, r = np.where(cs > 4, cs, 0), np.radians(h)
        # 1 = a single hue
        one = np.hypot((w * np.cos(r)).sum((1, 2)), (w * np.sin(r)).sum((1, 2))) / np.maximum(w.sum((1, 2)), 1e-6)
        return float(np.median(cs.mean((1, 2)) * (1 - one)))

    q = {s: fullness(s) for s in shots() if s < "S24"}
    now, best = fullness("S24", 8), max(q, key=lambda s: q[s])
    _, c, h = tint(shot("S24", 8), 4)
    b, w = np.median(share(c, h, *BLUE)), np.median(share(c, h, *WARM))
    note(
        f"variety of colour {now:.1f} against {q[best]:.1f} in {best}, the richest shot before; {100 * b:.0f} %",
        f"blue, {100 * w:.0f} % gold and orange",
    )
    assert now > 1.2 * q[best]
    assert b > 0.15
    assert w > 0.1

# ============================================================================================= group 11 · 运动 · Motion

def motion(a: int, b: int) -> float:
    m = sight().motion[a : b + 1]
    if len(m) < b + 1 - a:
        raise Missing(f"the film ends before frame {b}")
    return float(np.median(m))

def test_opening_barely_moves() -> None:
    """在她迈出第一步之前，画面几乎不动。
    Before she takes her first step, the picture hardly moves at all."""
    m = motion(1, shots()["S02"][1])
    note(f"{m:.2f} levels of change per frame")
    assert m < 1.5

def test_drops_move_more_than_verses() -> None:
    """高潮段的运动量，明显大于安静段。
    The drops move clearly more than the quiet passages."""
    quiet = float(np.median(np.r_[sight().motion[24:384], sight().motion[1194:1734]]))
    a, b = motion(474, 1148), motion(2004, 2678)
    note(f"quiet {quiet:.2f}, first drop {a:.2f}, second drop {b:.2f}")
    assert a > 1.4 * quiet
    assert b > 1.4 * quiet

def test_adagio_holds_its_breath() -> None:
    """慢板的画面很慢，很轻。
    The adagio is slow and light."""
    m = motion(shots()["S15"][0] + 1, shots()["S17"][1])
    note(f"{m:.2f} levels of change per frame")
    assert m < 1.8

def never_cuts(a: int, b: int, seconds: float) -> None:
    if sight().n <= b:
        raise Missing(f"the film ends before frame {b}")
    c = cuts(a, b, 3.0, 10, lasting=True)
    note(f"{b + 1 - a} frames,", f"cuts at {c}" if c else "no cut")
    assert not c
    assert b + 1 - a >= seconds * FPS

def test_long_take_never_cuts() -> None:
    """筑城一镜到底，270 帧，一刀未剪。
    The cathedral is built in one take: 270 frames without a cut."""
    never_cuts(shots()["S07"][0] + 6, shots()["S07"][1], 10.9)

def test_flight_over_empire_never_cuts() -> None:
    """飞越帝国，七秒半，一镜到底。
    Seven and a half seconds over the empire, in one flight."""
    never_cuts(shots()["S24"][0] + 8, shots()["S24"][1], 7)

def test_great_pull_back_never_cuts() -> None:
    """从花瓣拉到一页纸，十一秒没有剪切。
    From one petal back to one sheet of paper: eleven seconds without a cut."""
    never_cuts(shots()["S30"][0] + 3, shots()["S30"][1], 11)

def test_no_frame_is_frozen() -> None:
    """除了该黑、该白、该静的地方，没有一帧卡住。
    Except where the script wants black, white or stillness, no frame stands still."""
    s = sight()
    m, lum = s.motion, s.luma[:, SCOPE_ROWS].mean((1, 2))

    def near(f: int) -> float:
        return float(np.median(m[max(1, f - 4) : f + 5]))  # how much moves around this frame

    # not the black, not the white, not the last page
    here = [f for f in range(4, s.n - 4) if 4 <= lum[f] <= 250 and f < 3039]
    # in an almost still picture the encoder may repeat a frame; in a moving one it may not
    twin = [f for f in here if s.same[f] and (near(f) > 0.25 or s.same[f - 3 : f + 1].all())]
    hang = [f for f in here if near(f) > 0.8 and m[f] < 0.12 * near(f)]
    run = max((sum(1 for k in range(12) if f + k in hang) for f in hang), default=0)
    note(
        f"{len(twin)} repeated frames {twin[:4] or ''}, {len(hang)} frames that hang in a moving shot {hang[:4] or ''}",
    )
    assert s.n > 3038, "the film ends too early"
    assert not twin
    assert len(hang) <= 6
    assert run <= 2

def test_no_moment_happens_twice() -> None:
    """没有哪段动作在片子里出现两次。
    No moving moment appears twice, except in the montage and on the last page."""
    s = sight()
    a = s.rgb[:, SCOPE_ROWS].astype("f4")[:, 1:37].reshape(s.n, 9, 4, 24, 4, 3).mean((2, 4)).reshape(s.n, -1)
    n2 = (a**2).sum(1)
    d = np.sqrt(np.maximum(0, n2[:, None] + n2[None] - 2 * a @ a.T) / a.shape[1])
    own = np.array([d[f, max(0, f - 8)] for f in range(s.n)])  # how much the picture itself changes in 8 frames
    free = np.array([not (2364 <= f <= 2678 or f >= 3039) and a[f].std() > 5 and own[f] > 3 for f in range(s.n)])
    of = np.searchsorted([x for x, _ in shots().values()], np.arange(s.n), "right")
    # a march may repeat its step; two shots may not share a moment
    m = (d < 1.5) & free[:, None] & free[None] & (of[:, None] != of[None])
    twice: list[tuple[int, int]] = []
    for lag in range(12, s.n):
        q = np.diagonal(m, lag).astype("i4")
        if q.sum() >= 10:
            r = np.convolve(q, np.ones(12, int), "valid")
            if len(r) and r.max() >= 11:
                twice.append((int(r.argmax()), int(r.argmax()) + lag))
    note("repeated moments:", twice[:3] or "none")
    assert not twice

# ============================================================================================ group 12 · 渲染 · Renders

def test_every_shot_has_a_script() -> None:
    """32 个镜头，每个都有自己的代码。
    Thirty-two shots, and code for every one of them."""
    files = [p for p in code() if p.startswith("blender/shots/") and not Path(p).name.startswith("_")]
    have = {
        s
        for s in shots()
        if any(re.match(s + r"(?!\d)", Path(p).name) for p in files)
        or any(re.search(rf"Shot\(\s*['\"]{s}\b", code()[p].text) for p in files)
    }
    broken = {
        Path(p).name: why
        for p, why in BROKEN.items()
        if p.startswith("blender/shots/") and not Path(p).name.startswith("_")
    }
    gone = [s for s in shots() if s not in have and not any(re.match(s + r"(?!\d)", p) for p in broken)]
    note(f"{len(have)} of {len(shots())} shots have a script", gone[:8] or "")
    assert not broken, f"not valid Python: {broken}"
    assert not gone, f"no script for {gone}"

def test_no_frame_is_missing() -> None:
    """每一帧渲染图都在，一张不缺。
    Every frame of every shot has been rendered."""
    dark = {*range(468, 474), *range(1908, 1915)}  # pure black and pure white come from the script, not from a render
    gone = [f for f in renders().missing if f not in dark]
    note(
        f"{renders().total - len(renders().missing)} renders, {len(gone)} missing",
        f"from frame {gone[0]}" if gone else "",
    )
    assert not gone

def test_no_render_is_cut_short() -> None:
    """没有一个渲染文件写到一半就断了。
    Not one render file ends in the middle."""
    hs = renders().head
    bad = [f for f, h in hs.items() if h.why]
    note(f"{len(hs)} files read, {len(bad)} broken", bad[:5] or "")
    assert hs, "there are no renders"
    assert not bad

def test_no_pixel_is_nan() -> None:
    """没有一个像素是坏数。
    Not one pixel is infinite or not a number."""
    xs = renders().pix
    bad = [f for f, x in xs.items() if x.bad]
    per = {s: sum(a <= f <= b for f in xs) for s, (a, b) in shots().items()}
    note(
        f"{len(xs)} renders opened, every shot at least {min(per.values())} times; {len(bad)} with bad numbers",
        bad[:5] or "",
    )
    assert min(per.values()) >= 3
    assert not bad

def test_each_frame_knows_its_number() -> None:
    """每张渲染图里记的帧号，都和文件名一致。
    The number written inside every render is the number on its file."""
    hs = renders().head
    bad = [f for f, h in hs.items() if not re.fullmatch(r"0*" + str(f), h.frame or "none")]
    note(f"{len(hs) - len(bad)} of {len(hs)} agree", bad[:5] or "")
    assert hs, "there are no renders"
    assert not bad

def test_light_is_kept_linear() -> None:
    """渲染图保存真实光量，高光没有被削掉。
    The renders hold real amounts of light, with nothing clipped at white."""
    hs, xs = renders().head, renders().pix
    space = {h.space for h in hs.values()}
    top = {s: max((x.top for f, x in xs.items() if a <= f <= b), default=0) for s, (a, b) in shots().items()}
    over = [s for s, v in top.items() if v > 1.05]
    note(f"{sorted(map(str, space))}, light above 1.0 in {len(over)} shots, brightest {max(top.values()):.1f}")
    assert space == {"lin_rec709_scene"}
    assert len(over) >= 12

def test_depth_and_matte_travel_along() -> None:
    """深度和她的遮罩，跟着每一帧走。
    Depth and her own matte travel along with every frame."""
    hs = renders().head

    def has(h: Header, *w: str) -> bool:
        return all(any(k in c for c in h.channels) for k in w)

    bad = [f for f, h in hs.items() if not has(h, "Combined.R", "Combined.G", "Combined.B", "Depth", "char")]
    note(f"{len(hs) - len(bad)} of {len(hs)} renders carry picture, depth and matte", bad[:5] or "")
    assert hs, "there are no renders"
    assert not bad

def test_film_shows_its_own_renders() -> None:
    """片中的每个画面，都能对上它的渲染图。
    What the film shows is what was rendered, frame by frame."""
    s = sight()
    q: dict[int, float] = {}
    dark = {*range(465, 478), *range(1905, 1932), *range(1996, 2012)}

    def rank(a: F32) -> Floats:
        return np.argsort(np.argsort(a.ravel())).astype("f4")

    for f, x in renders().pix.items():
        b = x.thumb
        if b is None or f >= s.n or f in dark or b.std() < 0.02:
            continue
        a = s.luma[f]
        a = a[27 - b.shape[0] // 2 : 27 - b.shape[0] // 2 + b.shape[0]] if b.shape[0] < 54 else a
        k = min(len(a), len(b))
        q[f] = float(np.corrcoef(rank(a[:k][1:-1]), rank(b[:k][1:-1]))[0, 1])
    v = np.array(list(q.values()) or [0])
    low = [f for f in q if q[f] < 0.6]
    note(f"{len(q)} frames compared, median likeness {np.median(v):.3f}, {len(low)} unlike", low[:6] or "")
    assert len(q) >= 60, "too few renders to compare"
    assert np.median(v) > 0.85
    assert len(low) <= 0.15 * len(q)

# ============================================================================================== group 13 · 文字 · Words

def spoken() -> list[Line]:
    """the lines meant to be read: no counters, no labels that change on the spot, no texture"""
    return [t for t in letters().lines if not t.running and not t.tiny]

def bare(s: str) -> str:
    """letters and digits alone"""
    return re.sub(r"[\W_]+", "", s).lower()

def alike(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, bare(a), bare(b)).ratio()

def test_six_birthdays_are_true() -> None:
    """六个发布日期，和官方资料一天不差。
    The six release dates on the steles are true to the day."""
    history = re.search(r"发布史\*\*[:：](.*)", read("docs", "facts.md"))
    days = re.findall(r"([\d.]+)\((\d+) 月 (\d+) 日\)", history[1]) if history else []
    fact = {v: f"2026.{int(m):02d}.{int(d):02d}" for v, m, d in days}
    a, b = shots()["S04"]
    ls = [t for t in letters().lines if a <= t.first <= b]
    names = {m[1]: t for t in ls if (m := re.search(r"Opus (\d(?:\.\d)?)", t.text))}

    def under(date: Line, name: Line) -> bool:
        spot = {p.frame: p for p in name.path}
        return any(
            abs(p.x0 + p.x1 - q.x0 - q.x1) < 2 * name.size and 0 <= q.y - p.y < 3 * name.size
            for q in date.path
            if (p := spot.get(q.frame))
        )

    shown = {  # the date stands right under the name
        v: next((m[0] for u in ls if (m := re.search(r"\d{4}\.\d\d\.\d\d", u.text)) and under(u, t)), None)
        for v, t in names.items()
    }
    r = sight().read.lines
    seen = [
        v
        for v in names
        if (day := fact.get(v))
        and any(
            day.replace(".", "") in re.sub(r"\D", "", r.get(i, ""))
            for i, u in enumerate(letters().lines)
            if a <= u.first <= b
        )
    ]
    note(
        ", ".join(f"{v} {d}" for v, d in shown.items()) or "no caption on the steles",
        f"· {len(seen)} read back from the picture",
    )
    assert len(fact) == 6, "docs/facts.md does not list six releases"
    assert shown == fact
    assert len(seen) >= 5, "the dates cannot be read"

ONES: Final[dict[str, int]] = dict(zip("零一二两三四五六七八九", (0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
PLACES: Final[dict[str, int]] = {"十": 10, "百": 100, "千": 1000}
TENS: Final[tuple[str, ...]] = (
    *("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"),
    "twenty",
)

def numerals(s: str) -> list[str]:
    """every number in a line as plain text, numbers from ten upwards that are written as words included, in both
    languages"""
    out: list[str] = re.findall(r"\d+(?:\.\d+)*", re.sub(r"(?<=\d),(?=\d{3})", "", s))
    out += [str(10**6) for _ in re.findall(r"(?<![\d.])1M\b", s)] + [
        str(10 + TENS.index(w)) for w in re.findall("[a-z]+", s.lower()) if w in TENS
    ]
    words: list[str] = re.findall(r"[零一二两三四五六七八九十百千万]{2,}", s)
    for w in words:
        total, part, one = 0, 0, 0
        for c in w:
            if c in ONES:
                one = ONES[c]
            elif c == "万":
                total, part, one = (total + part + one) * 10**4, 0, 0
            else:
                part, one = part + max(1, one) * PLACES[c], 0
        if total + part + one >= 10 and re.search("[十百千万]", w):
            out.append(str(total + part + one))
    return out

def test_every_number_has_a_source() -> None:
    """屏幕上的每个数字，都查得到出处。
    Every number on the screen has a source."""
    facts = set(numerals(read("docs", "facts.md")))
    ours = {str(FRAMES), str(FRAMES - 1), str(FPS), str(BPM), "5", "8", "7", "56", "0", "1", "2", "474", "743"} | {
        x for s in shots() for x in (s[1:], s[1:].lstrip("0"))
    }
    ours |= {str(json.loads(p.read_text())["count"]) for p in ROOT.glob("shots/*/count.json")}
    ours |= {f"{v:.3f}" for p in ROOT.glob("shots/*/scale.json") for v in json.loads(p.read_text()).values()}
    works = read("docs", "worlds.md") if (ROOT / "docs/worlds.md").exists() else ""
    # it writes 380 000 with a space
    ours |= {x for s in (works, re.sub(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}(?!\d))", "", works)) for x in numerals(s)}
    said = {(x, t.text) for t in spoken() for x in numerals(t.text)}
    loose = sorted(
        {
            (x, s)
            for x, s in said
            if x not in facts | ours
            and x.lstrip("0") not in facts | ours
            and not all(k in facts | ours or k.lstrip("0") in facts | ours for k in x.split("."))
        }
    )
    note(
        f"{len({x for x, _ in said})} different numbers on {len({s for _, s in said})} lines, {len(loose)} without a",
        "source",
        loose[:3] or "",
    )
    assert said, "there is no text"
    assert not loose

def test_no_claim_we_cannot_prove() -> None:
    """不说一句查无实据的话。
    We claim nothing that we cannot prove."""
    table = read("docs", "facts.md").split("## 0.")[1].split("\n## ")[0]
    never = [q for row in re.findall(r"^\|([^|]+)\|", table, re.M) for q in re.findall(r'"([^"]+)"', row)]
    text = [t.text for t in spoken()]
    bad = [s for s in text for q in never if bare(q) in bare(s)]
    bad += [
        s
        for s in text
        if re.search(r"最强|最好|史上|全面超越|strongest|best|greatest|most powerful|first ever", s, re.I)
    ]
    bad += [
        s
        for s in text
        if re.search(r"第一(?![次个座帧音片])|第 1\b|#1|No\. ?1", s) and not re.search(r"发布日|launch day|2026", s)
    ]
    note(f"{len(text)} lines against {len(never)} forbidden claims", bad[:3] or "")
    assert len(never) >= 5, "nothing to compare"
    assert text, "nothing to compare"
    assert not bad

def test_every_line_stays_to_be_read() -> None:
    """每行字都停得够久，来得及读完。
    Every line stays long enough to be read."""
    ls = [t for t in spoken() if len(t.text) > 1]
    short = [
        (t.first, t.text, t.last - t.first + 1, round(need(t.text)))
        for t in ls
        if t.last - t.first + 1 < need(t.text) - 0.5
    ]
    r = sight().read.lines
    sure = [alike(r.get(letters().lines.index(t), ""), t.text) >= 0.5 for t in ls]
    note(
        f"{len(ls)} lines, {sum(sure)} of them read back from the finished picture;",
        f"too short: {short[:4]}" if short else "none too short",
    )
    assert len(ls) >= 10, "there is no text"
    assert sum(sure) >= 0.75 * len(ls), f"not on the picture: {[t.text for t, s in zip(ls, sure) if not s][:4]}"
    assert not short

def test_no_letter_is_an_empty_box() -> None:
    """所有字都有字形，没有一个豆腐块。
    Every letter has a glyph. There is not one empty box."""
    bad = sorted({t.text for t in letters().lines if not t.ok})
    note(
        f"{len({c for t in letters().lines for c in t.text})} different characters, {len(bad)} lines with a missing",
        "glyph",
        bad[:3] or "",
    )
    assert letters().lines, "there is no text"
    assert not bad

def test_every_line_has_its_own_place() -> None:
    """每行字各有位置，不出界，也不互相压住。
    Every line has a place of its own, inside the safe area and never on top of another."""
    w, h = letters().w, letters().h
    ls = [t for t in spoken() if t.size < 600]

    def astray(t: Line) -> bool:
        """what stands still stays in the safe area; a label that travels with a thing in the picture may leave with
        it, once it could be read, but is never cut by the edge"""

        def off(m: float) -> int:
            return sum(
                p.alpha > 0.2
                and (p.x0 < m * w or p.x1 > w - m * w or p.y - 0.8 * p.size < m * h or p.y + 0.1 * p.size > h - m * h)
                for p in t.path
            )

        if abs(t.path[-1].x0 - t.path[0].x0) > 0.03 * w:
            return off(0) > 0 or len(t.path) - off(0.035) < need(t.text)
        return off(0.035) > 0

    out = sorted({t.text for t in ls if astray(t)})
    where: dict[int, list[tuple[Line, Place]]] = {}
    clash: set[tuple[str, str, int]] = set()
    for t in ls:
        for p in t.path:
            where.setdefault(p.frame, []).append((t, p))
    for q in where.values():
        for (t, a), (u, b) in itertools.combinations(q, 2):
            wide = min(a.x1, b.x1) - max(a.x0, b.x0)
            high = min(a.y, b.y) - max(a.y - 0.75 * a.size, b.y - 0.75 * b.size)
            if wide > 4 and high > 0.35 * min(0.75 * a.size, 0.75 * b.size):
                clash.add((t.text, u.text, u.first))
    note(
        f"{len(ls)} lines, {len(out)} too near the edge, {len(clash)} on top of another",
        [*out, *sorted(clash)][:2] or "",
    )
    assert ls, "there is no text"
    assert not out, out[:3]
    assert not clash, sorted(clash)[:3]

def test_light_changes_from_0_to_1() -> None:
    """她只改了一行：light = 0 改成 light = 1。
    She changes one line: light = 0 becomes light = 1."""
    a, b = shots()["S21"]
    r = sight().read
    seen: list[tuple[int, str]] = []
    for f, page in r.pages.items():
        if a <= f <= b:
            seen += [(f, w) for w in page]
            seen += [(f, r.codes[f])] if f in r.codes else []
    seen += [(t.mid, r.lines.get(i, "")) for i, t in enumerate(letters().lines) if t.last >= a and t.first <= b]
    state: dict[int, int] = {}
    for f, w in seen:
        # the zero of a programmer's typeface has a dot, a one drawn by hand has none
        if m := re.search(r"l[il1]gh?t[=＝二:-]{1,2}([01OoθΘøØQCDIil|!])", re.sub(r"\s", "", w)):
            state[f] = 1 if m[1] in "1Iil|!" else 0
    note("read on the picture:", ", ".join(f"{f}: light = {v}" for f, v in sorted(state.items())) or "nothing")
    zero, one = [f for f, v in state.items() if v == 0], [f for f, v in state.items() if v == 1]
    assert zero, "the line cannot be read on the picture"
    assert one, "the line cannot be read on the picture"
    # the frame that divides the zeros from the ones best
    turn = min(state, key=lambda c: sum((f >= c) != v for f, v in state.items()))
    wrong = sum((f >= turn) != v for f, v in state.items())
    assert min(zero) < turn <= max(one) < 1908
    assert wrong <= 0.2 * len(state), "it does not change once and for all"

def test_title_reads_opus_5_6() -> None:
    """片名读得出来：作品第 5.6 号。
    The title can be read: Op. 5.6."""
    ps = [w for f, page in sight().read.pages.items() if 3084 <= f <= 3176 for w in page]
    hit = [
        w
        for w in ps
        if not re.search("claude", w, re.I)
        and re.search(r"(作品第|Op(us)?\.?|No\.?)5\.6号?|5\.6号", w.replace(" ", ""), re.I)
    ]
    note("read on the last page:", " | ".join(ps)[:160] or "nothing")
    assert hit

# =========================================================================================== group 14 · 公式 · Formulas

def test_seeds_turn_137_508_degrees() -> None:
    """每粒种子比上一粒多转 137.508 度。
    Every seed turns 137.508 degrees further than the one before."""
    said, f = formulas().doc, formulas().code.flowers
    golden = 180 * (3 - 5**0.5)
    note(f"measured on {f.seeds} seeds: {f.turn:.5f} degrees; the golden angle is {golden:.5f}")
    assert abs(f.turn - golden) < 5e-4
    assert f.turn_spread < 1e-6
    assert not undocumented(said.flowers, round(golden, 3)), "docs/worlds.md gives another angle"

def test_flowers_spread_by_square_root() -> None:
    """第 n 朵花的距离，正好是 c 乘根号 n。
    The nth flower stands at c times the square root of n, so the field is evenly full."""
    said, f = formulas().doc, formulas().code.flowers
    note(f"distance over the square root of n: {f.c_out:.6f}, for c = {f.c_in:g}; spread {f.c_spread:.1e}")
    assert abs(f.c_out - f.c_in) < 1e-6
    assert f.c_spread < 1e-6
    assert not undocumented(said.flowers, f.c_in), "docs/worlds.md gives another c"

def the_sea() -> Sea:
    f = formulas().code
    assert f.sea, "the shot S11 has no sea to measure: " + str(f.broken or "no Sea was found")
    return f.sea

def test_waves_obey_deep_water() -> None:
    """每道浪的快慢，都服从深水波公式。
    Every wave travels as deep water does: omega squared is g times k."""
    d = the_sea().dispersion
    note(f"omega^2 / (g k) = {d.min():.6f}..{d.max():.6f} for all {len(d)} waves of the film")
    assert np.ptp(d) < 1e-6
    assert 0 < d.mean() < 1 + 1e-6  # below one: the same sea in slow motion

def test_sea_is_a_sum_of_circles() -> None:
    """整片海，是许多圆周运动之和。
    The whole sea she stands on is a sum of circles: every drop only goes round. (The breaking wave behind her is thrown water, see the formulas on the screen.)"""
    f = the_sea()
    gone = undocumented(formulas().doc.waves, *[v for w in f.waves for v in w])
    note(
        f"{f.drops} drops against x = x0 - sum A d sin, z = sum A cos: worst difference {f.circle_error:.1e} m;",
        f"{len(f.waves)} waves, {len(gone)} numbers not in the document",
    )
    # a tenth of a millimetre: the engine counts in single precision, and the sea is 110 m wide
    assert f.circle_error < 1e-4
    assert not gone, f"docs/worlds.md does not mention {gone[:6]}"

def test_mountains_are_folded_noise() -> None:
    """山脊是对折的噪声：1 减去绝对值，再平方。
    The ridges are folded noise: one minus the absolute value, squared."""
    f = formulas().code.mountains
    r = f.ridge
    gone = undocumented(formulas().doc.mountains, r.h, r.lac, r.octv, r.offset, r.gain)
    note(
        f"{f.folds} heights against the ridged multifractal: worst difference {f.fold_error:.1e};",
        f"H {r.h:g}, lac {r.lac:g}, octv {r.octv:g}, offset {r.offset:g}, gain {r.gain:g}",
    )
    assert f.fold_error < 1e-4
    assert not gone, f"docs/worlds.md does not mention {gone}"

def test_galaxy_keeps_one_pitch() -> None:
    """星系旋臂从里到外，倾角始终如一。
    The arms of the galaxy keep one and the same angle from the centre to the rim."""
    f = formulas().code.galaxy
    note(f"pitch {f.pitch:.3f} degrees, spread {f.pitch_spread:.1e}")
    assert 3 < abs(f.pitch) < 60
    assert f.pitch_spread < 1e-6
    assert not undocumented(formulas().doc.galaxy, f.arm_a, f.arm_pitch), "docs/worlds.md gives other numbers"

def test_sun_opens_twenty_four_rays() -> None:
    """画面里的太阳，数得出二十四道光。
    The sun in the picture has twenty-four rays: we counted them."""
    q = {f: rays(f) for f in range(436, 468, 6)}
    note(", ".join(f"frame {f}: {k} rays ({v:.2f})" for f, (k, v) in q.items()))
    assert all(k == 24 for k, _ in q.values())
    assert np.median([v for _, v in q.values()]) > 0.7, "they do not stand evenly"

def test_screen_shows_the_real_formulas() -> None:
    """屏幕上写的公式，就是代码里算的公式。
    The formulas on the screen are the formulas in the code."""
    f, ls = formulas().code, letters().lines

    def standing(sid: str) -> str:
        a, b = shots()[sid]
        words = " ".join(t.text for t in ls if a <= t.first <= b)
        return re.sub(r"[\s_{}^·×]", "", words).replace("−", "-")

    def printed(m: re.Match[str], *values: float) -> bool:
        """is it this number, as far as it is printed?"""
        return all(abs(v - float(m[1])) < 0.5001 * 10 ** -len(m[1].partition(".")[2]) for v in values)

    # what must stand there, and whether the code, run on its own, does exactly that
    def seeds(m: re.Match[str]) -> bool:
        return f.flowers.c_spread < 1e-6 and printed(m, f.flowers.turn)

    def water(_: re.Match[str]) -> bool:
        return (
            f.sea is not None
            and f.fall is not None
            and f.sea.circle_error < 1e-4
            and bool(abs(f.sea.dispersion - 1).max() < 1e-6)
            and abs(f.fall.g / 9.81 - 1) < 0.003
            and f.fall.error < 0.03  # the drops also feel the air: 3 % of the fall for a heavy one
        )

    def ridges(_: re.Match[str]) -> bool:
        return f.mountains.fold_error < 1e-4 and abs(f.mountains.lacunarity - f.mountains.ridge.lac) < 1e-3

    def arms(m: re.Match[str]) -> bool:
        return f.galaxy.pitch_spread < 1e-6 and printed(m, f.galaxy.pitch, f.galaxy.arm_pitch)

    want: dict[str, tuple[str, Callable[[re.Match[str]], bool]]] = {
        "S10": (r"r=c√n.*θ=n(\d+\.\d+)°", seeds),
        "S11": (r"x=x0-ΣAidisinφi.*ωi2=gki.*z=z0\+wt-gt2/2", water),
        "S12": (r"si=\(o-\|N\(lip\)\|\)2clamp\(gsi-1\).*h=Σsil-iH", ridges),
        "S13": (r"r=aebθ.*b=tan(\d+(?:\.\d+)?)°", arms),
    }
    found = {s: re.search(p, standing(s)) for s, (p, _) in want.items()}
    lost, wrong = [s for s, m in found.items() if not m], [s for s, m in found.items() if m and not want[s][1](m)]
    note("on the screen:", " ".join(t.text for t in ls if "=" in t.text and 834 <= t.first <= 1148))
    assert not lost, f"no formula in {lost}"
    assert not wrong, f"the code does something else in {wrong}"

# ============================================================================================ group 15 · 诚实 · Honesty

def credited(*words: str) -> None:
    """Is it lettered, does it stay long enough, and can it be read on the finished picture?"""
    ls, r = letters().lines, sight().read

    def legible(w: str, seen: str) -> float:
        if w in seen:
            return 1.0
        return difflib.SequenceMatcher(None, w, seen).find_longest_match().size / len(w)

    page = " ".join(bare(w) for texts in r.pages.values() for w in texts)
    for w in words:
        k = bare(w)
        t = [t for t in ls if k in bare(t.text) and t.last - t.first + 1 >= need(w)]
        eye = max([legible(k, bare(r.lines.get(ls.index(u), ""))) for u in t] + [float(k in page)])
        note(f"'{w}':", f"frames {t[0].first}-{t[0].last}," if t else "not lettered,", f"legible {100 * eye:.0f} %")
        assert t or k in page, f"'{w}' is not in the film"
        assert eye > 0.7, f"'{w}' cannot be read on the picture"

def test_says_it_is_unofficial() -> None:
    """片子自己写明：同人二创，非官方。
    The film says so itself, in both languages: an unofficial fan work."""
    credited("非官方", "unofficial")

def test_composer_is_named() -> None:
    """写出了音乐的作者和曲名。
    The music is credited by name: Lunak, Imperial Ambition."""
    credited("Lunak", "Imperial Ambition")

def test_her_designer_is_named() -> None:
    """写出了她最初的设计者。
    The artist who first designed her is credited by name."""
    credited("ZipZipPipe")

def test_no_video_model_was_used() -> None:
    """没有一行代码请过视频模型。
    Not one line of code calls a video model."""
    never = (
        r"\b(sora|veo|kling|seedance|hunyuan.?video|wan2\.|minimax|hailuo|runway(ml)?|pika|luma.?ai|cogvideo|"
        r"animatediff|svd|video.?diffusion|image.?to.?video|text.?to.?video|generate_video|generate_videos)\b"
    )
    use = {"torch", "diffusers", "transformers", "replicate", "openai", "fal_client", "comfy", "runwayml", "google"}
    bad = [p for p, c in code().items() if any(re.search(never, s, re.I) for s in c.strings) or c.imports & use]
    clips = [
        f"{p}: {s}"
        for p, c in code().items()
        for s in c.strings
        if re.search(r"\.(mp4|mov|webm|avi)$", s, re.I)
        and not re.search(r"^(out|.*/out)/", s.replace("\\", "/"))
        and "light-equals-one_master" not in s
    ]
    note(f"{len(code())} scripts searched", bad[:3] or "", clips[:3] or "")
    assert not bad
    assert not clips, "a finished clip is used as material"

BORROWED: Final[str] = (
    r"(^|[/\\])(char[/\\](ref|gen)([/\\]|$)|ai[/\\]|research[/\\])|"
    r"(sheet|crops|ref_(face|front|side|back))\.png$|^https?://|\.(safetensors|ckpt|gguf)$"
)

def test_no_picture_is_borrowed() -> None:
    """没有借来的图：生成图和参考图都不进画面。
    No picture is borrowed: neither generated images nor reference sheets reach the screen."""
    draw = {p: c for p, c in code().items() if p != "char/build.py"}
    bad = sorted(
        {(p, s) for p, c in draw.items() for s in c.strings if re.search(BORROWED, s.strip(), re.I) and "\n" not in s}
    )
    model = ROOT / "char" / "claude.blend"
    names: list[bytes] = []
    if model.exists():
        names = re.findall(rb"char[/\\](?:ref|gen)[/\\][\w.-]+|(?:sheet|crops)\.png", model.read_bytes())
    inside = sorted({m.decode("latin1") for m in names})
    note(f"{len(draw)} scripts searched", bad[:3] or "", inside[:3] or "")
    assert not bad
    assert not inside

def test_every_frame_came_from_blender() -> None:
    """每一帧都带着 Blender 的签名。
    Every single render carries the signature of Blender."""
    hs = renders().head
    by = {h.software for h in hs.values()}
    paths = [int(h.samples) for h in hs.values() if h.samples and h.samples.isdigit()]
    note(f"{len(hs)} renders, made by {sorted(map(str, by))}, {min(paths, default=0)} light paths per pixel or more")
    assert len(hs) >= 0.99 * (FRAMES - 13), "renders are missing"
    assert all(re.match(r"Blender \d", s or "") for s in by)
    assert len(paths) == len(hs)

def test_no_official_logo_is_drawn() -> None:
    """不画官方标志：我们的徽记是二十四瓣。
    The official logo is never drawn. Our own emblem has twenty-four petals."""
    mark = (
        r"(logo|spark|press.?kit|brand)[\w-]*\.(png|svg|jpg|webp|exr)$|claude[\w-]*\.(png|svg|jpg|webp)$|"
        r"anthropic[\w./-]*\.(png|svg|jpg|webp)$"
    )
    bad = sorted({s for c in code().values() for s in c.strings if re.search(mark, s, re.I)})
    ours = petals()
    note(
        "petals:",
        ", ".join(f"{k} {v}" for k, v in sorted(ours.items(), key=lambda q: q[1])) or "no emblem found",
        bad[:3] or "",
    )
    assert ours, "no emblem found"
    assert set(ours.values()) == {24}, f"not twenty-four: {', '.join(k for k, v in ours.items() if v != 24)}"
    assert not bad

def test_every_pane_names_a_real_test() -> None:
    """玻璃上刻的每个名字，都是这里真实存在的检验。
    Every name engraved in the glass is a real test in this file."""
    real = [n for n, v in vars(sys.modules[__name__]).items() if n.startswith("test_") and callable(v)]
    meta = json.loads((TESTS / "names.json").read_text(encoding="utf-8"))
    f = formulas().code
    glass = f.glass  # what the code of the window itself reads and engraves
    assert glass, "the window engraves no names: " + f.broken.get("window2d", "it has none")
    wrong = [f"pane {i}: {a}" for i, (a, b) in enumerate(zip(glass.names, real)) if a != b]
    p, r = glass.petals, glass.rings
    note(
        f"{len(glass.names)} names on the glass, {p} petals of {r} and {128 - p * r} in the heart; {len(real)} tests",
        wrong[:3] or "",
    )
    assert len(real) == 128, f"not a test: {wrong[:3]}"
    assert glass.names == real, f"not a test: {wrong[:3]}"
    assert real[glass.middle] == real[-1] == "test_frame_1914_let_there_be_light"
    place = [(i // r + 1, i % r + 1) if i < p * r else (0, i - p * r + 1) for i in range(128)]
    assert [(m["pane"], m["petal"], m["ring"], m["name"]) for m in meta] == [
        (i, *place[i], n) for i, n in enumerate(real)
    ], "names.json does not follow the window"
    assert all(han(m["zh"]) and re.search("[A-Za-z]", m["en"]) for m in meta)

# =============================================================================================== group 16 · 光 · Light

def dark_run(a: int, b: int) -> list[int]:
    """frames between a and b in which the picture is black (grain allowed), measured inside 2.39 : 1"""
    p = sight().luma[:, SCOPE_ROWS]
    if len(p) <= b:
        raise Missing(f"the film ends before frame {b}")
    return [f for f in range(a, b + 1) if p[f].mean() < 3 and p[f].max() < 10]

def test_film_begins_in_darkness() -> None:
    """起初，是黑暗。
    In the beginning there is darkness."""
    d = dark_run(0, 22)
    note(f"{len(d)} of the first 23 frames are black")
    assert len(d) >= 22
    assert d[0] == 0

def first_light(f: int) -> tuple[int, int, float] | None:
    y = (mid(f)[0, 38:232].astype("f4") - 16) * 255 / 219
    m = y > max(90, 0.6 * y.max())
    if not m.any():
        return None
    r, c = np.flatnonzero(m.sum(1) > 0), np.flatnonzero(m.sum(0) > 0)
    return int(r[-1] - r[0]) + 1, int(c[-1] - c[0]) + 1, float(m.mean())

def test_first_light_is_one_upright_line() -> None:
    """第一道光，是一根竖线。
    The first light is one upright line."""
    seen = {f: q for f in range(20, 31) if (q := first_light(f))}
    first = min(seen, default=None)
    if first is None:
        raise Missing("there is no light at all around frame 24")
    note(f"first light on frame {first}: {seen[first][0]} rows high, {seen[first][1]} columns wide")
    assert abs(first - 24) <= 1
    h, w, area = seen[first + 1] if first + 1 in seen else seen[first]
    assert h >= 4 * w
    assert area < 0.05

def test_frame_134_she_opens_her_eye() -> None:
    """第 134 帧，00:05.60，她睁开眼睛。
    On frame 134, at 00:05.60, she opens her eye."""
    d = sight().change
    if len(d) < 160:
        raise Missing("the film ends before she wakes")
    calm = np.median(d[118:133])
    noise = np.median(np.abs(d[118:133] - calm))
    first = next((f for f in range(122, 158) if d[f] > calm + max(6 * noise, 0.5 * calm, 0.25)), None)
    note(
        f"133 to 134 changes {d[134]:.2f} levels, before it {calm:.2f}; first movement on frame {first},",
        f"00:{(134.5) / FPS:05.2f}",
    )
    assert first == 134

def test_half_a_beat_of_black() -> None:
    """爆发之前，全黑半拍。
    Before the first drop, half a beat of pure black."""
    d = dark_run(460, 480)
    note(
        f"black on frames {d[0]}..{d[-1]}" if d else "never black",
        f"({len(d)} frames, half a beat is {BEAT / 2:.1f})",
    )
    assert d
    assert abs(d[0] - 468) <= 1
    assert d[-1] == 473
    assert d == list(range(d[0], 474))

def test_last_half_beat_turns_white() -> None:
    """光照到她，最后半拍化为一片白。
    The light reaches her, and the last half beat turns white."""
    m = sight().luma[:, SCOPE_ROWS].mean((1, 2))
    if len(m) < 2005:
        raise Missing("the film ends before the light reaches her")
    note("brightness", " ".join(f"{v:.0f}" for v in m[1996:2005]), "from frame 1996")
    assert m[2003] > 240
    assert all(b >= a - 1 for a, b in itertools.pairwise(m[1998:2004]))
    assert m[1996] < 0.8 * m[2003]

def test_last_light_is_the_cursor() -> None:
    """最后还亮着的，是一枚光标。
    The last thing alight is the cursor, waiting."""
    lit = {f: q for f in range(3186, FRAMES) if (q := first_light(f))}
    assert lit, "the last second is dark"
    h, w, area = lit[max(lit)]
    y = (mid(max(lit))[0, 38:232].astype("f4") - 16) * 255 / 219
    m = y > max(90, 0.6 * y.max())
    on = np.array([(mid(f)[0, 38:232][m].mean() - 16) * 255 / 219 > 0.5 * y[m].mean() for f in range(3186, FRAMES)])
    turns, around = int(np.abs(np.diff(on.astype(int))).sum()), float(np.percentile(y, 97))
    note(
        f"last light on frame {max(lit)}: {h} rows high, {w} columns wide, darkness of {max(0, around):.0f} around",
        f"it; it goes on or off {turns} times in the last {len(on)} frames",
    )
    assert h >= 2.5 * w
    assert area < 0.02
    assert around < 45, "something else is still alight"
    assert turns >= 1, "it does not blink"

def test_six_black_frames_before_dawn() -> None:
    """天亮之前，是六帧的黑。
    Before dawn, six frames of black."""
    d = dark_run(1900, 1913)
    note(f"black on frames {d[0]}..{d[-1]}" if d else "never black")
    assert d
    assert abs(len(d) - 6) <= 1
    assert d == list(range(d[0], 1914))

def test_frame_1914_let_there_be_light() -> None:
    """第 1914 帧：要有光。
    Frame 1914: let there be light."""
    p = sight().luma[:, SCOPE_ROWS]
    if len(p) <= 1914:
        raise Missing("the film ends in the dark")
    before, light = p[1913], p[1914]
    note(f"frame 1913 is at most {before.max():.0f}, frame 1914 at least {light.min():.0f}, of 255")
    assert before.max() < 10
    assert light.min() > 250
