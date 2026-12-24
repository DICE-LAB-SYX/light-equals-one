from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import re
import subprocess
import sys
from typing import Final, final

from common import programs
from common.paths import ROOT
from common.say import say

R: Final[str] = ROOT
PICTURE: Final[str] = R + "/out/video_master.mkv"
MUSIC: Final[str] = programs.MUSIC
MASTER: Final[str] = R + "/out/light-equals-one_master.mp4"
SHARE: Final[str] = R + "/out/light-equals-one_share.mp4"
FILM: Final[str] = os.path.join(R, os.environ.get("FILM") or "out/light-equals-one_1080p.mp4").replace("\\", "/")
# music: untouched except for the 62.5 ms start offset (bar 1 lands on frame 24), one constant gain for headroom,
# silence to the last frame
SOUND: Final[str] = "adelay=62.5:all=1,volume={gain:.2f}dB,apad,atrim=0:134.125,aresample=48000:resampler=soxr"
# 4:2:0, and no value outside of what a television shows; in the dark after the flash one step more
LIMITS: Final[str] = (
    "format=yuv420p,limiter=min=16:max=235:planes=1,"
    "limiter=min=17:max=235:planes=1:enable='between(t,45.98,49.8)',limiter=min=16:max=240:planes=6,"
    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
)
FULL_SIZE: Final[str] = "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
X264: Final[tuple[str, ...]] = ("-c:v", "libx264", "-preset", "slow", "-profile:v", "high")
BEST: Final[tuple[str, ...]] = (
    *("-maxrate", "110M", "-bufsize", "160M", "-g", "48", "-keyint_min", "24", "-bf", "3"),
    *("-x264-params", "aq-mode=3:aq-strength=0.9:deblock=-1,-1"),
)
TAGS: Final[tuple[str, ...]] = (
    *("-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"),
)
END: Final[tuple[str, ...]] = ("-t", "134.125", "-movflags", "+faststart")

def run(*args: str) -> None:
    say(" ".join(args[-6:]))
    _ = subprocess.run([programs.ffmpeg(), "-v", "error", "-stats", "-y", *args], check=True)

def gain() -> float:
    """dB to turn the music down, so that its true peak stays under -1.6"""
    ask = [programs.ffmpeg(), "-hide_banner", "-i", MUSIC, "-af", "ebur128=peak=true", "-f", "null", "-"]
    r = subprocess.run(ask, check=False, capture_output=True, text=True, errors="ignore").stderr
    peak = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)[-1])
    loud = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r)[-1])
    g = min(0.0, -1.6 - peak)
    say(f"music {loud} LUFS, true peak {peak} dBTP -> gain {g:.2f} dB")
    return g

@final
@dataclass(slots=True)
class Options:
    audio: bool = False
    master: bool = False
    hd: bool = False
    share: bool = False

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="encode the film from out/video_master.mkv and the music")
    _ = parser.add_argument("--audio", action="store_true", help="only the sound, audio/film_mix.wav")
    _ = parser.add_argument("--master", action="store_true", help=MASTER)
    _ = parser.add_argument("--hd", action="store_true", help=FILM)
    _ = parser.add_argument("--share", action="store_true", help=f"smaller, from the master: {SHARE}")
    return parser.parse_args(args, Options())

def main(q: Options) -> None:
    sound = ("-af", SOUND.format(gain=gain()), "-ar", "48000")
    if q.audio:
        run("-i", MUSIC, *sound, "-c:a", "pcm_s24le", R + "/audio/film_mix.wav")
        return
    source = ("-i", PICTURE, "-i", MUSIC, "-map", "0:v", "-map", "1:a", "-vf", FULL_SIZE + LIMITS)
    aac = (*sound, "-c:a", "aac", "-b:a", "320k")
    if q.master:
        run(*source, *X264, "-level", "5.1", "-crf", "14", *BEST, *aac, "-ac", "2", *END, MASTER)
    if q.hd:
        run(*source, *X264, "-level", "5.1", "-crf", "13", *BEST, *aac, *TAGS, *END, FILM)
    if q.share:
        smaller = ("-crf", "17", "-maxrate", "24M", "-bufsize", "36M", "-g", "48", "-c:a", "copy")
        picture = "scale=1920:1080:flags=lanczos+accurate_rnd," + LIMITS
        run("-i", MASTER, "-vf", picture, *X264, *smaller, "-movflags", "+faststart", SHARE)

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
