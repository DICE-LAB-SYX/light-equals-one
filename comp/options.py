from __future__ import annotations

from dataclasses import dataclass, field
from typing import final

type Pair = tuple[float, float]
type Rgb = tuple[float, float, float]
type Quad = tuple[float, float, float, float]

@final
@dataclass(frozen=True, slots=True)
class Drawing:
    """colours and measures of a drawn style (comp/styles.py)"""

    paper: Rgb = (0.972, 0.945, 0.905)
    ink: Rgb = (0.105, 0.075, 0.070)
    acc: Rgb = (0.90, 0.36, 0.16)
    k0: float = 300.0
    k1: float = 0.0
    k2: float = 0.0

@dataclass(slots=True, kw_only=True)
class Finish:
    """What the finishing does with one frame (Engine.process, the shaders are in comp/shaders.py). comp/looks.py says
    it for every shot. Lengths are meant for a film 1920 wide."""

    # brush
    paint: float = 0.85
    paint_r: float = 4.5
    paint_n: float = 0.35
    paint_z: Pair = (25.0, 140.0)
    paint_keep: Pair = (0.030, 0.120)
    paint_fk: float = 0.32
    expo: float = 1.0
    wb: Rgb = (1.0, 1.0, 1.0)
    # glow
    bloom: float = 0.10
    bloom_thr: float = 0.9
    bloom_knee: float = 0.5
    bloom_cap: float = 60.0
    bloom_sp: float = 0.5
    bloom_c: Rgb = (1.0, 1.0, 1.0)
    hal: float = 0.06
    ca: float = 1.2
    sat: float = 1.0
    con: float = 1.0
    lift: Rgb = (0.0, 0.0, 0.0)
    gain: Rgb = (1.0, 1.0, 1.0)
    shadt: Rgb = (0.0, 0.0, 0.0)
    hight: Rgb = (0.0, 0.0, 0.0)
    shoulder: float = 0.72
    desat_hi: float = 0.55
    vig: float = 0.16
    grain: float = 0.035
    grain_sz: float = 1.0
    flash: float = 0.0
    flashc: Rgb = (1.0, 1.0, 1.0)
    inv: float = 0.0
    fade: float = 0.0
    fadec: Rgb = (0.0, 0.0, 0.0)
    scope: float = 2.39
    # move of the finished picture
    dx: float = 0.0
    dy: float = 0.0
    zoom: float = 1.0
    rot: float = 0.0
    rx: float = 0.5
    ry: float = 0.5
    radial: float = 0.0
    dbx: float = 0.0
    dby: float = 0.0
    # she and the world in one light
    wrap: float = 0.0
    rim: Quad = (0.0, 0.0, 0.0, 2.6)
    rim_c: Rgb = (1.0, 0.8, 0.6)
    amb: float = 0.0
    contact: float = 0.0
    contact_r: float = 1.0
    trace: float = 0.0
    sun: Quad = (0.0, 0.0, -1.0, 0.36)
    sun_a: float = 0.0
    sun_c: Rgb = (1.0, 0.62, 0.30)
    sun_g: float = 0.45
    sun_z: float = 40.0
    air: float = 0.0
    air_z: Pair = (40.0, 200.0)
    air_c: Rgb = (1.0, 1.0, 1.0)
    air_sky: float = 0.0
    # lens and print
    acu: float = 0.0
    clar: float = 0.0
    burn: float = 0.0
    veil: float = 0.0
    df: float = 0.0
    df_r: float = 1.0
    streak: float = 0.0
    streak_thr: float = 2.2
    streak_l: float = 0.93
    streak_c: Rgb = (1.0, 0.82, 0.62)
    dust: float = 0.0
    para: Quad = (0.0, 0.5, 0.0, 1.0)
    para_c: Rgb = (0.55, 0.5, 0.6)
    flare: Quad = (0.0, 0.5, 1.0, 1.0)
    flare_c: Rgb = (1.0, 0.8, 0.55)
    flare_her: float = 0.45
    pool: Quad = (0.0, 0.5, 0.5, 1.0)
    burst: float = 0.0
    roll: float = 0.0
    sat_hi: float = 1.0
    sat_sh: float = 1.0
    dens: float = 0.0
    env_o: float = 0.0
    her_o: float = 0.0
    sh_ab: Pair = (0.0, 0.0)
    hi_ab: Pair = (0.0, 0.0)
    tex: float = 0.0
    hold: float = 0.0
    # a way of drawing instead of the photograph: name in comp/styles.py
    style: str | None = None
    style_opt: Drawing = field(default_factory=Drawing)
