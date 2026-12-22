from __future__ import annotations

import math

from char.lib.toon import Builder, Socket
from common.bl import put, tree, world

import bpy


def silk_wall(
    pool: float = 0.42,
    damask: float = 0.085,
    slub: float = 0.045,
    fold: float = 0.055,
    rows: float = 5.2,
    at: tuple[float, float] = (0.52, 0.60),
    turn: float = 0.0,
) -> bpy.types.Node:
    """raw silk with damask suns behind her, for the pictures of S27"""
    nt = tree(world())
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    b = Builder(nt)

    def noise(v: Socket, detail: float = 1.0) -> Socket:
        n = b.n("ShaderNodeTexNoise", noise_dimensions="2D")
        b.link(v, n.inputs["Vector"])
        put(n.inputs["Scale"], 1.0)
        put(n.inputs["Detail"], detail)
        return n.outputs[0]

    s = b.sep(b.n("ShaderNodeTexCoord").outputs["Window"])
    asp = 16 / 9
    x = b.math("MULTIPLY", s[0], asp)
    y = s[1]
    # pool of light
    dx, dy = b.math("SUBTRACT", x, at[0] * asp), b.math("SUBTRACT", y, at[1])
    d = b.math("SQRT", b.math("ADD", b.math("MULTIPLY", dx, dx), b.math("MULTIPLY", b.math("MULTIPLY", dy, dy), 1.35)))
    light = b.ramp(d, 0.05, 1.05, 1.0 + 0.32 * pool, 1.0 - pool)
    # damask: suns in staggered rows
    u, v = b.math("MULTIPLY", x, rows), b.math("MULTIPLY", y, rows * 1.0)
    row = b.math("FLOOR", v)
    u = b.math("ADD", u, b.math("MULTIPLY", b.math("MODULO", row, 2.0), 0.5))
    fx, fy = b.math("SUBTRACT", b.math("FRACT", u), 0.5), b.math("SUBTRACT", b.math("FRACT", v), 0.5)
    r = b.math("SQRT", b.math("ADD", b.math("MULTIPLY", fx, fx), b.math("MULTIPLY", fy, fy)))
    a = b.math("ADD", b.math("ARCTAN2", fy, fx), math.pi / 24)
    w = b.math("ABSOLUTE", b.math("COSINE", b.math("MULTIPLY", a, 12.0)))
    lng = b.math("MULTIPLY_ADD", b.math("SIGN", b.math("COSINE", b.math("MULTIPLY", a, 12.0))), 0.035, 0.375)
    petal = b.math(
        "MULTIPLY",
        b.ramp(b.math("SUBTRACT", b.math("MULTIPLY", lng, b.math("POWER", w, 0.42)), r), 0.0, 0.018),
        b.ramp(r, 0.105, 0.120),
    )
    heart = b.math("MULTIPLY", b.ramp(r, 0.088, 0.074), b.ramp(r, 0.040, 0.052))
    dot = b.ramp(r, 0.030, 0.020)
    ring = b.math("MULTIPLY", b.ramp(r, 0.462, 0.470), b.ramp(r, 0.490, 0.482))
    vein = b.ramp(w, 0.93, 0.99, 0.0, 0.45)
    q = b.math(
        "MAXIMUM",
        b.math("MULTIPLY", petal, b.math("SUBTRACT", 1.0, vein)),
        b.math("MAXIMUM", heart, b.math("MAXIMUM", dot, b.math("MULTIPLY", ring, 0.6))),
    )
    sheen = b.math(
        "ADD", 0.30, b.math("MULTIPLY", 0.70, noise(b.xyz(b.math("MULTIPLY", x, 1.7), b.math("MULTIPLY", y, 0.8)), 0.0))
    )
    q = b.math("MULTIPLY", b.math("MULTIPLY", b.math("SUBTRACT", q, 0.30), sheen), damask * 1.8)
    # raw silk and folds
    sl = b.math(
        "MULTIPLY",
        b.math(
            "ADD",
            b.math("SUBTRACT", noise(b.xyz(b.math("MULTIPLY", x, 9.0), b.math("MULTIPLY", y, 330.0)), 0.0), 0.5),
            b.math(
                "MULTIPLY",
                b.math("SUBTRACT", noise(b.xyz(b.math("MULTIPLY", x, 520.0), b.math("MULTIPLY", y, 14.0)), 0.0), 0.5),
                0.35,
            ),
        ),
        slub * 2.2,
    )
    fo = b.math(
        "MULTIPLY",
        b.math(
            "SUBTRACT",
            noise(
                b.xyz(
                    b.math("ADD", b.math("MULTIPLY", x, 5.5), b.math("MULTIPLY", y, 0.6 + turn)),
                    b.math("MULTIPLY", y, 0.5),
                ),
                1.0,
            ),
            0.5,
        ),
        fold * 2.6,
    )
    b.link(
        b.math("MULTIPLY", light, b.math("ADD", 1.0, b.math("ADD", q, b.math("ADD", sl, fo)))), bg.inputs["Strength"]
    )
    return bg
