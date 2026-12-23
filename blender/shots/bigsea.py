from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import os
import sys
from typing import Final, final

from blender.lib import opus_lib
from blender.shots.ndsl import G, X, lin, shader
from common.bl import eye, fill, layer, layer_of, lens, material_cycles, mesh, put, refresh, scene, setup, tree, world
from common.kinds import F32, F64, Point, xyz
from common.say import say

import bpy
from mathutils import Vector
import numpy as np


@final
@dataclass(slots=True, frozen=True)
class Palette:
    """What the water of the great wave is painted with."""

    deep: str = "#040A14"
    dark: str = "#0A1A30"
    mid: str = "#23507A"
    teal: str = "#205A60"
    bright: str = "#A6CDAE"
    foam: str = "#FBF6EA"
    foam_s: str = "#8EA4BE"
    haze: str = "#B4B4AB"

SEA: Final[Palette] = Palette()

def wave_mat(
    name: str,
    hs: float = 60.0,
    haze: tuple[float, float, float] | None = (520.0, 1.6, 1.0),
    glow: float = 1.0,
    k: float | None = None,
    foam: float = 1.0,
    near: bool = False,
    veins: float = 1.0,
    rough: float = 0.07,
    relief: float = 1.0,
    threads: float = 1.0,
    hang: bool = True,
    edge: Callable[[G, X], X] | None = None,
    veil: float = 0.0,
    strand: float = 1.0,
    fine: float = 1.0,
    soft: float = 0.03,
    gloss: Callable[[G, X], float | X] | None = None,
    foot: float = 1.0,
) -> bpy.types.Material:
    """hs: height of the wave (sets the size of all patterns). haze: distance, exponent, strength. glow: how much sun
    comes through the crest. relief, threads: less of both for a wave that is seen from kilometres away.
    hang=False: a wall whose thickness is right as it stands in the file (the sides of the cut in S11 D). edge(g,X):
    thickness beside such a cut, where light comes through from the side at every height.
    veil 0..1: how much of the lip is water instead of foam: a thin curtain, clear and green against the light, with
    streaks of foam in it, that goes over into strands and gaps towards its edge (the strands and beads that fall from
    it: fx/). strand: width of these strands, 1 for a lens ten metres away, 3 for a hundred. fine, soft: at the very
    edge, how thin the strands are (share of strand) and how softly they end. gloss(g,X): share of the mirror, to take
    the sun out of places where it would shine like an eye. foot: the net of foam on the flat water before the wall;
    thin, it looks like roots or cracks: 0 where white water of fx/froth.py lies there"""
    _m, g, done = shader(name)
    k = k or hs / 50.0
    x_, s, u, up, rd, lip, th = (g.attr(a) for a in ("X", "S", "u", "up", "ridge", "lip", "thick"))
    _ = g.geo("Normal")
    _ = g.geo("Incoming")
    d = g.cam("View Distance")

    def q(a: float, b: float, o: float = 0.0) -> X:
        return g.xyz(x_ / (a * k), s / (b * k), o)

    wv = g.noise(q(16.0, 52.0, 3.0), 1.0, detail=3)
    w2 = g.noise(q(4.6, 17.0, 9.0), 1.0, detail=3)
    xw = x_ + ((wv - 0.5) * 13.0 + (w2 - 0.5) * 4.2) * k
    sw = s + (w2 - 0.5) * 7.0 * k

    def r(a: float, b: float, o: float = 0.0) -> X:
        return g.xyz(xw / (a * k), sw / (b * k), o)

    # fine relief: threads of water that run up the wall, ripples across them
    t1 = g.noise(r(0.62, 6.5, 1.0), 1.0, detail=5, rough=0.62)
    t2 = g.noise(r(0.21, 1.7, 2.0), 1.0, detail=4, rough=0.6)
    cross = g.noise(r(2.4, 1.1, 4.0), 1.0, detail=4, rough=0.55)
    h = (
        (t1 - 0.5) * 0.62
        + (t2 - 0.5) * 0.20 * g.step(220.0 * k, 40.0 * k, d)
        + (cross - 0.5) * (0.22 + (0.0 if near else g.step(0.22, 0.0, up) * 1.3))
    )
    bu = g.node("ShaderNodeBump")
    put(bu.inputs["Strength"], 0.85)
    put(bu.inputs["Distance"], 0.55 * k * relief)
    g.put(bu.inputs["Height"], h)
    nb = X(g, bu.outputs[0])
    # light that comes through: only where the wall is thin, broken up by the threads
    seen = g.sat(1.0 - g.path("Is Glossy Ray") * 0.72)
    thr = g.step(0.32, 0.86, rd * 0.62 + (t1 - 0.5) * 1.25 + 0.24)
    gl = (
        g.pow(g.step(0.52, 0.02, th), 2.2)
        * glow
        * g.max(g.step(0.42, 0.95, up), (0.0 if near else g.step(12.4, 11.0, u) * g.step(4.5, 5.5, u) * 0.75))
    )
    if hang and not near:
        # The files call the lip thin as far as u=12.2, and there the full wall begins at once: taken as it is, that
        # line cuts the wave in two. So from the tip of the lip on (u=9) the light has its own way down: it follows
        # the water in strands, every strand reaches another depth (u 12.6 to 16.2), and it fades all the way
        k1 = g.step(0.30, 0.70, g.noise(r(5.2, 170.0, 21.0), 1.0, detail=2, rough=0.5))
        k2 = g.step(0.30, 0.70, g.noise(r(1.5, 75.0, 22.0), 1.0, detail=3, rough=0.55))
        k3 = g.step(0.30, 0.70, g.noise(r(0.46, 30.0, 23.0), 1.0, detail=3, rough=0.6))
        low = 12.6 + 3.6 * g.sat(k1 * 0.42 + k2 * 0.36 + k3 * 0.22)
        f_all = g.step(0.0, 1.0, (low - u) / (low - 9.5))
        f_all = g.max(f_all, g.step(0.34, 0.06, edge(g, x_)) * g.step(0.30, 0.85, up)) if edge else f_all
        gl = g.mix(gl, f_all * (0.86 * glow) * g.step(0.10, 0.62, up), g.step(8.6, 10.2, u))
    base = g.mix(
        a=g.mix(lin(SEA.deep), lin(SEA.dark), g.step(-0.05, 0.70, up + (wv - 0.5) * 0.7)),
        b=lin(SEA.mid),
        f=thr * (0.10 + 0.62 * g.step(0.20, 1.0, up + (w2 - 0.5) * 0.4)),
    )
    body = g.mix(base, lin(SEA.teal), g.sat(gl * (0.30 + 1.0 * thr)))
    hot = g.sat(gl * 1.30 - 0.50) * g.pow(thr, 1.8)
    body = g.mix(body, lin(SEA.bright), hot)
    lum = (0.62 + 0.55 * g.step(-0.3, 0.9, nb.z) + gl * 0.95 + hot * 1.5) * seen
    water = g.emission(body, lum)
    fs = g.node("ShaderNodeFresnel")
    put(fs.inputs[0], 1.333)
    _ = g.link(nb.s, fs.inputs["Normal"])
    gls = g.call("ShaderNodeBsdfGlossy", {"Color": (0.80, 0.88, 0.96, 1), "Roughness": rough, "Normal": nb})
    gx = gloss(g, x_) if gloss else 1.0
    water = g.mixsh(g.sat(X(g, fs.outputs[0]) * (0.85 if near else 0.62)) * gx, water, gls)
    # foam: a net of white threads, drawn out along the water, closing up towards the lip
    e1 = g.voronoi(
        p=r(1.35, 8.2, 5.0) + g.xyz((w2 - 0.5) * 1.6, (w2 - 0.5) * 1.2, 0),
        scale=1.0,
        feature="DISTANCE_TO_EDGE",
        dims="2D",
    )
    e2 = g.voronoi(
        p=r(0.50, 2.7, 6.0) + g.xyz((t1 - 0.5) * 0.9, (t1 - 0.5) * 0.9, 0),
        scale=1.0,
        feature="DISTANCE_TO_EDGE",
        dims="2D",
    )
    e3 = g.voronoi(r(0.20, 0.75, 7.0), 1.0, feature="DISTANCE_TO_EDGE", dims="2D")
    n0 = g.noise(r(7.0, 46.0, 8.0), 1.0, detail=5, rough=0.62)
    lace = g.min(e1 * 1.25 + 0.010, e2 * 1.35 + 0.030, e3 * 2.0 + 0.070)
    if near:
        am = g.sat(lip * 0.9 + (n0 - 0.45) * 1.6 * veins + (rd - 0.72) * 0.40)
    else:
        am = g.sat(
            lip * (1.35 - 0.95 * veil)
            + (n0 - 0.50) * 0.95 * veins * g.step(0.02, 0.30, up) * (0.55 + 0.45 * g.step(0.30, 0.70, wv))
            + g.step(0.80, 1.01, up) * (0.62 - 0.22 * veil) * g.step(10.5, 6.0, u)
            + (g.step(0.20, 0.0, up) * (n0 - 0.33) * 1.9 + g.step(0.45, 0.1, up) * (n0 - 0.45) * 0.8)
            * min(1.0, veins * veins * 1.15)
            * foot
        )
    th1 = 1.0 - g.abs(g.noise(r(0.95, 15.0, 12.0), 1.0, detail=3, rough=0.5) - 0.5) * 2.0
    th2 = 1.0 - g.abs(g.noise(r(0.38, 6.5, 14.0), 1.0, detail=3, rough=0.5) - 0.5) * 2.0
    pat = g.step(0.46, 0.66, g.noise(r(11.0, 34.0, 15.0), 1.0, detail=3))
    thread = (
        g.sat(g.step(0.945, 0.985, th1) * 0.75 + g.step(0.955, 0.99, th2) * 0.5)
        * pat
        * (0.0 if near else 1.0)
        * g.step(0.05, 0.30, up)
    )
    f = g.step(-0.020, 0.018, am * 0.30 * foam - lace) * g.step(0.05, 0.16, am)
    sol = g.step(0.60, 0.86, am + (t1 - 0.5) * 0.60 + (t2 - 0.5) * 0.25)
    if veil:
        por = g.noise(r(0.10, 0.34, 17.0), 1.0, detail=3, rough=0.65)
        strk = g.step(
            a=0.40,
            b=0.74,
            x=g.noise(r(0.27 * strand, 9.0, 18.0), 1.0, detail=4, rough=0.62) * 0.62 + por * 0.38 + (am - 0.5) * 0.5,
        )
        sol = sol * (1.0 - veil) + sol * strk * veil  # streaks that run with the water, porous like froth
    f = g.sat(g.max(f * (0.35 + 0.55 * g.step(0.34, 0.62, t2 + (t1 - 0.5) * 0.4)), sol) * foam)
    lit = g.step(0.25, 0.75, t2 * 0.55 + cross * 0.45)
    f = g.max(f, thread * (0.62 * threads))
    fcol = g.mix(lin(SEA.foam_s), lin(SEA.foam), 0.22 + 0.78 * lit)
    nf = g.node("ShaderNodeBump")
    put(nf.inputs["Strength"], 1.0)
    put(nf.inputs["Distance"], 1.9 * k)
    g.put(nf.inputs["Height"], h * 1.2 + f * 0.45)
    nfs = X(g, nf.outputs[0])
    fo = g.mixsh(
        f=0.46,
        a=g.call("ShaderNodeBsdfDiffuse", {"Color": fcol, "Normal": nfs}),
        b=g.call("ShaderNodeBsdfTranslucent", {"Color": g.mix(fcol, (1.0, 0.86, 0.66, 1), 0.35), "Normal": nfs}),
    )
    fo = g.addsh(fo, g.emission(g.mix(lin(SEA.foam_s), lin(SEA.foam), 0.5), (0.16 + 0.16 * gl) * seen))
    fo = g.addsh(fo, g.emission(g.mix(lin(SEA.foam), (1.0, 0.90, 0.72, 1), 0.5), g.pow(g.sat(gl), 1.5) * 0.15 * seen))
    if veil:
        # light that hangs in the thin water of the lip: bright towards the light, green where it is a little thicker
        lz = g.step(11.4, 8.8, u) * g.step(4.6, 6.4, u)
        k4 = g.noise(r(0.62 * strand, 14.0, 24.0), 1.0, detail=4, rough=0.6)
        clear = g.mix(lin(SEA.teal), lin(SEA.bright), g.step(0.30, 0.62, k4))
        wtr = g.mix(clear, lin(SEA.foam), g.step(0.60, 0.80, k4) * 0.55)
        water = g.mixsh(
            f=lz * veil * 0.72,
            a=water,
            b=g.emission(wtr, (0.42 + 0.95 * g.step(0.28, 0.72, k4) + 0.35 * (t2 - 0.5)) * (0.35 + 0.65 * glow) * seen),
        )
        water = g.mixsh(
            f=g.sat(
                X(g, fs.outputs[0]) * 0.9
                + g.step(0.66, 0.80, g.noise(r(0.16 * strand, 0.9, 25.0), 1.0, detail=3, rough=0.6)) * 0.35
            )
            * lz
            * veil
            * gx,
            a=water,
            b=gls,
        )
    sh = g.mixsh(f, water, fo)
    if veil:
        # towards the edge (u=9) the curtain opens: gaps between strands, the same on its upper and its lower side
        e = g.abs(u - 9.0)
        wob = (w2 - 0.5) * 0.9 * k
        n1 = g.noise(g.xyz((x_ + wob) / (0.62 * strand * k * fine), e * 0.55, 31.0), 1.0, detail=3, rough=0.62)
        n2 = g.noise(g.xyz((x_ + wob) / (0.17 * strand * k * fine), e * 0.9, 33.0), 1.0, detail=3, rough=0.6)
        st = n1 * 0.58 + n2 * 0.42
        cut = st - g.step(1.75, 0.25, e, (0.22, 0.605)) - g.step(0.34, 0.10, e) * 0.5
        keep = g.max(g.step(0.0, soft, cut), g.step(1.70, 1.85, e))
        keep = keep * veil + (1.0 - veil)
        rim = g.step(0.075, 0.015, cut) * g.step(1.7, 0.9, e) * veil
        sh = g.mixsh(rim * 0.55, sh, g.emission(g.mix(lin(SEA.bright), lin(SEA.foam), 0.6), (0.75 + 0.5 * glow) * seen))
        sh = g.mixsh(keep, g.transparent(), sh)
    if haze:
        a = (1.0 - g.exp(-((d / haze[0]) ** haze[1]))) * haze[2]
        sh = g.mixsh(a, sh, g.emission(lin(SEA.haze), 1.0))
    return done(sh)

def dawn(
    sun: Point = (0, 0.92, 0.40),
    glow: float = 1.0,
    top: str = "#101C30",
    mid: str = "#54677E",
    low: str = "#CFC3AE",
    hot: str = "#FFE9C4",
    clouds: float = 0.7,
    rim: float = 0.0,
) -> Vector:
    """sky of the wave scenes: light stands behind the water. rim: height (sine) below which the clouds dissolve; they
    lie on a flat ceiling, and right above the horizon that pattern is drawn out into upright bars"""
    nt = tree(world())
    nt.nodes.clear()
    g = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    d = g.norm(g.tc("Generated"))
    z = d.z
    s_ = Vector(sun).normalized()
    cs = g.sat(g.dot(d, xyz(s_)))
    q = g.xyz(d.x / (g.max(z, 0.02) + 0.12), d.y / (g.max(z, 0.02) + 0.12), 0.0)
    n = g.noise(q * (1.0, 0.55, 1.0), 1.35, detail=7, rough=0.56, dist=0.35)
    cl = g.step(0.47, 0.72, n) * clouds
    cl = cl * g.step(rim * 0.25, rim, z) if rim else cl
    el = g.asin(g.clamp(z, -1, 1)) * (180 / math.pi)
    col = g.ramp(g.line(-6, 75, el), [(0, lin(low)[:3]), (0.10, lin(low)[:3]), (0.34, lin(mid)[:3]), (1, lin(top)[:3])])
    halo = g.pow(cs, 10.0) * 0.30 + g.pow(cs, 90.0) * 0.75 + g.pow(cs, 700.0) * 2.2 + g.pow(cs, 4000.0) * 14.0
    col = g.mix(col, lin(hot), g.sat(g.pow(cs, 9.0) * 0.70))
    col = g.mix(col, g.mix(lin("#5B6B80"), lin(hot), g.sat(g.pow(cs, 5.0) * 1.1 + 0.10)), cl * 0.75)
    b = nt.nodes.new("ShaderNodeBackground")
    g.put(b.inputs[0], col)
    g.put(b.inputs[1], 0.72 + halo * glow)
    _ = g.link(b.outputs[0], o.inputs[0])
    return s_

@final
class Plate:
    """The painted wave of S25 and S26 (fx/crown.py): a picture with transparency for every frame, thrown from the
    place of the camera onto a wall of nothing that stands round the city, r metres from its centre. The world in
    front of it, lens blur and motion blur cut it out as if it were there.
    pattern: path of the plates with {f} ; at: (x,y) of the centre ; wide: how much wider than the picture the plates
    were painted (crown.WIDE)"""

    def __init__(
        self,
        pattern: str,
        at: tuple[float, float],
        r: float = 1356.0,
        z: tuple[float, float] = (-40.0, 2600.0),
        wide: float = 1.10,
        n: int = 360,
        name: str = "WAVE_PLATE",
    ) -> None:
        self.p: str = pattern
        self.wide: float = wide
        m, g, done = shader(name)
        im = bpy.data.images.new(name, 8, 8, alpha=True, float_buffer=True)
        im.source = "FILE"
        _ = setup(im.colorspace_settings, name="Linear Rec.709")
        im.alpha_mode = "CHANNEL_PACKED"
        self.im: bpy.types.Image = im
        c = g.attr("uvw", out="Vector")
        t = g.node("ShaderNodeTexImage", image=im, interpolation="Cubic", extension="CLIP")
        w = g.max(c.z, 1e-4)
        g.put(t.inputs[0], g.xyz(c.x / w + 0.5, c.y / w + 0.5, 0.0))
        on = c.z > 1e-3
        a = g.sat(X(g, t.outputs[1])) * on
        _ = done(g.addsh(g.emission(X(g, t.outputs[0]), on), g.mixsh(a, g.transparent(), g.transparent((0, 0, 0, 1)))))
        material_cycles(m).emission_sampling = "NONE"
        th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        q = np.stack([at[0] + r * np.cos(th), at[1] + r * np.sin(th)], 1)
        self.verts: F64 = np.concatenate([np.c_[q, np.full(n, z[0])], np.c_[q, np.full(n, z[1])]])
        i = np.arange(n)
        j = (i + 1) % n
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.verts.tolist(), [], np.stack([i, j, j + n, i + n], 1).tolist())
        me.materials.append(m)
        _ = layer(me, "uvw", "FLOAT_VECTOR", "POINT")
        self.o: bpy.types.Object = bpy.data.objects.new(name, me)
        scene().collection.objects.link(self.o)
        for k in (
            "visible_shadow",
            "visible_diffuse",
            "visible_glossy",
            "visible_transmission",
            "visible_volume_scatter",
        ):
            setattr(self.o, k, False)
        opus_lib.PRE.append(self.go)

    def go(self, f: int) -> None:
        """the plate of film frame f, seen from the camera of this moment"""
        sc = scene()
        p = self.p.format(f=f)
        on = os.path.exists(p) and "--nowave" not in sys.argv
        if self.o.hide_render == on:
            self.o.hide_render = not on
        if not on:
            say("PLATE none for", f)
            return
        c = eye()
        ms = np.array(c.matrix_world.inverted())
        q = np.c_[self.verts, np.ones(len(self.verts))] @ ms.T
        fs = lens(c).lens / lens(c).sensor_width / self.wide
        asp = sc.render.resolution_x / sc.render.resolution_y
        seen: F32 = np.stack([q[:, 0] * fs, q[:, 1] * fs * asp, -q[:, 2]], 1).astype("f4")
        fill(layer_of(mesh(self.o), "uvw").data, "vector", seen.ravel())
        mesh(self.o).update_tag()
        self.o.update_tag(refresh={"DATA"})
        if self.im.filepath != p:
            self.im.filepath = p
        refresh()

def proxies(path: str, spans: Mapping[str, tuple[int, int]]) -> list[bpy.types.Object]:
    """the same wave as a coarse shape for everything that is seen in glass, water and gold (never by the camera
    itself). path: npz of fx/crown.py proxy ; spans: name -> (first frame, last frame)"""
    ds = np.load(path)
    m, g, done = shader("WAVE_PROXY")
    _ = done(g.emission(g.attr("col", out="Color"), 1.0))
    material_cycles(m).emission_sampling = "NONE"
    out: list[bpy.types.Object] = []
    for n, (a, b) in spans.items():
        if n + "_P" not in ds:
            continue
        p: F64 = ds[n + "_P"]
        c: F64 = ds[n + "_C"]
        nx: int = p.shape[0]
        nu: int = p.shape[1]
        i = np.arange((nx - 1) * nu).reshape(nx - 1, nu)[:, :-1].ravel()
        me = bpy.data.meshes.new("proxy_" + n)
        me.from_pydata(p.reshape(-1, 3).tolist(), [], np.stack([i, i + nu, i + nu + 1, i + 1], 1).tolist())
        me.materials.append(m)
        tint: F32 = np.c_[c.reshape(-1, 3), np.ones(nx * nu)].astype("f4")
        fill(layer(me, "col", "FLOAT_COLOR", "POINT").data, "color", tint.ravel())
        fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
        o = bpy.data.objects.new("WAVE_PROXY_" + n, me)
        scene().collection.objects.link(o)
        out.append(o)
        for k in ("visible_camera", "visible_shadow", "visible_diffuse", "visible_volume_scatter"):
            setattr(o, k, False)
        for f in (2100, a, b + 1):
            o.hide_render = not a <= f <= b
            _ = o.keyframe_insert("hide_render", frame=f)
    return out
