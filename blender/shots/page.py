from __future__ import annotations

from collections.abc import Sequence
import itertools
import math
import os
from pathlib import Path
import re
import time
from typing import Final, final

from blender.lib import opus_lib
from blender.lib.opus_lib import add_node, aim, connect, empty, new_mat, obj
from blender.lib.shot import Shot
from blender.shots import finale, page_draw, petal
from common import bl
from common.bl import driver, lens, put, scene, scene_cycles, setup
from common.kinds import F64, Point, xyz
from common.say import say

import bmesh
import bpy
from mathutils import Matrix, Vector
import numpy as np

MM: Final[float] = 0.01

type Tint = bpy.types.NodeSocket | tuple[float, float, float]

def from_mm(x: float, y: float, z: float = 0.0) -> Vector:
    return Vector((x * MM, y * MM, z * MM))

def _m(
    nt: bpy.types.ShaderNodeTree, op: str, *a: float | bpy.types.NodeSocket, clamp: bool = False
) -> bpy.types.NodeSocket:
    n = setup(nt.nodes.new("ShaderNodeMath"), operation=op, use_clamp=clamp)
    for i, x in enumerate(a):
        if isinstance(x, bpy.types.NodeSocket):
            _ = nt.links.new(x, n.inputs[i])
        else:
            put(n.inputs[i], x)
    return n.outputs[0]

def _mix(nt: bpy.types.ShaderNodeTree, f: bpy.types.NodeSocket, a: Tint, b: Tint) -> bpy.types.NodeSocket:
    n = setup(nt.nodes.new("ShaderNodeMix"), data_type="RGBA")
    _ = setup(n, blend_type="MIX")
    for i, x in ((0, f), (6, a), (7, b)):
        if isinstance(x, bpy.types.NodeSocket):
            _ = nt.links.new(x, n.inputs[i])
        else:
            put(n.inputs[i], (*x, 1))
    return n.outputs[2]

def _tex(
    nt: bpy.types.ShaderNodeTree,
    img: bpy.types.Image,
    vec: bpy.types.NodeSocket,
    interp: str = "Cubic",
    cs: str | None = None,
) -> bpy.types.Node:
    t = setup(nt.nodes.new("ShaderNodeTexImage"), image=img, interpolation=interp, extension="EXTEND")
    if cs:
        _ = setup(img.colorspace_settings, name=cs)
    _ = nt.links.new(vec, t.inputs[0])
    return t

def height(x: float | F64, y: float | F64) -> F64:
    """how the sheet lies: flat in the middle, corners and edges lift a little (mm)"""
    ex = np.maximum(np.abs(x) - 118, 0) / 30
    ey = np.maximum(np.abs(y) - 84, 0) / 21
    c = (
        ex**2 * 2.2
        + ey**2 * 1.6
        + 5.2 * (ex * ey) ** 1.4 * np.where((x > 0) & (y < 0), 1.9, np.where((x < 0) & (y > 0), 0.4, 0.9))
    )
    return c + 0.10

def sheet_mesh(nx: int = 198, ny: int = 140) -> bpy.types.Mesh:
    """197 x 139 quads with a deckle edge, uv = sheet"""
    g = np.random.default_rng(11)
    w, h = page_draw.SHEET
    u = np.linspace(-1, 1, nx)
    v = np.linspace(-1, 1, ny)

    def f(t: F64) -> F64:
        return np.sign(t) * (1 - (1 - np.abs(t)) ** 1.12)

    x, y = np.meshgrid(f(u) * w / 2, f(v) * h / 2)

    def rough(n: int, a: float) -> F64:
        q: F64 = np.convolve(g.normal(0, 1, n + 16), np.ones(3) / 3, "same")[8 : 8 + n]
        s: F64 = np.convolve(g.normal(0, 1, n + 64), np.hanning(21) / 10, "same")[32 : 32 + n]
        return a * (0.55 * q + 0.30 * s)

    x[:, 0] += rough(ny, 0.20)
    x[:, -1] += rough(ny, 0.20)
    y[0] += rough(nx, 0.20)
    y[-1] += rough(nx, 0.20)
    z = height(x, y) + 0.05 * np.sin(x / 37 + 1) * np.cos(y / 29)
    v_ = np.stack([x, y, z], -1).reshape(-1, 3) * MM
    me = bpy.data.meshes.new("sheet")
    fs = [
        (j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
        for j in range(ny - 1)
        for i in range(nx - 1)
    ]
    me.from_pydata(v_.tolist(), [], fs)
    ls = bl.uv(me, "UV")
    li = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "vertex_index", li)
    uv = np.stack([x.ravel() / w + 0.5, y.ravel() / h + 0.5], 1)
    bl.fill(ls, "uv", uv[li].astype("f4").ravel())
    bl.fill(me.polygons, "use_smooth", np.ones(len(me.polygons), bool))
    return me

@final
class Page:
    def __init__(self, res: tuple[int, int], k: float) -> None:
        self.mw: int = int(res[0] * k)
        self.mh: int = int(res[1] * k)
        self.root: bpy.types.Object = empty("PAGE")
        self.img: bpy.types.Image = bpy.data.images.new("INK", self.mw, self.mh, alpha=True, float_buffer=False)
        _ = setup(self.img.colorspace_settings, name="Non-Color")
        # the view the ink was drawn for
        self.last: tuple[float, ...] | None = None
        self.dial: bpy.types.Object = empty("PAGE_CTL")
        for n, v in (("star", 0.0), ("ink", 1.0), ("rel", 1.0)):
            self.dial[n] = v
        self.sheet: bpy.types.Object = obj("sheet", sheet_mesh(), self.paper_mat(), parent=self.root)
        _ = setup(bl.modifier(self.sheet, "t", "SOLIDIFY"), thickness=0.28 * MM, offset=-1)
        self.make_desk()
        self.lamp: bpy.types.Object = self.light(
            name="Lamp",
            loc=(-430, 335, 330),
            look=(-12, 14, 0),
            size=95,
            power=88,
            col=(1.0, 0.845, 0.655),
            spread=math.radians(74),
        )
        self.night: bpy.types.Object = self.light(
            name="Night", loc=(620, -260, 520), look=(60, -20, 0), size=520, power=6, col=(0.60, 0.70, 1.0)
        )
        self.make_pen()
        self.cur: bpy.types.Object = self.make_cursor()
        c = bpy.data.cameras.new("PageCam")
        self.cam: bpy.types.Object = bpy.data.objects.new("PageCam", c)
        scene().collection.objects.link(self.cam)
        scene().camera = self.cam
        c.lens = 50
        c.clip_start = 0.0004
        c.clip_end = 200
        self.cam.rotation_mode = "QUATERNION"

    # ------------------------------------------------------------ dials (keyframe Page.dial['star'] ...)
    def dv(self, sock: bpy.types.NodeSocket, prop: str, expr: str = "v") -> None:
        d = driver(sock, "default_value")
        v = d.variables.new()
        v.name = "v"
        v.type = "SINGLE_PROP"
        v.targets[0].id = self.dial
        v.targets[0].data_path = f'["{prop}"]'
        d.expression = expr

    def value(self, nt: bpy.types.ShaderNodeTree, prop: str, expr: str = "v") -> bpy.types.NodeSocket:
        n = nt.nodes.new("ShaderNodeValue")
        n.label = prop
        self.dv(n.outputs[0], prop, expr)
        return n.outputs[0]

    # ------------------------------------------------------------ materials
    def paper_mat(self) -> bpy.types.Material:
        m, nt, o = new_mat("laid_paper")
        pc, ph = page_draw.paper()
        uv = nt.nodes.new("ShaderNodeUVMap").outputs[0]
        win = nt.nodes.new("ShaderNodeTexCoord").outputs["Window"]
        col = _tex(nt, bpy.data.images.load(pc, check_existing=True), uv, "Linear").outputs[0]
        hi = bpy.data.images.load(ph, check_existing=True)
        h = _tex(nt, hi, uv, "Cubic", cs="Non-Color").outputs[0]
        i = _tex(nt, self.img, win, "Linear", cs="Non-Color")
        sp = nt.nodes.new("ShaderNodeSeparateColor")
        connect(nt, i.outputs[0], sp.inputs[0])
        ink, gold = sp.outputs[0], sp.outputs[1]
        geo = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        n = nt.nodes.new("ShaderNodeTexNoise")
        put(n.inputs["Scale"], 260)
        put(n.inputs["Detail"], 5)
        put(n.inputs["Roughness"], 0.62)
        connect(nt, geo, n.inputs["Vector"])
        fine = n.outputs[0]  # fibres at reading distance
        soak = _m(
            nt,
            "MULTIPLY",
            ink,
            _m(nt, "ADD", 0.985, _m(nt, "MULTIPLY", 0.04, _m(nt, "SUBTRACT", fine, 0.5))),
            clamp=True,
        )
        inkc = _mix(nt, fine, (0.0072, 0.0048, 0.0042), (0.0150, 0.0104, 0.0088))
        c = _mix(nt, soak, col, inkc)
        c = _mix(nt, gold, c, (1.0, 0.60, 0.20))
        b = add_node(nt, "ShaderNodeBsdfPrincipled")
        connect(nt, c, b.inputs["Base Color"])
        connect(nt, _m(nt, "SUBTRACT", 0.32, _m(nt, "MULTIPLY", ink, 0.25)), b.inputs["Specular IOR Level"])
        ro = _m(nt, "SUBTRACT", 0.88, _m(nt, "MULTIPLY", ink, 0.36))
        connect(nt, _m(nt, "SUBTRACT", ro, _m(nt, "MULTIPLY", gold, 0.22)), b.inputs["Roughness"])
        connect(nt, _m(nt, "MULTIPLY", gold, 0.75), b.inputs["Metallic"])
        rel = self.value(nt, "rel")
        bu = nt.nodes.new("ShaderNodeBump")
        put(bu.inputs["Distance"], 0.115 * MM)
        connect(nt, _m(nt, "MULTIPLY", rel, 0.62), bu.inputs["Strength"])
        connect(nt, _m(nt, "ADD", h, _m(nt, "MULTIPLY", fine, 0.05)), bu.inputs["Height"])
        b2 = nt.nodes.new("ShaderNodeBump")
        put(b2.inputs["Distance"], 0.05 * MM)
        connect(nt, _m(nt, "MULTIPLY", rel, 0.45), b2.inputs["Strength"])
        connect(nt, ink, b2.inputs["Height"])
        connect(nt, bu.outputs[0], b2.inputs["Normal"])
        connect(nt, b2.outputs[0], b.inputs["Normal"])
        # while we are still inside the ink the blank dots shine: they are stars. Farther out, where the ink opens
        # into strokes, blank paper is only paper
        dv = nt.nodes.new("ShaderNodeVectorMath")
        _ = setup(dv, operation="DISTANCE")
        connect(nt, geo, dv.inputs[0])
        put(dv.inputs[1], xyz(from_mm(*page_draw.EMB[:2])))
        nr = nt.nodes.new("ShaderNodeMapRange")
        _ = setup(nr, interpolation_type="SMOOTHSTEP")
        connect(nt, dv.outputs["Value"], nr.inputs["Value"])
        for k, v in (
            ("From Min", (page_draw.NIGHT + 0.042) * page_draw.EMB[2] * MM),
            ("From Max", (page_draw.NIGHT - 0.016) * page_draw.EMB[2] * MM),
            ("To Min", 0.0),
            ("To Max", 1.0),
        ):
            put(nr.inputs[k], v)
        st = _m(nt, "MULTIPLY", self.value(nt, "star"), nr.outputs[0])
        em = add_node(nt, "ShaderNodeEmission")
        lp = nt.nodes.new("ShaderNodeLightPath").outputs[0]
        connect(nt, _mix(nt, gold, (1.0, 0.93, 0.82), (1.0, 0.66, 0.26)), em.inputs[0])
        connect(
            nt=nt,
            a=_m(
                nt,
                "MULTIPLY",
                lp,
                _m(nt, "MULTIPLY", st, _m(nt, "MAXIMUM", _m(nt, "SUBTRACT", 1.0, ink), _m(nt, "MULTIPLY", gold, 1.6))),
            ),
            b=em.inputs[1],
        )
        ad = nt.nodes.new("ShaderNodeAddShader")
        connect(nt, b.outputs[0], ad.inputs[0])
        connect(nt, em.outputs[0], ad.inputs[1])
        connect(nt, ad.outputs[0], o.inputs["Surface"])
        return m

    def make_desk(self) -> None:
        """walnut, almost black, oiled: long grain, pores, a hint of the lamp in it"""
        m, nt, o = new_mat("desk")
        g = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        mp = nt.nodes.new("ShaderNodeMapping")
        put(mp.inputs["Scale"], (0.16, 1.0, 1.0))
        put(mp.inputs["Rotation"], (0, 0, 0.035))
        connect(nt, g, mp.inputs[0])
        p = mp.outputs[0]

        def ns(scale: float, det: int, ro: float, vec: bpy.types.NodeSocket, dist: float = 0.0) -> bpy.types.NodeSocket:
            n = nt.nodes.new("ShaderNodeTexNoise")
            put(n.inputs["Scale"], scale)
            put(n.inputs["Detail"], det)
            put(n.inputs["Roughness"], ro)
            put(n.inputs["Distortion"], dist)
            connect(nt, vec, n.inputs["Vector"])
            return n.outputs[0]

        a = ns(1.1, 4, 0.5, p, 0.8)
        w = nt.nodes.new("ShaderNodeTexWave")
        _ = setup(w, bands_direction="Y")
        put(w.inputs["Scale"], 0.95)
        put(w.inputs["Distortion"], 7.5)
        put(w.inputs["Detail"], 3)
        put(w.inputs["Detail Scale"], 0.8)
        connect(nt, p, w.inputs["Vector"])
        f = ns(14, 6, 0.68, p)
        mp2 = nt.nodes.new("ShaderNodeMapping")
        put(mp2.inputs["Scale"], (0.035, 1, 1))
        connect(nt, g, mp2.inputs[0])
        po = ns(46, 3, 0.6, mp2.outputs[0])
        po = _m(nt, "MULTIPLY", _m(nt, "GREATER_THAN", po, 0.60), 0.8)
        c = _mix(nt, _m(nt, "MULTIPLY", w.outputs[1], 0.75), (0.0230, 0.0115, 0.0070), (0.0560, 0.0285, 0.0165))
        c = _mix(nt, _m(nt, "MULTIPLY", a, 0.8), c, (0.0310, 0.0150, 0.0090))
        c = _mix(nt, _m(nt, "MULTIPLY", f, 0.55), c, (0.0120, 0.0062, 0.0042))
        c = _mix(nt, po, c, (0.0050, 0.0028, 0.0020))
        b = add_node(nt, "ShaderNodeBsdfPrincipled")
        connect(nt, c, b.inputs["Base Color"])
        connect(nt, _m(nt, "ADD", 0.36, _m(nt, "MULTIPLY", f, 0.22)), b.inputs["Roughness"])
        put(b.inputs["Specular IOR Level"], 0.42)
        put(b.inputs["Coat Weight"], 0.22)
        put(b.inputs["Coat Roughness"], 0.24)
        bu = nt.nodes.new("ShaderNodeBump")
        put(bu.inputs["Strength"], 0.30)
        put(bu.inputs["Distance"], 0.10 * MM)
        connect(nt, _m(nt, "SUBTRACT", f, po), bu.inputs["Height"])
        connect(nt, bu.outputs[0], b.inputs["Normal"])
        connect(nt, b.outputs[0], o.inputs["Surface"])
        me = bpy.data.meshes.new("desk")
        q = 2600 * MM
        me.from_pydata([(-q, -q, 0), (q, -q, 0), (q, q, 0), (-q, q, 0)], [], [(0, 1, 2, 3)])
        _ = obj("desk", me, m, loc=(0, 0, -0.32 * MM), parent=self.root)

    def light(
        self, name: str, loc: Point, look: Point, size: float, power: float, col: Point, spread: float | None = None
    ) -> bpy.types.Object:
        """one warm lamp from the upper left, low enough to rake over the laid lines; a breath of night from the
        right. `e` keeps the full power, the shots dim them"""
        o = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        ls = bl.area_lamp(o)
        ls.shape = "DISK"
        ls.size = size * MM
        ls.energy = power
        ls.color = col
        if spread:
            ls.spread = spread
        scene().collection.objects.link(o)
        o.location = from_mm(*loc)
        _ = aim(o, from_mm(*look))
        o.parent = self.root
        o["e"] = ls.energy
        return o

    def make_pen(self) -> None:
        """the baton / pen of light, resting beside the sheet"""
        length, r, turn = 118, 1.75, -4.2
        bm = bmesh.new()
        n = 40
        rows: list[tuple[float, float]] = [
            (0, 0.16),
            (0.004, 0.55),
            (0.012, 0.86),
            (0.026, 1.0),
            (0.60, 0.98),
            (0.90, 0.80),
            (0.955, 0.60),
            (0.985, 0.30),
            (1.0, 0.10),
        ]
        ring = [
            [
                bm.verts.new(
                    (
                        r * q * math.cos(2 * math.pi * i / n) * MM,
                        (u - 0.5) * length * MM,
                        r * q * math.sin(2 * math.pi * i / n) * MM,
                    )
                )
                for i in range(n)
            ]
            for u, q in rows
        ]
        for a, b in itertools.pairwise(ring):
            for i in range(n):
                _ = bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        _ = bm.faces.new(ring[0][::-1])
        _ = bm.faces.new(ring[-1])
        me = bpy.data.meshes.new("pen")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        m, nt, o = new_mat("pen_light")
        e = add_node(nt, "ShaderNodeEmission")
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        put(lw.inputs[0], 0.35)
        connect(nt, _mix(nt, lw.outputs[1], (1.0, 0.93, 0.82), (1.0, 0.70, 0.38)), e.inputs[0])
        self.dial["pen"] = 1.0
        lp = nt.nodes.new("ShaderNodeLightPath").outputs[0]
        connect(
            nt=nt,
            a=_m(nt, "MULTIPLY", self.value(nt, "pen"), _m(nt, "ADD", 15.0, _m(nt, "MULTIPLY", lp, -12.6))),
            b=e.inputs[1],
        )
        connect(nt, e.outputs[0], o.inputs["Surface"])
        _ = obj("pen", me, m, loc=from_mm(171, 2, r), rot=(0, 0, math.radians(turn)), parent=self.root)

    def make_cursor(self) -> bpy.types.Object:
        """the upright cursor, lying in the plane of the sheet: a thin bar of light. Pose with cursor(x,y,on)"""
        h, w, power = 36.0, 1.05, 4.2
        me = bpy.data.meshes.new("cursor")
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1)
        bmesh.ops.scale(bm, vec=(w * MM, h * MM, 0.7 * MM), verts=list(bm.verts))
        bmesh.ops.translate(bm, vec=(0, 0, 0.75 * MM), verts=list(bm.verts))
        bm.to_mesh(me)
        bm.free()
        m, nt, o = new_mat("cursor_light")
        e = add_node(nt, "ShaderNodeEmission")
        put(e.inputs[0], (1.0, 0.90, 0.76, 1))
        self.dial["cur"] = 1.0
        self.dial["spill"] = 1.0
        lp = nt.nodes.new("ShaderNodeLightPath").outputs[0]
        connect(
            nt=nt,
            a=_m(
                nt,
                "MULTIPLY",
                self.value(nt, "cur"),
                _m(
                    nt,
                    "ADD",
                    _m(nt, "MULTIPLY", lp, power),
                    _m(nt, "MULTIPLY", _m(nt, "SUBTRACT", 1.0, lp), self.value(nt, "spill", "v*40")),
                ),
            ),
            b=e.inputs[1],
        )
        connect(nt, e.outputs[0], o.inputs["Surface"])
        return obj("cursor", me, m, parent=self.root)

    # ------------------------------------------------------------ camera
    def look(self, cx: float, cy: float, width: float, tilt: float = 0.0, roll: float = 0.0) -> None:
        """frame `width` mm across the picture at the point (cx,cy) of the sheet. tilt: degrees off the vertical, seen
        from the lower edge. roll: turns the camera (radians, sheet appears turned the other way)"""
        c = self.cam
        d = width / (2 * math.tan(lens(c).angle_x / 2))
        q = Matrix.Rotation(math.radians(tilt), 3, "X")
        up = q @ Vector((0, 1, 0))
        n = q @ Vector((0, 0, 1))
        r = bl.cross(up, n)
        m = Matrix((xyz(r), xyz(up), xyz(n))).transposed() @ Matrix.Rotation(roll, 3, "Z")
        c.location = from_mm(cx, cy) + n * d * MM
        c.rotation_quaternion = m.to_quaternion()

    def homography(self, w: int, h: int) -> F64:
        """3x3: sheet mm -> pixels of a w x h picture with this camera (full 16:9 or 2.39, same width)"""
        c = self.cam
        bl.refresh()
        x = c.matrix_world.inverted()
        t = math.tan(lens(c).angle_x / 2)
        f = (w / 2) / t
        ks = np.array([[f, 0, -w / 2], [0, -f, -h / 2], [0, 0, -1.0]])
        a = np.array(x)
        es = np.stack([a[:3, 0] * MM, a[:3, 1] * MM, a[:3, 3]], 1)
        hs: F64 = ks @ es
        return hs / hs[2, 2]

    # ------------------------------------------------------------ ink
    def ink(self) -> None:
        """draw everything that is printed, for the present camera"""
        m = self.homography(self.mw, self.mh)
        k = tuple(map(float, np.round(m.ravel(), 7)))
        if k == self.last:
            return
        self.last = k
        d = page_draw.Draw(self.mw, self.mh, m)
        wd = self.mw / max(d.scale, 1e-9)
        if wd > 40:
            d.staves()
            d.riff()
            d.heading()
            d.scale_bar()
        d.emblem()
        a = d.arr()[..., 3]
        g = page_draw.Draw(self.mw, self.mh, m)
        g.gold()
        b = g.arr()[..., 3]
        px = np.empty((self.mh, self.mw, 4), "f4")
        px[..., 0] = a[::-1] / 255.0
        px[..., 1] = b[::-1] / 255.0
        px[..., 2] = 0
        px[..., 3] = 1
        bl.paint(self.img, px.ravel())
        self.img.update()
        self.img.update_tag()

    def resize(self, w: int, h: int) -> None:
        if (w, h) != (self.mw, self.mh):
            self.mw, self.mh = w, h
            self.img.scale(w, h)
            self.last = None

    def cursor(self, x: float, y: float, on: float = 1.0, frame: int | None = None, h: float = 1.0) -> None:
        hs = self.homography(1920, 804)
        u = (hs[0, 0] * x + hs[0, 1] * y + hs[0, 2]) / (hs[2, 0] * x + hs[2, 1] * y + hs[2, 2])
        # upright in the picture: seen at a slant from the lower edge, a bar beside the middle would lean
        self.cur.rotation_euler = (0, 0, math.atan((hs[0, 1] - u * hs[2, 1]) / (hs[0, 0] - u * hs[2, 0])))
        self.cur.location = from_mm(x, y)
        # the last one has the proportions of the very first light (S01: 26 to 300)
        self.cur.scale = (1 + 0.9 * max(0.0, min(1.0, (1 - h) / 0.36)), h, 1)
        self.dial["cur"] = float(on)
        self.cur.hide_render = on <= 0
        if frame is not None:
            _ = self.cur.keyframe_insert("location", frame=frame)
            _ = self.cur.keyframe_insert("rotation_euler", frame=frame)
            _ = self.cur.keyframe_insert("scale", frame=frame)
            _ = self.dial.keyframe_insert('["cur"]', frame=frame)
            _ = self.cur.keyframe_insert("hide_render", frame=frame)

    # ------------------------------------------------------------ the petal that fell in S29 lies on the sheet as well
    def petal(self, x: float, y: float, turn: float, tilt: tuple[float, float] = (5.0, -6.0)) -> bpy.types.Object:
        """it lies on its belly and touches the paper: the lowest point of the tilted mesh stands on the sheet, root
        nearly down, tip and flanks up"""
        u = 1000 * MM
        me = petal.mesh(unit=u)
        me.materials.append(petal.pbr_mat(unit=u, glow=0.92))
        q = Matrix.Rotation(math.radians(tilt[1]), 3, "Y") @ Matrix.Rotation(math.radians(tilt[0]), 3, "X")
        co = np.empty(len(me.vertices) * 3, "f4")
        bl.read(me.vertices, "co", co)
        low = float((co.reshape(-1, 3) @ np.array(q)[2]).min()) / MM
        return obj(
            name="petal",
            me=me,
            mat=None,
            loc=from_mm(x, y, float(height(x, y)) + 0.04 - low),
            rot=(math.radians(tilt[0]), math.radians(tilt[1]), math.radians(turn)),
            parent=self.root,
        )

PETAL: Final[tuple[float, float, float]] = (-118.0, 57.0, -38.0)

def still(shot: Shot) -> Page:
    """the resting picture of S31/S32 with cursor, lamp and pen on the film clock"""
    opus_lib.render_frames = render_unique
    sc = scene()
    # a still life: rendered at master size, equal frames are copied
    sc.render.resolution_x, sc.render.resolution_y = 3840, 2160 if shot.full else 1608
    res = (sc.render.resolution_x, sc.render.resolution_y)
    p = Page(res=res, k=1.5)
    e = finale.END
    lens(p.cam).lens = e.lens
    p.look(e.cx, e.cy, e.width, e.tilt)
    _ = p.petal(*PETAL)
    scene_cycles(sc).use_animated_seed = False
    p.ink()
    for f in shot.frames:
        x, y, on, h = finale.cursor(f)
        p.cursor(x, y, on, frame=f, h=h)
        k = finale.lamp(f)
        bl.lamp(p.lamp).energy = bl.noted(p.lamp, "e") * k
        _ = bl.lamp(p.lamp).keyframe_insert("energy", frame=f)
        bl.lamp(p.night).energy = bl.noted(p.night, "e") * finale.night(f)
        _ = bl.lamp(p.night).keyframe_insert("energy", frame=f)
        for dial, v in (("pen", finale.pen(f)), ("spill", finale.spill(f))):
            p.dial[dial] = float(v)
            _ = p.dial.keyframe_insert(f'["{dial}"]', frame=f)
    hold(p.cur, p.dial)
    return p

def hold(*ob: bpy.types.Object) -> None:
    """no interpolation between frames: every frame has its own key"""
    for o in ob:
        for fc in bl.fcurves(o):
            for k in fc.keyframe_points:
                k.interpolation = "CONSTANT"

def state(f: int) -> tuple[float, ...]:
    """all that can change in the resting picture: frames with the same numbers are the same picture"""
    x, y, on, h = finale.cursor(f)
    return tuple(
        round(float(v), 4)
        for v in (
            *((x, y, h) if on > 0 else (0, 0, 0)),
            on,
            finale.lamp(f),
            finale.night(f),
            finale.pen(f),
            finale.spill(f) if on > 0 else 0,
        )
    )

def relabel(src: str, dst: str, f: int) -> None:
    """copy of a finished picture under its own number: frame number and time code in the header are those of the
    copy"""
    b = bytearray(Path(src).read_bytes())
    new = {b"Frame": f"{f:04d}".encode(), b"Time": f"00:{f // 1440:02d}:{f // 24 % 60:02d}:{f % 24:02d}".encode()}
    for m in re.finditer(rb"(?<!Render)(Frame|Time)\0string\0(....)", bytes(b[:400000]), re.S):
        n = int.from_bytes(m[2], "little")
        if n == len(new[m[1]]):
            b[m.end() : m.end() + n] = new[m[1]]
    t = f"{dst}.{os.getpid()}.tmp"
    _ = Path(t).write_bytes(b)
    os.replace(t, dst)

def render_unique(outdir: str, frames: Sequence[int], exr: bool = True, skip: bool = True) -> None:
    """like opus_lib.render_frames, but a frame whose cursor, lamp and pen are the same as in a finished one is
    copied"""
    s = scene()
    os.makedirs(outdir, exist_ok=True)
    done: dict[tuple[float, ...], str] = {}
    for f in frames:
        p = os.path.join(outdir, f"{f:04d}.exr")
        k = state(f)
        if skip and os.path.exists(p) and os.path.getsize(p) > 1000:
            _ = done.setdefault(k, p)
            continue
        if k in done:
            relabel(done[k], p, f)
            say(f"FRAME {f} copy")
            continue
        s.frame_set(f)
        opus_lib.output(p, exr)
        t = time.time()
        _ = bpy.ops.render.render(write_still=True)
        done[k] = p
        say(f"FRAME {f} {time.time() - t:.2f}s")
