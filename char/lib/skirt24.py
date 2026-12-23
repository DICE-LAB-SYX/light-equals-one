from __future__ import annotations

from typing import Final

from common.bl import fill, find, layer_of, mesh, read, uv_of
from common.kinds import F64, Ints
from common.say import say

import bpy
import numpy as np

N: Final[int] = 24
# how far the point of a petal runs out beyond its creases (metres)
SHEETS: Final[dict[str, float]] = {
    "sk_front": 0.060,
    "sk_blackL": 0.075,
    "sk_blackR": 0.075,
    "sk_orange": 0.075,
    "sk_overL": 0.105,
    "sk_overR": 0.105,
    "sk_overB": 0.085,
    "sk_flounce": 0.055,
    "sk_seamcord": 0.0,
    "sk_under": 0.0,
}

def ss(a: float, b: float, x: F64) -> F64:
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def place(ps: F64) -> tuple[F64, F64]:
    """points of the hanging skirt -> angle round the body (rad), distance from the base surface"""
    from char.modules import skirt

    a, f, b = skirt.prof(ps[:, 2])
    c = (f + b) / 2
    r = (b - f) / 2
    q = np.zeros(len(ps))
    n = np.zeros((len(ps), 2))
    ph = np.arctan2(ps[:, 0] / a, -(ps[:, 1] - c) / r)
    for _ in range(6):
        s, k = np.sin(ph), np.cos(ph)
        n = np.stack([r * s, -a * k], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        bs = np.stack([a * s, c - r * k], 1)
        q = ((ps[:, :2] - bs) * n).sum(1)
        x = ps[:, :2] - n * q[:, None]
        ph = np.arctan2(x[:, 0] / a, -(x[:, 1] - c) / r)
    return ph, q

def direction(ph: F64) -> F64:
    # where the hem at body angle ph points to when the skirt is open (0 = front)
    return np.arctan2(1.63 * np.sin(ph), np.cos(ph))

def petal(ph: F64) -> tuple[F64, F64]:
    """0 in a crease .. 1 on the ridge ; 0 .. 1 along the outline of the tip"""
    u = (direction(ph) / (2 * np.pi) * N) % 1.0
    h = np.sin(np.pi * u)
    return h**0.62, 1 - np.abs(2 * u - 1) ** 1.7

RIDE: Final[tuple[str, str]] = ("sk_bandL", "sk_bandR")  # what lies on the cloth goes up and down with it

def points(o: bpy.types.Object) -> F64:
    """the points of a mesh in the rest pose (n,3)"""
    ps = np.empty(len(mesh(o).vertices) * 3, np.float32)
    read(mesh(o).vertices, "co", ps)
    return ps.reshape(-1, 3).astype(float)

def shape(o: bpy.types.Object, arch: float, tip: float, frill: float) -> tuple[F64, tuple[F64, F64, Ints]]:
    """-> new points, and for the points that slid along the ribs (angle, height, index)"""
    from char.modules import skirt

    me = mesh(o)
    n = len(me.vertices)
    ps = points(o)
    ph, q = place(ps)
    h, p = petal(ph)
    z = ps[:, 2]
    e = np.zeros(n)
    if SHEETS.get(o.name, 0) > 0:  # distance from the own hem, read from the cloth coordinate
        w = np.empty(len(me.loops) * 2, np.float32)
        read(uv_of(me, "UV"), "uv", w)
        li = np.empty(len(me.loops), np.int32)
        read(me.loops, "vertex_index", li)
        v = np.ones(n)
        v[li] = w[1::2]
        if o.name == "sk_flounce":
            d = v * 0.10
        else:
            from char.tex.skirt import skirt_paint

            d = skirt_paint.gv_inv(np.clip(v, 0, 1))
        e = SHEETS[o.name] * tip * (p - 0.58) * ss(0.20, 0.0, d)
    z = z - e
    # a point slides down along the flare and takes the height that the petal has there: sheets keep their order, and
    # so do the folds of one sheet
    t = np.clip(skirt.rib_s(ph, z), 0, 1.1)
    dq = arch * ss(0.18, 1.0, t) ** 1.15 * (h - 0.42)
    if o.name in ("sk_flounce", "sk_seamcord"):
        dq = dq + (frill - 1) * (q - np.interp(t, [0.9, 1.0], [0.006, 0.014]))  # the gathers calm down
    qs, _ = skirt.body(ph, z, 0.0, q + dq)
    i = np.nonzero(np.abs(e) > 0.002)[0]
    return qs, (ph[i], z[i], i)

def reweigh(o: bpy.types.Object, ph: F64, z: F64, i: Ints) -> None:
    """points that slid along the ribs hang on the ribs where they are now"""
    from char.modules import skirt

    own = [g for g in o.vertex_groups if g.name.startswith("skirt#")]
    ix = [int(k) for k in i]
    for g in own:
        g.remove(ix)
    for name, k, w in skirt.rib_list(skirt.rib_weights(ph, z)):
        g = find(o.vertex_groups, name) or o.vertex_groups.new(name=name)
        for a, b in zip(k, w):
            g.add([ix[int(a)]], float(b), "REPLACE")

def crease(o: bpy.types.Object, k: float) -> None:
    """the shade between two petals, painted into the vertex attribute `dk`: thin at the waist, deepest two thirds
    down, gone at the very hem so that the gold line runs through"""
    from char.modules import skirt, top_geo

    me = mesh(o)
    ps = points(o)
    ph, _ = place(ps)
    t = np.clip(skirt.rib_s(ph, ps[:, 2]), 0, 1.1)
    u = (direction(ph) / (2 * np.pi) * N) % 1.0
    x = np.minimum(u, 1 - u)
    old = np.zeros(len(ps), np.float32)
    if "dk" in me.attributes:
        read(layer_of(me, "dk").data, "value", old)
    top_geo.dark(
        o=o,
        k=np.maximum(
            old,
            k
            * (0.72 * np.exp(-((x / 0.055) ** 2)) + 0.28 * np.exp(-((x / 0.17) ** 2)))
            * ss(0.10, 0.55, t)
            * (1 - 0.55 * ss(0.80, 1.0, t)),
        ),
    )

def bloom(
    arch: float = 0.050,
    tip: float = 1.0,
    frill: float = 0.40,
    keys: list[tuple[int, float]] | None = None,
    value: float = 1.0,
    shade: float = 0.0,
    weigh: bool = True,
) -> None:
    """arch: height of a petal at the hem (metres) ; tip: length of the points relative to SHEETS ; frill: what is
    left of the gathers of the petticoat ; keys: [(frame, 0..1)]
    shade: how dark the creases are painted (0..1.2). It does not follow the keys, so leave it low where she also
    stands ; weigh: hang the points of the petals on the ribs where they lie now (off where the skirt hangs for most
    of the shot)"""
    for nm in (*SHEETS, *RIDE):
        if (o := find(bpy.data.objects, nm)) is None:
            continue
        q, mv = shape(o, arch, tip, frill)
        k = _form(o, "PETALS", q)
        k.slider_max = 1.5
        k.value = value
        if weigh and len(mv[2]):
            reweigh(o, *mv)
        for f, v in keys or ():
            k.value = v
            _ = k.keyframe_insert("value", frame=f)
        if shade > 0 and nm in SHEETS:
            crease(o, shade)

def _form(o: bpy.types.Object, name: str, qs: F64) -> bpy.types.ShapeKey:
    """the points qs as a shape key of the sheet"""
    if not mesh(o).shape_keys:
        _ = o.shape_key_add(name="Basis", from_mix=False)
    keys = mesh(o).shape_keys
    k = (find(keys.key_blocks, name) if keys else None) or o.shape_key_add(name=name, from_mix=False)
    fill(k.data, "co", qs.astype(np.float32).ravel())
    return k

def pressed(o: bpy.types.Object, name: str, qs: F64, keys: list[tuple[int, float]]) -> None:
    """the points qs as a shape key with these keys"""
    k = _form(o, name, qs)
    k.value = keys[0][1]
    for f, v in keys:
        k.value = v
        _ = k.keyframe_insert("value", frame=f)

def rest(o: bpy.types.Object) -> tuple[F64, F64, F64]:
    """points of a sheet, their angle round the body and their distance from the base surface"""
    ps = points(o)
    return (ps, *place(ps))

def lie(press: list[tuple[int, float]], frill: float = 0.30) -> None:
    """for cloth that lies on the floor (kneeling, sitting): the gathers of the petticoat are pressed flat, its edge
    draws one soft line there and not a comb. press: [(frame, 0 hangs .. 1 lies)].
    The petals (bloom) stay off here: on the floor their points would stand up"""
    from char.modules import skirt

    for nm in ("sk_flounce", "sk_seamcord"):
        if o := find(bpy.data.objects, nm):
            p, ph, q = rest(o)
            t = np.clip(skirt.rib_s(ph, p[:, 2]), 0, 1.1)
            # and a little lower, under the hem that lies on it
            pressed(
                o=o,
                name="LIES",
                qs=skirt.body(
                    phi=ph,
                    z=p[:, 2],
                    d=0.0,
                    e=q + (frill - 1) * (q - np.interp(t, [0.9, 1.0], [0.006, 0.014])) - 0.0045,
                )[0],
                keys=press,
            )

def trim(overlap: float = 7.0) -> None:
    """call it right after Shot.cast(): cuts off what the front sheet hides under the orange and the black panels,
    except for `overlap` degrees. Nobody ever sees that margin, but where she kneels, the ribs it hangs on are folded
    sharply: it turns over and comes out on top as white splinters"""
    from char.modules import skirt

    import bmesh

    if (o := find(bpy.data.objects, "sk_front")) is None:
        return
    s = skirt.sheets()
    f = skirt.cover([s[k].cloth for k in ("orange", "blackL", "blackR") if k in s])
    p, ph, _q = rest(o)
    d = np.degrees(ph)
    zz = np.linspace(0.14, 0.46, 33)
    a = np.arange(0, 120, 0.5)
    far = np.zeros(len(p))
    for sg in (1, -1):  # angle at which the covering sheet begins, for every height
        a_all, z = np.meshgrid(np.radians(a * sg), zz, indexing="ij")
        c = f(a_all, z) < 0.5
        e = np.where(c.any(0), a[c.argmax(0)], 999.0)
        m = np.sign(d) == sg
        far[m] = np.abs(d[m]) - np.interp(p[m, 2], zz, e) - overlap
    bm = bmesh.new()
    bm.from_mesh(mesh(o))
    bm.verts.ensure_lookup_table()
    dead: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace]
    dead = [v for v in bm.verts if far[v.index] > 0]
    _ = bmesh.ops.delete(bm, geom=dead, context="VERTS")
    bm.to_mesh(mesh(o))
    bm.free()
    mesh(o).update()
    say("TRIM sk_front", len(dead), "of", len(p), "points")
