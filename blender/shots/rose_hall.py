from __future__ import annotations

from typing import NamedTuple

from blender.lib.shot import Shot
from blender.shots import window2d
from blender.shots.window import (
    HERO,
    NIGHT,
    SEAT,
    Gap,
    Projector,
    Window,
    hall,
    haze,
    light_her,
    moonlight,
    own_light,
    rose_light,
    rose_window,
    sanctuary,
    screen,
    sky,
)
from char.lib import toon

import bpy
from mathutils import Vector
import numpy as np


class RoseHall(NamedTuple):
    rig: bpy.types.Object
    window: Window
    beam: Projector

def rose_hall(shot: Shot) -> RoseHall:
    """Build the hall of S15 with her in it. S16 uses the same one, so the cut between the two stays invisible."""
    rig = shot.cast()
    _ = sky("#101114", "#8A8B8C", 0.20, 2.6)
    _ = hall(lances=False, banners=False)
    w = rose_window("flaw", gain=1.0, warmth=0.72)
    _ = sanctuary()
    _ = screen()
    own_light(w)  # the glass is alight, pale and quiet; only the upright pane in the middle is dead
    st = np.array([(1, 0, 1.0)] * 128)
    st[HERO] = (0, 1, 4.2)
    pic = window2d.slide(st, "s15", sat=0.85, warmth=0.72)
    st[HERO] = (0, 1, 1.9)
    pic2 = window2d.slide(st, "s15", sat=0.85, warmth=0.72)
    # the moon stands behind the window; the red pane of the heart falls on the place where she sits
    crown = w.at(HERO)
    d = (Vector(SEAT) + Vector((0, 0, 0.45)) - crown).normalized()
    p = Projector(w, w.loc - d * 400, pic, power=1.7, color=(1.0, 0.885, 0.72), on="her")
    _ = rose_light(w, p, (pic2, 3.8))
    _ = haze(
        size=(1600, 1500, 116),
        loc=(0, 740, 57),
        far=150,
        level=0.075,
        color="#B4B4B2",
        scatter=0.0022,
        aniso=0.30,
        fill=4.5,
    )
    # from high on her right: tall shafts, none of them in front of the glass; the widest stand in the mist behind it.
    # The last six are in the nave behind the camera: S16 looks at them
    _ = moonlight(
        d=NIGHT.d, key=13.0, air=200.0, leak=0.05, shafts=[*NIGHT.shafts, Gap(-12.3, 204.8, 6.5, 1.6, 3.4, 0.8)]
    )
    _ = toon.set_key(d, key="#FFF4E2", shade="#B5ABA0", rim=0.9, rim_col="#FFE2B0", level=1.0, line=0.7)
    light_her(p, amb=0.72, key=0.80, tint=(1.0, 0.97, 0.93))
    return RoseHall(rig, w, p)
