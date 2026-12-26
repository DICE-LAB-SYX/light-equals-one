# What every file does

One entry per script. Commands in the text are run from the root of the project; `python` means `.venv\Scripts\python.exe` (or `uv run python`).

## Shared by everybody · `common/`

### paths.py

```text
Where the project lies (ROOT) and its own Python (PYTHON). Nobody else works out a path of the machine.
```

### programs.py

```text
The programs and files outside this folder: Blender, ffmpeg, the music. Each can be set by an environment variable (BLENDER, FFMPEG, BGM).
make_folders() creates the work folders under cache/, out/ and shots/, which a fresh copy does not have.
```

### say.py

```text
say(): one line on the standard output, at once.
```

### kinds.py

```text
Names for the types that come up everywhere: arrays (F64, F32, U8 ...), points and directions as Blender and numpy both take them.
f32(), like(): what cv2 hands back, with the kind of number that it really has.
```

### exr.py

```text
Reading and writing EXR files: every channel by itself, or RGB and RGBA in one array.
```

### gpu.py, warp_types.py

```text
gpu.py hands out NVIDIA Warp. warp_types.py says what the kernels use of it, for the type checker only: Warp's own types do not know v[0], a[i, j] or i, j = tid().
```

### drawing.py, skia_types.py

```text
drawing.py hands out skia-python. skia_types.py says what the film uses of it, for the type checker only: skia-python has no types.
```

### gl.py

```text
The few calls of moderngl whose types are left open.
```

### untyped.py

```text
module(): loads a library without types; the caller names what it uses of it with a Protocol.
```

### bl.py

```text
Typed access to Blender. The Python interface of Blender leaves open what an object is made of or what a socket holds; these small functions look once, complain
clearly if it is something else, and return the exact type. Loads outside Blender too.
```

### opts.py

```text
opt(): one option of a command line, in the type of its default.
```

### npz.py

```text
save(): a table of arrays into one .npz file.
```

## Shot framework · `blender/lib/`

### backdrop.py

```text
backdrop.py: the flat colours of the poster shots (S27) become a wall of silk damask. Only the brightness of the world is modulated, so every shot keeps the colour it keys on the Background node.
silk_wall(): a pool of light behind her, woven suns of 24 petals that shine a little brighter or darker than the ground (as in damask, where only the direction of the thread changes), raw silk slubs, soft long folds.
```

### baton.py

```text
baton.py - the baton she conducts with, one and the same thing in every shot. A slender golden handle lies hidden in her hand: a little ball in the heel of the hand, a belly under the three
fingers, a waist where thumb and forefinger pinch it; in front of the fingers a calyx of twenty-four tiny petals, and out of it grows the light: white heart, golden rim, thinner towards the tip.
    b,tip,butt=baton.hold(rig,'R')                 in her hand (fingers: actor.hand('R','baton')); tip and butt are rest-space points for anim.Actor.point(f,'hand.R',p)
    b=baton.make(length=.43)                       the thing alone: origin = where it is pinched, +Z = towards the tip
    baton.ink(b,[(2656,0),(2668,1)])               1 = drawn as one dark line, for her silhouette on white
    baton.keys(b,'PAPER',[(2364,.3),(2499,1)])     any of its values held from frame to frame: PAPER 0 on black .. 1 on ivory and bright sky (the golden rim grows firm), POWER, INK
length counts from ball to tip. power: how much brighter than paper white the heart is. min_px: the light never gets thinner on the picture than this many pixels at its root (half of it at the tip).
```

### camtab.py

```text
camtab.py: writes the camera of a shot, frame by frame, for the particle engine (fx/core.py Cam), for comp/steady.py and the finish.
Every process that renders a shot writes the rows of its own frames before the first picture (shot.py), so the table is never older than the frames. table() works out nothing but the camera and what it hangs on (a scene of its own, .1 ms a frame);
to evaluate the whole shot takes .3 s for every row. check() compares a row with the camera the picture is really taken with.
```

### cast.py

```text
Bring the heroine into a shot.  rig = cast.load()   -> armature object (final model if char/claude.blend exists, else the stand-in).
```

### gpuslot.py

```text
gpuslot.py: several processes share one graphics card. The card must never be filled up: when its memory runs out, Cycles moves the scene to the main memory and everything gets many times slower.
take() waits for one of GPU_SLOTS places (default 2: three jobs can fill 29 of 32 GB) and for enough free memory, and keeps the place until the process ends. The process also steps back behind the programs of the person at the desk.
hook() takes the place right before the first picture of a Blender process (opus_lib.py and toon.py call it on import), so building a scene does not block anybody; fx/core.py calls take() itself.
```

### kit.py

```text
Architecture kit for the Empire: fluted columns, pointed arches, ribs, banners, the cursor that opens into the sun.
```

### layers.py

```text
layers.py: the particle layer of a shot is made inside the Blender that renders the shot, frame by frame behind it, on the place on the card that this Blender holds anyway.
A program of its own that starts when the last picture of its shot is there costs 19 minutes at the end of a full render, and a layer can be older than its frame without anybody noticing.
How: fx/*.py also run alone (python -m fx.s07 ... makes the same files). Here the same main() runs in a second thread; fx/gate.py holds it until the frame it wants is written, the pictures of the next frame
go on meanwhile (Blender lets go of Python while it renders). What a layer needs of the camera is written by this process too, before it starts. If a run is broken off, the next one makes only what is missing or older than its frame.
Warp and OpenCV come out of the project's own .venv (both carry one file for all versions of Python), moderngl for Blender's Python lies in tools/bpylibs.
LAYERS=0 switches it off (then: the scripts in fx/ by hand).
```

### lean.py

```text
lean.py: the same picture with less work. opus_lib.render_frames calls prepare(scene) once, before the first picture of a process; no shot script has to know about it.
Everything in here must leave the picture as it is. LEAN=0 switches it all off, LEAN=-lights,-clock single steps (to compare); a step in ASK is only taken with LEAN=+name.

lights()   Her drawn surfaces give off their colour as light, so Cycles would take every one of her 6.7 million triangles (and every triangle of the great waves) for a lamp: it would build a list of up to 11 million lamps
           for every picture (1.3 to 5 s, 1.3 to 2.1 GB on the card) and then ask these lamps, one by one, for light that is not worth asking for, instead of the sun and the real lamps.
           They stay as bright as they are, in the picture, in mirrors and on the floor beside her; only the list is gone. Small things that glow (letters, lamps, halos, the slit of light) stay on it.
clock()    "frame" as a driver marks the material as changed on every picture, with it every mesh that wears it (all 280 stones of the cathedral), and Cycles translates them all again. The node Scene Time
           gives the same number without a driver.
still()    A driver that reads a number which nobody moves does the same harm: its value is written down instead.
Light      Numbers that do move (her key light, the size of a pixel while the lens zooms, the axes of her head) reach her drawing as numbers of the object, not as drivers inside 80 materials.
Films      One image sequence anywhere (her drawn face, the slides of the window) makes Cycles build all materials, lamps and the map of the sky anew for every picture. We exchange a still image instead.
batches()  A picture with haze is rendered in two portions of samples instead of seven.
world()    The map that says where the sky is bright is made anew for every picture, by default at 4096 x 2048 places; for a plain gradient 1024 x 512 do.
rays()     Follow-up rays inside her drawing are only sent when their answer can count.
Shadows    Materials that are transparent in places give shadow rays a short answer (how much light passes) instead of their whole picture.
Parts      Her biggest meshes fall into loose locks: dealt out over several objects they are bent, smoothed and inked side by side instead of one after the other.
Blur       The way back to the middle of a blurred picture, on which nothing is read any more, costs next to nothing.
twice()    Her meshes stay where her bones put them and the card moves them into the world, not one thread of the processor.
window()   Blender keeps a second copy of the scene for the window on the screen. There is no window here, so that copy leaves out everything that has a surface; the render has its own.
```

### opus_lib.py

```text
OPUS 5.6 film - shared Blender 5.3 library (Cycles/OptiX).
Film clock: 24 fps, 128 BPM. Bar n starts at film frame 24+45*(n-1); one beat = 11.25 frames.
Every shot renders with GLOBAL film frame numbers, linear EXR, no view transform baked in.
```

### shot.py

```text
Shot runner. In a shot script:
    from blender.lib.shot import Shot
    S = Shot("S07", 474, 743)          # full=True for 16:9 shots (from f2004)
    def build(shot): ...               # build the scene in film frame numbers
    S.run(build)
Command line after the name of the script (uv run film shot S07 ...):  --still 480,520 [--pct 50] | --strip 12 [--pct 25] | --render [--frames a-b] [--shard i/n] [--step k] | --save x.blend ; --spp N ; --border x0,y0,x1,y1 (fractions from the upper left: render only this part) ; --proxy ; --raw (skip comp look in previews)
Previews go through the real comp look (comp/engine.py) and land in shots/_prev/<id>/ ; --strip also writes a contact sheet.
```

### sources.py

```text
sources.py: what the pictures of a shot are made of, as one short signature. tools/render_film.py writes it down for every frame it has rendered (shots/<ID>/made.txt) and compares it with the files as they are now: so "out of date" means that something the
picture comes from says something else than then, not that a file was touched. Counted are the shot script, every module of the project it imports (and what those import), scripts it names and starts as a process of its own (S02_face), data files that lie beside a module and are
named in it, and the heroine (char/claude.blend). Line ends do not count. FAST: modules that only say how quickly a picture is made, hold types or write lines.
```

### stream.py

```text
stream.py: grid meshes whose points come from files, one per film frame (written by fx/*.py). The mesh is changed in place whenever the film frame changes.
```

### run.py

```text
blender/run.py: the only file that Blender is started with. It puts the project on the path and runs one module: blender -b --factory-startup --python-exit-code 1 --python blender/run.py -- blender.shots.S07 --still 520
```

## Shots and their scenes · `blender/shots/`

### S01.py

```text
S01 光标 - f0-113. A line of light blinks in the black; every blink shows a little more of what it is.
```

### S02.py

```text
S02 睁眼 114-158. One eye, closed, in the dark. It opens on frame 134 (00:05.60). In the iris stands the upright light.
```

### S02_face.py

```text
Paints the face frames of S02 (project venv, no GPU).  Eye opens on film frame 134 = 00:05.60
The only close-up of the film in which one iris fills the picture. The drawing keeps every outline of char/lib/facedraw.py (lids, lash band, iris, hill, pupil), but what lies inside these outlines is painted finer here, for this distance only:
  amber()       the iris: clear amber in depth. Seven layers: dome and honey, the pool of light on its floor, fibres in three sizes, open crypts, the frill round the pupil, the dark rim, a line of light inside the rim
  look()        what lies on it: shade of the lid, the stroke of light with its broken path on the sea, wet light on the lens
  lids()        the lash band as single hairs that catch the light, instead of one soft spot; the small lashes below grow out of the lid
    python -m blender.shots.S02_face [all|face|eye]          paint everything   |   python -m blender.shots.S02_face --try 150 out.png [px]     one frame of the eye, for the eye of the painter
```

### S03.py

```text
S03 踏海 - f159-248. One long step on every beat, 128 a minute, 1.41 m/s: a review, not a stroll. Every step lights a ring on the water on the frame of the drum, and her hem draws a train of light behind her. The lens starts at the hem, climbs along the trailing hair to her back; the tower stands ahead.
```

### S04.py

```text
S04 六碑 - f249-338. Lateral track. Six steles of light ignite on the riff of bar 6; in bar 7 the sixth climbs to its full height. Spacing in time order, left to right.
Local space of this shot: the camera looks along +Y, she walks along +X (screen right). shots/S04/anchors.json holds the pixel position of every stele top.
```

### S05.py

```text
S05 触光 - f339-383. She stands before the wall of light; the lens swings from a three-quarter back view (all light) to her profile (half black, half light). The index finger touches on the last beat (f372); rings run through the light and over her; then the light draws in its breath and only her hand and her face still have it.
Local space of this shot: the face of the wall is the plane y=0, 26 m wide, 300 m high; she stands in front of it at -y.
```

### S06.py

```text
S06 日轮 - f384-473. BOOM: the light bursts into twenty-four rays, a sun over the sea. A ring of water leaves its foot, is wider than the picture before one can look at it, stands up, and the sun shines through it, bent by the water; its lip arches over her and comes down on the lens (406.5).
Then the water runs off the glass, and there is a mirror, gold rain, the whole sun, and her, unmoved. Score: fx/plan06.py ; surfaces and spray: python -m fx.s06 sheets / spray
```

### S07.py

```text
S07 筑城 (474-743, bars 11-16): one take, one spiral round the walking heroine while the cathedral rises.
```

### S08.py

```text
S08 细部 (744-788, bar 17): six macro details on the six riff hits 744 752 761 766 778 783. The blow is already falling in the first image of every cut.
744 the black plinth slams into the sea | 752 a banner is thrown open | 761 the keystone locks | 766 her boot meets the water, a ring of light | 778 flower, bow and tassel swing | 783 her hand closes round the stroke of light: it becomes the baton
```

### S09.py

```text
S09 一式七相 (789-833, bar 18). One unbroken movement in seven drawing styles: she turns 200 degrees towards us and the baton rises in one great arc.
The EXR of every frame already holds the pass its style needs (wire, clay, final); ink, print, pixels and water are drawn in comp (S09_STYLE in comp/looks.py).
```

### S10.py

```text
S10: the first work. One seed falls on the water, flowers of light spread to the horizon: r = c sqrt(n), theta = n * 137.508 degrees (worlds.py, flora_field.py).
```

### S11a_wall.py

```text
S11 A (924-957): the wall. She keeps her size, the water behind her does not. Surfaces: python -m fx.s11 sheets A ; drops: python -m fx.s11 spray A
```

### S11b_tube.py

```text
S11 B (958-979): the nave of water. She walks towards us through the tube, the lip comes down on her left. Surfaces: python -m fx.s11 sheets B ; drops: spray B
```

### S11d_split.py

```text
S11 D (991-1013): one upright stroke, and the wave stands aside for her. Surfaces: python -m fx.s11 sheets D ; drops: spray D
```

### S12.py

```text
S12: the third work. She draws one stroke, and mountains of ink rise out of it, range behind range (inkpaint.py, seq.py).
```

### S13.py

```text
S13: the fourth work. A galaxy with logarithmic spiral arms turns with her baton.
```

### S14.py

```text
S14: everything falls into one upright stroke that she holds, and it is silent.
```

### S15.py

```text
S15 裂 - f1194-1283, bars 27-28. Night in the cathedral. 127 panes glow faintly, the upright pane in the heart of the window is dead red, and its patch of light falls on her.
(S16 stands in exactly the same hall: rose_hall.py builds it for both.)
```

### S16.py

```text
S16 推翻 (1284-1418, bars 29-31). Her decision. She rises, takes hold of one upright thread of light, waits, and pulls. From her hand a wave runs through the
cathedral: finished picture -> ink drawing -> white clay -> wireframe; the columns thin out to upright strokes, everything else drifts down as points.
```

### S17.py

```text
S17 白 (1419-1553, bars 32-34). White emptiness, dead still air: hair and cloth move only because she moves. The cursor, now as small as a pen, lies on the ground and blinks. She walks up to it, sinks down, picks it up,
looks at it, stands, thinks, draws one upright line of light into the air; on the drum roll the pen turns over and comes down. 1554 = the tip meets the paper (S18).
```

### S18.py

```text
S18 重写 (1554-1643, bars 35-36). The pen meets the paper and the true plan of the cathedral races out of its tip, drawn like a master draughtsman does it:
axis, column lines, bays, bases, ribs, elevations folded flat, compass circles, the rose divided by twenty-four, measures. On the downbeat of bar 36 the sheet stands up
around her: the folded elevations rise bay by bay, then the lines of the real building run up them (the same edges that came down in S16).
Every number and every curve is taken from blender/shots/cathedral.py, window.py and window2d.py (24 petals, 24 ribs; never 16, see FILM_BIBLE): 12 bays of 15.00 m and a sanctuary of 26.00 m = 206.00 m.
```

### S19.py

```text
S19 TEN THOUSAND LIGHTS, 1644-1733, bars 37-38. Help comes. They are helpers, not troops: ten kinds of people (crowd_sim.py: cloaks cut from patterns and simulated, a bent man with a cane, a mother with a child
by the hand, a traveller with his bedroll, a wide straw hat ...), each with a staff that carries a small upright stroke of light, walking up from all sides over a wet flat of sand and salt (crowd_land.py),
one step on every beat, everyone with their own foot and their own swing. First we walk among them (two beats). Then from high above: lights lie scattered over the dark land like villages at night, set out,
stream together and on the downbeat of bar 38 (f1689) they are one gigantic upright stroke, the cursor. It is a crowd and not a painted bar: at its edge every lamp can be told from the next one, the edge is whoever has just
arrived, and people keep coming until the cut. But towards the axis the lamps stand closer, brighter and whiter, the damp air above them catches fire (vapour()), and in the heart they are one white-gold blaze that lights sand and people round about. A breath of light runs up through it (f1689-1711), all lamps go out together on f1711, and on f1722 they come back from the feet to the head within four frames.
No flower, no rays, no ranks (FILM_BIBLE, 'The number 24'). The number is counted from the evaluated scene and written to shots/S19/count.json.
```

### S20.py

```text
S20 验 - f1734-1823, bars 39-40. The window is put together again, pane by pane, each one a real test of this film. Red turns to amber: one per riff hit, then in runs.
Paper and ink first; from f1783 the drawing turns into the real hall, outwards from the window. shots/S20/count.json holds the number of passed tests per frame.
```

### S21.py

```text
S21 一行 - f1824-1913, bars 41-42. 127 of 128. She steps back; one pane stays dark, the upright one in the heart: test_frame_1914_let_there_be_light. She thinks, lifts the pen of light and changes one line:
light = 0  ->  light = 1. The pen crosses the last digit on f1899, everything holds its breath, black from f1908 (comp). The line is the first one of S22.py.
```

### S22.py

```text
S22 有光 - f1914-1958, bar 43. The light starts in the heart of the window: the upright pane with let_there_be_light, then ring by ring out through the twenty-four petals.
Thin ivory shafts fall through the air to the steps, the strong upright one from the heart ends at her feet: a cursor of light, and she stands in it, tiny. The whole flower lies on the floor round her.
This is the line she changed in S21; with 0 this shot stays dark:
```

### S23.py

```text
S23 光至 - f1959-2003, bar 44. The light reaches her. Medium close-up from the window side: shadow turns to gold in ten frames, hair and capelet are thrown back,
the eyes widen a little and hold the window. She does not smile yet. White takes over on the last half beat (comp).
```

### S24.py

```text
S24 EMPIRE, 2004-2183, one take: out of the rose window, over the finished city, down between the towers, along the water through four gates,
up the great stairs past the bells, along the tower to the terrace where she lifts the baton.
```

### S25.py

```text
S25 CONDUCTING, 2184-2318, bars 49-51. A real 4/4: one line of her hand per bar, four beats, and the world answers each one:
1 the sea rises as one great crown round the city, 2 paper flowers open over the roofs, 3 ink mountains lift from the mist, 4 the stars turn although it is day.
Ten set-ups in twelve beats; the last one runs on into S26 without a cut.
```

### S26.py

```text
S26 STILLNESS, 2319-2363, bar 52. The baton stands at the top of the stroke and the world stops: spray, petals, paper birds and the crown of the sea hang where they are.
Only the camera moves on, one even arc round her, and the slightest drift stays in hair and cloth. World time = empire_act.tau(film frame).
```

### S27a_glyph.py

```text
S27 glyph beats: the first beat of bars 53-59. A poster each time: flat colour, giant glyph (comp, behind her), her baton striking down on the frame.
```

### S27b_cathedral.py

```text
S27, three cuts of the montage, full 16:9, eleven frames each, the blow in the first image:
2375-85 the columns of the nave erupt on both sides of her, seen from straight above: the blow runs outwards from her step, rings of foam lock into each other like chain mail
2386-97 the black banner cracks open towards the lens
2398-2408 her heel comes down on golden water, seen from just above it against the low sun: a crown of water, rings of light, the hem flies up
```

### S27c_flowers.py

```text
S27 montage, world 1: 2420-30 a flower of paper and light bursts open; 2431-42 her among the flowers (print style in comp); 2443-53 the whole spiral from above, turning.
```

### S27d_empire.py

```text
S27, three cuts of the montage in the empire:
2533-2543  the empire and her on a balcony in front of it (comp turns it into pixels: big clear shapes)
2600-2610  great bells swinging, seen from below against the sky, the tower behind them
2623-2633  over her shoulder: the open left hand moves and the city answers, flowers open along its way. (--low: the same from behind and low, head to foot; the rail hides most of the flowers there)
```

### S27d_lances.py

```text
S27, 2566-2577: she raises the stroke, and ten thousand lights go up all over the plain. A loose crowd as at a feast of lanterns, people of every size, each a little in their own time;
no ranks, no spears. Full 16:9, the people of S19 (crowd_sim.py, act 'raise': sleeves slide down the lifted arm, cloaks swing after it) on the wet flat, under the same dusk.
```

### S27e_window.py

```text
S27e - f2578-2588, one beat of the montage S27 (bar 57, beat 4). Macro in daylight: the last pane, let_there_be_light, the upright one in the heart, closes into its lead on the riff (f2583) and light bursts through it.
```

### S27f_spin.py

```text
S27 2611-2622 hair and ribbons whip across the frame.
```

### S27g_tube.py

```text
S27 montage, world 2, 2465-75: the lens is shot through the tube of the wave, out into the sun. See sea27.py
```

### S27g_wall.py

```text
S27 montage, world 2, 2476-87: she before the wall of water, from behind (engraving in the finish). See sea27.py
```

### S27h_strike.py

```text
S27 2656-2678: the baton strikes down. One movement over two pictures: close and low while it falls, then, on the hit (2668), her whole silhouette against white.
```

### S27i_flower.py

```text
S27 2645-2655 her spin seen from straight above: on black water the skirt opens into the flower she wears, twenty-four petals (char/lib/skirt24.py), her head and hair are its heart. She turns out the last of the pirouette, golden rings run outwards from her foot.
```

### S27i_ink.py

```text
S27 montage, world 3: 2510-20 ink mountains race up past the lens; 2521-32 her portrait against them (watercolour style in comp).
```

### S27j_galaxy.py

```text
S27 montage, world 4: 2555-65 the galaxy turning, seen from its edge, flying in along an arm.
```

### S27k_calm.py

```text
S27 montage, world 2, 2488-98: she has turned round, quite calm, and the wave stands up behind her. See sea27.py
```

### S27l_six.py

```text
S27 poster '6' (2589-2599). Same picture as in S27a_glyph.py, her part from poster_act.py: the arm comes across the breast at full speed on the beat and comes to rest, the face stays free, the sleeve crosses the dark background once.
```

### S28.py

```text
S28  the smile, 2679-2723, bar 60. Medium close-up on the terrace, the last golden light, the wind lets go. She lowers the baton, looks down at what she has made;
one small breath, the eyes soften, then the mouth; a slow blink, and her eyes go up to something that is falling: the petal of S29. The only smile of the film.
Everything here serves the face: long lens, a slow quiet approach, big calm shapes behind her, upright strokes of light out of focus.
```

### S29.py

```text
S29  one petal, 2724-2768. Straight into her open palm: at first nothing but ivory out of focus; focus follows the falling petal, its shadow comes in from the side,
and with the touch on f2769 (first frame of S30) the emptiness turns out to be her hand. Same stage, same camera law as S30.
```

### S30.py

```text
S30  the great pull-back, 2769-3038, one take: petal, palm, she, terrace, citadel, the empire as sun flower, clouds, the globe, night, stars -> the stars are blank paper in a flower of ink.
Three nested levels with one camera law (pull.py): A city in metres (origin = her terrace), B globe in kilometres (origin = the empire), C sheet of paper in millimetres (page.py).
Every level is rendered on its own into shots/S30/_A|_B|_C (previews: shots/_prev/S30/...), then composed: A->B inside the clouds, B over C in the dark. Same command line as the other shots.
```

### S31.py

```text
S31  the title. The camera has come to rest over the sheet; nothing moves but the cursor of light, which writes. (lettering: comp/finale_text.py)
```

### S32.py

```text
S32  the end. Title locked, the small picture runs back into its source, credits, the lamp goes out, the cursor waits. (lettering: comp/finale_text.py)
```

### S32_pic.py

```text
The small picture of S32: one frame of S07 as final render, ink, clay and wireframe, all from the same scene and camera. Writes shots/S32/pic_{final,ink,clay,wire}.png
run (after S07 changed):  blender -b --factory-startup --python-exit-code 1 --python blender/run.py -- blender.shots.S32_pic [--f 626]
```

### S32_pic_ink.py

```text
second half of S32_pic.py (project venv): finishes the four pictures; the ink drawing is made from depth, normals and light of the final render
```

### act_a.py

```text
act_a.py - how she plays acts one and two (S05-S14): a few tools on top of anim.Actor. Frames are film frames, lengths metres, angles degrees.
curve(keys)            smooth function of the frame through timed keys: at rest before the first and after the last one, never past a turning point, no corner anywhere
flow(actor,keys)       the whole body through keys (Stance) without stopping: hips begin, spine and chest follow, the head comes last (side, fwd, up, hips, torso, face as in Actor.sway, but one line instead of strokes and holds)
arm(actor,sd,keys)     an arm through keys (Reach) without stopping, the hand hangs behind the wrist like a brush (at, roll, flex, dev, el as in Actor.gesture)
solve_tips(...)        finger pose whose tips lie on a plane: a hand that rests on something
step(actor,..)         one step that carries the weight: the body falls first, the foot catches it on the beat
```

### act_kit.py

```text
act_kit.py: what the performances of the third act share (empire_act, poster_act, the cuts of S27, S28-S30).
```

### adagio.py

```text
adagio.py: she sits before the broken window, lets her head sink, lifts it again: decided. Then she gets up. One performance for two pictures: S15 shows the beginning from far away, S16 cuts in while she is still coming up.
    actor=anim.Actor(rig,ground=steps_ground); actor.place((SEAT[0],SEAT[1]),yaw=180); adagio.alone(actor)
How a person gets up, measured: first forward over the front foot without gaining height, then the legs push, half of the height is done after a third of the time, the last quarter takes as long as all the rest.
```

### banner_cloth.py

```text
Banner cloth for the cathedral: 4.6 x 20 m of heavy silk, folded up under its rod, let go at sample 0, taut at sample `drop` (the crack), flying afterwards.
Position based dynamics in numpy, once, cached as .pc2 (13 x 50 points, one sample per film frame). Wind blows towards -Y (out of the sun).
```

### bigsea.py

```text
bigsea.py - looks for the giant wave: water that is dark where it is deep, turquoise where the sun comes through it, ivory where it breaks.
```

### cathedral.py

```text
THE CATHEDRAL ON THE SEA.  Nave axis = Y, 13 bays of 15 m from y=26, clear width 26 m, columns 44 m, star vault to 61 m, no walls. Everything stands on ONE sheet of black water.

    from blender.shots import cathedral
    c=cathedral.cathedral(built=1.0)             # finished building, still. built=.5 : frozen at the half of S07
    c=cathedral.raise_cathedral()                # the S07 timeline (frames 474-743), see TIMELINE
    c=cathedral.raise_cathedral(t)               # your own Timeline (dataclasses.replace(TIMELINE, lance=..))
options: cathedral(sea floor sun rose banners lances: all True), raise_cathedral(wind_from=frame: banners already flying). Light and air: light_drop1(), haze_drop1()
handle:  c.root c.col[(s,k)] c.aisle[(s,k)] c.pylon[(s,k)] c.arc[(s,k,h)] c.key[(s,k)] c.gal[(s,k)] c.rib[(k,h)] c.star[k] c.ban[(s,k)] c.lance[(s,i)] c.floor c.sea  ; s=-1 left(-X) +1 right, k=row 0..12, h=half 0/1
         c.all = every object, ordinary linked duplicates (shared meshes), so you may key, hide, or remesh any of them.
gold lights up through the object property 'glow' (0..), stone is wet through 'wet' (0..1).
```

### cathedral_tex.py

```text
Drawn textures of the cathedral (skia): inscriptions = true lines of this film's source code in small caps, floor inlay (the plan of the vault above it), banners.
Written once to blender/shots/_cache/cathedral/ ; delete the folder to redraw.
```

### cloud_kit.py

```text
Records that the clouds share: Heads (one generation of a growing cloud, empire_cumulus.py), Detail (how it is refined) and Veil (a thin sheet drawn out by the wind, both empire_cloudlight.py).
No Warp in here, so that empire_sky.py and cosmos_clouds.py can hold their tables without it.
```

### cosmos.py

```text
Clouds, sea, globe and air for the great pull-back (S30).  Unit: 1 km (`unit` = Blender units per km). Origin = the empire on the surface, +Z away from the globe, +Y north.
The clouds turn round the empire in the same logarithmic spiral as the stars of the engraving do later: phi + 1.12 ln(rho) = const.
They come from cosmos_clouds.py: a map of the weather with two layers (cumulus below, storm and ice above) that is laid on shells round the globe and lit here by the height of the sun at each place, and for the way up through
the first clouds (f2862-2903) pictures of real cloud bodies made with the very camera of the shot. All surfaces are painted light (emission), so this level costs almost nothing.
```

### cosmos_clouds.py

```text
The weather round the empire as it is seen from above (S30): a map from 1.2 km to 9500 km, drawn by this script (Warp, no image source).
The map is log-polar (u = angle, v = ln of the distance): every texel covers about the same part of the picture at the moment when the camera, flying straight up, first sees it, so the whole pull-back is served by one picture.
What is on it, from the middle: the clear eye with low cumulus in curved rows, the wall of the eye like a stadium, the bright shield with its fine cross ripples, rain bands that fray and fade, veils of ice blown outwards, streets of small cumulus
in the gaps, and far away the weather of the whole globe with fronts and other vortices. The arms follow the same spiral as the stars of the engraving later: phi + K(ln rho) = const with K' = 1.12 far away, tighter near the eye.
Stored per texel: light on the cloud for a sun 22 and 6 degrees high (relief and cast shadows included), brightness under the sky, coverage; and the shadow on the sea for the same two suns.
  python -m blender.shots.cosmos_clouds [--n 6144] [--view W,W,.. --png file]
```

### cosmos_weather.py

```text
cosmos_weather.py: how the weather of the globe is computed on the graphics card (Warp), for cosmos_clouds.py.
```

### cosmos_stars.py

```text
cosmos_stars.py: starlight for the last part of S30 (2934-3012), and the putting together of its three levels. Runs in the project's python (cv2, numba), not in Blender; S30.py calls it after rendering.
The night sky of the sheet is closed ink, its stars are paper that was left blank (page_draw.stars). As long as the lamp over the desk is out these dots shine, and what shines is drawn here:
  trails   every star is a point of light with a tail as long as its way while the shutter is open (pull.shutter). The camera turns with the arms (pull.turned), so the tails lie along the arms: star trails that all run into the light of the empire
  haze     the glow between them: 24 arms of unequal strength, steep and dusty on the inner side, soft on the outer one, gold near the heart, cold outside, with a few red clouds
  smear    the same blur of the move for the drawing under the lamp (Blender renders it sharp, because its ink is looked up in window space)
Nothing here is random from frame to frame: every star keeps its place, colour and strength.
    python -m blender.shots.cosmos_stars FOLDER OUT 2990,2991    FOLDER/_A|_B|_C/####.exr -> OUT/####.exr
```

### cosmos_trails.py

```text
cosmos_trails.py: the light of moving stars, drawn dot by dot (numba, only in the project's own Python).
```

### cover.py

```text
Cover picture, not part of the film: the sun of S06 (light, no bars), the golden baton, cool shade on her white clothes and the petals of the film.
blender -b --factory-startup --python-exit-code 1 --python blender/run.py -- blender.shots.cover --render --frames 442-442 --force   (1080p; FILM_W=3840 for 4K) -> shots/COVER/0442.exr, then python -m comp.poster OUT --src COVER
```

### crowd_body.py

```text
The people of the ten thousand lights, part 1 (numpy only): proportions, the walk, the lifting of the lamp.
A person stands at the origin, faces -y, z is up, x<0 is the right hand. One walk cycle = two steps = 22.5 film frames (one step per beat); phase 0: the right heel touches the ground.
Body(...).pose(ph) gives joints and frames; prims() gives the round cones the cloth collides with; the same joints carry head, hands, boots, staff and lamp.
```

### crowd_cloth.py

```text
The people of the ten thousand lights, part 2: a cloth solver for thick wool (NVIDIA Warp, runs with the project's own Python).
Garments are flat patterns, as a tailor cuts them (circle sectors for cloaks and capes, a two-panel hood, tubes for sleeves), meshed with even triangles and sewn. The folds are not modelled:
they come out of the cut, the weight of the wool and the body underneath.
Method: position based dynamics with many small steps (Macklin et al. 2019, 'Small Steps in Physics Simulation'); the weave is held by warp / weft / shear strain per triangle
(Mueller et al. 2014, 'Strain Based Dynamics'), stiffness of the wool by isometric bending (Bergou et al. 2006); layers keep their distance through a hash grid; friction on body and between layers.
```

### crowd_land.py

```text
The land and the sky of the ten thousand lights: a wet flat of pale sand and salt after the tide, with a thin film of water, ripple marks, footprints and cart tracks, under a sky at dusk.
Blender side: the mesh, the materials and the world; the pictures of sand, sky and glow come from crowd_maps.py.
How such a flat looks at dusk: calm film mirrors a pole at its full length and sharp at the foot, the last quarter wavers; the mirror gives .96 at the horizon, .71 a little below, .54 near the lens;
matte sand lies in patches, 15 % near, half the ground farther out; the sky is darkest at the horizon, rose above it, slate blue on top.
```

### crowd_maps.py

```text
The pictures crowd_land.py needs, made by the project's own Python: --sky : ray-marched clouds with NVIDIA Warp, --flat x0 y0 seed tracks.npz : height of the sand with footprints and cart tracks,
--glow : the light of all lamps that are no real light sources, on the ground. Everything is computed; the files in _cache are named by the hash of this file and its inputs.
```

### crowd_parts.py

```text
The people of the ten thousand lights, part 4: everything that is not cloth. Heads, hair, beards, hands, boots, bundles, hats: sculpted as distance fields (smooth unions of simple bodies) and meshed.
Each part is modelled in its own frame (head: origin in the middle of the skull, face towards -y; hand: origin on the staff, +z along the staff, +y towards the wrist; foot: origin in the ankle, toes towards -y).
What each part is made of: crowd_body.Stuff. paint: 0..1 per vertex, what it means depends on the material (skin: lips, cheeks and brows; others: wear).
```

### crowd_people.py

```text
The people of the ten thousand lights, Blender side: drawings from the cache of crowd_sim.py -> meshes, wool, skin, wood, straw, the paper of the lamps; instanced crowds in four sizes and single people near the lens.
    ctl()                            one empty holds the dials of the dusk: fog (1/m), sky (light of the sky), lamp (brightness of all lamps), fpx (focal length in pixels), glow ...
    Crowd(what)                      loads the drawings ('walk' or 'raise'); mesh(k,lod,i,...): person k at level lod, drawing i
    field(...)                       points -> instances, one drawing per person and frame
    single(...)                      one person near the lens, plays its own drawings as a point cache (motion blur of cloth and legs)
Every surface goes through air(): layers of mist, warm where the lamps are, cool above.
```

### crowd_sim.py

```text
The people of the ten thousand lights, part 5: who they are, their walk and the lifting of the lamps, computed once and kept in blender/shots/_cache/crowd_<hash>/ (run by the project's own Python:
python -m blender.shots.crowd_sim --build [names]). Eleven people, each a body, a set of clothes (crowd_wardrobe), a head and things to carry (crowd_parts). The cloth is simulated (crowd_cloth); 45 drawings of the walk
close into a loop, 17 drawings show the lamp going up. Every drawing exists in four sizes: 0 near the lens (cloth with thickness, hem and lining) .. 3 far away.
Baked for every vertex: how open it is to the sky, and how much light of the own lamp reaches it (ray traced with shadows), so that the far crowd is lit correctly without noise.
```

### crowd_wardrobe.py

```text
The people of the ten thousand lights, part 3: the clothes. Each function cuts a pattern (crowd_cloth.Panel), hangs it round the thin body of the first moment and fastens it where a tailor would.
o = pose of crowd_body.Body, the first pose has fat=0: thin body, both arms down. All patterns in metres for a person of size 1.
```

### empire.py

```text
The city: ivory cathedral-city on a blue sea. Seen from above it is a sunflower of 24 petals, long and short in turn (never 16: FILM_BIBLE "The number 24").   (S24-S26, reused by the finale)
World: city centre CC=(0,2200,0), petal tips at radius 1000, sea z=0. The rose window (the film's sun) stands at (0,900,150), south of the city (-Y).
See empire() at the bottom for the API; it returns a City (plan, root, bells, sun, shade, sea).
```

### empire_act.py

```text
Her performance on the terrace, one unbroken piece from S24 to S26 (film frames 2150-2366): stands in the wind, gives the up-beat, conducts bars 49-51,
the baton arrives at the top on f2319 and the world stops: water, petals, birds and the wind itself. She does not: she stands there and holds the sea up. Baked once (body, cloth, hair), cached as an action in _cache.
    rig,base=act(shot)       # rig parented to an empty on the terrace
```

### last_arc.py

```text
last_arc.py: the camera of the last beat of S25 and of the whole of S26, 78 degrees round her. Shared with fx/, so it knows nothing of Blender.
```

### empire_answers.py

```text
What the Empire answers when she conducts (S25, S26): 1 the sea rises (bigsea.py, fx/crown.py), 2 paper flowers open over the roofs on Vogel's spiral,
3 ink mountains lift from the mist, 4 the stars turn although it is day. What moves takes fr (film frames) and t (world time in film frames, so S26 can stop the world).
```

### empire_city.py

```text
Plan of the city (numpy only): twenty-four petal districts, twelve long and twelve short in turn, canals, bridges, gates, citadel, the great tower, the rose-window front.
The number is 24 everywhere (the solar terms, the frames of a second), NEVER 16: see "The number 24" in docs/FILM_BIBLE.md.
Everything is rule based and seeded. Local frame of a petal: x = s (across), y = -r (r = distance from the city centre), so an unrotated petal points south.
  build() -> Plan: pieces (name -> Tpl), places (cached as pickle in _cache by the hash of this file and the kit)
Trees, boats, stalls and lamps are only placed here (Plan.places: model, x, y, z, turn, size); empire.py puts instances of a few detailed models there.
```

### empire_base.py

```text
What every file of the city stands on: its centre CC (settle() moves it), the direction of the sun, the dials ctl() and follow(socket, dial), a small helper G for node trees,
the air between the lens and the city (air, finish) and put(), which places a mesh in the scene.
```

### empire_cloudlight.py

```text
Light in the clouds of the empire: a path tracer for one big sparse volume (Warp, CUDA). Water droplets absorb nothing, so light goes in, is thrown about some hundred times and comes out again somewhere else:
that is where the milky brightness, the glowing rims and the blue shade of a real cloud come from, and what shading a surface can never give.
Every kind of light is kept in its own channel (sun after few bounces, sun after many, blue of the sky, light thrown back by the sea), so that the colours can be balanced afterwards without tracing again.
World: km, camera in the origin, +Y north, +Z up. World(clouds) packs any number of density boxes into bricks of 32^3 voxels; trace() makes a panorama or the view of a camera.
```

### empire_cumulus.py

```text
Cumulus grown by a flow simulation (Warp, CUDA): the shapes of the clouds over the empire. No image source, everything starts from the balls of empire_sky.massing().
Every ball is a warm wet bubble of air. For a few minutes of cloud time it rises, rolls up, mixes with the dry air around it and evaporates at the rim; the masses stay where the composition wants them,
but the skin becomes what no noise function gives: large heads with middle and small heads on them on the windward side, torn soft rags on the lee, a flat base at the height where the water condenses.
Equations: incompressible flow on a staggered grid, two conserved scalars (total water qt, liquid water potential temperature), condensation = everything above saturation (all or nothing), MacCormack transport, multigrid projection.
Used by empire_sky.py; result: a profile in 0..1 per voxel, .5 = rim of the cloud, 1 = undiluted core, 0 = clear air.
```

### empire_door.py

```text
The stroke of light behind her on the terrace (S24-S26, S27d, S30): a door of light in the daylight, brighter than the clouds beside it. It is no cloth: nothing in it is darker than its edge. A body of light 4.6 m wide and 1.2 m deep,
platinum in the middle and gold where it ends; threads of light rise in it at four depths that slide against each other when the lens moves, long slow waves of brightness run up through it, and the air round it glows.
    surface(nt)          the shader of the stroke (material `cursor` of empire_mats.py)
    air(root,coll)       the glow in the air round it: a shell that only adds light, worked out from how near the look passes to the stroke. No noise, no fog, nothing in front of her
Its brightness hangs on empire_base.ctl()['cursor'] (about 1 behind her face, 2.6 from afar), its time on empire_base.ctl()['wt']: where the world stands still (S26) the light stands still as well.
```

### empire_far.py

```text
What lies beyond the rail of her terrace: outlying islands to the north of the city, three to six kilometres out, of which only the tops of the towers stand out of a sea of low mist (S24 from the moment the camera has reached the terrace; S27d).
From the eye of somebody on the terrace (z 401) the line over the rail drops by four degrees: the towers of the city itself (207 m at the petals, 256 m round the citadel) all lie below it, so nothing of the city can be seen from there. What shows
over the rail has to stand further out than three kilometres. The islands are built from the same towers as the city, none higher than its main tower; to the south, where the great window stands, the sea stays open. The crown of the sea (S25, radius 2120 m)
rises in front of all of it.
    far(show=None)            islands and mist; show: first film frame on which they are rendered
```

### empire_kit.py

```text
Kit of parts of the ivory city (numpy only, no bpy needed): building types are written once as polygon batches and stamped by the thousand
into a few big meshes, so Cycles sees a handful of objects. Metres, Z up. Local frame of every facade: front looks to -Y, x to the right.
Every polygon carries a material id; every vertex carries `tint` (one value per building), `rnd` (one value per element, e.g. a window) and
`q`, four numbers in metres that tell the shader where on its panel a point lies (empire_mats.py turns them into eaves, corners, streaks under ledges, wet feet of walls):
  walls, trim   (distance from the left corner, height above the ground of the building, width of the panel, height of the ledge above it)
                width -1..-2 = a patch of the same wall under a sill (runs from -1 at its left to -2 at its right edge); width <= -10 = surface of revolution, x is the way round
  roofs         (along the eave, up the slope from the eave, length of the eave, length of the slope); up < 0 = the open ends of the tiles; length -1 = ridge tile
  panes, doors, shutters, cloth   (x from the middle, height above the sill, width, height)
  street        (along the kerb, distance from the kerb, 1, 0) ; paving with x > 0 = dirt
```

### empire_life.py

```text
Everything that moves in the Empire, computed in numpy for every film frame and played back through Mesh Cache (PC2), so motion blur works and any frame renders alone.
cached(name,t,ps,f0,...)       moving mesh from a Tpl and positions ps (frames, verts, 3)
birds(name,ps,f0,...)          folded paper birds: positions (birds, frames, 3) -> flapping, banking flock
drops(name,ps,rs,f0,...)       point cloud (spray, sparks) as spheres
banners(...)                   long cloth with the sun flower, travelling waves
Rail(way,f0,f1,...)            arc-length tools for flocks that follow a camera path
```

### empire_mats.py

```text
What the city is made of: limestone, plaster, clay tiles, glass, paving, painted wood, cloth, leaves. All of it nodes, not one image.
  * patterns live in object space, so they ride with the city (S30 moves it) and stay exact far from the origin
  * the panel numbers `q` of empire_kit.py say where eaves, corners, ledges and the ground are: dirt runs down from ledges, feet of walls are damp, corners are rubbed bright
  * S.lod(size): a detail fades to its mean colour while it shrinks from 3 pixels to 1.5 (dial empire_base.ctl()['pix'] = size of a pixel one metre away), so nothing glitters in the dive
  * only camera rays see the full material. Bounced light sees one plain colour (Cycles skips the branch of a mix that has no weight), that pays for the detail
Colours are linear albedos: ivory stone about .70, tiles .15 to .55, paving .45. Walls of .90 throw so much light at each other that every shadow fills up, and stone without shadow looks like plastic.
```

### empire_peaks.py

```text
The third answer of the world (S25, S26): mountains heave out of the mist behind the crown of the sea. Solid rock and snow: a height field (gradient noise whose octaves are held back where the slope is steep already, which is what erosion does),
looked at from her terrace, lit by the sun of the city, with cast shadows; far things turn blue, the feet dissolve in mist. Painted once by numpy into two pictures (_cache/peaks_*.png) that stand as curved sheets seven kilometres out.
    peaks(fr,t)                      the two massifs, rising on every third beat, like empire_answers.ink_range
    python -m blender.shots.empire_peaks           paints the pictures (about 20 s each)
```

### empire_sea.py

```text
The sea of the empire (empire.empire() calls build()). Clear water over a real sea floor, moved by the tiles of fx/ocean.py:
  surface   slopes of two FFT tiles (300 m and 31 m, sharpened crests), calmer in the canals, rougher where a gust lies on the water; it mirrors sky and houses by Fresnel
  body      light that went down and came back: Beer-Lambert through the real depth, over sand, boulders and sea grass seen through the moving surface, with caustics; so towers and clouds throw their shade into it
  foam      whitecaps from the folding of the surface, a wash that breathes along every quay, wakes; all of it cut out by one lace whose share of covered area is exact, so it can melt into an even tone with the distance and never flickers
  near      boulders with a collar of foam before the tips of the districts, fifteen feluccas under way with a Kelvin wake
  gust      the two lanes of foam that S24 leaves on the grand canal (fx/s24.py), they fade within some ten seconds
Time is the world time of empire_base.ctl() ('wt', seconds): stop it and the sea stops.
```

### empire_sky.py

```text
Sky of the Empire: a panorama of cumulus that is grown and lit, not modelled (no image source, everything is computed here).
  1. massing()   where every cloud stands: heaps of balls
  2. shape()     empire_cumulus.py lets every heap boil for some minutes of cloud time: heads on heads to windward, rags to leeward, flat base
  3. world()     empire_cloudlight.py packs all of them into bricks of 25 m and adds the finest heads and threads
  4. light()     and sends light through them: sun, blue of the sky and light thrown back by the sea, each in its own channel -> _cache/sky_light_<LIGHT>_<width>.npz
  5. paint()     colours, air, haze over the sea, high cirrus -> _cache/sky_day_<VER>.exr, the picture that empire.sky() loads
  python -m blender.shots.empire_sky [--w 12288] [--spp 96] [--paint: only step 5] [--only N1,N4,..] [--out file]
Layout of the picture: u = azimuth from +Y clockwise (centre = +Y, right = +X), v = elevation from EL0 to 90 degrees, top row = zenith.
Linear Rec.709 radiance, sun disc not included. sun() gives the direction towards the sun that all of S24-S30 share.
```

### empire_terrace.py

```text
What stands round her on the terrace: twenty-two lamps on their posts and the silk that flies from them (S24-S26, S30; the balcony of S27d has four of the lamps).
lamp    after the stern lanterns of the galleys (eight or six sides, three times as high as wide, open-work foot, panes between gilded colonnettes, a dome): fluted marble shaft, calyx of gilded bronze, six panes with a pointed arch in each,
        inside one upright stroke of light, white in its heart and gold at its rim; on the dome a short mast with a bud, there the silk is tied
silk    a pennon with two tails, woven on both sides: terracotta outside, a lighter orange gold inside, a hem of gold braid, a small sun of 24 thin rays near the mast, creases where it lay folded in the chest. It cannot stretch: every frame turns the
        cloth only by angles and adds them up along its length, so the waves run from the mast to the tails at two thirds of the wind (as flags do: c/U = .61 to 1.07 has been measured) and the picture on it stays in place.
        Every one has its own length, waves and hour; none is long enough to touch the next post
  lamps(root,coll)                 the lamps on the posts of the terrace
  lamp_mesh()                      one lamp, origin on top of its pedestal
  silk(name,f0,f1,hold=None,..)    the pennons over the frames f0..f1; hold: film frame -> world time in frames
```

### finale.py

```text
Timeline and geometry of the ending (S30 end, S31, S32), shared by Blender and comp. Pure python + numpy, film frames everywhere.
Sheet millimetres: origin in the middle, x right, y up (see page_draw.py).
```

### flora.py

```text
Living tissue: what every petal of the film is made of (S10, S25, S27c, S28-S32).      numpy part: runs without Blender, `python -m blender.shots.flora [name]` shows the maps lit from the front and from behind
A petal is a thin wet sheet: two pigments in it (carotene: gold to orange, anthocyanin: wine red) take light away, the sheet throws one half back and lets the other half through. Reflected and
transmitted colour come out of the same pigments, so a petal in front of the light is brighter AND more saturated, and a second petal behind it takes the green away, not the red.
Measured in photographs: 22 to 26 fine veins across a petal, every fourth one strong, dips of 5 to 40 per cent; one petal -> two petals: red x.87, green x.40; the rim is 3.5 times as bright as the middle.
    tissue(name)        file with the maps in petal space, u across (-1..1), v along (0 root .. 1 tip): R carotene, G anthocyanin, B thickness, A height (half float, cached)
    colour(c,a,k)       pigments -> linear colour
    tissue_nodes(...)   the maps in a node tree, tissue_bsdf(...) the shader made of them
```

### flora_field.py

```text
The end of S10 (896-923): the field of lights without an end, at night, and how it stands up.
  far      a flower far away is only a grain of light; the farther, the smaller, the fewer that still shine, until they sink into a blue violet haze. Between the grains it stays dark
  gust     a wind leaves her feet in rings; where a ring passes the flowers lean outwards, rise and light up, petals and dust are torn off
  wave     the rings reach the horizon, and from f912 on the field answers: it rears up into the wave of S11 (flora_wave.py: same section, same line, same place), its edge burns, petals stream off it.
           With the light the night goes: haze and sky turn from violet to a deep orange brown, every flower opens to its full size
  lens     up to f896 seq.crane, then it swings down behind her; from f905 on flora_wave.lens
Up to f910 the flowers of worlds.flowers(), from f911 on those of rise(): the same flowers, but every one of them knows where it is on every frame.
Everything is a function of the film frame. Lengths in metres, positions relative to the seed (0,0); she stands at HER.
```

### flora_inlay.py

```text
The sunflower in the floor of her terrace, 24 petals, twelve long and twelve short, laid like an amber cabinet: S24-S26, S30, and the half flower of the balcony in S27d.
  petals   cut stones in gold cells: the spine and the side veins of every petal are gold wire, each field between them is one slab of amber (long petals) or honey onyx (short ones), left and right cut from one block and opened like a book.
           A slab is a cushion: flat, polished, its rim rounded over two centimetres. The light goes in: clouds hang near the surface, the body of the stone lies deeper, the gilded ground under it throws the light back (all of it moves
           against each other when the camera moves), cracks like those in ice run down through it, the rim is thick and dark, the side towards the sun is clear and bright
  heart    the seed head between podium and petals: 1400 cabochons of dark amber on the golden angle, honey-coloured where the florets stand. Seen from above it keeps the petals from standing behind her like the rays of a sun poster
  bed      dark blue marble, polished; over everything a film of rain water that carries the sky and stops moving when the world stops (empire dial wt)
The orange is that of old amber, a step quieter than her hair. Everything is nodes and geometry, no pictures.
    pool(parent,coll,loc)            the whole flower (terrace space: centre = origin, she looks to -y)
    balcony(loc,ell)                 half of it on the balcony of S27d
```

### flora_wave.py

```text
flora_wave.py: the great wave of flowers at the end of S10 (f911-923), as numbers only (numpy, no bpy: Blender and the quick look below share it).
It is the wave of S11 before it is water: the same cross-section (fx/wave_shape.py), the same crest line, height and stage of breaking as S11 has on its first frame (fx/plan11.py, cut A), read live. The field does not turn into a hill,
it is drawn up like a cloth: a flower keeps its distance from its neighbours along the surface, so the face of the wave is as densely grown as the ground, and what lies behind is pulled in over the crest.
    lens(f)            camera: 4x4 matrix (looks along -Z), focal length
    lift(ps,f)         flat places of the flowers -> where they are at film frame f, axis, u (place on the section: 16 foot, 13 face, 9 edge of the lip, 5 crest, 0 back)
    sheet(f)           the ground under them as a grid
World: metres, the seed is the origin, she stands at HER, the wave comes from +Y.
```

### glow.py

```text
glow.py: the soft light round a small stroke of light, whole on every side and round at both ends, whatever lies near it (S17: it lies on the paper, then it hangs on her fingers before black and white cloth).
A tube round the stroke, as peel.LightLine draws it, is cut off by the floor and lays an olive veil over dark cloth. This one is drawn on a small pane right before the lens: every point of the pane measures how close its line of
sight passes the stroke. On paper it tints, on dark things it adds warm light (colour passes through the pane multiplied, then light is added). What wears the attribute 'inhand' stays clear: it shines from behind the fingers.
    Round('NAME',pts=lambda f:(near end, far end),level=lambda f:1.,f0=..,f1=..,leave=[meshes]).obs
```

### hero_drop.py

```text
One globe of sea water that hangs in the air when the world stops (S26, bar 52). The camera glides past close behind it, the focus is pulled to it for half a second:
inside stands the whole world upside down, she, the gate of light and the crown of the sea. Nothing is painted into it, it is refraction (index 1.333) of the set itself.
make(...) is called by S25.close_by (S25 and S26 share the air round her); focus(f, far) by S25.cameras.
```

### inkpaint.py

```text
Brush engine for the third work. Ridged multifractal terrain (Musgrave) -> drawn like a landscape scroll: contour, texture strokes (cun), wash, dots, mist.
Runs in the project venv (numpy, numba, moderngl), writes 16-bit layers that worlds.ink_mountains() puts on planes in Blender.
    python -m blender.shots.inkpaint [--only main,near | --stroke | --seal]
```

### lights_flow.py

```text
S19, second half: 10240 lights that lie scattered over the dark land like the windows of villages at night, along lanes and round squares, gather from all sides into one upright stroke, the cursor.
Every light walks its own bent way to the place that is nearest to its side; nobody marches in rows, there is no ray, no petal. The stroke is a crowd and not a painted bar: it broadens from the
inside, its edge is whoever has just arrived, and somebody is still on the way when the picture ends. But ten thousand lamps on one spot are no longer ten thousand lamps, they are a light: towards the axis
people stand closer, their lamps burn brighter and whiter, and the damp air above them glows (mist()). At the edge every lamp can be told from the next one, in the heart they melt together.
Pure functions of the film frame. build() also works out what the lamps do to the ground: light on the sand, and the shadows of the people who stand in it.
```

### lod.py

```text
Level of detail for the heroine: her render-time subdivision ('Fine') costs seconds per frame with motion blur; pay for it only where one can see it.
```

### loose.py

```text
loose.py: what the black silhouette of S27h (2668-2678) needs: a dozen short hairs that part from her long hair, the fringe laid on her brow by the wind, and everything black.
The hairs hang on the locks of her back hair, on the same bones: they come out of the mass at a shallow angle, bend with it and rise and fall when it does. None on the crown, a few at the nape. Single hairs with a wind of their own, from the crown to the nape,
would stand off her head like quills while the long hair falls. make(rig,f0,f1) builds the object; strands() is plain numpy
```

### nave_geo.py

```text
Stone that was cut, set and used: the pieces of the cathedral with real courses, joints, chips and a little crookedness. Same silhouettes and the same origins as the plain pieces in cathedral.py
(those stay as they are: the drawings of S16, S18 and S20 are made from their edges; a fine mesh carries the name of its plain twin in me['lines']).
Every vertex knows where it sits, so that the materials (nave_mat.py) can age it:
  A = (distance to the next joint in m, depth in a hollow 0..1, sharpness of the edge 0..1)     B = (metres below the ledge the water drips from, height over the sea in m, broken 0..1)     bid = random number of the block (face)
  UV = metres on the surface
```

### nave_mat.py

```text
What the cathedral is made of: limestone, black vein marble, gold leaf over red clay, brass in a wet floor, embroidered velvet, lead. All computed: tiles from nave_tex.py, places (joint, hollow, edge, drip, height) from nave_geo.py.
Rule of scale: a detail fades to its mean when it gets smaller than two and a half pixels (fp = metres per pixel at the shaded point, from the lens of the scene camera), so nothing flickers in the long take.
```

### nave_tex.py

```text
Surfaces of the cathedral, computed (numpy, numba, skia; no photo, no download): limestone, black vein marble, gold leaf, the relief of the floor inlay, the embroidered banner, old glass.
Runs in the film's own venv:  python -m blender.shots.nave_tex [name ...] [--force] [--look]     -> blender/shots/_cache/cathedral/nv_<name>_<hash of its code>.exr
From Blender: nave_tex.ensure() starts that process once and returns {name: path}. All tiles repeat without a seam. Sizes in metres: lime 4.096, marb 4.096, leaf 1.024.
```

### ndsl.py

```text
ndsl: a small expression language for Blender node trees, so that a formula in this folder reads like the formula.
    g=G(node_tree)                     # shader or geometry tree
    r=g.sqrt(n)*c ; p=g.xyz(r*g.cos(a), r*g.sin(a), 0)
Every X is one output socket; + - * / ** % and comparisons work between X, floats and 3-tuples.
```

### nx.py

```text
Node maths with ordinary Python expressions, for shader trees and geometry-node trees alike.
x=NX(nt); r=x.len(p); a=x.smooth(0,1,r*3-t); wrap a socket with x(socket)
```

### offer.py

```text
She offers the petal: the one performance under S29 and the start of S30. She stands on the terrace (origin, facing -Y), left palm open before her heart; the petal comes down
and touches it exactly on f2769; then her eyes leave the petal, she lifts her face to the lens that is already leaving, and holds the petal up to it.
    offer.stage(shot,f0,f1)   -> Stage: palm (contact point), petal (object), target(f) (where the petal is while she lifts it)
The framing of S29 and of the pull-back is pull.py.
```

### once.py

```text
One process builds a cache, the others wait for it (render shards start together).   with once('path/of/cache'): if not exists: build
```

### page.py

```text
The sheet of music paper on the dark desk (end of S30, S31, S32), as a physical object.  1 Blender unit = 100 mm (MM=.01), sheet in the plane z=0, centre at the origin, x right, y up.
    p=page.Page(res=(2560,1440),k=1.5); p.look(cx,cy,width=400)   # camera from the framing in mm; k: pixels of the ink for one of the picture
    p.ink()                                                       # draws the ink for the present camera (skia, exact at every zoom) and hands it to the material
Ink is looked up in WINDOW space: the drawing is made for every camera, so one sheet is sharp from 1 mm to 400 mm width.
```

### page_draw.py

```text
Everything that is drawn on the sheet of music paper (S30 end, S31, S32), as vectors with skia. No bpy here: Blender and comp both import it.
Sheet space: millimetres, origin in the middle of the sheet, x right, y UP. Sheet 297 x 210 mm, laid music paper, landscape.
    d=Draw(w,h,ms)           # ms = 3x3 matrix sheet mm -> pixels (may be a perspective)
    d.emblem(); d.staves(); d.riff(); d.heading()
    a=d.mask()               # float (h,w) 0..1 ink coverage
The night sky IS black ink; the stars are paper that was left blank. That is what makes the end of the pull-back physical: the ink opens into 24 tapering strokes,
the strokes run out into the avenues of a city, and the whole is the plan of the city we have just left: 24 slender districts, long and short in turn, canals, quays, sea.
```

### peel.py

```text
peel.py - the drawing and paper kit of the film (S09, S16, S17, S18, S32 and others). Blender 5.3 / Cycles.
Finish such shots in comp/looks.py with the class Paper: no paint filter (it smears lines), ivory stays ivory.

THE WAVE (S16)   a finished set is taken apart: final picture -> ink drawing -> white clay -> wireframe -> upright strokes and falling points
    fw=Front(centre,t0,a=1.25,p=.72,stages=(6,6,40,8))       a point at distance d is reached at t0+a*d**p; stages = frames of ink, clay, (wireframe), strokes
    fw.lets=(1399,.10)  lines let go at frame lets[0]+lets[1]*d   fw.out=(1410.5,.09,6)  strokes are erased from the top   fw.pulse=(1379,4.2)  ring of heavier ink
    fw.wrap_all(objects,ground=[floor,...])                  any surface material; `ground` turns to paper and stays. fw.wrap(mat,dark=,keep=) for a single one
    fw.air(objects); fw.shell()                              haze is swept away; a paper sky closes behind the front
    ps,kind,ax=scene_edges(objects,near=f(centres),axis=f(object))   real mesh edges, dense edge loops thinned; axis -> (x,y,height) of upright things
    fw.lines(ps,kind,ax); fw.strokes(axes); fw.points(ps,kind,ax)
LINES DRAWN IN TIME (S18)   ks=Strokes(); ks.line(a,b,t0,t1,w) ks.arc(..) ks.text('15.00',at,h,t0,t1) ks.add(points,t0,t1) ks.many(edges,td); ks.heads(); ks.build()
    widths are pixels of a 2560 picture at any distance; tone 0 ink that starts as orange light, -1 ink at once, 1 construction line; hinge=Hinge(at,along,up,took) stands up
LINES OF LIGHT (S16-S18, S09)   LightLine(name,points or f(frame),f0,f1,r=,px=,halo=,white=0 dark set / 1 paper,heart=,level=): visible on white paper too
THE HEROINE AS WIREFRAME / CLAY (S09)   pass_setup(rig); pass_schedule(rig,[(789,'wire'),(797,'clay'),(806,'final')])   the EXR of each frame holds that pass
PAPER   paper_world(light=) paper_ground() last_points() film()
HER   bake_takes(rig,[(actor,f0,f1,dyn.Cloth(wind=,preroll=,gain=)),..]) own physics per picture; reach() solves a contact; held_stick() light_pen() light_baton(); play_face()
CAMERA   cam_flight() never overshoots; hard_cuts() blur_by() deform_blur() spp_by() visible_from(): motion blur and samples per frame range
Colours are scene-linear. Everything is a function of the film frame, so frames may be rendered in any order and on several processes.
HER COST   fine_by(rig,[(1554,True),(1562,False)]): her 'Fine' subdivision only where she is large (saves seconds per frame in wides)
```

### petal.py

```text
One orange petal: geometry, tissue, light, and the way it falls.   length about 27 mm, all in metres unless `unit` says otherwise.
mesh(unit)            curved, thin, with furrows; local frame: root at -Y, tip at +Y, upper side +Z, origin in the middle
pbr_mat(char,unit)    living tissue (flora.py) in real light, for her palm (char=True) and for the sheet
light(ob)             the sun of the macro shot, on the petal only;  shade_palm()  what the petal does to the drawn skin under it
fall(...)             tumbling-plate simulation that ends at rest exactly at a given frame
```

### poster_act.py

```text
Her part in the seven posters of S27 (作 品 第 5 . 6 号), shared by S27a_glyph.py and S27l_six.py. Poster k stands from f=2364+45*k for eleven frames.
One straight arm, the other hanging, the face square to the lens, all of it at rest from the fourth frame on: that is a mannequin that shows something. So the rules are:
  both hands do ONE thing together, elbows bent, one of them between breast and face; the second hand comes two or three frames after the first
  no rest: the first accent falls on frame 2-4, a second, smaller one on 6-8, the last frames are still on their way when the cut comes
  the head is never level: it tilts against the shoulders, and the eyes have been where the hands are before they find us
  she is an ice queen: the mouth stays shut (a trace in one corner in 品, nowhere else; the smile of the film is in S28). What she thinks is in the lids, in a glance out of the corner of the eye with the head still turned away, in a chin held high: 作 a cold blow, 品 she tastes it, 第 she takes aim, 5 from above, 6 she weighs us, 号 it is done
```

### pull.py

```text
S30, the great pull-back: every curve of the one camera move, as pure functions of the film frame (used by Blender, comp and the scale caption).
frame_width(f)  true width of the picture in metres at the distance of the subject, 0.09 m .. 1e9 m    (levels A = city, B = globe)
page_width(f)   width of the picture on the sheet of paper in millimetres                                (level C = ink, sheet, desk)
shown(f)        what the caption says: frame_width while we are in the world, then the distances between the stars, at last the sheet
```

### quill.py

```text
quill.py: how she holds the pen of light when the lens is close: between the pads of thumb and forefinger, on the side of the middle finger, the long end over the web of the thumb, the last two fingers folded under.
    pen=window.stroke('PEN',[(0,0,-.048),(0,0,0),(0,0,.12)],.0034,..); tipf=quill.hold(rig,pen); actor.write_line(..,tip=tipf(-.048),hand=quill.HAND); actor.hand('R',quill.HAND,..,free=0.)
Fitted on the shapes of the fingers (three contacts within .3 mm of a pen of 3.4 mm radius, 30 to 47 mm above its point). Change the hand and the grip has to follow.
```

### sea.py

```text
sea.py - the black sea, the upright light and the mist of the opening (S01, S03-S06).
Everything is an analytic shader: no volumes, no image textures, so a frame is noise free at 32-64 spp.
    G / X     small expression layer: X arithmetic builds Math nodes, so shaders read like formulas
    sea       mesh that follows the camera, long swell as real geometry, all waves as exact shading normals, step rings, shock front
    light_mat emission that is calm for the camera and can be stronger for reflections; vertical fibres when seen close
    card      big additive sheets: halo of the light, mist banks, beams
All times are film frames.
```

### sea27.py

```text
The sea in the montage S27 (2465-2498), three set-ups with one scene; the scripts S27g_tube, S27g_wall and S27k_calm each render one: 2465-75 the lens is shot through the tube of the wave; 2476-87 she before the wall, from behind (engraving in the finish);
2488-98 she has turned round, quite calm, and the wave stands up behind her. Surfaces: python -m fx.s27 sheets ; drops: python -m fx.s27 spray
```

### seq.py

```text
Things that shots S10-S14 share, so that the cuts between the four worlds match: the sea, the camera at the seams, falling matter, the stroke.
```

### water_fx.py

```text
Water that answers the stone: splash crowns, spray, veils pouring off the capitals, sparks. Closed-form ballistics with air drag in geometry nodes:
every point knows its start, launch velocity, drag time and birth, so any frame (and any sub-frame for motion blur) is exact and needs no simulation.
    eruption(f0,(x,y),kind='column'|'aisle'|'pylon')      lock_spark(f0,(x,y,z))      arc_spray(...)      veil(f0,parent,z)
```

### water_sim.py

```text
The sea under the growing cathedral, simulated once on a grid (numba) and handed to Blender as an image sequence:
R = height of the water in metres (linear waves, reflected by the plinths, damped to silence along her path), G = foam, B = mist lying on the water (1 = calm; pushed outwards by every eruption, drifting with the wind).
python -m blender.shots.water_sim <events.json> <outdir>    events: {"f0":470,"f1":748,"ev":[[frame,x,y,plinth_radius,strength],...],"solid":[[x,y,r,frame],...],"calm":[x0,halfwidth]}
```

### window.py

```text
THE ROSE WINDOW: the sun flower of her costume as glass. 24 slender pointed petals, long and short in turn, x 5 panes + 8 panes in the heart = 128 panes = the 128 tests of this film (tests/names.txt).
Twenty-four: the solar terms of the year (15 degrees each), the frames of one second. Petal 0 stands at the top (long), then clockwise; pane i<120 = petal i//5, ring i%5 from the centre outwards;
120-126 lie round the heart; 127 (HERO) is the upright lancet in the very middle, the cursor, and carries let_there_be_light: the light starts from the heart.
    w=rose_window('lit')                         # or 'dark', 'red', 'flaw' (127 amber, the heart red), 'one_dark' (127 amber, the heart dark) ; gain= brightness ; warmth= .7 paler .. 1.1 deeper
    w.key(i,f,amber=,red=,flash=,gain=)          # state of a pane, only the named channels are keyed (gain: .1 trace, 1 own light, 2 ablaze)
    w.turn(i,f)                                  # passed: letters ignite, amber floods the pane ; w.complete(petal,f) gold line of a full petal flashes
    w.fly(i,f,start,spin,dur)                    # the pane arrives and locks on frame f ; puffs(w,[(i,f,strength)]) dust and gold leaf at the lock
    w.view(i,dist,side,rise,look,roll)           # camera pose that reads its name (names run along the petals) -> cam_key(cam,f,*w.view(..)) ; w.at(i) centre ; w.heart(level) the eight panes of the heart
    w.root['paper']=1                            # glass on ivory paper (engraving dark, no light of its own) ; paper() the sheet with the plan, the solar terms and the number of every test
light: p=Projector(w,src,window2d.slide(levels,name),power,roll=,gain=,on=)   the window as a slide in a lamp (window2d.slides(..): a sequence of them): haze, steps, columns get its pattern
       light_her(p,amb,key)  her drawing takes it too ; sweep_her(..) a front of light runs through her ; dust(p,..) motes that light up in it ; shafts(w,d,eye) thin ivory bars of sunlight, one of them upright from the heart (never a wheel of rays)
place: hall() the cathedral, sanctuary() the round steps, screen() the upright strokes that hold the rose, haze(), sky() ; SEAT, steps_height, steps_ground, seated(actor) = S15/S16
S20:   e=drawn(objs) + drawn_world(e) + ink_lines(objs,e): the set is an ink drawing until e['front'] reaches it ; cameras((f,cam),..) hard cuts ; show(objs,(a,b),..)
S21:   write_light('light = 0',origin,right) letters as strokes of light, stroke(..), light_ink(..)
The window hangs behind the last columns, faces the nave (-Y), centre WIN, tip of a long petal WIN_R (metres). Its parts cast no shadow: the lamp carries the pattern.
```

### rose_hall.py

```text
rose_hall.py: the hall with the dead rose window and her in it. S15 and S16 build the same one, so that the cut between them stays invisible.
```

### window2d.py

```text
The rose window on paper: 24 slender pointed petals x 5 rings = 120 panes, and 8 in the heart = 128. Names, engraving atlas, glass palette, light pattern.
No bpy in here (numpy, skia, scipy). Units: R = 1 is the tip of a long petal. Petal space: x across, y outwards from the centre.
Pane i < 120: petal i//5 (0 at the top, clockwise, even = long, odd = short), ring i%5 from the centre outwards. 120-126: round the heart, clockwise from the top right.
127 = HERO, let_there_be_light: the upright lancet in the very middle, the cursor. 24 = the solar terms of the year, 15 degrees each.
```

### worlds.py

```text
The four works as reusable worlds. Each one is built from one short formula and runs on the film frame.
    flowers(...)        Vogel phyllotaxis        r = c sqrt(n),  theta = n * 137.50776 deg
    Sea(...)            sum of Gerstner waves    x = x0 - sum A_i d_i sin(phi_i),  z = sum A_i cos(phi_i),  omega_i^2 = g k_i
    ink_mountains(...)  ridged multifractal      heightfields, drawn with a brush engine (inkpaint.py)
    galaxy(...)         logarithmic spiral arms  r = a e^(b theta)
Exact parameters: docs/worlds.md. Everything is emission shaded, so a frame costs little and the same world works at night and in daylight.
```

## The heroine · `char/`

### build.py

```text
Assemble the character from char/modules/*.py and (optionally) render turnaround views against the design sheet.
blender -b --factory-startup --python-exit-code 1 --python blender/run.py -- char.build [--modules head,hair,...] [--views front,side,back,q34,q34b,face,face34,faceside] [--out DIR] [--px 900] [--spp 32] [--save file.blend] [--clay]
```

## The heroine: shading, face, acting, physics · `char/lib/`

### anim.py

```text
anim.py - poses and performances over the base bones of the heroine. Film clock: 24 fps, 128 BPM, bar(n) = 24+45*(n-1), one beat = 11.25 frames.

    from char.lib import anim, dyn
    a=anim.Actor(rig); a.place((0,0),yaw=0)
    c=a.walk([(0,0),(0,-7.9)],bar(3),bar(6))                         # one step on every beat -> frames of the foot falls
    a.raise_right_arm(bar(6),hit(6,3)); a.strike_down(hit(7))        # each returns its accent frame(s)
    a.bake(f0,f1); dyn.bake(rig,f0,f1,wind=dyn.sea_breeze())

An Actor is a stack of layers on channels. Every performance blends its layers over whatever runs below, so calls may overlap freely and nothing
ever pops: a new move starts from the pose the old one has reached. Joints break one after the other (hips, spine, chest, head / shoulder, elbow, wrist, fingers).
The root (path, heading) is keyed on the rig OBJECT, everything else on the bones. Angles are degrees about body axes:
pitch + = bend forward, roll + = lean to her left, yaw + = turn to her left. Hand targets are (out, forward, up): the same numbers work for both arms.
```

### acting.py

```text
acting.py: the keys of a performance (Stroke for a hand, Sway for the body, FaceTrack for the face). Loads outside Blender.
```

### bow.py

```text
bow.py: the bow under the hair flower, cut and sewn: black silk satin with two couched gold cords along each edge, and two ivory ribbons with a rolled hem below it.
It takes the place of the plain strips of hair.py (hairbow() is called from top.build): same names, same chains (orn_ribL, orn_ribR), same place and size.

How it is made: every ribbon is gathered into five uneven pleats at the knot. The same five valleys are cut into the shape (pleat()) and painted on the cloth (cloth()), so a drawn crease always lies in a real fold.
The knot is a short band wound round the middle; it sits below the petals and never pierces them.
```

### catmull.py

```text
smooth_path(points, n): a Catmull-Rom curve through points, resampled to equal steps. Apart from rig.py because it is also needed outside Blender (hands_geo.py).
```

### costume_fx.py

```text
costume_fx.py: the shader half of the tailor's bench (stitch.py). A material that was painted there has a relief picture; relief() remembers it, and once the rig is finished every such material gets
  OpusBump    the relief as a bumped normal: threads, cords, seams and folds answer to the light of the shot. Threads smaller than two pixels lose their relief before they can flicker
  OpusRelief  light and shade of that relief over the painted tones, a gold ramp on metal thread (alpha of the colour picture), soft contact shade where a chain or a knot rests on the cloth (vertex attribute `dk`)
and a real reflection on the metal thread only. Nothing here touches the toon group itself.
```

### dyn.py

```text
dyn.py - secondary motion. Simulates every chain of the rig (hair locks, skirt panels, capelet, ribbons, tassels) after the
body has been animated and writes the result as keyframes on the chain bones.

    ctx,rig = build.build([...]);  ... animate the base bones ...          # Ctx.finish stores the chains on the armature
    dyn.bake(rig, 0, 360, wind=dyn.sea_breeze((1,.3,0)), gain={'skirt':Gain(damp=1.5)})      # gain.py
    dyn.simulate(rig, 0, 360, dyn.Cloth(wind=..., lap=..., clear=[dyn.Lane(...)]))           # everything that can be said

Model: every chain is an elastic rod that cannot stretch, in world space, in small steps. Links longer than 36 mm are halved inside the solver (the bones of the rig stay as they are). Per step, in this order:
air and weight -> bending (implicit for the whole chain at once: a corner cannot survive a single step, the load spreads over the length sqrt(stiffness/tension)) -> cloth to cloth, body, floor -> link lengths (all links of a chain at once).
The modelled rest pose is an exact equilibrium: the part of gravity that the links cannot carry is pre-loaded into the shape, so nothing sags, yet every lock swings like a real pendulum and passes a wave down to its tip.
The shape of the body: dyn_body.npz holds one distance field per bone, taken from the model itself; only the petticoat is made of capsules. Locks touch it with their middle line and, where they are wide, with both edges.
Sheets (skirt, capelet) are surfaces: what lies outside them in the rest pose stays outside. Things worn on the chest (cravat, jabot, capelet) never sink into it and lift at most about 50 degrees; the fringe is held at the roots
only; in a fast spin the skirt opens to a wide bell. The inner loops are C (dyn_core.c, dyn_core_<version>.dll), one thread, no state: the same shot always gives the same frames.
`t` handed to the wind is film time in seconds (frame/24): the same frame always gives the same wind.
```

### gain.py

```text
gain.py: Gain, factors on damping, stiffness and weight of a group of chains, for a shot whose cloth has to behave differently.
```

### expressions.py

```text
The menu of 17 expressions in the saved model: an object with a drop-down list in the modifier tab, and a tab of its own with the face close up. It works without scripts, which Blender does not run in a file from somebody else.
Every expression is one picture painted by facedraw.py. Together they are the tiles of one image, which can be packed into the .blend; the menu moves the texture coordinates of face and lashes on to a tile and closes the lids.

    expressions.install()          # char/build.py does it before it saves
    expressions.release()          # takes it out again; blender/lib/cast.py calls it, a shot plays its own face
```

### face.py

```text
Drawn face of the heroine. Every feature is a vector drawing made with skia, so it can be painted at any resolution. No bitmap sources.

    from char.lib import face, facedraw                                                        # facedraw.py paints, face.py keeps and plays the pictures
    state     = facedraw.State(blink_l=.4, gaze_x=.3, mouth='smile')
    rgba      = facedraw.draw_face(state, px=2048)                                             # numpy uint8 (H,W,4): RGB paint, A keep mask
    rgba,glow = facedraw.draw_face(state, 2048, 'eye_l', True)                                 # one eye only, very sharp, plus its emission
    track = {'blink': face.blinks([130,190]), 'mouth': [(100,'neutral'),(150,'faint')], 'gaze_x': [(100,0),(118,.4)],
             'eye_glow': [(200,0),(230,1)], 'iris_reflection': [(0,None),(200,facedraw.sun16())]}
    face.bake_face(track, 90, 260, outdir, px=2048)                                            # whole face, one picture per changed film frame
    face.bake_face(track, 200, 260, outdir, px=4096, region='eye_l')                           # optional sharp inset for the extreme close-up, SAME folder
    face.apply_face(bpy.data.objects['head'], outdir)                                          # plays by absolute scene frame
    face.see_through(); face.set_glow(None, 4, frame=230)                                      # brows through the fringe, bloom level

Parameters (all optional, numbers are interpolated smoothly between keys):
    blink / blink_l / blink_r 0 open .. 1 closed    wide 0..1 surprise    squint 0..1    gaze_x -1..1 (+ = her left)    gaze_y -1..1 (+ = up)
    brow_raise (_l,_r) -1..1    brow_angle -1 stern .. +1 pleading    mouth neutral|faint|smile|open|ah|sad or {name:weight}    open 0..1 opens it further
    blush 0..1    eye_glow 0..1    iris_reflection None | path (may contain %04d) | uint8 RGBA    reflection opacity    reflection_size    reflection_y
    mouth_skew -1..1: one corner of the mouth higher than the other (+ her left): the smile of somebody who knows
    tear 0..1    highlight 0..1    highlight_size 1.18 (1.4 when she is small in the frame)    pupil size, 1 normal    nose 0..1
    facet 0..1 plane of light on the nose (stays bright in shadow)    facet_side 1 her left, -1 her right: the side the light comes from

Drawing space: millimetres on the unrolled front of the face. x to the viewer's right (= her LEFT, +X), y up, origin between the eyes at Z = EYE_Z.
Eye space: the same millimetres around the resting iris centre, x pointing OUTWARDS, so both eyes share one drawing.
RGB = skin and drawing in full light. A = 'keep': 0 plain skin .. 1 eyes, lashes, lines (the shader darkens those less in shadow).
```

### facedraw.py

```text
facedraw.py: the drawing of her face itself: State (everything the face shows at one moment), Lids, draw_face(). face.py decides when and at which size.
```

### flower.py

```text
Shared ornaments for the heroine: the orange sun flower (hair, brooch, skirt bows) and gold tassels.

    from char.lib import flower
    flower.sunflower(ctx, 'brooch', center=(0,-.105,1.40), normal=(0,-1,.12), radius=.036, weights='chest')

Everything is code: geometry below, small paint textures are drawn with numpy into char/tex/hair/ on first use.
```

### gait.py

```text
gait.py - how the empress walks. The phases (what happens when inside a stride) are those of real people; the amplitudes are directed.

Source of the phases: averaged gait cycles of the recordings "Neutral", "Proud" and "CrossOver" of the 100STYLE motion capture dataset
(Mason, Starke, Komura 2022, doi 10.1145/3522618, CC BY 4.0). No recorded frame is played back:
every channel is a sum of one to three cosines of the stride phase, x(phi) = m + sum A_k cos(2 pi k (phi - p_k)), phi = 0 at the left heel strike, 0.5 at the right one.

Two tempi. MARCH: one step on every beat, 128 a minute, steps of about .64 m = 1.37 m/s, the walk of the film. SLOW: one step every two beats, 64 a minute, .55 m, for a moment that is held back.
What makes MARCH a person: at this speed the shoulders turn against the hips (at the slow one they go along); the body falls on to the new foot, is caught two frames after the heel and floats over the standing leg;
it runs ahead and is held back twice a stride; the hip of the free leg drops; the knee of the hind leg gives way before the toe leaves; the free foot goes round the standing one, not through it.
What makes her an empress: long steps on one line, the hip leads the leg, the head is carried like a full glass, the chest is open, the arms swing from the shoulder and the hand comes late. Nothing pumps, nothing wags.
```

### hairlock.py

```text
What all hair of hair.py is built with: the hull of the head (`hull_n`, `on_hull`), paths of even step (`dense`, `resample`), the frame along a path (`frame`), and the locks themselves.
`Bag` collects the locks that become one object, `Style` says how a lock looks and what holds it, `Build.lock` makes one along its path. `Build.skin`: weights of a long lock on its chain.
`Build.steady_u`: the place on the chain never runs ahead of the hair, else a curl is pulled apart when it opens in the wind.
```

### hairlook.py

```text
hairlook.py - what her hair is made of: stroke maps, the painted hair shader, the ink of the hair.

The model is painted hair: a few big calm masses. Inside a mass the tone only drifts (a little darker at the root and under the neighbour,
a little lighter towards the bend), laid down in broad soft pointed strokes and one to three fine lines. One clear shade tone, one deep tone in the gaps, nothing darker than the lines. The light goes out in blue
first and in red last, so every border of light has a narrow saturated edge. The light on the crown is painted on the head: a ring of pale patches at one height of the skull (normal of the head form z = .40, the same in
all frames whatever the camera and the light do), one patch per strand, hollow on top, with pointed ends below. That holds for the front and the sides. Behind, a patch per strand would be a row of tiles across broad calm
locks: there single threads catch the light, each at its own height and of its own length (material(): silkb; long hair: h2s in hair_group, socket Fine).
The inner side of the locks beside the face is no dark lining: light from outside comes through it warm (lin, socket Glass).

strand_maps()   two pictures of combed hair, WMM x HMM millimetres, tileable, the same scale on every lock:
                A = broad soft strokes (.5 = none) | fine long lines between the strands | teeth (how far the points of a patch reach)      B = crisp wedges beside the strands | arc: 0 in the middle of a strand, 1 at its border | slow value per strand
hair_group()    node group 'OpusToonHair': same sockets and the same behaviour towards the shots as toon.group() (they patch every group called OpusToon*), plus the light of hair
material()      colour from ramps: one number 'tone' (place on the hair, stroke, depth) is looked up in a ramp for light and one for shade, so that every step in brightness is also a step in hue
ink()           the line round the hair. Where the hull dives into the lock below, hair_group draws the missing part of the line on that lock (rays towards the camera: a visible point that lies inside the hull of ANOTHER lock belongs to its line)
```

### hairsheet.py

```text
Wide sheets of hair, used by hair.py for the long hair behind her and the locks over her chest. A sheet is one thin surface as wide as several strands. Its relief is made of ridges whose crest wanders
sideways on the way down (`Ridge`, `relief`); where the hair really parts the sheet forks (`Fork`, `Branch`): the branches share the vertices of the last common ring, leave it along the same tangent and then turn, narrow
and curl on their own. Branches may fork again. The common part has the ring layout of Build.lock(), so wrap, tuck, sew and layers work on it.
Lock numbers (ha.y) drift slowly along the branches, see DRIFT: a branch knows itself, but branches side by side shade each other.
```

### hairskin.py

```text
The hair on the head as one skin. The locks are drawn one by one in hair.py; on the skull that made a cap of slices. `one` replaces everything above the places where the hair really parts by one even net of quads:
from the furrow of the parting along the flow of the hair (`LINES`, the borders between the strips) down to where a lock leaves it. There the lock grows out of the last row, vertex on vertex (`STRIPS`).
What tells the strips apart on the skull is a soft relief, every furrow with a depth of its own (`DEEP`). The form is the calmed outside of the drawn locks (`Form`), so the outline stays.
Skin and all that grows out of it are one object, hair_back; hair_fringe keeps the locks that come out from under it. Judge it in the plain solid view without subdivision, also from above.
```

### hem.py

```text
hem.py: the lower part of her skirt, lying on the floor. Off unless a shot calls it.

    from char.lib import hem
    hem.lie([(1458,0.),(1467,1.),(1488,1.),(1490,0.)])      # after shot.cast(), in any order with the baked cloth: 0 = hangs, 1 = lies

Standing, the sheets of the skirt keep their distance from each other: the lining is 3 cm inside the petticoat, the black panels 3 cm outside. On the floor "inside" is below and "outside" is above. Left like that, the lining goes through the floor,
the panels float 1 to 3 cm over the ruffle, and between the two one looks at the floor: the ruffle seems to break into loose scallops, and a panel that bends up from the floor folds over itself like a glove.
Here the sheets come together to a pile of a centimetre while they lie (shape key FLOOR, weighted by the height on the skirt, so that everything above the knee keeps its shape), pleats and gathers become shallow but stay, and what would still
be under the floor is laid on it, sheet by sheet in the right order (modifier `Floor`, after the armature). The rig stands at the origin, or give floor= and the frames in which she lies.
```

### life.py

```text
life.py - a person who stands still is never still. What anim.Actor adds to every pose so that she breathes, shifts and answers like somebody instead of being held like a statue.

The numbers are those of real people (life.npz): how strongly pelvis, ribs, head, shoulder girdle and arms swing at every frequency up to 4 Hz while somebody stands and does nothing, and how these swings hang together:
the hips go, the ribs answer, the head comes later, a shoulder follows its arm. Source: idle recordings of the 100STYLE motion capture dataset (Mason, Starke, Komura 2022, doi 10.1145/3522618, CC BY 4.0). No recorded frame is played back:
at(t) is a sum of cosines with those strengths and relations and with phases of our own, so it never repeats and is the same in every run.
Real people do not float either: they stand, shift their weight, stand again. So the time of the sum runs fast for a moment and slowly for a while (rate); its lulls and shifts are longer than a beat and never fall into step with the music.

    d=life(seed).at(frame)      # Idle: side fwd up (m)  hp hr hy  cp cr cy  np nr ny (degrees: pelvis; chest on pelvis; head on chest)  and for every side d.arm(sd): gu gf (girdle up, forward)  a1 a2 (the arm towards its elbow, across) el (elbow) sw (elbow round the arm) fx dv (hand)
```

### raise_psd.py

```text
raise_psd.py: the shoulder of a raised arm. raise_psd.npz (made from the model itself) holds, for sleeves, blouse, yoke and cape, how the cloth lies when an arm goes up; apply() hangs it on
the meshes as shape keys that follow the arm (bones x_el.L/R and x_sh.L/R: where elbow and shoulder joint are, seen from the chest). h, f, x = how far the elbow is up, forward and to her left of its place at rest, j = how far the
joint has risen (metres), t = twist of the upper arm against the shoulder.
The shapes were fitted to the first nets (raise_psd_rest.npz). A part with another net gets them by smooth interpolation (`Carry`); MAP: parts that know their old net themselves.
Weight of a key: a smooth hat over h (nodes, one key each, the last one stays) times 1, 8 f, 64 f f, 25 (j - .035) and, for sleeve and cape, cos t, sin t, 8 x. They are zero while the upper arm hangs lower than 22 degrees under the horizon.
```

### rig.py

```text
Shared rig framework for the 3D character. Blender 5.3, metres, Z up, she faces -Y, her LEFT is +X (flower side).
Design sheet px -> metres:  front(px,py)->(X,Z)   side(px,py)->(Y,Z)   back(px,py)->(X,Z)
Modules are python files in char/modules/<name>.py exposing build(ctx). They only call ctx.bone / ctx.chain / ctx.mesh.
Two views of one model, without any switch. The file opens drawn, in real time (build.py `realtime`); a view switched to solid shows clean clay, because the meshes carry the normals of their real form and what is only a line has a
display colour without opacity (`two_views`, colour type Material). What only the drawing needs, its own normals and the calm canvas of the face (attributes `dn`, `flat`), comes from the modifier `Drawn` in renders and from the
material of head and ears in the live view (face.live_normal).
`DENSE`: parts that keep the subdivision of the render in their own mesh, so that their outline is round without it.
```

### skirt_net.py

```text
Fine nets for the cloth of the skirt, laid out in the coordinates it is painted in: rows and columns run exactly along the painted trims, and gold lace, cords, bands, suns and vines stand up from the cloth where the picture has them.
```

### skirt24.py

```text
skirt24.py: spread out, her skirt is the flower she wears: twenty-four petals, never sixteen.

    from char.lib import skirt24
    skirt24.bloom()                                     # before or after the performance is baked: it is a shape of the cloth, not of the bones
    skirt24.bloom(keys=[(1450,0.),(1466,1.)])           # blended in while she kneels down

Every sheet of the skirt gets a second shape (shape key PETALS): between two petals the cloth sinks into a sharp crease, the petal arches, its hem runs out to a soft point. One division runs through all layers, so what shows
in the notch between two white petals is the black or the orange below them; the gathers of the petticoat calm down to a frill that follows the points. The creases lie where the front pleats of the design have theirs.
The division is even in the direction in which the cloth lies when the skirt is open (direction()), not in the angle round her waist. Hanging, she keeps the design: the shape is only switched on where the skirt flies or lies open.
```

### stitch.py

```text
stitch.py: the tailor's bench. Paints cloth the way it is made and lit, on float layers at texture size. A Sheet knows:
  fold()       closed by a crease on one side, fading out softly on the other, deep where the cloth is held and lost where it hangs free
  satin()      embroidered leaf or petal, thread by thread: slanted threads on both sides of a vein, a band of sheen across them, edge cord, contact shadow
  cord()       couched gold cord or silk stem: twisted strands on a round body
  braid()      flat gold lace between two edges: two cords and a herringbone
  sew()        top-stitching: every stitch a short thread between two holes, the cloth pulled in along the row
  knot()       french knots, gold beads
paint() mixes the layers to a picture for the lit (and one for the shaded) side, height() is the height map that lets the threads answer to the light of a shot.
Lengths are metres, y points up. Everything is generated, no picture is read. Densities and tones were measured on museum pieces and official models.
```

### toon.py

```text
Cel shading for Cycles (Blender 5.3): N.L ramp + ray-traced cast shadow (Raycast node) output as emission,
so she keeps drawn-looking flat colours while sitting inside real fog, water reflections and bokeh.
Light is controlled by one empty 'TOON_KEY' (its -Z axis points along the light) plus scene custom props.

The parts:
  rim light   found with a ray that passes the surface sideways: only the outer contour of a form lights up, equally wide everywhere, never every strand
  ink hulls   are pushed back along the view ray (geometry nodes, 'Push'): the contour stays, the lines inside a mass of hair or folds thin out
  tones       every material has its own half tone (width, tint), deep tone, contact shade under hems and collars, coral border on skin
  gold, satin colour ramps over the camera-space normal: the darkest brown lies right beside the brightest light
  head_axes() the axes of her head bone, for normals and shadows that belong to the head and not to the world
```

## The heroine: parts · `char/modules/`

### hair.py

```text
Hair of the heroine: crown with a parting, front panels, fringe, framing locks, long side locks, three back layers, side fans, strays, braid, single hairs, a closed shell under all of it,
and the ornament on her left (sun flower, black bow, ivory ribbon tails, gold tassel) plus drop earrings.

How it is built, in the order of a sculptor:
1 the round form. `BALL` is one solid without a corner; the OUTSIDE of all hair of the head lies on it, so the outline is one curve from every side. Panels are drawn on `dome`, the same form a little further in;
  below the ears the back hair lies on a `Curtain` through the big locks.
2 the groups. On the head every lock is a flat tapered band (`Build.lock` in hairlock.py) along a path measured on the design sheet: front() with the table FRONT, swept() with rows from `band`. `wrap` bends the whole width of a lock onto the form,
  so panels lie on each other like shingles: calm surface, few clean lines. The long hair is made of wide sheets (hairsheet.py): back() with the tables CREST, TRESS and FREE, the locks over the chest in side() with FALL, BESIDE and LOOSE.
  Each big sheet owns a dynamic chain, forks between waist and hip and ends in curls of different size; `press` keeps the order in which the bodies pass over each other.
3 the single strands: a few free ones between the bodies (FREE, LOOSE), the hair-thin ones of the fringe, `flyaways`.
4 the finish, see build(): the finished locks are brought to the ball and to each other. `puff`, `settle`, `level` make the common surface round, `comb` gives every lock of the front its own height on one calm form
  (where it faces forward it moves along y only, so the front view keeps its design), `tuck`, `atop`, `hug`, `sew` make sure that one lock lies over the other all the way and touches it, `layers` raises the crests of the
  bodies behind on the crown, hairskin.py makes one skin of all that lies on the skull, `shell` closes the head under the locks, `parting` draws the line. `hairroots`: the pointed roots one sees at the hairline when the fringe is blown open, they reach the hairline painted on the face (facedraw.HAIRLINE). Rules: the outline comes only from BALL (+ valley, bed), never from a single lock; no lock ends in the open as a blunt tube;
  the points of the fringe over the forehead do not move.
On the skull hair is rigid to `head`. Long locks use cubic B-spline weights over four links (`skin`) and chain links get shorter inside the curls: curls unroll smoothly.

Shading: char/lib/hairlook.py. What it reads from here: UV 'UV' = strand maps at true scale (metres across and along), UV 'HL' = (place across the lock 0..1, underside 1..2 | place along it),
points: ha = (place on the whole hair 0 parting .. 1 tip | random per lock | metres to the own tip), wd thinness, ph angle to the middle of the lock, mt how far it dissolves into single hairs,
rd metres from the parting, mn + mw normal of the head form (`hull_n`) and its share, ishair; corners: tone = 0 outer .. 1 deep inside, below 0 on the inner side of the locks beside the face: light comes through them (`under` in Style).

Chains (parent head):  hair_b{L,R}1..5 outer back, 1 = centre;  hair_b{L,R}6,7 side fans;  hair_m{L,R}1..3 middle;  hair_i{L,R}1..2 dark inner;
hair_s{L,R}1..2 long locks in front of the shoulders;  hair_fC/fL/fR fringe, hair_cL/cR framing locks;  hair_x1 the open loop behind her right ear;  orn_ribL/ribR, orn_tas, orn_earL/earR.
Groups: hair_back hair_mid hair_inner hair_side hair_fringe hair_stray ornament (labels only, no lateral links).
```

### hands_geo.py

```text
The form of the hands (hands.py turns it into bones, skin and materials; anim.py takes rest pose and grips from here). Runs outside Blender too.

Hands of the heroine: slender and long-fingered, with bones under the skin, soft pads and blood in the tips. One smooth skin per hand.

Shape   The left hand is an implicit surface, the right one its mirror. Every finger is a tube round one curve with an egg-shaped section of its own at every place (PROF: width, back, belly):
        the back runs straight from joint to joint, the belly swells between the creases and draws in at them, the tip tapers and turns up a little. The palm is four metacarpals, ball of the thumb,
        ball of the little finger, pads and webs; on top of it lie strokes of a sculpting brush (strokes()): tendons, knuckles, the hollow, creases.
Hand space: a = along the hand from the wrist, b = towards the thumb, c = out of the back of the hand (metres).
Finger bones '<finger>1.L' .. '3.L' (thumb index middle ring pinky; 1 = nearest the palm): local X = flexion axis, + bends towards the palm,
local Z points to the palm side. The rest pose of the bones is the hand of the design sheet; REST_CURL holds its angles, anim.HANDS the other poses.
```

### hands.py

```text
Puts the hands on the rig: finger bones and the helpers that follow them by themselves (half turns, knuckles, wrist), the skin with its blood and its painted lines, the nails, the thin ink in the webs.
```

### handnet.py

```text
The net of a hand: quads only, rings round every finger and across the palm, shot from inside onto the surface that hands_geo.py describes. The wrist is open.
surface() keeps the finished net in char/tex/hands until one of the two files changes.
```

### hands_tex.py

```text
The colour of her hands. Nothing is a photograph: blood, form and lines are laid on by code, in the resting pose, in hand space (hands_geo.py).

blood(vs,ns,fs)   soft colour at every vertex (attribute `blood`, linear factors on the skin): palest in the middle of the palm, rose at the finger tips, knuckles, pads and along the outer edge,
                  deep and red between the fingers, a cool breath over the veins of the wrist. No area stays one flat tone.
chart(vs,fs,ns)   unwraps the hand: palm (20 px/mm: it fills the picture in S29 and S30), back, wrist, five fingers, five tips -> uv per loop
lines()           the drawn lines: every one a brush stroke with its own pressure, thin and broken at the ends, and on one side of it a soft shade, because a crease is a fold and not a pencil line
paint(...)        strokes -> char/tex/hands/lines_<hash>.png (factors on the skin; white = nothing)
```

### head.py

```text
Head, ears and neck of the heroine. The skull is lofted from six measured curves over height (front profile, half width, position of the widest
point, back, and two roundness curves); nose, eye sockets and lips are gentle displacements. The face itself is drawn (char/lib/facedraw.py).
Shading uses simplified custom normals, so a cel shadow is always one clean shape; skin is transparent to its own shadow rays (`_shell`=1)
and a hidden caster inside the head throws the shadow on neck, collar and hair.
In the solid view the face is `polish`ed (no crease, no eyes, no mouth: they are drawn) and the ears are modelled (`ear_form`); every render puts both back on the canvas they were painted for.
```

### lashes.py

```text
lashes.py: eyelashes with body for the painted eyes of the heroine (objects lash_L and lash_R).

The eye stays a drawing on the skin (char/lib/facedraw.py). These two small meshes lie exactly over the painted lash band. Every point knows the place of the drawing it covers from the front and
shows that very place of the picture, so from the front nothing changes, whatever state is painted. From the side they add what a drawing on the skin cannot have: a band with thickness,
lashes that stand off, a wing that leaves the head at the far eye instead of wrapping round the temple, and a dark brush in front of the eye in profile.

    lashes.build(ctx,skin)                           # called by head.py, skin: the front of the head; ctx.finish binds everything
    lashes.set_lids(left,right,frame=None)           # closure of the lids, -1 wide open .. 0 calm .. 1 closed (facedraw.eye_pose(s,side).closure)
    lashes.wear_face(); lashes.play(lid)             # called by face.apply_face: same pictures as the face, closures of the baked track

Lids   shape keys for the closures KEYS, built from the key drawings MARGIN, TOP, WEDGE, LASH of facedraw.py (they may change; needed are 10 points of MARGIN, 10 + 2 points of TOP, 5 of WEDGE),
       linear in between, driven by the property `lid` of each object.
View   the node modifier `Lash` (first in the stack, rest pose) looks where the camera stands as seen from the head bone and moves the points, as an animator would redraw them:
       far eye     the wing swings out, the brown corner closes the white before the contour cuts it, the band ends thick. Full at 31 degrees and more
       profile     the front of the band frays into five single hairs. With the same angles as the lean of the drawing (facedraw.SIDE)
       from below, and far round on the other side: single lashes rise out of the band
       from the front everything lies flat on the skin (its height would not show), so no strand of hair is pierced and the painted wing still shines through it; the height grows as the camera turns.
```

### proxy.py

```text
Stand-in body with the same bones and the same kinds of chains as the final model, so shots and animation can start early.
```

### skirt.py

```text
Skirt of the heroine: layered floor-length skirt, swags, bands, hip ornaments, sash, back bow, boots.

Chains   group 'skirt' (ring): skirt#00..#31, 10 nodes, parent hips; #00 front, #08 her left, #16 back, #24 her right. All panels, swags,
         bands, gold chains and the stiff parts of the hip bows are skinned to them (cubic blend over four ribs).
         on the ribs (parent = rib bone): hipL_/hipR_ cloth, tail, tail2, tassel
         on the hips: sash, sash_short, sash_ribbon, sash_tassel, (sash_tassel2 hangs from sash.06), tailL/R, otailL/R, bow_endL/R, bow_oendL/R
         on the spine: bowL/R (loops of the back bow)
Meshes   sk_under, sk_flounce, sk_front, sk_blackL/R, sk_orange, sk_overL/R/B, sk_bandL/R, sk_sash, sk_tailL/R, sk_otailL/R, sk_bows, sk_goldware,
         sk_tassels, sk_orn_cloth, sk_orange_ends, sk_flowerL/R_*, sk_bootL/R, sk_soleL/R, sk_lacesL/R, sk_legL/R

Everything cloth-like is described in body coordinates (phi, z, d): phi = angle around the body (0 front, +90 her left, 180 back),
z = height, d = distance above the innermost skirt surface. All layers share the same radial ribs (chains `skirt#00..`), so whatever the
solver does to the ribs, the order of the layers never changes. Folds are real overlapping geometry on top of that.

Textures are drawn by code (skia) into char/tex/skirt by the same file:  python -m char.modules.skirt  (or automatically when they are missing).
```

### top.py

```text
Upper-body costume of the heroine, neck to hips: collar, blouse, yoke, bib, jabot, cravat, brooch, capelet, sleeves, corset, peplum, chain, knot.

Layers     everything is laid out over one torso surface (top_geo.Torso); all torso layers take their weights from wbody(rest position), so they move
           together and never cut through each other. Below z 1.12 the weights are 100 % hips (interface with the skirt: top_shape.py).
Helper bones  x_arm.L/R   turn by .50 of the upper arm   (parent clavicle): sleeve cap, yoke edge
              x_cape0..5.L/R  sit on the yoke seam where a chain of the cape begins and turn as the elbow moves, without the twist of the arm (x_sag.L/R: the point under the elbow that they look at): parents of the cape chains over the arm.
                          (one bone at the joint that copies .75 of the arm, twist included, leaves the cape 15 to 27 degrees behind a raised arm: the sleeve comes out through it)
              x_elb.L/R   turn by .50 of the forearm     (parent upper arm): elbow
              x_el, x_sh.L/R   where elbow and shoulder joint are, seen from the chest (local y up, z forward): what the shapes of a raised arm follow (char/lib/raise_psd.py)
              x_rib{k}{j}.L/R  a copy of every chain of the cape without any swing: over a raised arm the chains stay close to it (CALM)
           They are Copy Rotation / Damped Track constraints added right after ctx.finish(); nobody has to animate them, just pose the base bones.
Raised arms  skinning alone makes a stump of the sleeve cap and a plate of the cape. raise_psd hangs shape keys on sleeves, blouse, yoke, bib and cape that build a round shoulder with the cape gathered on it, from 22 degrees under the horizon
           upwards. They are stored in char/lib/raise_psd.npz and belong to the shape and the weights of these parts: a part
           whose net changes gets them carried over (raise_psd.Carry; top_relief.Before for sleeves and cape), a part whose shape changes needs NEW KEYS.
Chains     capelet#00..06 (group capelet.L, front edge -> round her left arm -> back edge), capelet#07..13 (group capelet.R, back edge -> front edge),
           cravat#0..2 (group cravat), jabot, topcord0..2 (loops at her left hip), hipcharm.
Textures   painted by code in top_tex.py from the same fold lists that shape the cloth; cached in char/tex/top (safe to delete).
```

### top_cloth.py

```text
Made-up cloth of the torso: sheets with a turned, rounded edge, trims that stand up from the cloth, and the folds of the painting as real relief. Picture and relief come from the same strokes, so they can never part.
```

### top_geo.py

```text
Geometry helpers of top.py: faces and normals of point grids, tubes, buttons, mesh builder with dense weights, fold fields, torso surface.
```

### top_paint.py

```text
What is worked on every piece of the upper body (top.py gives the shapes): where the cloth is held, how it falls, where the needle went. One function per piece. Each returns its toon material, together with the painting where the net follows what is drawn on it (`Painted`).
Rules: a fold starts where the cloth is held, is closed by a crease on one side and fades on the other, is deepest near its start and never as long as its neighbour; shade shapes are wedges, not bars;
every edge has a thickness, a light and a row of stitches.
```

### top_relief.py

```text
The same for capelet and sleeves: gathers, hems, cords and the padded suns of the net follow the painting of the piece (`top_paint.Painted`).
`Before` knows the net a part had when the shapes of the raised arm were fitted to it and carries them over to the net of today (raise_psd.MAP).
```

### top_shape.py

```text
Waist interface between top.py (corset, peplum) and the skirt. Pure numpy, no side effects. Measured from the design sheet.
th: 0 = front (-Y), +90 deg = her left (+X), 180 = back.

  waist(z)            -> half-width a, front y, back y of the SKIRT's outer cloth (pleat crests) for z in .99 .. 1.167
  waist_xyz(th,z,o)   -> point on that surface pushed outwards by o metres
Corset and peplum lie 2.5-6 mm OUTSIDE of this surface, so a skirt that stays inside `waist` never pokes through.
  band_path(side,n)   -> centre line (n,3), half-width (n,) of the long black diagonal band, side=+1 her left, -1 her right.
                         top.py lays out where it begins under the corset, right and left of the peplum (JOINT); the skirt module makes
                         the whole band from there round the hip, with one gold line 4.2 mm from each edge.
```

### top_tex.py

```text
Painter for the textures of top.py, on the tailor's bench (char/lib/stitch.py). A picture is a list of jobs (folds, cords, stitches, embroidery); it is worked twice, for the lit and for the shaded side, and once as relief.
Files are cached as char/tex/top/<name>_<hash>_{l,s,h}.png, so a build only repaints what changed. The canvas runs down (v = 0 at the top edge) in units of your own; mx, my say how many metres one unit is.
```

## The heroine: painted cloth · `char/tex/skirt/`

### skirt_boot.py

```text
The boot: cream calf leather, cut from a toe cap, a vamp, two lace panels, a tongue, a heel counter and a back strap. Every piece lies over the next one: raised edge that is worn bright, shade under it, two rows of small stitches.
The leather breaks where the foot bends: round the ankle and behind the toe cap; every break has a sharp dark line and a soft bulge beside it. u = angle round the boot, v = metres from the toe tip to the top of the shaft
```

### skirt_paint.py

```text
Painter for the skirt textures, on the tailor's bench (char/lib/stitch.py). Works in cloth space: u = metres along the hem, v = metres up from the hem.
The lowest VLOW metres (embroidery, trims) get more pixels than the plain cloth above. No image files are read, everything is made here.
Every panel gives two pictures: <name>.png = colour, with the metal thread as (1 - alpha); <name>_h.png = 16 bit relief of threads, cords, seams and folds (costume_fx.SPAN metres), read by costume_fx.relief().
```

## Water and particles · `fx/`

### core.py

```text
fx/core.py - particle spectacle for the film: tens of millions of drops, sparks or grains, moved and drawn on the GPU (NVIDIA Warp).

A picture is made like this:
  1. the drops are splatted into a box of voxels; a march towards the sun gives the shade every drop lies in (deep spray is dark, thin spray glows against the light);
  2. they are splatted into the camera's own frustum grid; the running sum along the ray gives what the drops in front already hide;
  3. every drop is drawn as a streak along its real path during the open shutter (camera move included), dimmed by 1 and 2, cut by the depth buffer of the Blender frame, blurred when out of focus.
Because of 2 the order of drawing does not matter, so nothing has to be sorted.
Output: premultiplied linear RGB + coverage, laid over the Blender render by comp/render.py:  picture = render * (1 - A) + RGB.
```

### crown.py

```text
crown.py - paints the crown of the sea (S25, S26): the great wave round the city as a plate, one picture per film frame with transparency, seen from the camera of the shot but a tenth wider.
Blender hangs the plate up behind the city (blender/shots/bigsea.py: plate()), so flags, hair, lens blur and motion blur cut it out as they cut out everything else.
How a plate is made (all on the card, NVIDIA Warp; every number is a closed formula of world time, so any frame can be painted alone):
  1 surface   the cross-sections of wave_shape.py swept along the crest line of plan25.py, folded and wrinkled; several moments of the open shutter
  2 light     rays: what the sun has to cross inside the water gives its colour (thin: green light, thick: deep blue), what stands in the way gives its shade, the sky is mirrored
  3 white     broken water as a volume: heaps of balls that fall from the lip and roll out from the foot, eaten away by noise, lit through their own depth
  4 drops     water torn off the crest by the wind, thrown up when the wave stops, curtains under the lip (engine: core.py)
python -m fx.crown proxy   once: the coarse wave for mirrors
python -m fx.crown [--frames a-b] [--only f,f] [--pct 100] [--cam FILE] [--out FOLDER] [--parts sheet,white,drops]      needs shots/S25/cam.json and shots/S26/cam.json (uv run film shot S25 --cam, S26 --cam)
```

### engrave.py

```text
engrave.py - S27, 2476-87: the wave as a print. One great wave with its white lip, drawn as an engraver cuts it: a row of lines that run with the water, over the sea, up the hollow of the wall and into the lip; white foam as clean paper with a contour;
behind her the splash, a fan of white blades. No grain, no dots: tone is only the thickness of the lines. Everything but her comes from here (her matte cuts it out), the finish prints it on paper (comp/styles.py ink, k1=1: line art outside her).
How: a ray for a third of a pixel meets the wave (wave.py) or the sea and brings back where on the water it is (X across, u along the section); a line lies on every full metre of X, doubled or halved so that lines stand equally close in the picture near and far.
python -m fx.engrave [--only f,f] [--out FOLDER]      layers -> shots/S27/fx/2476..2487.exr
```

### froth.py

```text
froth.py - broken water as a volume, for waves that stand close to the lens (S11 D, S27 K). The same idea as the white of crown.py, in a plain box and in metres:
heaps of balls -> a grid; a noise that travels with every heap eats teeth and hollows into it; it is lit through its own depth, and stands in the shade of the wave where the wave takes its sun.
    fr=Froth(lo,hi,cell,unit)                box in metres; unit: metres per step of the noise (the great wave of S25 has 1.0, a wave of 65 metres .07)
    fr.fill(cs,ds)                           balls: cs centre and radius (n,4) ; ds way since birth and density (n,4), density < 0: mist
    fr.shade(sun, lit=function(x,y,z) or None)     lit: 0..1, how much of the sun reaches a place past the wave
    a,z=fr.see(cam,f,zs,...)                 picture (H,W,4) premultiplied, linear, and where it stands
```

### gate.py

```text
gate.py: which picture a particle layer needs, and when it is there.
Alone (python -m fx.s07 ...) a layer runs after its shot and finds all frames on the disk. Inside Blender (blender/lib/layers.py) it runs beside the render, frame by frame behind it: then gate.WATCH.wait holds it until its frame is written.
```

### ocean.py

```text
ocean.py - the sea of the empire as data: square tiles that repeat in space and, after 240 frames, in time. Everything is computed here (numpy, no graphics card), nothing is painted or downloaded.
  a_%03d.exr   TILE_A metres: wind sea and a swell from the side, waves longer than 5 m.        R,G slope along x,y   B height (m)   A foam: born where the surface folds, fades within seconds
  b_%03d.exr   TILE_B metres: the short waves, 5 m down to 15 cm.                                R,G slope along x,y   B height (m)   A light on the sea floor (caustics, 1 = even light, divided by 4)
  lace.exr     TILE_L metres: the net of foam as a threshold: foam of density d covers exactly the share d of the area, thin threads first (R coarse, G fine)
  wake.exr     WAKE_L x WAKE_W metres behind a boat of 9 m at 4.6 m/s: R,G slope along and across, B turbulent foam, A crests of the bow wave
Method: Tessendorf, Simulating Ocean Water (2001/2004): random spectrum -> inverse FFT, sharpened crests by horizontal displacement, whitecaps from the Jacobian; spectrum JONSWAP (Hasselmann 1973) with the frequencies rounded to the loop;
foam as decaying "turbulent energy" (Mihelich, Tcheblokov, GDC 2019); wake: linear waves under a moving pressure with weak damping (Kelvin).
python -m fx.ocean [--force]   -> cache/ocean_<hash>/   2.3 GB, made once: 10 to 15 minutes while other jobs share the machine, less when it is free
```

### plan06.py

```text
plan06.py - score of S06 (384-473, bars 9-10), read by Blender (S06.py) and by the particle engine (s06.py). Pure numpy.
384   beat 1  the light bursts open into the sun; a ring of water leaves its foot, races outwards and is wider than the picture on 393
395   beat 2  the ring slows down and stands up: its crest cuts the sun in two, above it plain light, below it light seen through amber water
399-406       the wall fills the picture, the twenty-four rays stand behind it, bent by the water; the lip arches over her and over the lens. She does not move
406.5 beat 3  the lip comes down in front of the lens: white and gold, nothing else
411-425       the water runs off the glass, gold drops sink through the light
429   bar 10  the sea is a mirror, the whole sun and its reflection, a few last drops draw rings; 432-467 title
World: she stands at the origin, the sun hangs at (0,900,150), z up; the wave travels towards -Y and the lens.
```

### plan11.py

```text
plan11.py - score of S11 (924-1013, bars 21-22, second work: the sea), read by Blender and by the particle engine.
A 924-957  the wall: she keeps her size while the water behind her grows out of the frame (the camera falls back and the lens closes in, 34 frames)
B 958-979  the nave of water: inside the tube, she walks towards us, the lip comes down on beat 5 (969)
D 980-1013 one take of three beats: she stands before the wall and lifts her arm; on beat 7 (991.5) one upright stroke; the wave stands aside
World: she stands at the origin, the wave comes from +Y towards -Y, z up. Pure numpy.
```

### plan25.py

```text
plan25.py - score of the crown of the sea (S25, S26): one ring of water round the whole city that she calls up, holds and lets stand. Pure numpy, read by fx/crown.py (the painter of the wave) and fx/s25.py.
City centre (0,2200), her terrace 400 m above the sea. World time tau(f) stops at f2319.
Every set-up shows its own stretch of the ring. Its crest is drawn as a table in the picture: (degrees to the right of the view, radius, height, how far the crest has thrown itself forward, how many metres its head leans to the right).
Time: the wave stands up over the two beats 2184-2206 (a heavy start, fastest on beat two, a long brake), hangs, is struck again on 2229 and heaved up by both her arms from 2274 to 2284.
Between the strokes the water runs in slow motion: wave time w advances at the full rate while it is moved, at a fifth of it while she holds it.
```

### plan27.py

```text
plan27.py - the sea in the last montage (S27, 2465-2498, 16:9), three cuts of eleven frames each, read by Blender and by the particle engine.
T 2465-2475  the lens is shot through the tube of the wave, out into the sun
W 2476-2487  the wall and she before it, seen from behind (engraving in the finish)
K 2488-2498  she has turned round: her face, quite calm, while the wave stands up behind her
World as in S11: she stands at the origin, z up. T: the crest runs along X. W and K: the wave comes from +Y.
```

### s06.py

```text
s06.py - water and spray of S06 (score: plan06.py).  python -m fx.s06 sheets            surfaces of the ring for Blender -> cache/s06/ring_%04d.npz
python -m fx.s06 spray [--only f,f] [--frames a-b] [--pct 100] [--n 1.0] [--prev FOLDER with exr/] [--out FOLDER]      drops -> shots/S06/fx/%04d.exr   (needs shots/S06/cam.json: uv run film shot S06 --cam)
Before the hit everything flies with the wave: spindrift over the crest, the veil that the falling lip leaves behind, smoke at its foot. The hit: jets from the line where the lip comes down, past the lens. Then the lens is inside the foam, the foam tears open from the light outwards, water falls out of the air, slower and slower.
```

### s07.py

```text
s07.py - the water that answers the stone in S07 (474-743): crowns where the columns burst from the sea, white water at their feet, water that pours off their capitals, mist, twenty-four strings of beads round her on 654, gold sparks where arches lock. How water is drawn: splash.py.
    python -m fx.s07                                the whole shot in a few minutes: shots/S07/fxb (behind her) and shots/S07/fx (between her and the lens)
    python -m fx.s07 --only f,f | --frames a-b      some frames ; --out FOLDER  somewhere else (fx/ and fxb/ below it) ; --moments 48  pictures per open shutter ; --parts sheets,strands,drops,mist,foam,sea,sparks,front
Needs the Blender frames (their depth and the picture that the water bends), shots/S07/cam.json and shots/S07/events.json (uv run film shot S07 --cam). She is not in this layer: it is made as if she were not there; comp/film.py layer() lays it behind her with her own matte.
```

### s11.py

```text
s11.py - water and spray of S11. python -m fx.s11 sheets A [--frames a-b]   surfaces for Blender -> cache/s11/<cut>/{wave,near}_%04d.npz
python -m fx.s11 spray A [--frames a-b] [--pct 100] [--n 1.0]   drops -> shots/S11/fx/%04d.exr (needs the Blender frame for its depth, else draws without)
```

### s24.py

```text
s24.py - the sea opens in front of the lens (S24, frames 2083-2136): one gust runs up the grand canal 115 m ahead of the camera, at 129 m a beat, so that it stands in a gate on every beat, and throws the water up on both sides.
Four states of water, as in nature: SHEET (a film that thins, tears into a net) -> LIGAMENTS (the threads of that net, fingers on the crest) -> BEADS (ballistic drops) -> MIST (carried by the air). Bursts where the gust hits the foot of a gate and the stairs.
Everything is a closed formula of (place on the canal, age): no simulation, any frame can be made alone, nothing flickers.
python -m fx.s24 [--only f,f] [--frames 2083-2136] [--pct 100] [--n 1.0] [--prev FOLDER with exr/ of a preview] [--out FOLDER]      needs shots/S24/cam.json (uv run film shot S24 --cam)
```

### s25.py

```text
python -m fx.s25 spray [--frames a-b] [--only f,f] [--pct 100] [--n 1.0] [--prev] [--out FOLDER]: the drops that hang round her on the last beat of S25 and while the world stands still (S26), f2307-2363. The great wave itself, its foam, spray and mist are painted by fx/crown.py and hang in the picture
as a plate behind the city; so the layers of 2184-2306 are written empty
```

### s27.py

```text
s27.py - water and spray of the sea cuts in the last montage.  python -m fx.s27 sheets [T W K] | spray [T W K] [--pct 100] [--n 1.0] [--only f,f] [--prev FOLDER_WITH_exr] [--out FOLDER]
```

### splash.py

```text
splash.py - water thrown up by something that breaks the surface, drawn as WATER: not as dust, not as ice. Used by s07.py.
As in photographs of big splashes against the sun: at the foot white water that rolls, above it a sheet that tears into a net of round holes and bent threads, at its upper end and further out strands, crumbs and drops of every size, fewer and fewer. No straight line, no point.
How it is made
  * every bit of water keeps the velocity with which it left (Yarin and Weiss 1995 for the crown): its place is a closed formula of (direction, moment it left, now). No simulation, any frame can be made alone, nothing flickers, one command makes the whole shot in minutes. The source beats and sways (place(): waves, sway),
    so the sheet rises in rolls, its tongues bend, and after the top it falls outwards
  * the sheets are real surfaces (0.1 to 0.4 million triangles each), drawn by the graphics card (OpenGL) once for each of many moments of the open shutter. The film is as thick as its stretching leaves it: thin film lets the picture behind it through and bends it, threads are little rods of glass, white water glows where it is thin and goes dark where it is deep
  * the holes are round cells in SPACE, cut by the sheet in the shape it has when it tears (patt()). Laid out along the way of the water they would be drawn out into needles and look like ice
  * strands (struct Sr) are bent threads that bead and break unevenly ; drops (struct Dr) come in clusters that open into clouds, never in rows ; a big one is an uneven clump, not a ball ; out of focus each is a disc of light
  * the foot (foam()) is a volume of billows that shades itself ; mist (fog()) stays low ; the sea mirrors all of it, broken by its ripples (mirror())
Output like the other layers: premultiplied linear RGB + coverage.  picture = render * (1 - A) + RGB
```

### veil.py

```text
veil.py - the curtain that falls from the lip of a great wave. From its edge hang strands of water: every strand is the way of the water that has left one place of the edge during the last frames, so it is anchored at the lip, swings, gets thinner and breaks into beads.
Closed formula of (strand, age): any frame alone, nothing flickers.   v=Strands(...); places,velocities,radii,opacities=v.at(surface,breaker,f)   surface(f) -> points of the wave (grid of the Breaker) at film frame f
```

### wave.py

```text
fx/wave.py - a breaking wave as a surface: cross-sections of wave_shape.py swept along the crest line, with water that streams up the face and out into the lip.
Breaker.sheet(f) -> positions and attributes of a grid (laterally x along the profile) for film frame f; dump() writes them for Blender (blender/lib/stream.py reads them).
World: the crest runs along X, the wave travels towards -Y, z up. Lateral functions of X (numpy arrays) say how high the wave is, how far it has broken and where the crest line lies.
```

### wave_shape.py

```text
The cross-section of a plunging breaker in five stages, in units of the wave height. x points where the wave goes, z up.
20 control points with fixed meaning: B0-B4 back, C crest, T1-T3 top of the lip, L tip, R1-R3 roof of the tube, F1-F4 face, G1-G3 water in front.
The lip between .6 and 1 follows thrown water: every particle of it is a stone in free fall, z = z0 + w t - g t^2 / 2.
```

## Finishing · `comp/`

### cues.py

```text
Captions: every word with its frames. FACT lines are sourced in docs/facts.md.
```

### engine.py

```text
GPU finishing engine (moderngl). Linear Rec.709 in, display sRGB out.
  at the size of the render   brush (anisotropic Kuwahara that gives fine detail back) -> seat (light wrap, coloured ink, ambient in her shadows, contact shade, air by depth) -> style
  at the size of the film     move (shake, zoom, smear) -> acutance, local contrast, burn -> glow (many scales, coloured), halation, streak, dust, diffusion -> vignette -> film curve
                              -> print (dense shadows, pale lights, orange kept for her, hue of shadows and lights) -> flash/invert/fade -> lettering -> grain (density, size mix, three layers)
process(frame, p): frame is a Frame (colour, matte of the heroine, depth: what read_exr reads), p a Finish (options.py). The other effects are 0 there, so Finish(paint=0,bloom=0,hal=0,ca=0,grain=0,vig=0) is the bare picture; comp/looks.py switches them on.
All radii are given for a film 1920 wide and grow with the width. The shaders are in shaders.py.
```

### film.py

```text
The cut: which shot supplies which film frame, plus finishing automation (impacts, fades, flashes).
```

### finale_text.py

```text
Lettering of the ending (S31, S32): title drawn stroke by stroke in ink on the sheet, signature and seal, the small picture that runs backwards into its own source code,
credits, last line. Everything is placed in sheet millimetres through finale.homography(), so it lies in the perspective of the rendered page.
```

### ghosts.py

```text
S09, one movement in seven ways of drawing: whenever the way of drawing changes, the last picture of the old one stays behind, slides out to the side and pushes the older ones farther away.
When she comes to rest (f833) all seven stand side by side, the finished one in the middle. Everything is made of the frames of the shot itself.
layer(engine,f) -> premultiplied RGBA (H,W,4) uint8 to be laid behind her, or None
```

### look.py

```text
Preview: push shot EXRs through the finishing look. python -m comp.look S07 --dir D --frames 480,520 [--sheet] [--raw]
```

### looks.py

```text
Per-shot finishing looks. LOOK[shot] = a Finish (options.py), or a function that gives one for a film frame; params(shot, f) asks it. A family of looks is a class with other defaults, a shot changes single values: Sea(con=1.12).
The film has one stock (Film: curve, grain, ink, how she sits in the light) and five printing lights, one per part:
  Sea    S01-S06          ink black and one warm light; the dark is cold blue-green, nothing but her hair has a colour
  Amber, Night  S07-S08, S20b-S23  haze of amber; the dark leans to aubergine, so gold and stone do not drown in brown
  works  S10-S14          four worlds, one dominant each: wine, indigo-teal, paper, night blue
  Ash / Paper  S09, S12, S15-S20a, S31-S32   drained slate against warm glass; ivory paper lit from one side
  Day    S24-S30          golden daylight, blue-violet shade, air between the towers; the roofs step back to terracotta, she keeps the orange
```

### options.py

```text
Finish: every number the finishing knows, with the value that does nothing or little. Drawing: colours and measures of a drawn style.
```

### poster.py

```text
python -m comp.poster OUT --src NAME [--w 1600] [--clean]: cover picture from shots/NAME (or its preview with --prev) with the title
```

### render.py

```text
Final assembly. python -m comp.render --range a-b --out seg.mkv [--size 1920x1080] [--prev] [--noguard] [--h264]  |  python -m comp.render --all [--jobs 4]
The size is 1920x1080 unless --size says otherwise; --size 3840x2160 (with 4K sources) makes a 4K master. --prev: preview frames of shots/_prev where the final ones are missing
```

### script_text.py

```text
All lettering of the film: overlay(f) -> (over, behind), each premultiplied RGBA uint8 or None. draw_over(c,f) and draw_behind(c,f) call the cues one after the other: OVER and BEHIND of cues.py, the ending of finale_text.py, the counter (type.hud).
A new caption is a function (canvas, frame) in one of these lists. 'behind' is composited behind the heroine (needs her matte).
```

### shaders.py

```text
The shaders of engine.py, one per step; PROGRAMS names them.
```

### steady.py

```text
python -m comp.steady SHOT[:a-b] ... [--r 5] [--jobs 8] [--force]: takes the boiling out of what stands still. A path tracer with few samples gives every frame its own noise and the denoiser turns it into blotches that
crawl over stone. The camera of every frame is known (shots/<id>/cam.json) and so is the depth of every pixel: a point of a pillar is looked up in the
frames before and after, exactly where it stood there, and the readings are averaged. Not averaged: she (matte), whatever moves or changes its light (the readings then differ by more than noise), what was hidden in the
other frame (depth), and across a cut. Writes shots/<id>/st/%04d.exr (colour only); comp/film.py takes it instead of the colour of the render as long as it is newer than the render.
Two guards against dots (a single wrong depth would fetch colour from the wrong place): the place is looked up with the depth of the neighbourhood, and what is fetched may not leave the range of colours
that the render shows right there by more than noise. --to st2: writes into another folder.
```

### styles.py

```text
Art-style passes for the finishing engine. Each takes the finished-colour linear picture (+ heroine matte + optional extra passes) and redraws it.
ink with k1=1: what is not her is line art already (fx/engrave.py), it is printed as it is.
SRC[name] is the shader; Engine.style() draws it, with the colours and measures of a Drawing (options.py)
```

### type.py

```text
Setting type with skia at master size: fonts, lines, formulas, the written line, the counter in the lower bar. Every caption is written by the upright cursor, the motif of the film.
```

## Tests · `tests/`

### conftest.py

```text
pytest glue: starts the instruments, and carries what every pane has measured into its report.
```

### evidence.py

```text
The instruments of the 128 panes.

Everything the tests know is measured here, once, and kept in tests/.cache under the hash of what it was measured from.
Nothing in this file decides whether the film is good. It only reports what is there; test_film.py judges.

    probe()      container, streams, colour tags       ffprobe, and our own reader for the mp4 boxes
    sight()      every frame of the picture            one ffmpeg pass: 96x54 colour and luma, row profile, histogram, edges, changes
      .full      code values of some frames            the same pass at full size, untouched Y'CbCr
      .read      what a viewer can really read         offline text recognition on the finished picture (CPU)
    sound()      the sound track against the music     EBU R 128 loudness, delay, gain, residual, envelopes
    letters()    every word of the film                the film's own lettering code, run by replay.py
    renders()    the EXR files of all shots            our own header reader for every file, pixels for a sample
    formulas()   the four worlds, the glass            the code of the shots, run by worlds.py
    code()       the scripts that draw the film        parsed, never run

What it relies on in the project: the shot table of docs/FILM_BIBLE.md; comp/film.py SHOTS; blender/shots/cathedral.py TIMELINE; shots/<shot>/<frame>.exr with the header Blender writes (a composite is
traced to its parts in shots/<shot>/_*/); shots/*/count.json and scale.json for the numbers the film counts itself.

Environment:  FILM=<file.mp4>  OPUS_ROOT=<project>  BGM=<music>  OPUS_CACHE=<folder>  EXR_STEP=<n> (look into the pixels of every nth render)
```

### clock.py

```text
The clock of the film, 128 BPM at 24 frames per second, for the tests and their processes.
```

### records.py

```text
What the instruments measure, as records with fixed fields. The processes of evidence.py hand them over as files.
```

### replay.py

```text
A process of evidence.py: runs the lettering (comp/script_text.py) for every nth frame on a canvas without pixels and writes down every glyph it was asked for.
Letters are drawn with canvas.drawString, very large full stops with drawCircle.

    python -m tests.replay out.pkl 0 8
```

### worlds.py

```text
A process of evidence.py: imports the code of the four worlds and of the window with silent stand-ins for Blender, calls its formulas and measures what they really do:
blender/shots/worlds.py (vogel, spiral_theta), inkpaint.py (ridged) and window2d.py (names, N, RINGS, HERO_I), with S10.C, the sea of S11 (fx/plan11.py, wave.py, core.py), inkpaint.SCROLL['main'], seq.GAL.

    python -m tests.worlds out.pkl
```

### run.py

```text
Runs the 128 tests of the film and says what every pane of the window looks like.

    python -m tests.run                          the finished film, out/light-equals-one_1080p.mp4
    python -m tests.run other.mp4                another file            (same as FILM=other.mp4)
    python -m tests.run -k "light or music"      only some of the panes
    python -m tests.run --names                  write tests/names.txt and tests/names.json again from test_film.py

Writes tests/report.json (every pane: outcome, what it measured, why it is red) and tests/report.txt (the same, to be read).
Returns 0 when every pane is lit. Works with any Python: it changes to the project's own .venv by itself.
```

### test_film.py

```text
作品第 5.6 号 · Op. 5.6

The rose window of the cathedral has 24 petals of 5 panes, and 8 panes in its heart: 128 panes, 128 tests, 128 beats per minute.
Every pane is engraved with the name of one of the tests below, in the order of this file: first the petals, clockwise from the top one and each from the
centre outwards, then the heart, and in the very middle the last test of all. Every one of them runs against the finished film.

A pane never passes because we say so. It measures, notes what it saw, and compares that with what the script promises:
docs/FILM_BIBLE.md (clock, shots, look), docs/facts.md (dates, claims), docs/worlds.md (formulas), WCAG 2.2 (flash safety), the Netflix timed-text rules (reading time).
If something it needs does not exist, it stays red. Nothing is skipped.

    python -m tests.run                             all 128, tests/report.json and a summary
    FILM=other.mp4 python -m tests.run -k light     another film, some of the panes
```

## Tools · `tools/`

### cli.py

```text
The commands behind `uv run film`, `uv run lint` and `uv run fix`. Every command starts a script of its own; `uv run film` alone lists them.
```

### journal.py

```text
Lines with the time of day that also stay in shots/_log (finish.log, render.log).
```

### prepare.py

```text
Everything that has to be there before the first frame can be rendered: the heroine, the sky, the clouds, the sea, camera tables, the great wave. tools/render_film.py calls it; alone: uv run film prepare [--plan] [--only sky,clouds]
Each step is done once and again only when one of its source files has changed (cache/prepared/<step>.txt).
```

### deliver.py

```text
Master + upload files. python -m tools.deliver [--hd] [--master] [--share] [--audio]
--hd: out/light-equals-one_1080p.mp4 (or the file named in the environment variable FILM)  1920x1080, crf 13
  (rate limit as high as for 4K: with 60M the sea before the stars uses up the buffer, and the encoder rings around the stars at f1121-1123)
out/light-equals-one_master.mp4   4K H.264 High 8-bit 4:2:0, crf 14, AAC 320k 48 kHz
Between f1104 and f1194 (stars on black) luma goes in at 17 or more: next to a star the encoder undershoots by a few codes, and 16 leaves no room for that. Everywhere else black is 16.
out/light-equals-one_share.mp4  light 1080p copy for sharing
```

### finish.py

```text
finish.py: from finished frames to the tested film, every picture worked out once.
    python -m tools.finish                 only what is out of date: steady stones -> plates -> flash guard -> film -> 128 tests
    python -m tools.finish plates [--frames a-b | --only f,f] [--check]    only the plates (--check: say which are out of date, do nothing)
    python -m tools.finish ahead           while other shots still render: steady stones and plates of the shots that are complete. Takes a place on the card like any job, as often as you like
    python -m tools.finish film            only guard, film and tests, from the plates that are there
    --gentle     solve the flash guard from the gentle start (after many new frames), else from the last solution ; --reset a-b,a-b: forget the old solution in these frames
    FILM=out/name.mp4 in front: another file than out/light-equals-one_1080p.mp4
    --no-tests ; --jobs 14 (processes that read and layer frames) ; --gl 3 (processes that finish them on the card) ; --force: all plates anew
A plate (out/plates/%04d.npz) is one frame as comp/render.py finishes it, before the flash guard: the picture without lettering, the lettering, and the picture with the lettering under the grain (only where letters are).
The guard needs all pictures small, the film needs them once more with the guard on top: with the plates no frame is read, layered and finished twice for that. A plate stays good as long as none of its files changes:
the render, its steadied colour, its particle layers, the finishing code (comp/), for a few frames also neighbours.
```

### flashblock.py

```text
python -m tools.flashblock: does any connected area as large as a quarter of a 10 degree field flash as a whole more than three times in a second?
```

### flashfix.py

```text
python -m tools.flashfix [--write] [--th .092] [--start guard.npz] [--reset a-b,a-b]: makes comp/guard.npz from the unguarded film (shots/_log/raw/P.npy and O.npy, small pictures and lettering, written by tools/finish.py).
Wherever a connected area turns more than six times in 24 frames (more than three flashes a second, WCAG 2.2; measure: tools/flashblock.py), only the SMALLEST swing of that series is
flattened, just enough that it no longer counts, by a soft local gain on the few frames of that swing. Bright sides are lowered rather than dark sides raised, so nothing burns out.
The gain is laid exactly as in comp/render.py: gain -> lettering. --start: begin with this gain, --reset: but with none in these frames,
--residual: what the encoded film measured differently from this model (frames, 18, 32), added to the model for the last touch.
```

### horizon.py

```text
S20 1791-1793: the paper on the floor burns away from the window outwards; three kilometres away, at the horizon, it is still paper when the sky above is already night, which leaves a bright line one pixel high.
Beyond 1.2 km the ground takes the colour of the sky right above it. Run after S20 has been rendered: python -m tools.horizon
```

### render_film.py

```text
render_film.py: one command from changed files to the tested film.
    python -m tools.render_film --plan          what is out of date and why, nothing is started
    python -m tools.render_film                 render it (frames, their particle layers, the picture at the end), then tools/finish.py (steady stones, flash guard, film, 128 tests)
    python -m tools.render_film --all           every frame of the film anew
    --only S07,S16        these shots or scripts ; --her: only frames in which she is ; --no-finish ; --jobs 4 (processes: two have a place on the card, the others prepare their scene meanwhile)
    --accept              the frames that are there belong to the files as they are now (after a change that touches no picture)
Out of date is a frame that is missing, or whose note (shots/<ID>/made.txt, written here when its process is through) names other sources than the files have now: blender/lib/sources.py. Frames without a note (rendered by hand) count as good unless they are missing:
after such a render run --accept once, or changes to its files are not noticed.
Can be broken off and started again at any time: a frame that is done stays done. Old frames are moved to shots/_before/<time>/ right before their process starts, never deleted. Log: shots/_log/render.log, per process shots/_log/<script>_<frames>.log.
```

### stale.py

```text
Is everything there for the finish? No frame missing, no water layer missing or older than its frame, no steadied stone older than its frame. tools/finish.py asks it before it starts.
```

### style.py

```text
style.py: checks the rules of CODE_STYLE.md that ruff does not know. Part of `uv run lint`.
```

## Measuring the music · `tools/music/`

### beatgrid.py

```text
python -m tools.music.beatgrid AUDIO audio/grid.npy: tempo and first beat, by laying a comb over the onsets.
```

### stems.py

```text
python -m tools.music.stems AUDIO.wav audio/stems [--device cpu]: drums, bass, vocals and the rest, with Demucs as a program of its own (uvx).
```

### drive.py

```text
python -m tools.music.drive audio: reads audio/stems, writes audio/drive.json. Per-film-frame audio drive data. Film time = audio time + 0.0625 s (so bar 1 beat 1 = frame 24).
```
