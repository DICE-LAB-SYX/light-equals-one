# 《作品第 5.6 号》 · Op. 5.6 — shot list

134 s, 24 fps, 3219 frames (0-3218). Music: Lunak《Imperial Ambition / 帝国野心》, 128.000 BPM, delayed by 0.0625 s so that **bar n starts exactly at frame 24+45*(n-1)**; one beat = 11.25 frames.
Rule of the film: every image is made by code (Blender geometry, shaders, simulation, vector drawing). No video model, no output of an image model on the screen.

## Idea
*Opus* is Latin for "a work". A cursor of light, one upright stroke ｜, is where every work begins. She meets it on a black sea, it opens into a sun, she raises a city with it, finds one flaw, **tears it down by her own decision**, and builds it again, right this time. At the end the whole city turns out to stand on one sheet of paper, and the cursor blinks, waiting for the viewer.
The "ambition" in the title of the music is not territory. It is to finish a great work.

**One motif carries everything: the upright stroke ｜.** cursor → monolith → ray of the sun → column → lance of light → baton and pen → lead line in the window → cursor again.
She is calm, dignified, precise, never a victim, never rescued. The only smile of the film is in bar 60 (S28).

## The number 24
Sun 24 rays, flower 24 petals (twelve long and twelve short, alternating), window 24 petals x 5 panes + 8 panes in the heart = 128, city 24 districts (`SUN_N` in `blender/lib/kit.py`). Twenty-four solar terms (二十四节气) make a year, twenty-four frames a second of film.
Sixteen is avoided on purpose: sixteen rays read as the Rising Sun flag, sixteen round petals as an imperial seal. For the same reason rays are thin bars of unequal length and never run to the edge of the picture, petals are slender and pointed, and there is no red disc on white.

## Clock
bar: frame — 1:24 3:114 5:204 7:294 9:384 11:474 13:564 15:654 17:744 19:834 21:924 23:1014 25:1104 27:1194 29:1284 31:1374 33:1464 35:1554 37:1644 39:1734 41:1824 43:1914 45:2004 47:2094 49:2184 51:2274 53:2364 55:2454 57:2544 59:2634 61:2724 63:2814 65:2904 67:2994 69:3084 71:3174 end 3218
Main riff inside a bar: beats **1, 1.75, 2.5, 3, 4, 4.5** = +0, +8, +17, +22, +34, +39 frames. Kick on every beat in the drops: +0 +11 +22 +34. Claps and snare on 2 and 4.
Bars without kick (one image is held): 18, 26, 52, 60, 68. Booms: bar 9 and bar 43. Drops: bar 11 (f474) and bar 45 (f2004). Final hit: bar 69 (f3084).
`audio/drive.json` has per-frame envelopes (kick, snare, hat, bass, lead, vox, full) and onset times.

## Frame and look
Up to f2003 the picture is 2.39:1; from the second drop (f2004) on it is 16:9. The opening of the frame is part of the hit.
Graphic and painterly, not photoreal: few colours, big readable silhouettes, deep haze, strong back light. She is cel-shaded with ink lines and keeps her own colours; the world around her has no ink lines and gets a light paint filter in the finish.
Ink black and one white light → amber haze, ivory, gold → four worlds of one dominant colour each → drained grey ivory → ink lines on paper, colour returns step by step → full daylight → gold to ivory paper.

## Shots
| id | frames | bars | what happens |
|---|---|---|---|
| **S01** 光标 | 0-113 | 1-2 | Black. A thin upright line of light blinks with the claps. Then its reflection: there is a sea. Then a tiny figure in front of it: the line is 300 m tall. |
| **S02** 睁眼 | 114-158 | 3 | One eye, closed. It opens at **exactly f134 (= 00:05.60)**. In the iris stands the reflection of the upright light. |
| **S03** 踏海 | 159-248 | 4-5 | She walks on the black water, every step on a beat sends out a ring of light. |
| **S04** 六碑 | 249-338 | 6-7 | Six tall steles of light ignite one after another on the six riff hits: the six Opus releases of 2026 with their dates. The last is by far the tallest. |
| **S05** 触光 | 339-383 | 8 | She stands before the wall of light and touches it; ripples run through the light. |
| **S06** 日轮 | 384-473 | 9-10 | The monolith fans out into the sun. A ring wave crosses the sea and breaks over the lens; behind it the water is a mirror, and she has not moved. |
| **S07** 筑城 | 474-743 | 11-16 | **The long take, 270 frames, no cut.** She walks towards the sun, one step on every beat. With every kick stone breaks out of the sea, arches lock on the claps, banners drop on the bar lines, until the wall-less cathedral stands round the small walking figure, the sun as its rose window. |
| **S08** 细部 | 744-788 | 17 | Six details on the six riff hits, and the words 以一竖，立一城. |
| **S09** 一式七相 | 789-833 | 18 | One unbroken movement while the drawing style changes seven times: wireframe, clay, ink, print, pixels, watercolour, final. |
| **S10** 花 | 834-923 | 19-20 | First work. Phyllotaxis, r = c·√n, θ = n·137.508°. One seed falls on the water, flowers of light spread to the horizon. |
| **S11** 海 | 924-1013 | 21-22 | Second work. Waves tall as cathedrals; one upright stroke, and the wave stands aside for her. |
| **S12** 山 | 1014-1103 | 23-24 | Third work. Ridged multifractal noise. She draws one stroke, ink mountains rise out of it, range behind range. |
| **S13** 星 | 1104-1148 | 25 | Fourth work. Logarithmic spiral arms. A galaxy of gold dust turns with her baton. |
| **S14** 归一 | 1149-1193 | 26 | Everything falls into one upright stroke that she holds. Silence. |
| **S15** 裂 | 1194-1283 | 27-28 | The rose window from inside: 128 panes, 127 glow amber, one is dead. |
| **S16** 推翻 | 1284-1418 | 29-31 | She stands up, takes hold of a thread of light, and pulls. She takes the cathedral down herself. Slow, quiet, beautiful. |
| **S17** 白 | 1419-1553 | 32-34 | White emptiness. She kneels, picks up the cursor, now as small as a pen, and begins to write. |
| **S18** 重写 | 1554-1643 | 35-36 | Ink lines race over the paper: the plan of the cathedral; the lines stand up around her. |
| **S19** 万灯 | 1644-1733 | 37-38 | Help comes: thousands of cloaked bearers, each with a light, walk in step with the beat and gather into one gigantic upright stroke. |
| **S20** 验 | 1734-1823 | 39-40 | The window is put together. Each pane is engraved with the name of a real test of this film (`tests/names.txt`), and one after another turns amber. |
| **S21** 一行 | 1824-1913 | 41-42 | One pane stays dark: test_frame_1914_let_there_be_light. She looks, and changes one line: `light = 0` → `light = 1`. |
| **S22** 有光 | 1914-1958 | 43 | f1914 is pure white. Out of the white the whole window ignites, beams roll through the nave. |
| **S23** 光至 | 1959-2003 | 44 | The light reaches her. |
| **S24** 城 | 2004-2183 | 45-48 | The frame opens to 16:9, full colour. One take: over the finished city, down between towers and banners, along the water through the gates, up to the terrace where she stands. |
| **S25** 指挥 | 2184-2318 | 49-51 | She conducts on the terrace, a real 4/4 pattern, and the world answers. |
| **S26** 静 | 2319-2363 | 52 | Baton at the top of the stroke. Everything stands still, only the camera travels round her. |
| **S27** 万象 | 2364-2678 | 53-59 | Montage, one cut per beat. The seven downbeats spell the title: 作 品 第 5 . 6 号. |
| **S28** 微笑 | 2679-2723 | 60 | She lowers the baton. For the first time she smiles, a little. |
| **S29** 一瓣 | 2724-2768 | 61 | Ivory emptiness. One orange petal falls. |
| **S30** 一页 | 2769-3038 | 62-67 | The pull-back, 11 s without a cut: petal, her palm, the terrace, the city, clouds, the curve of the world, stars, and all of it is a drawing on one sheet of music paper. |
| **S31** 题 | 3039-3083 | 68 | The sheet. The cursor stands beside the title. |
| **S32** 尾 | 3084-3218 | 69-71 | The title locks. Under it a frame of S07 runs backwards: final, ink, clay, wireframe, code. Credits. At the end only the cursor blinks. |

## World layout (S01-S08, S15-S16, S21-S24)
Sea level z=0. She walks along +Y, starting near the origin. The closed cursor is a bar 26 m wide, 5 m deep and 300 m tall, base centre (0,900,0); it is really 12 full bars that all go through (0,900,150), and fanning them out gives the 24 rays. The sun hangs there for the rest of the film and is the rose window of the cathedral.
The nave lies along Y: 13 bays of 15 m from y=26, clear width 26 m, columns 44 m high, pointed vault to about 62 m, no walls, black mirror water as floor.
