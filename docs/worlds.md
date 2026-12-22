# 四件作品的公式 · The four works, exactly as they are computed

Everything below is what the code really evaluates (`blender/shots/worlds.py`, `seq.py`, `inkpaint.py`). Lengths in metres, angles in degrees or radians as written, `f` = film frame, `t = f/24` s, `n = 0,1,2,…`.
The **caption** lines are the strings that appear in the film.

## 1. 花 · Vogel's phyllotaxis (S10, f834–923; S27)
**caption:** `r = c·√n   θ = n·137.508°`
- `r = c √n`, `θ = n γ + φ₀`, golden angle `γ = π(3−√5) = 137.50776405°`, `c = 0.62 m`, `φ₀ = 90° − γ` (so flower 1 lies behind the seed: she stands on it).
- Number of flowers in S10: **380 000** (radius 382 m). Flower size 0.66, spacing ≈ 1.9 c.
- Birth (bud breaks the water): n = 0 at f836, 1 at f846.5, 2 at f851.5, 3 at f863.5, 4–5 at f869; each bursts open about five frames later, on the riff. Then the front `N(f)` (log-linear between): 6@872, 21@876, 80@880, 130@882.5, 340@885, 700@890, 1 700@893.5, 2 900@896.5, 10 000@900, 70 000@907, 200 000@910, 380 000@914.
- Spiral arms are not drawn, they appear. Arms of family m (a Fibonacci number) dominate near `n ≈ m²/5.62`: **13 arms** at r ≈ 3.4 m, **21** at 5.5 m, **34** at 8.9 m, 55 at 14 m, 89 at 23 m, 144 at 38 m. The tint of a flower follows its arm: `(n·F(k−2)) mod F(k)`.
- The end (f897–923, `flora_field.py`): five rings of wind leave her feet at f897, 901.25, 906.9, 911.6 and 916.2, radius `1.2 a + 0.1 a²` metres after `a` frames. Up to f910 a flower beyond about 45 m is one grain of light; from f911 all of them open to their full size (`flora_wave.py`). From f912 the field rears up into the wave of S11 before it is water: same cross-section, crest line and stage of breaking (read from `plan11.py`, f924), 20 m high on the left, 58 m on the right; a flower keeps its distance from its neighbours along the surface.
- Each flower has **24 slender petals** (twelve long, twelve short, alternating; the 24 solar terms) and 24 bloom stages. Its heart is a small golden-angle head of its own (109 seeds, same formula).

## 2. 海 · a plunging breaker, and the swell she stands on (S11, f924–1013; S06, S25–S27 use the same engine)
**caption:** `x = x₀ − Σ Aᵢ dᵢ sin φᵢ   ωᵢ² = g kᵢ   z = z₀ + w t − g t²/2`   ·   *a wave that breaks, 34,000,000 drops in free fall*
Code: `fx/wave_shape.py`, `fx/wave.py`, `fx/plan11.py`, `fx/s11.py`, `fx/core.py` (NVIDIA Warp, own particle renderer), surface in Blender through `blender/lib/stream.py`.
- **The breaker**: one cross-section in five stages (swell, steep face, first lip, falling lip, touch-down), 20 control points each, interpolated in time and swept along the crest line; height 66 m (cut A), 40 m (B), 64 m (D). From stage .6 on the lip follows thrown water: every point of it is a stone in free fall, `z = z₀ + w t − g t²/2` with g = 9.81 m/s². On the surface run streaks, fingers and veins of noise that travel with the water up the face and out into the lip.
- **The swell around her**: seven Gerstner waves, `φᵢ = kᵢ (d̂ᵢ·x₀) − ωᵢ t + pᵢ`, `kᵢ = 2π/λᵢ`, `ωᵢ = √(g kᵢ)`; amplitude/length in metres: 0.62/38, 0.40/24, 0.26/15, 0.15/8.6, 0.09/5.1, 0.055/3.0, 0.035/1.9 (`COMPS` in `fx/plan11.py`, cuts A and D; cut B has four small ones: 0.10/9, 0.07/5.6, 0.045/3.3, 0.03/2.1). Near her the swell is calmed, so that she stands on still water. Real time, no slow motion.
- **The drops**: cut A 34 000 000, cut B 21 000 000, cut D 32 000 000 per picture, born on the surface with its velocity, then gravity, air drag, wind and curl noise; radius 1–3 cm at the median, down to mist. They are lit by the sun behind the wave through a volume that the drops themselves cast shadows into, and know the depth of the Blender picture, so they pass in front of her and behind her.
- **Cut D**: on f991.5 one upright stroke; from there the wave stands aside, the gap opens as `25·(1 − e^(−(f−992)/6.5)) m`.
- `worlds.py` also has a pure Gerstner sea (`Sea`, see the API below).

## 3. 山 · Ridged multifractal terrain, Musgrave (S12, f1014–1103; S27)
**caption:** `s₀ = (o−|N|)²   sᵢ = (o−|N(lⁱp)|)²·clamp(g·sᵢ₋₁)   h = Σ sᵢ l^(−iH)`
- N = Perlin gradient noise, offset `o = 1`, gain `g = 1.9`, lacunarity `l = 2.05`, domain warp 0.35, then `h^pw` times a composition envelope.

| range | seed | H | octaves | pw | noise units (wide × deep) |
|---|---|---|---|---|---|
| near | 41 | 1.10 | 9 | 1.2 | 12 × 1.9 |
| main | 102 | 1.20 | 9 | 2.0 | 9 × 2.2 |
| left | 77 | 1.15 | 9 | 1.5 | 10.5 × 2.2 |
| far 1 | 58 | 1.15 | 8 | 1.7 | 11 × 2.3 |
| far 2 | 35 | 1.20 | 8 | 1.3 | 12 × 2.4 |

- The height field is not shaded, it is **drawn**: hidden parts are removed, the edges of the folds become contour lines, **13 164** brush strokes (far 2: 1 392, far 1: 940, left: 2 122, main: 6 246, near: 2 464) follow the fall line (−∇h) of the slope: texture strokes (皴), dots (点), washes (染), mist left empty. Darkness comes from hollows, shadow side, steepness and the edge of the fold in front.
- The horizontal stroke bleeds by shortest travel time through a noise field of paper fibres (Dijkstra).

## 4. 星 · Logarithmic spiral arms (S13, f1104–1148; S14; S27)
**caption:** `r = a·e^(bθ)   b = tan 16.5°`
- `a = 70`, `b = 0.29621` (pitch 16.5°, each turn ×6.43), 2 major arms and 2 faint ones between them, disc radius 600 m, **2 421 026** points of gold dust (2 600 000 are sown; the ones that fall into the dark dust lanes along the arms are left out); the gas between them is the same spiral in the shader: phase `(θ − ln(r/a)/b)·m/2π`.
- Turning a logarithmic spiral by δ equals scaling it by `e^(−bδ)`: when her baton turns the disc, the arms really grow. The inside turns a little faster than the rim, as in a real galaxy: a star at radius r turns by `δ·(1 + 0.035R/(r + 0.12R))`, 3 % more than δ at the rim and up to 29 % more at the core.
- The last brush stroke of S12 is arm 0 of this galaxy at frame 1104, projected through the camera; the square red seal 作 sits exactly on its core.
- S14: every piece falls to the stroke on `θ = θ₀ − 1.35·ln r`, `r = ρ(e^(0.125(t_a−f)) − 1)`, last arrival f1171.

## API (`from blender.shots import flora, worlds`, inside a shot script)
- `flowers(births, nmax, c, size, phase, pulses=[(frame, speed, width, gain)], haze, heave, hue, lod, mat)` births: array n → frame. `flora.flower_mats(name, haze, level, ...)` makes their materials, `vogel(n,c,phase)` for positions.
- `Sea([(A, λ, direction°, phase | None = focus | (x,y,frame))], focus, ff)`: `.at(x,y,f)` → position, normal, J; `.height(xs,ys,f)`; `.nodes(g,x0,y0,fr)` for geometry nodes.
- `ink_mountains(t0={range: frame}, origin, names, scale, yaw, ranges={range: Range(...)})`, `paper_world()`, `seal(loc,size,t0)` (square, 作); pictures come from `python -m blender.shots.inkpaint [--only main,near | --stroke | --seal]` (venv).
- `galaxy(n, radius, center, tilt, arms, a, pitch, spin(g,frame), level, gas_level)`.
- `sky([(elevation°, colour)], strength)`, `flora.Haze(color, depth, power[, start[, glow]])`: colour, distance, exponent, start, strength (number or function(g)). All materials are emission: they look the same at night and in daylight, change `haze` for day.


## Rounded numbers on the screen

- 13,000 brush strokes: 13 164 counted on the five plates of S12
- 2,400,000 grains of gold: the code of S13 builds 2 421 026 points
