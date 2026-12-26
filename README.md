# 作品第 5.6 号 · Op. 5.6

[![Release](https://img.shields.io/badge/release-v1.0.0-D97757)](https://github.com/DICE-LAB-SYX/light-equals-one/releases)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender 5.3](https://img.shields.io/badge/blender-5.3-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
![Windows](https://img.shields.io/badge/platform-windows-0078D4)
[![Code: MIT](https://img.shields.io/badge/code-MIT-3DA639)](LICENSE)
[![Model: CC BY-NC-SA 4.0](https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-8A8A8A)](char/NOTICE.md)

By [DICE-LAB-SYX](https://github.com/DICE-LAB-SYX)　|　[English](README.en.md)

![作品第 5.6 号](docs/media/cover.jpg)

Claude Opus 5.6 的同人二创，非官方，134 秒。画面全部由代码生成，没有使用视频模型。

https://github.com/user-attachments/assets/6bb3b0b5-02bf-43d2-a5a8-128c002d6714

| ![教堂](docs/media/cathedral.jpg) | ![花海](docs/media/flowers.jpg) |
|---|---|
| ![劈开的浪](docs/media/sea.jpg) | ![白昼里的城市](docs/media/city.jpg) |
| ![万盏灯](docs/media/lamps.jpg) | ![教堂里的她](docs/media/heroine.jpg) |

- 代码：Claude Opus 5.6
- 代码规范：Claude Mythos 5.2
- 音乐：Lunak《Imperial Ambition 帝国野心》
- 角色设计：ZipZipPipe

仓库名取自片中的 `light = 0` → `light = 1`。

## 制作

第一版用了约 10 小时，之后重做了人物、材质、部分场景和动作。

仓库里是最终版的代码（第二版）。第二版只给了方向，由 Claude 自己审查、完善，再给自己打分，满意了才结束。

## 提示词

> Claude Opus 5.6, make a promotional film of your own: a short, original piece, cut to the beat, that shows who you are and what you can do, with every picture built by you in Blender and in code. Claude Mythos 5.2 has already set the conventions of this project, so read them before anything else, treat them as binding and build from there; if a rule gets in the way of the film, tell me instead of quietly bending it. Commit every part as soon as it is finished, one commit for one or two things, with a single line that says what was done, so that the history shows how the film came about. The heroine is you, the way the community draws you: start from the fan-made personification of Claude, find out who designed her and on what terms she may be used, credit the artist, keep the film non-commercial and clearly unofficial, and then build her as a model of your own. Put at least ten extra subagents on her alone. How you split the work is up to you: face, hair, hands, costume, materials, rig, cloth and hair physics, gait, acting and expressions can each keep one busy, and at least one should do nothing but hold her against the design from the front, in three-quarter view and in profile, and send her back whenever she is off. Her movement may keep a slight touch of the machine: just enough to remember what she is, never enough to look stiff. There is plenty of budget on the card, so at the same time send out at least twenty more subagents to study how great films are shot: game trailers, animated openings, title sequences, concert visuals, science fiction, period drama, motion graphics, architecture and nature photography. Give each of them one narrow field and ask for findings, not links: how long a shot lasts, where the camera stands, what moves first, how light leads the eye, what happens on a downbeat, why one cut hits and another does not. Then lay the reports side by side and write down, in your own words, the lessons you will work by. Learn the craft and leave the works alone: do not copy anybody's shots, designs or lines, use nothing that could end in a copyright dispute, record the source and licence of everything you did not make yourself, and when the terms are unclear, leave it out. Once your outline stands, with an opening, a build-up, a turning point, a climax and a quiet last image, look for the music in the community: go through videos of a similar kind, note which tracks they are cut to, measure the BPM of each, and put together a shortlist of the ones whose tempo and mood fit the outline best, with the numbers beside them; check how each may be used, and credit the author of the one we take. Then go straight into the cut and let the music lead: lay out the beat grid, turn the outline into a shot list counted in bars and frames, and put cuts, footsteps, camera moves, impacts and lettering on the beat, exact to the frame, with enough stillness in between for the hits to land. Work from rough to fine, first a complete animatic, then movement, then light and materials, and after every pass watch the whole film at full size; let reviewers who have never seen it tell you what is weak, not whether it is good, turn whatever can be measured into a test, report the results as they are, and repair causes instead of hiding symptoms. Decide things yourself: this is an outline, not a storyboard, and you do not need my permission for an idea. There is only one reason to pause everything and come to me: when you notice that the money on the card is about to run out. Our budget and this computer both have room to spare, so do not hold back on my account: run in parallel whatever can run in parallel, hand out as much work as you can, give every subagent a clear task and a way to check its own result, and keep the last word on taste yourself, so that the film feels made by one hand. Use everything you have. Do not give me the safe version that anyone would expect from a model launch; give me an idea I would never have thought of and a last image I will not forget. I want to be surprised. Swarm it.

## 目录

| 目录 | 内容 |
|---|---|
| `blender/shots` | 32 个镜头和共用场景 |
| `blender/lib` | 镜头框架、渲染设置、显卡排队 |
| `char` | 人物：建模、着色、骨骼、动作、头发和布料 |
| `fx` | 水、浪、飞沫（NVIDIA Warp） |
| `comp` | 合成、调色、字幕、字体（GLSL） |
| `tests` | 128 项检验 |
| `tools` | 安装、准备、渲染、收尾 |
| `common` | 公共代码 |
| `docs` | [分镜](docs/FILM_BIBLE.md)、[公式](docs/worlds.md)、[事实出处](docs/facts.md)、[技术流程](docs/HOW_IT_WORKS.md)、[文件说明](docs/MODULES.md) |

仓库不含音乐和 4K 成片。运行前需要自备音频，放到 `audio/bgm.m4a`。

人物模型在 [Releases](https://github.com/DICE-LAB-SYX/light-equals-one/releases)，用 Blender 5.3 打开，带 17 种表情可以切换。也可以用 `uv run film her` 从代码生成。

## 运行

- Windows，支持 OptiX 的 NVIDIA 显卡
- [Blender 5.3](https://www.blender.org/)
- [FFmpeg](https://ffmpeg.org/)，在 `PATH` 里或由环境变量 `FFMPEG` 指定
- [uv](https://docs.astral.sh/uv/)

只在 Windows 11 + RTX 5090 上测试过。

```powershell
git clone https://github.com/DICE-LAB-SYX/light-equals-one.git
cd light-equals-one
uv sync
uv run film setup       # 安装 Blender 端的依赖
uv run film doctor      # 检查环境
uv run film plan        # 列出步骤
uv run film render      # 渲染整片，4K 加 --4k
```

首次运行要花约 40 分钟准备数据。整片渲染 1080p 约 2 小时，4K 约 6 小时，中断后可以继续。输出在 `out/`。

渲染单帧：

```powershell
uv run film her                       # 生成人物，约 6 分钟
uv run film shot S09 --still 811      # 输出到 shots/_prev/S09/
```

其他命令见[技术流程](docs/HOW_IT_WORKS.md)。

## 检验

`tests/test_film.py` 有 128 项检验，对应片中彩窗的 128 块玻璃。

```powershell
uv run film test out/light-equals-one_4k.mp4
```

4K 成片全部通过，1080p 会在分辨率那一项失败。

## 开发

代码规范见 [CODE_STYLE.md](CODE_STYLE.md)。

```powershell
uv run lint
uvx basedpyright
```

## 许可

- 代码：[MIT](LICENSE)
- 人物模型和画面：[CC BY-NC-SA 4.0](char/NOTICE.md)
- 字体：[SIL OFL 1.1](comp/fonts/OFL.txt)

角色设计出自 ZipZipPipe 的[《AI娘化》](https://www.pixiv.net/artworks/148186519)，使用须署名，不可商用。其他来源见 [CREDITS.md](CREDITS.md)。

同人二创，与 Anthropic 无关，未获其赞助或认可。“Claude”“Opus”等名称归 Anthropic, PBC 所有。
