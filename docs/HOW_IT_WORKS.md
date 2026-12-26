# 技术流程 · How it works

## 三层画面

1. **Blender（Cycles + OptiX 降噪）**：场景和人物。每帧写一张线性多层 EXR：颜色、深度、人物遮罩。`shots/<镜头>/%04d.exr`
2. **`fx/`（NVIDIA Warp）**：水花、飞沫、雾、金雨。读第 1 层的深度，知道谁在前谁在后。`shots/<镜头>/fx/%04d.exr`
3. **`comp/`（ModernGL + Skia）**：合成、调色、字幕、残影、闪光守护，直接编码成片。

Blender 里的帧号就是成片帧号。所有动作、粒子和镜头都是帧号的函数，随机数种子固定，所以同一帧重渲，画面基本不变。例外有三处：

- **人群的布料**（S19、S27d）是显卡解算的，每次从头解算，褶皱都略有不同。解算结果会缓存，同一个工程里前后一致。
- **S18 从 1599 帧起**的线条要整镜一次渲完才和成片一样清晰；从中间开始渲，竖起的线条会带运动模糊。
- **降噪器和云**会带来肉眼看不出的细微差别。

## 一条命令里发生的事

`uv run film render`（`tools/render_film.py`）依次做：

| 步骤 | 脚本 | 产物 |
|---|---|---|
| 准备 | `tools/prepare.py` | 人物模型、天空、云图、海面、浪面、机位表，存在 `cache/` 等处。每步只做一次，源码改了才重做 |
| 渲染 | `blender/shots/S*.py` | EXR 帧。同时最多两个任务占用显卡，空闲显存不足 14 GB 时等待（`blender/lib/gpuslot.py`） |
| 水层 | `fx/*.py` | 一部分在 Blender 进程里随帧完成（`blender/lib/layers.py`），其余在帧渲完后单独跑 |
| 去抖 | `comp/steady.py` | 静止石面的渲染噪点按机位和深度跨帧平均 |
| 防闪 | `tools/flashfix.py` | 找出一秒内闪动超过三次的区域，用柔和的局部增益压到 WCAG 2.2 的限度内，写入 `comp/guard.npz` |
| 成片 | `tools/finish.py`、`tools/deliver.py` | `out/light-equals-one_1080p.mp4` |
| 检验 | `tests/run.py` | 128 项，结果在 `tests/report.txt` |

`render_film.py` 给每一帧记下它来自哪些源文件（`blender/lib/sources.py`），源码改了，受影响的帧才会重渲。常用参数：

```powershell
uv run film plan                      # 只列出过期的帧和原因
uv run film render --only S07,S16     # 只渲这些镜头
uv run film render --no-finish        # 只渲帧，不收尾
uv run film finish                    # 帧都在时，只做合成、编码和检验
uv run film render --4k               # 整条流程按 3840×2160 做，其他命令也认这个参数
```

## 单个镜头

```powershell
uv run film shot S07 --still 520,600     # 两张预览
uv run film shot S07 --strip 12          # 十二张小图拼成一张
uv run film shot S07 --save S07.blend    # 存成 .blend 打开看
```

预览已经过正式的调色，放在 `shots/_prev/<镜头>/`。每个镜头的调色参数在 `comp/looks.py`。

S02、S24–S30 和水面镜头（S06、S11）要先跑过 `uv run film prepare`。

## 人物

```powershell
uv run film her
```

结果存为 `char/claude.blend`。也可以从 Releases 下载 `heroine.blend`，改名放到这里，直接预览镜头；`film render` 仍会从代码重新生成一次。几何、贴图、骨骼、表情都由代码生成，第一次还会画出布料和皮肤的贴图。

顶部的「表情 Expressions」标签页里有一个下拉框，可以切换 17 种表情，不需要运行脚本（`char/lib/expressions.py`，加表情就在列表里加一行）。镜头载入人物时会把它卸下。

文件打开时是实时渲染（`char/build.py` 的 `realtime`）。视图切到实体模式就是灰模，不需要开关：描边在那里不显示，网格用的是真实形体的法线（`char/lib/rig.py` 的 `two_views`）。

| 文件 | 作用 |
|---|---|
| `char/modules/` | 头、发、上衣、手、裙 |
| `char/lib/toon.py` | 三渲二着色和描边 |
| `char/lib/facedraw.py` | 眼、嘴、眉的画法（skia） |
| `char/lib/face.py` | 逐帧画成贴图，并在 Blender 里播放 |
| `char/lib/expressions.py` | 模型文件里的表情菜单 |
| `char/lib/anim.py`、`gait.py`、`life.py` | 动作引擎、步态、呼吸和细微晃动 |
| `char/lib/dyn.py`、`dyn_core.c` | 头发、裙摆、飘带的解算 |

`dyn_core_20.dll` 由 `char/lib/dyn_core.bat 20` 编译（Visual Studio 2022）。

## 源码也在画面里

- S07 石柱上刻的是拍摄时的源码行，清单在 `blender/shots/cathedral_tex.py`。
- 片尾那张纸最后翻到 `blender/shots/S07.py`，显示的是这个文件拍摄时的样子，保存在 `comp/filmed/S07.txt`。
- S20 彩窗上的名字来自 `tests/names.txt`。

代码后来整理过排版、类型和命名，算出的画面不变；石柱和片尾保留拍摄时的原文。

## 环境变量

| 变量 | 作用 |
|---|---|
| `BLENDER` | `blender.exe` 的完整路径 |
| `FFMPEG` | `ffmpeg.exe` 和 `ffprobe.exe` 所在的文件夹 |
| `BGM` | 音乐文件，默认 `audio/bgm.m4a` |
| `FILM` | 要检验或写入的成片，默认 `out/light-equals-one_1080p.mp4`，4K 是 `_4k.mp4` |
| `FILM_W` | 画面宽度，默认 1920；`--4k` 等于设成 3840 |
| `CLAUDE_BLEND` | 换一个人物模型文件 |
| `GPU_NEED` | 开始渲染前必须空闲的显存（MB），默认 14000 |

S07 的刻字用的是 Windows 上随 Office 安装的 Copperplate Gothic Bold；没有时换成仓库里的 Bodoni Moda。

## 换一首音乐

`tools/music/` 里的三个脚本从音频量出节拍和响度，写成 `audio/drive.json`。`librosa` 在依赖组 `music` 里；分轨由 `uvx demucs` 单独运行，项目环境里不装 PyTorch。镜头的切点写死在 `comp/film.py` 的 `SHOTS` 里，按 128 BPM 排的。
