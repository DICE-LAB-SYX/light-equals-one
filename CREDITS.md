# 致谢与来源 · Credits

| 项目 | 来源 | 许可与说明 |
|---|---|---|
| 作者 | [DICE-LAB-SYX](https://github.com/DICE-LAB-SYX) | |
| 音乐 | Lunak《Imperial Ambition 帝国野心》 | 版权归原作者，不包含在仓库里。`audio/drive.json` 和 `grid.npy` 是从音频量出来的节拍与响度数据 |
| 角色形象 | ZipZipPipe [《AI娘化》](https://www.pixiv.net/artworks/148186519)、《大AI和小AI们》 | 作者说明：“方便所有人取用，需要标注作者，不可商用。” |
| 三视图、配色 | [GenderSwapAI 的 Claude 娘设定页](https://genderswapai.com/zh-CN/ai-gijinka/claude) | 根据 ZipZipPipe 的形象制作，页面提供下载，供绘画和 AI 创作参考。图本身不包含在仓库里 |
| 步态参考 | [The 100STYLE Dataset - Ian Mason](https://www.ianxmason.com/100style)，Mason、Starke、Komura 2022，[doi:10.1145/3522618](https://doi.org/10.1145/3522618) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。只使用统计规律并做了改动（`char/lib/gait.py`、`char/lib/life.npz`），没有回放动捕曲线 |
| 字体 | Barlow Condensed、Bodoni Moda、Cormorant Garamond、IBM Plex Mono、Noto Serif SC、STIX Two | SIL OFL 1.1，见 `comp/fonts/OFL.txt` |
| 工具 | Blender 5.3（Cycles）、Python、NVIDIA Warp、OpenCV、Skia、ModernGL、Numba、FFmpeg | 各自的许可 |
| 片中事实 | Anthropic 官方页面、Artificial Analysis | 见 `docs/facts.md` |

**关于图像模型：** 建模阶段用本地图像模型生成过几张不同角度的参考图，只用来对照形体。它们没有出现在成片里，也不包含在仓库里。

During modelling, a local image model was used to make a few reference pictures from other angles, only to check the shape. They do not appear in the film and are not part of this repository.
