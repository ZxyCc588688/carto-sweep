# Carto Sweep · 地图冲突检测与修复

**v0.1.0 实验版**　|　[English](README.md) · [结果与复现](docs/EXPERIMENTS.md) · [许可与署名](NOTICE.md)

这个程序会找出地图上互相遮挡的文字和建筑，尝试调整位置或合并部分建筑，检查有没有新增冲突。候选方案不合格就撤销。示例和实验在本地运行，无需大模型账号。

![上海老西门调整前后对照](docs/shanghai/comparison.png)

上海老西门，左侧调整前，右侧调整后。可以放大看中部挤在一起的标注。27 条标注全部保留，成对重叠面积下降 63.74%，19 条初始违规解决 8 条，仍余 11 条。地图数据 © [OpenStreetMap 贡献者](https://www.openstreetmap.org/copyright)。

## 不写代码也能看结果

- [上海街区对照图](docs/shanghai/comparison.png)展示标准符号配置。
- [柏林街区对照图](docs/berlin/comparison.png)展示密集符号配置。仍有 78 条违规，能看出局限。
- [九街区统计与柏林移位示意](docs/comparison.zh.html)可在下载并解压后用浏览器打开。

## 运行第一个示例

先准备 Python 3.12，解压项目，在本文件所在目录打开终端。首次安装需要访问软件包来源，装好后示例无需联网。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

**macOS 或 Linux**

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

打开 `output/cn_shanghai_laoximen_standard/` 中的 `comparison.png` 和 `metrics.json`。程序保留原地图，输出到新目录。再次运行时用 `--out` 指定一个尚不存在的目录。

后续命令里的 `python` 指虚拟环境里的解释器。Windows 可替换为 `.\.venv\Scripts\python.exe`。

```sh
python demo.py --tile berlin --profile dense_symbol --out output/berlin-example
python demo.py --help
python verify.py
```

文字显示方框时，请将环境变量 `CARTO_FONT` 设为本机支持对应文字的字体文件路径。原实验使用 Windows 微软雅黑，包内不含字体。字体不同可能导致布局和分数变化。仅检查已存的路径记录无需字体。

## 如何理解结果

现在有 27 个街区，每个街区两种符号配置。原 18 区追加修复后消解旧违规从 50 增至 233 条次，新 9 区从 48 增至 175 条次。新组仍余 1,858 条次，总体成对压盖降幅只增加约 0.17 个百分点。649 次已提交的建筑平移通过了独立的道路和水系检查。地理关系是否准确、地图是否更易读仍需人工判断。

程序在内存中调整地图，导出图片和指标。尚不能只凭一句自然语言生成完整地图，不宜用于导航、测绘或直接出版。可选的[大模型接口](docs/MODEL.md)只参与实验，默认关闭。

[实验设计与复现](docs/EXPERIMENTS.md) · [版本说明](CHANGELOG.md) · [参与改进](CONTRIBUTING.md) · [引用信息](CITATION.cff)

程序采用 [AGPL-3.0-only](LICENSE)，原创说明和图表设计采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans)，地图数据另按 ODbL 1.0 提供。详见[许可说明](NOTICE.md)。
