# Carto Sweep

**v0.1.0 · Experimental**　|　[简体中文](README.zh-CN.md) · [Evidence](docs/EXPERIMENTS.md) · [License guide](NOTICE.md)

Carto Sweep detects overlaps between labels, buildings, roads and water on vector maps. It tries local edits, rolls back rejected changes and checks building translations against mapped barriers. It includes an optional model selector. The examples and benchmarks run offline without a key.

![Shanghai before and after label and building adjustments](docs/shanghai/comparison.png)

*Shanghai, Laoximen · Standard profile.* Pair overlap fell by 63.74%. Eight of 19 initial rule violations were resolved. All 27 labels were retained. This example illustrates one scene. Neither a rule count nor an overlap score measures human readability. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## Try it

Use Python 3.12. Extract the archive, open a terminal in the directory containing this file and create a virtual environment. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

On Linux or macOS:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Only installation needs a package source. Open `output/cn_shanghai_laoximen_standard/comparison.png` and `metrics.json` in the same folder. Use a new output directory for each run. The following examples use the environment's Python. In PowerShell replace `python` with `.\.venv\Scripts\python.exe`.

```sh
python demo.py --tile berlin --profile dense_symbol --out output/berlin-example
python demo.py --help
python verify.py
```

[Berlin example](docs/berlin/comparison.png) · [Input list](data/manifest.json) · [Reproduction and limitations](docs/EXPERIMENTS.md) · [Optional model adapter](docs/MODEL.md)

If labels show empty squares, set `CARTO_FONT` to a local font file supporting the script before launching Python. The reference environment used Microsoft YaHei on Windows. The font is not redistributed. Font metrics can change label placement and scores.

## Scope

The program edits a projected, in-memory scene. It does not modify the OSM source. The demo exports a comparison image and metrics. It is a research prototype for testing edits, not an end-to-end natural-language map generator or a navigation product. Review the output before use.

| Group | Initial rules triggered | Resolved before → after extra repair | Pair overlap reduction before → after |
|---|---:|---:|---:|
| 18 development areas | 2,882 | 50 → 233 | 52.97% → 53.09% |
| 9 additional areas | 2,033 | 48 → 175 | 34.36% → 34.53% |

Results cover two profiles per area. Independent geometry checks found no new road or water intrusion in the 649 recorded translations. The repair stage adds runtime and leaves many conflicts unresolved. No claim of superiority over external products is made.

## Project

- [Solver](solvers.py) · [Barrier checks](sweep.py) · [Extra repair](study/repair.py) · [Independent checker](validation/reference.py)
- [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [How to cite](CITATION.cff)
- Code [AGPL-3.0-only](LICENSE) · Original documentation and figure design [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · Map data © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [NOTICE](NOTICE.md).
