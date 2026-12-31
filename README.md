# GapLens  [![Tests](https://github.com/CharlesChenME/GapLens/actions/workflows/test.yml/badge.svg)](https://github.com/CharlesChenME/GapLens/actions/workflows/test.yml)

**Can a small language model help decide which crystals deserve a hybrid DFT calculation?** GapLens fine-tunes Qwen2.5-0.5B-Instruct on inorganic compounds and tests how much one lower-cost GGA result changes the decision.

**10,457 structures** · **970 held-out chemical systems** · **110,592 trainable parameters** · **Apple Silicon and CPU**

**[Open interactive demo →](https://charleschenme.github.io/GapLens/)** · [中文说明](README.zh-CN.md) · [Evaluation protocol](PROTOCOL.md) · [Model card](MODEL_CARD.md) · [Data audit](DATA.md) · [Predictions](reports/predictions.csv)

[![The screening map ranks 1,562 test entries and highlights candidates within a 40 percent HSE budget.](docs/assets/explorer.png)](https://charleschenme.github.io/GapLens/)

### Try two decisions

Open [docs/index.html](docs/index.html) from a downloaded copy. All charts, switches and test cases work offline. Type a new formula in [Try a composition](https://charleschenme.github.io/GapLens/#local) to run logistic regression in your browser. The explorer uses stored Qwen predictions for the benchmark. To apply LoRA to a new formula, start the local server below.

1. **Which structures get HSE?** Switch between formula and formula + GGA. Move the HSE budget slider and inspect a missed positive. At 40% the assisted adapter recovers 608 of 701 positives in 625 slots. At 25% all 391 selections are positives, but 310 positives are missed.
2. **Which structures get GGA?** In the exploratory replay, start with formula scores. Reveal a GGA result only for the entries closest to the decision boundary. At half the budget the adapter achieves 90.4% balanced accuracy versus 83.9% in expectation for random allocation. This is a fixed-data simulation with no measured wall-time savings.

### Run locally

From a fresh environment in this repository, with Python 3.12 recommended, run

```bash
python -m pip install ".[model]"
gaplens fetch
gaplens predict BiFeO3
gaplens predict BiFeO3 --gga 2.26
gaplens batch examples/materials.csv
gaplens serve
```

`fetch` downloads approximately 1 GB of [pinned Qwen files](gaplens/fetch.py) and verifies all six checksums. The [trained adapter](gaplens/adapter) is already in this repository. Open [the local app](http://127.0.0.1:8765) after starting the server. It listens only on the local computer. Inference requires no key, API or remote compute.

| Test example | Input to the model | Yes score | HSE reference |
|---|---|---:|---:|
| All nine BiFeO₃ entries | `BiFeO3` | 0.265 | 1.56–3.56 eV |
| SM-15062 | `BiFeO3 \| GGA 0.66 eV` | 0.004 | 1.575 eV |
| SM-15898 | `BiFeO3 \| GGA 2.26 eV` | 0.793 | 3.333 eV |

The target is **HSE electronic gap ≥ 3.0 eV** in SNUMAT. The score is a relative preference between two next tokens. A score of 0.793 is neither a gap in eV nor a calibrated probability. Formula-only predictions must be identical across these structures.

![Local CPU comparison of logistic regression and Qwen with LoRA on the same BiFeO3 input.](docs/assets/local.png)

### What the comparison shows

The unit of evaluation is one structure. All compounds sharing a set of elements stay in one partition. The same 1,562 test entries are scored in both settings. The LoRA row uses one adapter trained jointly on both input formats.

| Method | Formula AUC | Balanced accuracy | With GGA AUC | Balanced accuracy |
|---|---:|---:|---:|---:|
| Training prevalence | 0.500 | 50.0% | 0.500 | 50.0% |
| Original Qwen, same prompt | 0.411 | 49.1% | 0.457 | 49.8% |
| Frozen Qwen + logistic probe | 0.813 | 71.7% | 0.976 | 92.0% |
| **Qwen + LoRA** | **0.832** | **74.7%** | **0.985** | **93.0%** |
| GGA alone | — | — | 0.968 | 90.8% |
| Element fractions + logistic regression | 0.856 | 79.0% | 0.985 | 94.3% |
| Element fractions + Extra Trees | 0.888 | 81.4% | 0.989 | 94.9% |

**The GGA result carries much of the signal.** Adding GGA raises LoRA AUC by 0.154. A simple tree ensemble is the strongest classifier in both columns. For a deployment limited to these two inputs, I would start with the trees. The adapter shows what parameter-efficient training can recover from the same limited inputs.

[Per-seed results and failure analysis](MODEL_CARD.md) · [Metrics](reports/metrics.json) · [Paired uncertainty intervals](reports/intervals.json) · [GGA allocation replay](reports/policy.json)

### Reproduce

No base weights are needed for tests or to rebuild the viewer from saved scores. Use a fresh output directory for each training run.

```bash
python -m pip install ".[model,dev,eval]"
python -m pytest -q
python -m tools.policy --out runs/policy.json
python -m tools.viewer --out runs/data.js
python -m tools.portable --out runs/linear.js
```

For the full training and test runs, fetch Qwen first. The feature cache uses about 2 GB of disk and can be shared across seeds.

```bash
gaplens fetch
python -m tools.cache
python -m tools.train --seed 42 --out runs/seed42
python -m tools.train --seed 17 --out runs/seed17
python -m tools.train --seed 73 --out runs/seed73
python -m tools.evaluate --adapter runs/seed42/adapter --repeat 17 73 --device cpu --out runs/eval
python -m tools.policy --predictions runs/eval/predictions.csv --out runs/eval/policy.json
```

To evaluate just the packaged adapter after caching, run `python -m tools.evaluate --device cpu --out runs/recheck`. See the [model card](MODEL_CARD.md) for a smaller training run, exact dependencies, split rules and how to interpret the results.

### Sources and limits

Adapted from [Kim et al., SNUMAT v7](https://doi.org/10.6084/m9.figshare.12839240.v7) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data audit](DATA.md) describes the modifications. The [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) base is Apache-2.0 licensed. See [adapter notes](gaplens/adapter/README.md).

The benchmark is retrospective. Pretraining exposure is unknown. An experimental optical gap, a defect level and device performance are outside the target. No production or experimental validation has been performed.
