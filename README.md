<p><a href="https://byhaochen.github.io/GapLens/#cases"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/en-night-small.webp?v=7f278a7629"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/en-day-small.webp?v=fdbfa96c63"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/en-night.webp?v=8b15f0265c"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/en-day.webp?v=d8edf361ca" alt="GapLens. Which crystals merit hybrid DFT? Nine pairs of octahedra illustrate nine BiFeO₃ band gaps. Orange marks the five that reach 3 eV."></picture></a></p>

**[Try the screening map](https://byhaochen.github.io/GapLens/#screening)** &nbsp;·&nbsp; [Test a formula](https://byhaochen.github.io/GapLens/#local) &nbsp;·&nbsp; [Model card](MODEL_CARD.md) &nbsp;·&nbsp; [Predictions](reports/predictions.csv) &nbsp;·&nbsp; [中文](README.zh-CN.md)

If you can afford hybrid DFT for only a fraction of your crystals, which ones should you choose? I fine-tuned **Qwen2.5-0.5B-Instruct** with LoRA to rank candidates using a chemical formula, with or without a lower-cost GGA band gap.

With both inputs and an HSE budget of **40%**, GapLens selected 625 of 1,562 test structures. This shortlist included **608 of the 701** structures with an HSE band gap of at least 3.0 eV, a recall of **86.7%**.

## One formula, nine gaps

The [nine BiFeO₃ entries](https://byhaochen.github.io/GapLens/#cases) have HSE gaps from **1.56 to 3.56 eV**. The banner plots these values as vertical gaps between pairs of octahedra. Orange marks the five entries at or above 3 eV. With the formula alone, Qwen gives all nine the same score, **0.265**. Adding GGA separates the two groups.

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-en-night-small.svg?v=07be420eb4"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-en-day-small.svg?v=01c6ad190b"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-en-night.svg?v=d49a6d258b"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-en-day.svg?v=bfd04d54a6" alt="All nine BiFeO₃ entries start at 0.265. Adding GGA gives scores of 0.004 to 0.047 for the four below 3 eV and 0.791 to 0.850 for the other five."></picture></p>

Each column represents one entry. Orange marks those at or above 3 eV. Qwen scores the tokens `Yes` and `No`. The score measures its relative preference for `Yes`. It has no energy units and has not been calibrated as a probability.

## How many HSE calculations can you afford?

Move the **HSE budget** slider in the [screening map](https://byhaochen.github.io/GapLens/#screening). This comparison assumes GGA results are available for all 1,562 test entries.

| HSE budget | Selected | Found | Missed |
|:--|--:|--:|--:|
| 25% | 391 | 391 | 310 |
| 40% | 625 | 608 | 93 |

At 25%, every selected entry clears 3 eV, yet 310 qualifying entries are left out. Raising the budget to 40% adds 234 slots and recovers 217 of them. These counts come from a retrospective benchmark. They do not measure DFT runtime or financial savings.

<p><a href="https://byhaochen.github.io/GapLens/#screening"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-en-dark-small.webp?v=636de47062"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-en-light-small.webp?v=2cb84e2464"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-en-dark.webp?v=80333767e5"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer.png?v=3ec41e596b" alt="At a 40% HSE budget, Qwen with LoRA finds 608 of 701 qualifying structures and misses 93."></picture></a></p>

<details>
<summary>What if the GGA budget is limited too?</summary>

In an [exploratory replay](https://byhaochen.github.io/GapLens/#policy), start with formula scores and give the 781 entries nearest the 0.5 cutoff a GGA result. Balanced accuracy reaches **90.4%**, versus **83.9%** expected from random allocation. This corrects 276 errors and introduces 27 new ones. [Allocation results](reports/policy.json)

</details>

The demo replays saved Qwen scores. [Try a formula](https://byhaochen.github.io/GapLens/#local) runs logistic regression directly in the browser. Open [docs/index.html](docs/index.html) from a downloaded copy for offline use.

## Run Qwen locally

Use a fresh environment at the repository root. Python 3.12 is recommended.

```bash
python -m pip install ".[model]"
gaplens fetch
gaplens predict BiFeO3
gaplens predict BiFeO3 --gga 2.26
gaplens batch examples/materials.csv
gaplens serve
```

The [trained adapter](gaplens/adapter) is included. `gaplens fetch` downloads about 1 GB of [pinned base model files](gaplens/fetch.py) and checks all six hashes. After `gaplens serve`, open [the local app](http://127.0.0.1:8765). The server listens only on this computer. Inference works offline on a CPU or Apple Silicon.

<details>
<summary>Check two BiFeO₃ predictions and preview the local app</summary>

Two rows from `gaplens batch examples/materials.csv` can be checked against the HSE references below.

| Entry | GGA | Score | HSE |
|:--|--:|--:|--:|
| SM-15062 | 0.66 eV | 0.004 | 1.575 eV |
| SM-15898 | 2.26 eV | 0.793 | 3.333 eV |

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-en-dark-small.webp?v=a9e13381d4"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-en-light-small.webp?v=60876af2de"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-en-dark.webp?v=a4212f88e1"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local.png?v=ebfe1952c8" alt="BiFeO₃ with a 2.26 eV GGA gap. The logistic model scores it 0.770 and Qwen with LoRA scores it 0.793."></picture></p>

</details>

## What did fine-tuning add?

I kept all **494 million base parameters** frozen and trained **110,592 parameters** with rank-8 LoRA in the last three attention blocks. Caching the first 21 blocks took about four minutes on an 18 GB M3 Pro. Each of three training runs then took about eight minutes on that machine.

I split the 10,457 retained SNUMAT entries by element set. The test set contains **970 held-out chemical systems**. The same adapter handles both input formats. Each cell reports **ROC AUC / balanced accuracy** on the same 1,562 entries.

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-en-night-small.svg?v=12fa17016b"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-en-day-small.svg?v=17ba94903e"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-en-night.svg?v=0c5ff8d2a0"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-en-day.svg?v=6264367cad" alt="Held-out ROC AUC across 970 chemical systems comparing formula-only and formula plus GGA inputs across Extra Trees, logistic regression, Qwen with LoRA, frozen Qwen with a linear probe, GGA alone and original Qwen."></picture></p>

| Method | Formula | Formula + GGA |
|:--|--:|--:|
| Training prevalence | 0.500 / 50.0% | 0.500 / 50.0% |
| Original Qwen | 0.411 / 49.1% | 0.457 / 49.8% |
| Frozen Qwen + linear probe | 0.813 / 71.7% | 0.976 / 92.0% |
| **Qwen + LoRA** | **0.832 / 74.7%** | **0.985 / 93.0%** |
| GGA alone | — | 0.968 / 90.8% |
| Element fractions + logistic regression | 0.856 / 79.0% | 0.985 / 94.3% |
| Element fractions + Extra Trees | 0.888 / 81.4% | 0.989 / 94.9% |

Adding GGA raised LoRA AUC from 0.8316 to 0.9852, a gain of **0.154** after rounding. Extra Trees scored highest in both settings. For screening with just these inputs, I would start with the trees. The comparison with frozen Qwen isolates what the adapter learned beyond a linear readout.

[Evaluation protocol](PROTOCOL.md) · [Training and failures](MODEL_CARD.md) · [Metrics](reports/metrics.json) · [Paired uncertainty intervals](reports/intervals.json) · [Test runs](https://github.com/byhaochen/GapLens/actions/workflows/test.yml)

## Reproduce

Tests and the viewer rebuild use saved predictions and require no base weights. Run these commands in a fresh environment.

```bash
python -m pip install ".[model,dev,eval]"
python -m pytest -q
python -m tools.policy --out runs/policy.json
python -m tools.viewer --out runs/data.js
python -m tools.portable --out runs/linear.js
```

<details>
<summary>Start with a 128-structure training run</summary>

```bash
gaplens fetch
python -m tools.cache
python -m tools.train --limit 128 --epochs 1 --out runs/smoke
gaplens predict BiFeO3 --gga 2.26 --adapter runs/smoke/adapter
```

This run checks the training loop. Use the full runs below to reproduce the benchmark.

</details>

For the full experiment, use a new output directory for each run. The feature cache takes about 2 GB and can be shared across seeds.

```bash
gaplens fetch
python -m tools.cache
python -m tools.train --seed 42 --out runs/seed42
python -m tools.train --seed 17 --out runs/seed17
python -m tools.train --seed 73 --out runs/seed73
python -m tools.evaluate --adapter runs/seed42/adapter --repeat 17 73 --device cpu --out runs/eval
python -m tools.policy --predictions runs/eval/predictions.csv --out runs/eval/policy.json
```

After caching, run `python -m tools.evaluate --device cpu --out runs/recheck` to evaluate just the packaged adapter. See the [model card](MODEL_CARD.md) for checkpoint selection, dependencies and the evaluation procedure.

## Scope and credit

The CLI accepts simple integer formulas such as `BaTiO3` within the 73 supported elements. It cannot represent fractional occupancies. The target is a computed electronic gap threshold. Experimental optical gaps, defect levels and device performance are outside the evaluation. Base-model pretraining exposure is unknown. No production or experimental validation has been performed.

The dataset and the nine reference gaps in the schematic are adapted from [Kim et al., SNUMAT v7](https://doi.org/10.6084/m9.figshare.12839240.v7) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data audit](DATA.md) documents filtering, formula reduction, rounding and splits. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is licensed under Apache-2.0. [Adapter notes](gaplens/adapter/README.md)
