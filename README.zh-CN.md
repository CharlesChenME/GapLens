<p><a href="https://byhaochen.github.io/GapLens/?lang=zh#cases"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/zh-night-small.webp?v=fe3b1b8abb"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/zh-day-small.webp?v=a35c057d7b"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/zh-night.webp?v=b7df405535"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/zh-day.webp?v=d9c7661c5f" alt="GapLens · 哪些晶体值得优先做 HSE 计算？九对八面体示意九个 BiFeO₃ 带隙，橙色的五个达到 3 eV。"></picture></a></p>

**[打开筛选图](https://byhaochen.github.io/GapLens/?lang=zh#screening)** &nbsp;·&nbsp; [试一个化学式](https://byhaochen.github.io/GapLens/?lang=zh#local) &nbsp;·&nbsp; [模型说明](MODEL_CARD.md) &nbsp;·&nbsp; [逐条预测](reports/predictions.csv) &nbsp;·&nbsp; [English](README.md)

如果只够给一部分晶体做杂化泛函计算，先算哪些？我用 LoRA 微调了 **Qwen2.5-0.5B-Instruct**，比较两种筛选方法。一种只给模型化学式，另一种再给它一次低成本 GGA 计算得到的带隙。

同时给出化学式和 GGA 带隙，GapLens 从 1,562 个测试结构中选出 **40%**（625 个）。在 HSE 带隙达到 3.0 eV 的 701 个结构中，这份名单命中 **608 个**，召回率为 **86.7%**。

## 一个化学式，九个带隙

[BiFeO₃ 的九条记录](https://byhaochen.github.io/GapLens/?lang=zh#cases)里，HSE 带隙从 **1.56 到 3.56 eV** 不等。顶部的带隙示意图用每对八面体的竖直间距表示带隙。橙色标出带隙不低于 3 eV 的五条记录。只输入化学式时，模型给九条记录打出了相同的分数 **0.265**。补上 GGA 带隙后，阈值两侧的样本才分开。

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-zh-night-small.svg?v=27729f4f68"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-zh-day-small.svg?v=ee941e2e5b"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-zh-night.svg?v=d3dd798744"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/gaps-zh-day.svg?v=7145da62c2" alt="九条 BiFeO₃ 记录的化学式得分均为 0.265。加入 GGA 后，低于 3 eV 的四条得分为 0.004 至 0.047，其余五条得分为 0.791 至 0.850。"></picture></p>

图中每列代表一条记录，橙色表示带隙达到 3 eV。模型在 `Yes` 和 `No` 两个候选词元之间作选择，分数表示它对 `Yes` 的相对偏好。这个分数没有能量单位，也未经过概率校准。

## HSE 计算名额有限时怎么选？

在[筛选图](https://byhaochen.github.io/GapLens/?lang=zh#screening)里拖动 **HSE 预算**滑块。这里假定测试集中 1,562 个结构的 GGA 带隙均已知。

| HSE 预算 | 选中 | 命中 | 漏掉 |
|:--|--:|--:|--:|
| 25% | 391 | 391 | 310 |
| 40% | 625 | 608 | 93 |

预算为 25% 时，选出的 391 条全部达标，同时漏掉了 310 条。再增加 234 个名额，可以多找回 217 条。这是对已有数据的回测，未测量实际节省的计算时间或费用。

<p><a href="https://byhaochen.github.io/GapLens/?lang=zh#screening"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-zh-dark-small.webp?v=2758ccb6fe"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-zh-light-small.webp?v=61377dfe2d"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-zh-dark.webp?v=91debc1a47"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/explorer-zh-light.webp?v=8f3492c06c" alt="HSE 预算为 40% 时，微调后的 Qwen 命中 608 个达标结构，漏掉 93 个。"></picture></a></p>

<details>
<summary>如果只能给一半样本做 GGA 呢？</summary>

在[探索性回放](https://byhaochen.github.io/GapLens/?lang=zh#policy)中，先用化学式打分，再优先给离 0.5 分界线最近的 781 条记录补上 GGA 带隙。平衡准确率为 **90.4%**，随机分配相同名额的理论期望为 **83.9%**。补充这些信息纠正了 276 个错误，也引入了 27 个新错误。[逐档结果](reports/policy.json)

</details>

下载仓库后，双击 [docs/index.html](docs/index.html) 即可离线查看已保存的 Qwen 预测。网页的 [试一个化学式](https://byhaochen.github.io/GapLens/?lang=zh#local) 在浏览器中实时运行逻辑回归。用 Qwen 预测新输入请启动下方的本机服务。

## 在本机运行 Qwen

建议使用 Python 3.12，在仓库根目录新建并激活虚拟环境后运行以下命令。

```bash
python -m pip install ".[model]"
gaplens fetch
gaplens predict BiFeO3
gaplens predict BiFeO3 --gga 2.26
gaplens batch examples/materials.csv
gaplens serve
```

仓库已包含[训练好的适配器](gaplens/adapter)。`gaplens fetch` 会下载约 1 GB 的[指定版本基础模型文件](gaplens/fetch.py)，并逐一核对六个文件的校验值。运行 `gaplens serve` 后打开[本机页面](http://127.0.0.1:8765)。服务只监听本机地址，下载完成后可以在 CPU 或 Apple Silicon 上离线推理。

<details>
<summary>核对两个 BiFeO₃ 样本的输出，查看本机页面</summary>

运行 `gaplens batch examples/materials.csv` 时，可以用下面两条记录核对本机输出。

| 编号 | GGA | 分数 | HSE |
|:--|--:|--:|--:|
| SM-15062 | 0.66 eV | 0.004 | 1.575 eV |
| SM-15898 | 2.26 eV | 0.793 | 3.333 eV |

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-zh-dark-small.webp?v=484f36eaca"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-zh-light-small.webp?v=8ebfa0972b"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-zh-dark.webp?v=1dceede985"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/docs/assets/local-zh-light.webp?v=fb05b9f921" alt="BiFeO₃ 的 GGA 带隙为 2.26 eV 时，逻辑回归得分为 0.770，使用 LoRA 的 Qwen 得分为 0.793。"></picture></p>

</details>

## 微调带来了多大提升？

我冻结了基础模型约 **4.94 亿个参数**，只训练最后三个注意力模块中的 **110,592 个参数**，LoRA 的秩设为 8。在一台 18 GB 内存的 M3 Pro 上，缓存前 21 层的输出约需四分钟。之后用三个随机种子分别训练，每次约八分钟。

SNUMAT 的 10,457 条记录按元素集合划分，同一化学体系的所有结构都留在同一集合。测试集覆盖 **970 个独立留出的化学体系**。同一个适配器处理两种输入。各方法均在相同的 1,562 条记录上评测，每格依次列出 **ROC AUC / 平衡准确率**。

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-zh-night-small.svg?v=8832a112c8"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-zh-day-small.svg?v=c0601a2521"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-zh-night.svg?v=8496c0e40e"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/GapLens/main/assets/readme/benchmark-zh-day.svg?v=8c0eb58697" alt="970 个独立留出化学体系上的 ROC AUC 对比：仅化学式与化学式加 GGA 在极端随机树、逻辑回归、Qwen + LoRA、冻结 Qwen 加线性探针、仅 GGA 与原始 Qwen 之间的表现。"></picture></p>

| 方法 | 仅化学式 | 化学式 + GGA |
|:--|--:|--:|
| 训练集正例比例 | 0.500 / 50.0% | 0.500 / 50.0% |
| 原始 Qwen | 0.411 / 49.1% | 0.457 / 49.8% |
| 冻结 Qwen 加线性探针 | 0.813 / 71.7% | 0.976 / 92.0% |
| **Qwen + LoRA** | **0.832 / 74.7%** | **0.985 / 93.0%** |
| 仅 GGA | — | 0.968 / 90.8% |
| 元素比例加逻辑回归 | 0.856 / 79.0% | 0.985 / 94.3% |
| 元素比例加极端随机树 | 0.888 / 81.4% | 0.989 / 94.9% |

加入 GGA 后，LoRA 模型的 AUC 从 0.8316 升至 0.9852，提升约 **0.154**。两种输入条件下，极端随机树的指标都最高。如果实际筛选只用到这两类输入，我会优先尝试树模型。微调实验则量化了小型语言模型从相同信息中能学到多少。

[评测方法](PROTOCOL.md) · [训练曲线和失败案例](MODEL_CARD.md) · [评测指标](reports/metrics.json) · [配对不确定性区间](reports/intervals.json) · [自动测试](https://github.com/byhaochen/GapLens/actions/workflows/test.yml)

## 复现实验

测试和重建网页只需已保存的预测结果，无需下载基础模型。请使用新建的虚拟环境。

```bash
python -m pip install ".[model,dev,eval]"
python -m pytest -q
python -m tools.policy --out runs/policy.json
python -m tools.viewer --out runs/data.js
python -m tools.portable --out runs/linear.js
```

<details>
<summary>先用 128 个结构跑一轮训练</summary>

```bash
gaplens fetch
python -m tools.cache
python -m tools.train --limit 128 --epochs 1 --out runs/smoke
gaplens predict BiFeO3 --gga 2.26 --adapter runs/smoke/adapter
```

这个小规模示例用于检查训练流程。复现上表结果请使用下方的完整训练命令。

</details>

完整实验使用三个随机种子，每次训练六轮，按验证集损失选择模型。每次训练请指定新的输出目录。三个种子可共享约 2 GB 的特征缓存。

```bash
gaplens fetch
python -m tools.cache
python -m tools.train --seed 42 --out runs/seed42
python -m tools.train --seed 17 --out runs/seed17
python -m tools.train --seed 73 --out runs/seed73
python -m tools.evaluate --adapter runs/seed42/adapter --repeat 17 73 --device cpu --out runs/eval
python -m tools.policy --predictions runs/eval/predictions.csv --out runs/eval/policy.json
```

已有缓存时，执行 `python -m tools.evaluate --device cpu --out runs/recheck` 即可只评测仓库自带的适配器。详见[模型说明](MODEL_CARD.md)和[英文复现步骤](README.md#reproduce)。

## 适用范围与数据来源

命令行支持 `BaTiO3` 等简单整数化学式，覆盖训练集中的 73 种元素，不支持非整数占位。评测目标是计算得到的电子带隙是否达到阈值。实验光学带隙、缺陷能级和器件性能均超出适用范围。无法排除基础模型在预训练时接触过相关数据，尚未做生产或实验验证。

数据和主图中的九条参考带隙改编自 [Kim 等人的 SNUMAT v7](https://doi.org/10.6084/m9.figshare.12839240.v7)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[数据审计](DATA.md)记录了筛选、化学式约分、数值精度和分组方式。基础模型 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 使用 Apache-2.0 许可。[适配器说明](gaplens/adapter/README.md)
