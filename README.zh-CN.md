# GapLens · 哪些晶体值得优先做 HSE 计算？

在一批新材料里，怎样找出 HSE 电子带隙至少为 3 eV 的候选？GapLens 用同一个微调过的 Qwen 模型分别读入化学式、化学式加 GGA 带隙，衡量一次较低成本的计算提供了多少额外信息。

**[打开在线演示 →](https://charleschenme.github.io/GapLens/)** · [English](README.md) · [评测约定](PROTOCOL.md) · [模型与复现](MODEL_CARD.md) · [数据审计](DATA.md) · [逐条预测](reports/predictions.csv)

[![可以切换模型、输入条件和 HSE 预算的筛选图](docs/assets/explorer.png)](https://charleschenme.github.io/GapLens/)

## 不装 Python 也能试

下载仓库，直接双击 `docs/index.html`。网页可离线使用。

- **换一个输入。** 试试 BiFeO₃。测试集里有九条相同化学式的记录，其中五条达到阈值，四条没有。只给化学式时，模型只能给出同一个分数。
- **换一个预算。** 假定所有候选的 GGA 带隙均已知。HSE 名额为 40% 时，微调模型选出的 625 条里有 608 条达标。名额降到 25% 后，选出的 391 条全部达标，同时漏掉 310 条。高精确率和高召回率是两回事。
- **换一个模型。** 网页最后可以输入自己的化学式，在浏览器里实时运行逻辑回归。网页中的 Qwen 基准结果来自已经保存的预测。新输入要使用 Qwen，可以启动下面的本机服务。

## 用自己的电脑跑 Qwen

推荐 Python 3.12，在虚拟环境中进入仓库根目录。

```bash
python -m pip install ".[model]"
gaplens fetch
gaplens predict BiFeO3
gaplens predict BiFeO3 --gga 2.26
gaplens batch examples/materials.csv
gaplens serve
```

首次运行 `gaplens fetch` 会下载约 1 GB 的官方模型和配置并核验文件。仓库随附约 445 KB 的 LoRA 权重。启动服务后打开 [本机页面](http://127.0.0.1:8765)，在底部对比两个模型。按 Ctrl+C 退出。预测无需云端接口。

![同一输入在逻辑回归与 Qwen LoRA 上的实时对照](docs/assets/local.png)

例如 SNUMAT 的 SM-15898 记录，输入 `BiFeO3` 时，Qwen 微调版给出 0.265，加上 GGA 带隙 2.26 eV 后得到 0.793，参考 HSE 带隙为 3.333 eV。分数由 Yes 和 No 两个候选词元的相对倾向得到，不能当作带隙值或经过校准的成功概率。

## 模型学到了什么

用了 10,457 条计算记录，按元素集合划分训练、验证和测试集。一个化学体系的所有化学计量比和结构都留在同一集合。测试集包含 970 个不同的元素集合、1,562 个结构。每列比较完全相同的候选。

| 方法 | 只看化学式 AUC | 平衡准确率 | 加入 GGA 后 AUC | 平衡准确率 |
|---|---:|---:|---:|---:|
| 原始 Qwen，同一提示词 | 0.411 | 49.1% | 0.457 | 49.8% |
| 冻结 Qwen 特征加线性分类器 | 0.813 | 71.7% | 0.976 | 92.0% |
| **Qwen + LoRA** | **0.832** | **74.7%** | **0.985** | **93.0%** |
| 仅 GGA | — | — | 0.968 | 90.8% |
| 元素比例加逻辑回归 | 0.856 | 79.0% | 0.985 | 94.3% |
| 元素比例加极端随机树 | 0.888 | 81.4% | 0.989 | 94.9% |

**对这个任务，物理输入很有价值。** 微调改善了 Qwen 在固定提示词上的表现。给定相同的化学式和 GGA，简单的树模型仍表现最好。如果只需这两个输入，优先试树模型有充分依据。

**如果 GGA 预算也有限呢？** 另做了一项探索性回放，先用化学式打分，再优先给离 0.5 最近的候选补充 GGA。只补充 781 条时，LoRA 平衡准确率为 90.4%，随机分配相同数量的理论期望为 83.9%。这批补算信息纠正了 276 个错误，也引入了 27 个新错误。回放按条目计数，尚未测量真实计算时间或费用。

## 从一次小规模训练开始

模型固定了 Qwen 原有的约 4.94 亿个参数，只更新最后三个注意力模块中的 110,592 个 LoRA 参数。先缓存前 21 层结果，再训练后 3 层适配器，最终重新加载模型做完整推理。

```bash
python -m pip install ".[model,dev,eval]"
python -m pytest -q
gaplens fetch
python -m tools.cache
python -m tools.train --limit 128 --epochs 1 --out runs/smoke
gaplens predict BiFeO3 --gga 2.26 --adapter runs/smoke/adapter
```

小规模训练只用于走通流程。完整实验使用三个随机种子，每次训练六轮，按验证集损失选择模型。详见[完整命令](README.md#reproduce)、[逐轮损失与三次训练结果](MODEL_CARD.md)和[配对区间](reports/intervals.json)。

## 适用范围

只接受简单整数化学式，如 `BaTiO3`。当前覆盖训练集中的 73 种元素。不能用分数判断缺陷能级、非整数占位、实验光学带隙或器件性能。即便元素组合未在微调中见过，也无法排除基础模型曾从公开数据接触过相关材料。

数据改编自 [Kim 等人的 SNUMAT v7](https://doi.org/10.6084/m9.figshare.12839240.v7)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，做了筛选、化学式约分、分组和格式转换。基础模型为 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)，采用 Apache 2.0 许可。
