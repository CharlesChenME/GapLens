# GapLens model card

**Question.** Does this SNUMAT entry have a computed HSE electronic band gap of at least 3.0 eV? The result is a ranking score and a binary decision. The model does not return a continuous band gap.

[Checkpoint](gaplens/adapter) · [Data and license](DATA.md) · [Training protocol](PROTOCOL.md) · [All test logits](reports/predictions.csv)

## Input and output

An example held-out structure is SM-15898. Only the following messages enter the model.

```text
system    Is the HSE band gap >= 3 eV? Answer Yes or No.
user      BiFeO3 | GGA 2.26 eV
assistant
```

The formula-only variant ends the user turn at `BiFeO3`. Each example is an independent forward pass, using the pinned Qwen chat template with an empty assistant turn. The model sees neither a record identifier nor the HSE value, coordinates or database name.

Take the decoder's last real prompt position. Project its hidden vector onto the original language head for the tokens `No` and `Yes`. Both are checked to be single tokens. The stored logit is z = logit(Yes) − logit(No). The displayed score is sigmoid(z). The decision is Yes when z ≥ 0. Training minimizes cross-entropy over **these two options**. There is no sampling, free-form answer parser or full-vocabulary generation loss. A high score can be wrong.

## Adaptation on a laptop

- **Base.** [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), revision `7ae557604adf67be50417f59c2c2f167def9a775`. All 494,032,768 existing parameters stay frozen.
- **PEFT.** Rank-8 LoRA with α = 16 and dropout 0.05 on `q_proj`, `v_proj` and `o_proj` in blocks 21–23, numbered from zero. The update adds 110,592 trainable parameters, 0.0224% of the base size. Only the adapter's 18 tensors are distributed.
- **Reuse.** Store the first 21 blocks' activations once as FP16, then restore FP32 for the final three blocks. Among 20,914 paired inputs, 18,888 have distinct prompts. A lookup replicates the appropriate activations for each original example. The embedding probe uses frozen full-depth FP32 states. All cache indices, hashes and timing live in [cache.json](reports/cache.json).
- **Numerical check.** Right padding is masked by causality at the selected positions. The cache builder compares the split decoder with unpadded library calls on three examples. The largest observed absolute token-logit difference was 0.000021. FP16 storage changed selected token logits by at most 0.00435 on the first batch. These checks cover representative samples only. Test adapters run through a reloaded, full FP32 model on CPU with no cached activations.
- **Training.** Both prompt types appear in every epoch, shuffled together. 7,300 structures produce 14,600 training inputs. AdamW, peak learning rate 0.0006, 6% warmup and cosine decay, batch size 32, six epochs, 457 steps per epoch. Validation uses 3,190 inputs. Select the epoch with the lowest average validation log loss. Test data never choose a seed or checkpoint.

On one M3 Pro with 18 GB unified memory, prefix construction took about 253 seconds. The three Metal training runs took approximately 8–8.4 minutes each after caching. Disk use includes the 1 GB base, approximately 2 GB of activations and the Python environment. These are measurements on one machine. CPU runtime and exact results depend on the machine, library versions and floating-point kernels.

## Three seeds, same split

Seed 42 was specified in the protocol as the published adapter. Seeds 17 and 73 check variation across training runs. The scores below come from reloading each seed's validation-selected checkpoint.

| Seed | Best epoch | Validation loss | Formula AUC | Balanced accuracy | With GGA AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| [42](reports/history-42.json) | 3 | 0.3505 | 0.8316 | 74.73% | 0.9852 | 93.04% |
| [17](reports/history-17.json) | 3 | 0.3566 | 0.8306 | 74.56% | 0.9839 | 93.08% |
| [73](reports/history-73.json) | 4 | 0.3566 | 0.8420 | 75.63% | 0.9848 | 94.53% |

After the selected epoch, the seed-42 training loss keeps falling while validation loss rises. Reporting the last epoch simply because it trained longer would miss this behavior.

## What changes the result?

Each comparator receives the same input information in its column. See [baselines.py](tools/baselines.py). The scalar GGA-only model is included only in the second view.

| Comparator | What it tests |
|---|---|
| Constant training prevalence | How ties and class imbalance affect the metrics |
| Original Qwen | Whether this exact two-token prompt works without adaptation |
| Frozen Qwen + logistic probe | Whether a linear classifier can use the original last-token features |
| Element fractions + logistic regression | How far a simple numerical model gets |
| Extra Trees | Whether nonlinear tabular interactions outperform the text representation |
| GGA alone + logistic regression | How much information one lower-fidelity calculation already contains |

Logistic models fit training-only standardization. C is 0.01 for the probe and 1 for the other logistic models. Extra Trees uses 256 trees, feature fraction 0.5 and a minimum leaf of two. The browser calculator folds each scaler into the logistic weights and bias. [A Node test](tests/portable.cjs) compares all 3,124 logits with scikit-learn predictions. The online version computes new linear predictions entirely in the browser. New Qwen predictions require the local server.

**Uncertainty.** Resample the 970 test element sets with replacement 2,000 times and preserve all rows of every sampled set. Compute paired differences with fixed predictions. The [95% percentile intervals](reports/intervals.json) for AUC changes are

| Comparison | Difference | Interval |
|---|---:|---:|
| Add GGA to LoRA | +0.1537 | [+0.1317, +0.1768] |
| Assisted LoRA minus GGA alone | +0.0170 | [+0.0105, +0.0242] |
| Assisted LoRA minus assisted logistic model | −0.0002 | [−0.0044, +0.0040] |
| Assisted LoRA minus assisted trees | −0.0039 | [−0.0080, −0.0002] |

Intervals describe variation in the sampled test systems, conditional on fitted models. They do not address variation across different databases, alternative prompts or pretraining exposure. AUC evaluates ranking. Balanced accuracy averages sensitivity and specificity at a fixed decision threshold. A shortlist uses the highest scores, rounding its size up and assigning fractional expected credit for ties at the cutoff.

## Failure analysis

- **Ambiguous input.** Nine BiFeO₃ test entries share a formula. Five are positive and four negative. The formula-only adapter classifies all nine as negative. Across the 22 mixed test formulas, even choosing the majority label separately for every formula with hindsight would leave at least 27 mistakes among 1,562 entries. This is a lower bound for deterministic formula-only classification on this table.
- **Confident miss.** SM-1348, Ge₃N₄, has a stored GGA gap of 1.77 eV and HSE gap of 3.264 eV. The assisted Yes score is only 0.035. For the whole test set the assisted adapter misses 74 positives and selects 29 negatives at 0.5.
- **Difficult cases.** A post-hoc slice isolates 321 entries where the scalar GGA-only model scores between 0.2 and 0.8. Balanced accuracy on that subset is 69.7% for GGA alone, 80.5% for LoRA and 86.5% for trees. The subset is defined using a comparator and is descriptive only.

## Two budgets

The main experiment ranks entries for an **HSE** follow-up. At a 25% budget, the assisted LoRA shortlist contains 391 positives. That is high precision with 55.8% recall. This result cannot guarantee future perfect precision.

The [separate post-hoc replay](tools/policy.py) assigns a **GGA** budget. Start with formula logits. Sort by increasing absolute logit and break ties with a deterministic hash of the record identifier, without HSE labels or GGA. Replace only selected scores with their assisted counterparts. At 781 observations the LoRA policy corrects 276 errors and creates 27 new errors. For a uniform sample of k out of N structures the expected balanced accuracy equals the formula-only value plus k/N times the difference between all-GGA and formula-only performance. Linearity holds because the class denominators are fixed. See [policy.json](reports/policy.json).

These are simulated allocations. No real DFT jobs were run or timed. A realistic policy would account for atom counts, k-point density, convergence failures and the value of missed candidates.

## Reproduce or modify

Python 3.12 and the versions in [constraints.txt](constraints.txt) were used on macOS. Run all `tools` commands from the repository root. Start in an empty environment. Use the extra constraints only when compatible wheels exist.

```bash
python -m pip install -c constraints.txt ".[model,dev,eval]"
gaplens fetch
python -m tools.cache
python -m tools.train --limit 128 --epochs 1 --out runs/smoke
gaplens predict BiFeO3 --gga 2.26 --adapter runs/smoke/adapter
gaplens predict BiFeO3 --gga 2.26 --raw
```

This small run checks the training loop. It has only 128 training and 128 validation structures. The [README](README.md#reproduce) gives full-run commands. Change `--out` each time. Use `--device cpu` to force CPU or `--device mps` on supported Macs. The automatic setting selects Metal when available and otherwise CPU. You can point `GAPLENS_BASE` at a verified base directory. Inference reads local files only.

The CLI supports flat integer formulas such as `BaTiO3`. It refuses fractional occupancies and unknown training elements. A structure with vacancies or disorder cannot be represented faithfully by this interface. The trained task excludes experimental gap prediction, electronic-structure reconstruction, general chat and defect-level inference.
