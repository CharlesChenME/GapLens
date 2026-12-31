# GapLens LoRA adapter

This directory contains a local PEFT adapter trained for the SNUMAT HSE gap threshold task. It changes query, value and output projections in the final three attention blocks of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The original base is provided by the Qwen team under the [Apache License 2.0](LICENSE-QWEN). The original base weights and tokenizer are not bundled. The separate adapter tensors were learned on the [adapted data](../data/README.md) using the training code in this repository.

The checkpoint uses seed 42, validation-selected epoch 3 and 18 LoRA tensors. Inspect its digest in [metrics.json](../../reports/metrics.json). See [MODEL_CARD.md](../../MODEL_CARD.md) for the exact decision rule, the numeric baselines and limits. The score assumes the original tokenizer and a two-token readout. Avoid interpreting unrestricted chat generation as a screening result.
