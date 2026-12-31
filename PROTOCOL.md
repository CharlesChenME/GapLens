# Evaluation protocol

**Decision.** For a SNUMAT entry, is the stored HSE electronic band gap at least 3.0 eV? This is a fixed screening threshold chosen for this project. The optical gap is not used. Predictions are scored per structure even if two rows have the same chemical composition.

**Two views.** Give the same model the reduced formula, then independently the formula plus the source GGA electronic gap rounded to two decimal places. Each structure creates two training records. The GGA-assisted view requires this lower-fidelity calculation at inference. The second view does not have access to the first prediction.

**Partitions.** Chemical systems stay together. The first ten hexadecimal digits of SHA-256 over alphabetically joined unique element symbols with a hyphen give a bucket modulo 100. Buckets 0–69 train, 70–84 validate, 85–99 test. At the split boundary there are 7,300 training, 1,595 validation and 1,562 test structures. Keep all eligible systems, including repeated formulae, contradictory polymorph labels and zero gaps.

**Training.** Use Qwen2.5-0.5B-Instruct with a LoRA adapter on q, v and output projections of the final three attention blocks. Rank 8, alpha 16, adapter dropout 0.05. Train for six epochs with batch size 32. AdamW uses a peak learning rate of 0.0006, warmup over the first 6% of steps, then cosine decay to 10% of peak. Weight decay is 0.01 and gradient norm is clipped at 1. Select the epoch with the lowest average validation log loss across the two views. The default published adapter uses seed 42. Seeds 17 and 73 measure training variation. Do not choose a seed on the test set.

**Scoring.** Compare logits for exactly two next tokens, No and Yes. Use their normalized binary score and a threshold of 0.5. No free-form parsing. Report ROC AUC, balanced accuracy, macro F1, log loss, Brier score and shortlist performance. Use uncalibrated raw scores for the main language model results. Re-evaluate the saved adapter via full, uncached inference.

**Comparators.** Include a constant training prevalence, regularized logistic regression on element fractions, an Extra Trees model and a logistic readout of frozen Qwen embeddings. In the GGA view the numerical baselines receive the same rounded gap. Also compare against a scalar GGA-only ranker. Evaluate the original Qwen with the exact same prompt. Use predicted scores to rank a 25% screening budget. Include matched comparisons and uncertainty resampling whole chemical systems.

**Interpretation.** This is an evaluation on one filtered database. Pretraining exposure is unknown. A formula cannot identify a polymorph. The test is open and retrospective, with no external prospective cohort or claimed DFT speedup.
