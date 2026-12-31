# Data audit

### Source

S. Kim, M. Lee, C. Hong, Y. Yoon, H. An, D. Lee, W. Jeong, D. Yoo, Y. Kang, Y. Youn and S. Han. [SNUMAT band-gap database, version 7](https://doi.org/10.6084/m9.figshare.12839240.v7). [Scientific Data 7, 387 (2020)](https://doi.org/10.1038/s41597-020-00723-8). The [versioned license record](https://api.datacite.org/dois/10.6084/m9.figshare.12839240.v7) identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The compact CSV, reference values in reports, example inputs and the test replay in `docs/data.js` contain adapted material from this release. Changes include filtering, reducing formulas, rounding GGA inputs, adding splits, selection of fields and joining model outputs. The original researchers do not endorse this project. The data license covers the data. A separate software license has not been granted for the original project code.

### Decision boundary

Use `Band_gap_HSE` for the target and optionally `Band_gap_GGA` as a feature. The 3.0 eV threshold is a project choice. It does not define a universal material class. SNUMAT uses a high-throughput protocol with PBE-relaxed structures and one-shot HSE06 evaluation at selected band edges. The stored quantities are protocol-dependent **computed electronic gaps**. No optical gap or experimental measurement enters the classifier.

A GGA result contains physical information about the particular structure. It costs a calculation to obtain in a new screening campaign. Reporting both input views and a GGA-only model distinguishes the value of that calculation from the value of the adapter.

### Rebuild

The repository includes [the compact table](gaplens/data/snumat.csv) and [the audit counts](gaplens/data/audit.json). To reconstruct both from the pinned 9 MB source, run from the project root

```bash
mkdir -p runs
curl -fL 'https://ndownloader.figshare.com/files/27536420' -o runs/snumat.zip
python -m tools.prepare runs/snumat.zip --out runs/rebuilt
cmp runs/rebuilt/snumat.csv gaplens/data/snumat.csv
cmp runs/rebuilt/audit.json gaplens/data/audit.json
```

[The converter](tools/prepare.py) checks SHA-256 before parsing JSON documents in the archive. It reads species and multiplicities from the relaxed structure, combines repeated symbols, maps D to H, reduces by the greatest common divisor and sorts by element symbol. For example, `Ti2O4` becomes `O2Ti`. No filename heuristics, structure IDs or HSE-derived descriptors are used to form prompts. GGA is formatted to two decimal places. Stored HSE precision is retained for the label.

The archive contains 10,477 JSON records. Nineteen lack a valid HSE gap and one has a negative HSE value. The remaining 10,457 structures include zero gaps, repeated compositions and cases near the cutoff. The archive contents determine these counts.

| Split | Entries | Element sets | Reduced formulas | Formulas with both labels | HSE ≥ 3 eV |
|---|---:|---:|---:|---:|---:|
| Train | 7,300 | 4,544 | 6,055 | 102 | 3,282 |
| Validation | 1,595 | 1,006 | 1,347 | 24 | 699 |
| Test | 1,562 | 970 | 1,308 | 22 | 701 |
| Total | 10,457 | 6,520 | 8,710 | 148 | 4,682 |

### Leakage and ambiguity

- The split depends only on the alphabetized element set. For `Bi-Fe-O` every stoichiometry goes to test. No set crosses a partition. The exact rule is in [PROTOCOL.md](PROTOCOL.md).
- All 73 elements in these data occur in training. The test stresses new combinations of known elements. It gives no direct evidence for unseen elements or a new database.
- The frozen network can encode all unique inputs up front. It receives no target labels. No normalizer, classifier or trainable representation fits on a held-out feature. Validation loss selects checkpoints.
- A reduced formula with both labels imposes irreducible error for a deterministic formula-only classifier. Distinct entries can encode different structures or computational states. An identical reduced formula does not by itself establish the cause of the gap difference.
- The database's own inclusion and electronic-structure protocols restrict the population. Qwen's pretraining corpus is not fully observable. A disjoint fine-tuning split cannot rule out pretraining exposure.

For a new study, freeze the protocol first and test on structures from another source using matched calculation settings. Report the cost and failures of obtaining GGA as well as the HSE follow-ups.
