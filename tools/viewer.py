"""Build the portable static demo from the saved test report."""

from __future__ import annotations

import argparse
import csv
import json
from math import isclose
from pathlib import Path

from gaplens.dataset import VIEWS
from gaplens.metrics import evaluate


def _equivalent(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equivalent(v, b[k]) for k, v in a.items())
        )
    return isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def build(source, path):
    metrics = json.loads((source / "metrics.json").read_text())
    if metrics["split"] != "test":
        raise ValueError("The public viewer expects the test partition.")
    models = ["lora", "base", "probe", "trees", "linear", "gga_only", "prior"]
    table = {}
    with (source / "predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            k = r["id"]
            base = [k, r["formula"], float(r["gga_eV"]), float(r["hse_eV"])]
            if k not in table:
                table[k] = base + [None, None]
            i = VIEWS.index(r["view"]) + 4
            if table[k][:4] != base or table[k][i] is not None:
                raise ValueError("Inconsistent rows.")
            table[k][i] = [float(r[m + "_logit"]) if r[m + "_logit"] else None for m in models]
    rows = list(table.values())
    if any(entry[-1] is None or entry[-2] is None for entry in rows):
        raise ValueError("Missing paired input.")
    labels = [int(a[3] >= 3) for a in rows]
    dashboard = []
    for j, key in enumerate(VIEWS):
        checks = {}
        for i, k in enumerate(models):
            logits = [row[4 + j][i] for row in rows]
            if logits[0] is None:
                continue
            actual = evaluate(labels, logits)
            if not _equivalent(actual, metrics["views"][key][k]):
                raise ValueError(f"Incorrect scores for {key} {k}")
            checks[k] = {
                field: actual[field]
                for field in ("auc", "balanced_accuracy", "macro_f1", "logloss", "brier")
            }
        dashboard.append(checks)
    history = json.loads((source / "history-42.json").read_text())
    loss = [[0, None, history["initial"]["logloss"]]] + [
        [step["epoch"], step["train_logloss"], step["validation"]["logloss"]]
        for step in history["epochs"]
    ]
    result = dict(
        policy=json.loads((source / "policy.json").read_text())["cascade"],
        models=models,
        rows=rows,
        metrics=dashboard,
        curve=loss,
        selected=history["best_epoch"],
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        "// SNUMAT v7 CC BY 4.0, adapted. See DATA.md. Generated via tools.viewer.\nwindow.GAP = "
        + json.dumps(result, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    print(f"Verified {len(rows)} test structures, {sum(labels)} positives. Wrote {path}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("runs/data.js"))
    a = p.parse_args()
    build(a.reports, a.out)
