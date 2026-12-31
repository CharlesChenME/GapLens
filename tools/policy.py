"""Exploratory acquisition policy from paired, already fixed test scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from gaplens.dataset import VIEWS
from gaplens.metrics import evaluate, sigmoid

FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def acquire(initial, ids, budget):
    """Choose small absolute margins first. Break ties by an ID hash, without labels."""
    if len(initial) != len(ids) or not 0 <= budget <= len(ids):
        raise ValueError("Check input length and budget.")
    tie = [hashlib.sha256(uid.encode()).hexdigest() for uid in ids]
    order = sorted(range(len(ids)), key=lambda i: (abs(initial[i]), tie[i]))
    chosen = np.zeros(len(ids), dtype=bool)
    chosen[order[:budget]] = True
    return chosen


def analyse(y, z0, z1, ids):
    first = evaluate(y, z0)["balanced_accuracy"]
    final = evaluate(y, z1)["balanced_accuracy"]
    result = []
    for part in FRACTIONS:
        k = int(np.ceil(part * len(y)))
        mask = acquire(z0, ids, k)
        combined = np.where(mask, z1, z0)
        data = evaluate(y, combined)
        # Expected balanced accuracy is linear because class counts are fixed.
        expected = first + (final - first) * k / len(y)
        result.append(
            dict(
                fraction=part,
                calls=k,
                balanced_accuracy=data["balanced_accuracy"],
                random_expected=expected,
                lift=data["balanced_accuracy"] - expected,
                corrected=int(np.sum(((z0 >= 0) != y) & ((combined >= 0) == y))),
                broken=int(np.sum(((z0 >= 0) == y) & ((combined >= 0) != y))),
            )
        )
    return result


def build(path, out):
    with path.open() as stream:
        table = list(csv.DictReader(stream))
    a, b = ([r for r in table if r["view"] == view] for view in VIEWS)
    ids = [r["id"] for r in a]
    if ids != [r["id"] for r in b] or len(set(ids)) != len(ids):
        raise ValueError("Expected paired scores per structure.")
    y = np.asarray([int(r["target"]) for r in a])

    def logits(t, name):
        return np.array([float(r[name + "_logit"]) for r in t])

    methods = ["lora", "trees", "linear", "probe"]
    cascade = {name: analyse(y, logits(a, name), logits(b, name), ids) for name in methods}
    scalar = sigmoid(logits(b, "gga_only"))
    subsets = {
        "gga_score_0.2_to_0.8": (scalar >= 0.2) & (scalar <= 0.8),
        "contains_Fe": np.array(["Fe" in r["system"].split("-") for r in b]),
        "contains_O": np.array(["O" in r["system"].split("-") for r in b]),
    }
    slices = {}
    for key, mask in subsets.items():
        scores = {}
        for name in [*methods, "gga_only"]:
            d = evaluate(y[mask], logits(b, name)[mask])
            scores[name] = {metric: d[metric] for metric in ("balanced_accuracy", "auc", "brier")}
        slices[key] = {"n": int(mask.sum()), "positive": int(y[mask].sum()), "metrics": scores}
    result = dict(status="exploratory_post_hoc", cascade=cascade, subsets=slices)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for model, entries in cascade.items():
        print(
            model,
            " | ".join(
                f"{r['calls']} GGA, {r['balanced_accuracy']:.3f} ({r['lift']:+.3f})"
                for r in entries
            ),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("reports/predictions.csv"))
    p.add_argument("--out", type=Path, default=Path("runs/policy.json"))
    a = p.parse_args()
    build(a.predictions, a.out)
