"""Train the exact same linear baselines and export browser-sized parameters."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gaplens.dataset import VIEWS, parse_formula, records

from .baselines import fit_logistic, fractions


def fit():
    train = [r for r in records() if r.split == "train"]
    vocab = sorted({e for r in train for e in r.system.split("-")})
    comp = fractions(train, vocab)
    labels = np.array([r.target for r in train])
    gga = np.array([r.gga for r in train])[:, None]
    params = []
    for x in (comp, np.hstack([comp, gga])):
        scaler, classifier = fit_logistic(x, labels, np.ones(len(train), dtype=bool), 1.0)
        weights = classifier.coef_[0] / scaler.scale_
        bias = float(classifier.intercept_[0] - weights @ scaler.mean_)
        z = x @ weights + bias
        np.testing.assert_allclose(z, classifier.decision_function(scaler.transform(x)), atol=1e-8)
        params.append(dict(weights=weights.tolist(), bias=bias))
    return dict(elements=vocab, models=params, maximum=float(gga.max()))


def score(params, formula, gap=None):
    counts = parse_formula(formula)
    total = sum(counts.values())
    if not counts.keys() <= set(params["elements"]):
        raise ValueError("Out-of-scope element")
    x = [counts.get(e, 0) / total for e in params["elements"]]
    model = params["models"][int(gap is not None)]
    if gap is not None:
        x.append(gap)
    return model["bias"] + sum(a * b for a, b in zip(x, model["weights"], strict=True))


def verify(params, path):
    with path.open() as stream:
        samples = list(csv.DictReader(stream))
    actual = [
        score(params, r["formula"], None if r["view"] == VIEWS[0] else float(r["gga_eV"]))
        for r in samples
    ]
    reference = [float(r["linear_logit"]) for r in samples]
    delta = max(abs(a - b) for a, b in zip(actual, reference, strict=True))
    np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=0)
    return len(actual), delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/linear.js"))
    parser.add_argument("--predictions", type=Path, default=Path("reports/predictions.csv"))
    args = parser.parse_args()
    params = fit()
    n, delta = verify(params, args.predictions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "// Frozen training-only logistic models from tools.portable\nwindow.LINEAR = "
        + json.dumps(params, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    print(f"Checked {n} test logits. Maximum absolute error {delta:.3g}.")


if __name__ == "__main__":
    main()
