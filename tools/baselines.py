"""Independent comparators fit on train only. No HSE values in input features."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gaplens.dataset import parse_formula
from gaplens.metrics import log_odds


def fractions(rows, vocabulary):
    order = {element: i for i, element in enumerate(vocabulary)}
    values = np.zeros((len(rows), len(order)))
    for i, r in enumerate(rows):
        atoms = parse_formula(r.formula)
        total = sum(atoms.values())
        for s, n in atoms.items():
            if s in order:
                values[i, order[s]] = n / total
    return values


def fit_logistic(x, labels, train, regularization):
    fitted = make_pipeline(
        StandardScaler(), LogisticRegression(C=regularization, max_iter=3000, solver="lbfgs")
    )
    return fitted.fit(x[train], labels[train])


def logistic(x, labels, train, holdout, regularization):
    fitted = fit_logistic(x, labels, train, regularization)
    return fitted.decision_function(x[holdout])


def baselines(rows, cache, split):
    """Report each of the two views on identical chemical systems."""
    train = np.array([r.split == "train" for r in rows])
    ix = np.array([r.split == split for r in rows])
    labels = np.array([r.target for r in rows])
    vocab = sorted({e for r in rows if r.split == "train" for e in r.system.split("-")})
    comp = fractions(rows, vocab)
    gga = np.array([r.gga for r in rows])[:, None]
    lookup = np.load(cache / "ids.npy", allow_pickle=False)
    hidden = np.load(cache / "probe.npy", allow_pickle=False, mmap_mode="r")
    zero = np.load(cache / "base_logits.npy", allow_pickle=False)
    scores = []
    for i in [0, 1]:
        ids = lookup[i::2]
        x = comp if i == 0 else np.hstack([comp, gga])
        result = {
            "prior": np.full(ix.sum(), float(log_odds(labels[train].mean()))),
            "base": zero[ids[ix]].astype(float),
            "linear": logistic(x, labels, train, ix, 1.0),
            "probe": logistic(hidden[ids].astype(float), labels, train, ix, 0.01),
        }
        clf = ExtraTreesClassifier(
            n_estimators=256, max_features=0.5, min_samples_leaf=2, n_jobs=2, random_state=42
        )
        clf.fit(x[train], labels[train])
        result["trees"] = log_odds(clf.predict_proba(x[ix])[:, 1])
        if i == 1:
            result["gga_only"] = logistic(gga, labels, train, ix, 1.0)
        scores.append(result)
    return scores
