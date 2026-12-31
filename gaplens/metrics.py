"""Pure NumPy metrics. Budget ties receive their fractional expected credit."""

from __future__ import annotations

import math

import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


def log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)
    return np.log(p) - np.log1p(-p)


def check(y, score):
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    if y.ndim != 1 or y.shape != score.shape or len(y) == 0 or not np.isfinite(score).all():
        raise ValueError("Expected finite, equally sized, nonempty score and label vectors.")
    if not np.isin(y, (0, 1)).all() or y.min() == y.max():
        raise ValueError("Both classes are required for balanced metrics.")
    return y, score


def shortlist(y, score, fraction=0.25):
    y, score = check(y, score)
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be positive and at most one.")
    k = math.ceil(len(y) * fraction)
    threshold = np.sort(score)[-k]
    above = score > threshold
    tied = score == threshold
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return dict(
        budget=int(k), hits=float(hits), precision=float(hits / k), recall=float(hits / y.sum())
    )


def weighted_auc(y, scores, weights):
    """ROC AUC with half-credit for ties and any number of weight vectors."""
    _, group = np.unique(scores, return_inverse=True)
    order = np.argsort(group, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1]
    pos = np.add.reduceat((weights * y)[..., order], starts, axis=-1)
    neg = np.add.reduceat((weights * (1 - y))[..., order], starts, axis=-1)
    concordance = (pos * (neg.cumsum(axis=-1) - 0.5 * neg)).sum(axis=-1)
    return concordance / (pos.sum(axis=-1) * neg.sum(axis=-1))


def evaluate(y, logits):
    y, z = check(y, logits)
    p = sigmoid(z)
    pred = z >= 0.0
    tp = float(y[pred].sum())
    tn = float((1 - y[~pred]).sum())
    fp = float(pred.sum() - tp)
    fn = float(len(y) - pred.sum() - tn)
    return dict(
        n=len(y),
        positive=int(y.sum()),
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        macro_f1=tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
        auc=float(weighted_auc(y, z, np.ones_like(y))),
        logloss=float(np.mean(np.logaddexp(0, z) - y * z)),
        brier=float(np.mean((p - y) ** 2)),
        confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
        top_quarter=shortlist(y, z),
    )


def paired_bootstrap(y, systems, logits, reference="lora", draws=2000):
    """Paired AUC and balanced accuracy gains, resampling whole chemical systems."""
    y = np.asarray(y, dtype=float)
    _, inv = np.unique(systems, return_inverse=True)
    n = inv.max() + 1
    rng = np.random.default_rng(42)
    dist = {k: [] for k in logits}
    for st in range(0, draws, 100):
        counted = rng.multinomial(n, [1 / n] * n, size=min(100, draws - st))
        weights = counted[:, inv]
        total_pos = weights @ y
        total_neg = weights @ (1 - y)
        use = (total_pos > 0) & (total_neg > 0)
        weights, total_pos, total_neg = weights[use], total_pos[use], total_neg[use]
        for k, z in logits.items():
            z = np.asarray(z)
            auc = weighted_auc(y, z, weights)
            tpr = (weights @ (y * (z >= 0))) / total_pos
            tnr = (weights @ ((1 - y) * (z < 0))) / total_neg
            dist[k].append(np.stack([auc, 0.5 * (tpr + tnr)], axis=1))
    dist = {k: np.vstack(v) for k, v in dist.items()}
    gains = {}
    for k, data in dist.items():
        if k == reference:
            continue
        limits = np.percentile(dist[reference] - data, [2.5, 97.5], axis=0).T
        gains[k] = dict(auc=limits[0].tolist(), balanced_accuracy=limits[1].tolist())
    return gains
