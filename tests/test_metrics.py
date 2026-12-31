import numpy as np
import pytest

from gaplens.metrics import evaluate, log_odds, paired_bootstrap, shortlist, sigmoid, weighted_auc


def test_tied_positives_at_cutoff():
    result = shortlist([1, 1, 1, 0, 0], [4, 2, 2, 2, 1], 0.4)
    assert result["budget"] == 2
    assert result["hits"] == pytest.approx(1 + 2 / 3)
    assert result["precision"] == pytest.approx(5 / 6)
    assert result["recall"] == pytest.approx(5 / 9)


def test_constant_model():
    y = [1, 0, 1, 1, 0]
    m = evaluate(y, [1] * len(y))
    assert m["auc"] == 0.5
    assert m["balanced_accuracy"] == 0.5
    assert m["top_quarter"]["precision"] == pytest.approx(0.6)
    assert m["confusion"] == dict(tp=3, fp=2, tn=0, fn=0)


def test_extreme_and_well_ordered_scores():
    assert evaluate([1, 0], [1000, -1000])["auc"] == 1.0
    assert evaluate([1, 0], [-1000, 1000])["auc"] == 0.0
    assert evaluate([1, 0], [1000, -1000])["logloss"] == 0.0
    assert evaluate([1, 0], [-1000, 1000])["logloss"] == 1000
    p = np.asarray([0.001, 0.4, 0.82, 0.99])
    np.testing.assert_allclose(sigmoid(log_odds(p)), p)


def test_fraction_and_single_class():
    with pytest.raises(ValueError):
        evaluate([1, 1], [1, 1])
    with pytest.raises(ValueError):
        shortlist([0, 1], [1, 0], 1.2)


def test_auc_by_all_pairs():
    y = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    score = np.array([3, 5, 3, 7, 5, 4])
    weights = np.array([[1, 1, 1, 1, 1, 1], [2, 1, 0, 1, 1, 1]])
    for got, w in zip(weighted_auc(y, score, weights), weights, strict=True):
        scores = score.repeat(w)
        classes = y.repeat(w)
        pairs = scores[classes == 1, None] - scores[classes == 0]
        assert got == pytest.approx(np.mean((pairs > 0) + 0.5 * (pairs == 0)))


def test_identical_models_have_zero_bootstrap_interval():
    z = np.array([1, -0.2, 1, 1, -1, 0])
    result = paired_bootstrap(
        [1, 0, 1, 0, 0, 1], ["a", "a", "b", "b", "c", "c"], dict(lora=z, clone=z), draws=123
    )
    assert result["clone"] == dict(auc=[0, 0], balanced_accuracy=[0, 0])
