"""Test the complete reproducibility path without downloading a base model."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from gaplens.dataset import VIEWS, digest, records
from gaplens.metrics import evaluate
from tools import policy, viewer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports"


def test_rebuild_heldout_report(tmp_path):
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    assert metrics["adapter_sha256"]["lora"] == digest(
        ROOT / "gaplens/adapter/adapter_model.safetensors"
    )
    expected = {(r.uid, v): r for r in records() if r.split == "test" for v in VIEWS}
    with (SOURCE / "predictions.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    actual = {(r["id"], r["view"]) for r in samples}
    assert len(samples) == len(actual)
    assert actual == expected.keys()
    for r in samples:
        ref = expected[r["id"], r["view"]]
        assert int(r["target"]) == ref.target
        assert (r["formula"], r["system"]) == (ref.formula, ref.system)
        assert (float(r["hse_eV"]), float(r["gga_eV"])) == (ref.hse, ref.gga)
    for v in VIEWS:
        part = [r for r in samples if r["view"] == v]
        for name, result in metrics["views"][v].items():
            labels = [int(r["target"]) for r in part]
            z = [float(r[name + "_logit"]) for r in part]
            assert viewer._equivalent(evaluate(labels, z), result)
    target = tmp_path / "policy.json"
    assert viewer._equivalent(
        policy.build(SOURCE / "predictions.csv", target)["cascade"]["lora"][3],
        json.loads((SOURCE / "policy.json").read_text())["cascade"]["lora"][3],
    )
    rebuilt = tmp_path / "data.js"
    viewer.build(SOURCE, rebuilt)

    def decode(js):
        return json.loads(js.read_text().split("window.GAP = ", 1)[1].strip().removesuffix(";"))

    website = decode(ROOT / "docs/data.js")
    rebuilt = decode(rebuilt)
    assert website.keys() == rebuilt.keys()
    for k in website:
        if k == "metrics":
            for a, b in zip(website[k], rebuilt[k], strict=True):
                assert viewer._equivalent(a, b)
        else:
            assert website[k] == rebuilt[k]


def test_acquisition_is_blind_and_permutation_equivariant():
    ids = ["one", "two", "three", "four", "five"]
    z = np.array([3.2, -0.5, 0.1, 0.5, 1.0])
    mask = policy.acquire(z, ids, 2)
    assert mask.sum() == 2 and mask[2] and (mask[1] ^ mask[3])
    order = [4, 3, 0, 1, 2]
    reordered = policy.acquire(z[order], [ids[i] for i in order], 2)
    np.testing.assert_array_equal(reordered, mask[order])
    with pytest.raises(ValueError):
        policy.acquire(z, ids, len(ids) + 1)


def test_uniform_allocation_expected_value_by_enumeration():
    ids = list("abcde")
    y = np.array([1, 0, 0, 0, 1])
    first = np.array([1, 2, 1, -3, -1.2])
    second = np.array([-1, -2, -1, -3, 1.2])
    for result in policy.analyse(y, first, second, ids):
        values = []
        for ix in combinations(range(len(y)), result["calls"]):
            replay = first.copy()
            replay[list(ix)] = second[list(ix)]
            values.append(evaluate(y, replay)["balanced_accuracy"])
        assert result["random_expected"] == pytest.approx(np.mean(values))
        if result["calls"] in (0, len(y)):
            assert result["lift"] == pytest.approx(0.0)


def test_portable_parameters_match_all_saved_logits():
    from tools.portable import verify

    payload = (ROOT / "docs/linear.js").read_text().split("window.LINEAR = ", 1)[1]
    params = json.loads(payload.strip().removesuffix(";"))
    n, delta = verify(params, SOURCE / "predictions.csv")
    assert n == 3124 and delta < 1e-6
