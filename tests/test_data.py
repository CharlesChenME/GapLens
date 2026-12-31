import csv
import json
from textwrap import dedent

import pytest

from gaplens.cli import read_csv
from gaplens.dataset import DATA, TABLE, digest, formula_of, parse_formula, records, split_for
from gaplens.predict import request
from tools.prepare import row


@pytest.mark.parametrize(
    ("formula", "reduced"),
    [
        ("BiFeO3", "BiFeO3"),
        ("O6Fe2Bi2", "BiFeO3"),
        ("TiO2", "O2Ti"),
        ("H2OD2O", "H2O"),
        ("AlAlO3", "Al2O3"),
        ("O4", "O"),
    ],
)
def test_formula_canonicalization(formula, reduced):
    assert formula_of(parse_formula(formula)) == reduced


@pytest.mark.parametrize(
    "bad", ["", "H2O!", "Si0", "Al2(O3)", "Na+", "Si.1", "Fe0.95O", "O03", "Yy2", "<Si>", "Fe\n2"]
)
def test_formula_rejection(bad):
    with pytest.raises(ValueError):
        parse_formula(bad)


def test_one_source_row():
    text = dedent("""\
        Label
        1.0
        5 0 0
        0 6 0
        0 0 7
        O Fe Bi O
        2 2 2 4
        Direct
    """)
    d = dict(SNUMAT_id="SM-x", Band_gap_HSE=3.12, Band_gap_GGA=1.6751, Structure_rlx=text)
    info = row(d)
    assert info[:5] == ["SM-x", "BiFeO3", "Bi-Fe-O", "1.68", "3.12"]
    assert row(dict(d, Band_gap_HSE=-0.05)) == "negative_Band_gap_HSE"
    assert row(dict(d, Band_gap_HSE=None)) == "missing_Band_gap_HSE"


def test_release_hash_and_split_integrity():
    details = json.loads((DATA / "audit.json").read_text())
    assert details["table_sha256"] == digest(TABLE)
    assert len(records()) == 10457 == len({r.uid for r in records()})
    assignment = {}
    for r in records():
        assert r.gga >= 0 and r.hse >= 0
        assert r.system == "-".join(parse_formula(r.formula))
        assert assignment.setdefault(r.system, r.split) == r.split == split_for(r.system)
    assert len(assignment) == 6520
    for part in ["train", "val", "test"]:
        sample = [r for r in records() if r.split == part]
        expected = details["splits"][part]
        assert len(sample) == expected["n"]
        assert sum(r.target for r in sample) == expected["positive"]
    test = [r for r in records() if r.formula == "BiFeO3"]
    assert {r.split for r in test} == {"test"}
    assert {r.target for r in test} == {0, 1}


def test_inference_request_and_csv(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text("formula,gga_eV\nTi2O4,2.514\nBiFeO3,\n")
    items = read_csv(p)
    assert [r.text for r in items] == ["O2Ti | GGA 2.51 eV", "BiFeO3"]
    assert any("polymorphs" in s for s in items[1].flags)
    assert any("training" in s for s in request("Al2O3", 4.78).flags)
    p.write_text("formula,gga_eV,hse_eV\nTiO2,1.52,3.2\n")
    with pytest.raises(ValueError, match="columns"):
        read_csv(p)
    with TABLE.open() as stream:
        assert len(list(csv.DictReader(stream))) == len(records())


@pytest.mark.parametrize("g", [-0.01, True, float("inf"), float("nan"), 80])
def test_bad_gap(g):
    with pytest.raises(ValueError):
        request("BiFeO3", g)


def test_reject_out_of_vocabulary():
    with pytest.raises(ValueError, match="Outside"):
        request("UO2")
