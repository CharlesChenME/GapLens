"""Rebuild the compact CC BY table from SNUMAT v7. No structure files are redistributed."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from gaplens.dataset import CUTOFF, digest, formula_of, split_for, stoichiometry

ARCHIVE_SHA = "6c630f40c6c8afcfa433e69591be04ed95dd128f22e9dfe11bbd7161bcd74c78"
URL = "https://ndownloader.figshare.com/files/27536420"


def row(doc):
    for key in ["Band_gap_HSE", "Band_gap_GGA"]:
        gap = doc.get(key)
        if not isinstance(gap, (int, float)) or not math.isfinite(gap):
            return "missing_" + key
        if gap < 0:
            return "negative_" + key
    if not doc.get("Structure_rlx"):
        return "missing_structure"
    lines = doc["Structure_rlx"].splitlines()
    atoms = stoichiometry(zip(lines[5].split(), map(int, lines[6].split()), strict=True))
    system = "-".join(atoms)
    return [
        doc["SNUMAT_id"],
        formula_of(atoms),
        system,
        format(doc["Band_gap_GGA"], ".2f"),
        repr(doc["Band_gap_HSE"]),
        split_for(system),
    ]


def prepare(path, out):
    if digest(path) != ARCHIVE_SHA:
        raise ValueError("Expected the pinned SNUMAT v7 archive. Check the SHA-256.")
    out.mkdir(parents=True, exist_ok=True)
    exclusions = Counter()
    data = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".json"):
                continue
            r = row(json.loads(archive.read(name)))
            if isinstance(r, str):
                exclusions[r] += 1
            else:
                data.append(r)
    data.sort(key=lambda r: r[0])
    if len({r[0] for r in data}) != len(data):
        raise ValueError("Repeated SNUMAT id.")
    with (out / "snumat.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "formula", "system", "gga_eV", "hse_eV", "split"])
        writer.writerows(data)
    details = {}
    for split in ("train", "val", "test", "all"):
        rows = [r for r in data if split == "all" or r[-1] == split]
        decision = defaultdict(set)
        for r in rows:
            decision[r[1]].add(float(r[4]) >= CUTOFF)
        details[split] = dict(
            n=len(rows),
            systems=len({r[2] for r in rows}),
            formulas=len(decision),
            mixed_formulas=sum(len(s) > 1 for s in decision.values()),
            positive=sum(float(r[4]) >= CUTOFF for r in rows),
        )
    audit = dict(
        source="10.6084/m9.figshare.12839240.v7",
        archive_sha256=ARCHIVE_SHA,
        table_sha256=digest(out / "snumat.csv"),
        json_records=len(data) + sum(exclusions.values()),
        excluded=dict(exclusions),
        splits=details,
    )
    print(json.dumps(audit, indent=2))
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/rebuilt"))
    a = p.parse_args()
    prepare(a.archive, a.out)
