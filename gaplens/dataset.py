"""Chemistry and benchmark boundary. No model runtime required."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"
TABLE = DATA / "snumat.csv"
CUTOFF = 3.0
ELEMENTS = set(
    """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga
Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd
Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk
Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og""".split()
)
VIEWS = ("formula", "formula+gga")


def stoichiometry(pairs):
    """Treat deuterium as hydrogen and combine repeated species before reduction."""
    atoms = Counter()
    for symbol, count in pairs:
        symbol = "H" if symbol == "D" else symbol
        if symbol not in ELEMENTS or type(count) is not int or count < 1 or count > 100_000:
            raise ValueError(f"Invalid species/count: {symbol}{count}")
        atoms[symbol] += count
    if not atoms:
        raise ValueError("Formula must include a chemical element.")
    gcd = math.gcd(*atoms.values())
    return {k: n // gcd for k, n in sorted(atoms.items())}


def parse_formula(text):
    """Flat integer formulas only. Reject partial parsing and ambiguous syntax."""
    if len(text) > 120 or not re.fullmatch(r"(?:[A-Z][a-z]?(?:[1-9][0-9]{0,4})?)+", text):
        raise ValueError("Use a flat integer formula with element symbols, such as Al2O3.")
    return stoichiometry((s, int(n or "1")) for s, n in re.findall(r"([A-Z][a-z]?)([0-9]*)", text))


def formula_of(counts):
    return "".join(k + (str(n) if n != 1 else "") for k, n in sorted(counts.items()))


def split_for(system):
    bucket = int(hashlib.sha256(system.encode("ascii")).hexdigest()[:10], 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


@dataclass(frozen=True)
class Crystal:
    uid: str
    formula: str
    system: str
    gga: float
    hse: float
    split: str

    @property
    def target(self):
        return int(self.hse >= CUTOFF)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def records():
    with TABLE.open() as file:
        return tuple(
            Crystal(
                r["id"],
                r["formula"],
                r["system"],
                float(r["gga_eV"]),
                float(r["hse_eV"]),
                r["split"],
            )
            for r in csv.DictReader(file)
        )


def input_for(formula, gga=None):
    if gga is not None and (not math.isfinite(gga) or gga < 0 or gga > 50):
        raise ValueError("GGA gap must be finite and between 0 and 50 eV.")
    return formula if gga is None else f"{formula} | GGA {gga:.2f} eV"


def prompts_for(rows):
    return [input_for(r.formula, gga) for r in rows for gga in [None, r.gga]]
