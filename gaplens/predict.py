"""Common interface for the command line and the optional loopback-only demo."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .dataset import CUTOFF, formula_of, input_for, parse_formula, records
from .metrics import sigmoid


@dataclass(frozen=True)
class Request:
    formula: str
    gga: float | None
    flags: tuple[str, ...]

    @property
    def text(self):
        return input_for(self.formula, self.gga)


@lru_cache(maxsize=1)
def training_scope():
    train = [r for r in records() if r.split == "train"]
    vocab = {e for r in train for e in r.system.split("-")}
    formulas = {r.formula for r in train}
    return vocab, formulas, max(r.gga for r in train), max(map(len, formulas))


def request(formula, gga=None):
    if not isinstance(formula, str):
        raise ValueError("Formula must be a string.")
    counts = parse_formula(formula.strip())
    canonical = formula_of(counts)
    vocab, formulas, max_gga, max_length = training_scope()
    if set(counts) - vocab:
        raise ValueError("Outside training elements: " + ", ".join(sorted(set(counts) - vocab)))
    flags = []
    if gga is not None:
        if isinstance(gga, bool):
            raise ValueError("Supply the numerical GGA electronic gap in eV.")
        gga = float(gga)
        if not math.isfinite(gga) or gga < 0 or gga > 50:
            raise ValueError("Supply a finite GGA gap of 0 to 50 eV.")
        gga = float(f"{gga:.2f}")
        if gga > max_gga:
            flags.append("Above the maximum GGA input in training.")
    else:
        flags.append("All polymorphs of this formula receive the same input.")
    if canonical in formulas:
        flags.append("This composition occurs in training.")
    if re.search(r"D(?![a-z])", formula):
        flags.append("Deuterium is mapped to hydrogen.")
    if len(canonical) > max_length:
        flags.append("Longer formula than any in training.")
    return Request(canonical, gga, tuple(flags))


class Predictor:
    def __init__(self, base, device, adapter, raw=False):
        from .model import choose_device, load_adapter, load_base

        self.device = choose_device(device)
        model, self.tokenizer = load_base(base, self.device)
        self.model = model if raw else load_adapter(model, adapter)
        self.raw = raw

    def predict(self, items):
        from .model import score_texts

        if not items:
            raise ValueError("Empty input.")
        z = score_texts(self.model, self.tokenizer, [r.text for r in items], self.device)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite model output.")
        return [
            dict(
                formula=r.formula,
                gga_eV=r.gga,
                prompt_input=r.text,
                cutoff_eV=CUTOFF,
                model="base" if self.raw else "lora",
                decision="Yes" if logit >= 0 else "No",
                yes_score=round(float(sigmoid(logit)), 7),
                logit=float(logit),
                flags=list(r.flags),
            )
            for r, logit in zip(items, z, strict=True)
        ]
