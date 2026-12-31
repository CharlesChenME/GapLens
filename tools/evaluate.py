"""Score checkpoint files with uncached inference, then compare against fixed baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from gaplens.dataset import VIEWS, digest, prompts_for, records
from gaplens.fetch import BASE
from gaplens.metrics import evaluate, paired_bootstrap
from gaplens.model import ADAPTER, choose_device, load_adapter, load_base, score_texts

from .baselines import baselines
from .cache import CACHE, check_cache


def batched(model, tok, texts, device, batch_size):
    """Deduplicate identical prompts. Replicate their scores for row-level evaluation."""
    distinct = list(dict.fromkeys(texts))
    lookup = {t: i for i, t in enumerate(distinct)}
    pieces = []
    for i in range(0, len(distinct), batch_size):
        pieces.append(score_texts(model, tok, distinct[i : i + batch_size], device))
        if i % (batch_size * 40) == 0:
            print(
                f"  {min(i + batch_size, len(distinct))}/{len(distinct)} unique prompts", flush=True
            )
    return np.concatenate(pieces)[[lookup[t] for t in texts]].astype(float)


def save_scores(directory, rows, scores, adapters):
    directory.mkdir(exist_ok=True, parents=True)
    fields = ["id", "formula", "system", "gga_eV", "hse_eV", "target", "view"]
    methods = list(dict.fromkeys(key for s in scores for key in s))
    with (directory / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*fields, *[k + "_logit" for k in methods]])
        for i, r in enumerate(rows):
            for view, result in zip(VIEWS, scores, strict=True):
                writer.writerow(
                    [
                        r.uid,
                        r.formula,
                        r.system,
                        f"{r.gga:.2f}",
                        r.hse,
                        r.target,
                        view,
                        *[float(result[k][i]) if k in result else "" for k in methods],
                    ]
                )
    y = [r.target for r in rows]
    systems = [r.system for r in rows]
    stats = {
        "split": rows[0].split,
        "systems": len(set(systems)),
        "adapter_sha256": {
            k: digest(path / "adapter_model.safetensors") for k, path in adapters.items()
        },
        "views": {},
    }
    for view, result in zip(VIEWS, scores, strict=True):
        stats["views"][view] = {key: evaluate(y, v) for key, v in result.items()}
        for key, d in stats["views"][view].items():
            print(
                f"{view:13s} {key:12s} · AUC {d['auc']:.4f} · balanced {d['balanced_accuracy']:.4f} · log loss {d['logloss']:.4f} · top 25% precision {d['top_quarter']['precision']:.3f}",
                flush=True,
            )
    (directory / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    comparison = {
        v: paired_bootstrap(y, systems, result) for v, result in zip(VIEWS, scores, strict=True)
    }
    comparison["added_gga"] = paired_bootstrap(
        y, systems, {"lora": scores[1]["lora"], "formula": scores[0]["lora"]}
    )["formula"]
    (directory / "intervals.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n"
    )


def run(args):
    rows = records()
    selected = [r for r in rows if r.split == args.split]
    texts = prompts_for(selected)
    device = choose_device(args.device)
    check_cache(args.cache, prompts_for(rows))
    results = baselines(rows, args.cache, args.split)
    adapters = {"lora": args.adapter}
    for seed in args.repeat:
        adapters["seed" + str(seed)] = args.runs / f"seed{seed}" / "adapter"
    for name, path in adapters.items():
        print(f"Uncached {name}", flush=True)
        base, tok = load_base(args.base, device)
        if name == "lora":
            # Check equivalence of the two frozen forward paths on the first batch.
            expected = np.column_stack([r["base"] for r in results]).ravel()[: args.batch_size]
            actual = score_texts(base, tok, texts[: len(expected)], device)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01)
        tuned = load_adapter(base, path)
        z = batched(tuned, tok, texts, device, args.batch_size)
        if not np.isfinite(z).all():
            raise ValueError(f"{name} produced non-finite logits")
        for i, r in enumerate(results):
            r[name] = z[i::2]
        del tuned, base, tok
        if device.type == "mps":
            torch.mps.empty_cache()
    save_scores(args.out, selected, results, adapters)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--adapter", type=Path, default=ADAPTER)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--repeat",
        nargs="*",
        type=int,
        default=[],
        help="Optional extra training seeds, e.g. 17 73",
    )
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("runs/eval"))
    run(p.parse_args())
