"""GapLens command-line interface. Only the explicit fetch operation needs the network."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__
from .fetch import BASE, fetch
from .predict import Predictor, request


def add_options(p):
    p.add_argument("--base", type=Path, default=BASE, help="Local directory with pinned Qwen files")
    p.add_argument("--adapter", type=Path, default=Path(__file__).parent / "adapter")
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")


def read_csv(path):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if (
            not rows.fieldnames
            or "formula" not in rows.fieldnames
            or set(rows.fieldnames) - {"formula", "gga_eV"}
        ):
            raise ValueError("Use CSV columns formula and optionally gga_eV.")
        items = []
        for i, row in enumerate(rows, start=2):
            try:
                if None in row:
                    raise ValueError("Extra CSV field.")
                items.append(request(row["formula"], row.get("gga_eV") or None))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV line {i}: {exc}") from exc
    if not items:
        raise ValueError("No inputs in CSV.")
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gaplens", description="Screen for an HSE electronic gap of at least 3.0 eV."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="Verify or download the pinned Qwen files (~1 GB)")
    download.add_argument("--base", type=Path, default=BASE)
    pred = commands.add_parser("predict", help="Score one material using the local CPU or GPU")
    pred.add_argument("formula")
    pred.add_argument("--gga", type=float, help="Optional GGA electronic gap in eV")
    pred.add_argument("--json", action="store_true")
    batch = commands.add_parser(
        "batch", help="Read a CSV and write a JSON array to standard output"
    )
    batch.add_argument("csv", type=Path)
    serve = commands.add_parser(
        "serve", help="Run the project explorer with local inference on 127.0.0.1"
    )
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--docs", type=Path, default=Path("docs"))
    for p in (pred, batch, serve):
        add_options(p)
        if p != serve:
            p.add_argument(
                "--raw", action="store_true", help="Use original Qwen with the same prompt"
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.base)
            return 0
        if args.command == "serve":
            from .server import run

            return run(args)
        items = read_csv(args.csv) if args.command == "batch" else [request(args.formula, args.gga)]
        model = Predictor(args.base, args.device, args.adapter, args.raw)
        results = []
        for i in range(0, len(items), 16):
            results.extend(model.predict(items[i : i + 16]))
        if args.command == "batch" or args.json:
            print(
                json.dumps(
                    results if args.command == "batch" else results[0], indent=2, allow_nan=False
                )
            )
        else:
            r = results[0]
            print(
                f"{r['prompt_input']} · HSE gap >= 3.0 eV? {r['decision']} · {r['model']} Yes score {r['yes_score']:.4f}"
            )
            for note in r["flags"]:
                print(note, file=sys.stderr)
            print(
                "Two-token screening score. Verify using an appropriate electronic structure calculation.",
                file=sys.stderr,
            )
        return 0
    except ImportError as exc:
        parser.error(f"Install the model extra with pip install '.[model]'. {exc}")
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
