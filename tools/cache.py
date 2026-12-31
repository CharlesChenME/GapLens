"""Cache the first 21 frozen decoder blocks once, without any HSE labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from gaplens.dataset import TABLE, digest, prompts_for, records
from gaplens.fetch import BASE, REVISION
from gaplens.model import (
    BLOCKS,
    MAX_TOKENS,
    SYSTEM,
    answer_ids,
    choose_device,
    encode,
    frozen_prefix,
    load_base,
    readout,
    render,
    select_head,
)

CACHE = Path("runs/features")


def signature(inputs):
    return dict(
        revision=REVISION,
        table=digest(TABLE),
        system=SYSTEM,
        tail=BLOCKS,
        width=MAX_TOKENS,
        ordered_prompts=hashlib.sha256("\n".join(map(render, inputs)).encode()).hexdigest(),
    )


def check_cache(folder, inputs):
    meta_path = folder / "metadata.json"
    if not meta_path.is_file():
        raise ValueError("Feature cache missing or incomplete. Run python -m tools.cache first.")
    meta = json.loads(meta_path.read_text())
    if meta["signature"] != signature(inputs):
        raise ValueError("Mismatched cache. Rebuild under a new --cache path.")
    for name, value in meta["sha256"].items():
        if digest(folder / name) != value:
            raise ValueError(f"Corrupt feature cache: {name}")
    return meta


@torch.no_grad()
def build(folder, base, device, batch_size):
    start = time.monotonic()
    if (folder / "metadata.json").is_file():
        print("Found completed cache. Verifying...")
        print(check_cache(folder, prompts_for(records()))["signature"])
        return
    folder.mkdir(exist_ok=True, parents=True)
    data = prompts_for(records())
    unique = list(dict.fromkeys(data))
    lookup = {text: k for k, text in enumerate(unique)}
    ids_by_row = np.array([lookup[t] for t in data], dtype=np.int32)
    model, tok = load_base(base, device)
    net = model.model
    head = select_head(model, answer_ids(tok))
    actual = tok.apply_chat_template(
        [dict(role="system", content=SYSTEM), dict(role="user", content=unique[0])],
        add_generation_prompt=True,
        tokenize=False,
    )
    if actual != render(unique[0]):
        raise ValueError("Prompt format differs from the original chat template.")
    ids, last = encode(tok, unique, width=MAX_TOKENS)
    n = len(unique)
    print(
        f"{len(data)} inputs, {n} unique, lengths {int(last.min()) + 1}..{int(last.max()) + 1}, {device}",
        flush=True,
    )
    dim = model.config.hidden_size
    prefix = np.lib.format.open_memmap(
        folder / "prefix.npy", mode="w+", dtype=np.float16, shape=(n, MAX_TOKENS, dim)
    )
    probe = np.empty((n, dim), dtype=np.float32)
    base_logits = np.empty(n, dtype=np.float32)
    check_delta = cache_delta = 0.0
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        idx = last[i:j].to(device)
        x = ids[i:j].to(device)
        stem = frozen_prefix(net, x)
        logits, hidden = readout(net, stem, idx, head)
        if i == 0:
            # Compare unpadded library calls to the batched split-decoder path.
            for k in range(min(3, j - i)):
                full = model(
                    input_ids=x[k : k + 1, : int(idx[k]) + 1], use_cache=False, logits_to_keep=1
                )
                ref = full.logits[0, 0, answer_ids(tok)].float()
                check_delta = max(check_delta, (ref - logits[k]).abs().max().item())
            rounded, _ = readout(net, stem.half().float(), idx, head)
            cache_delta = (rounded - logits).abs().max().item()
            print(
                f"Split forward max diff {check_delta:.6f}, fp16 cache diff {cache_delta:.6f}",
                flush=True,
            )
            if check_delta > 0.01 or cache_delta > 0.1:
                raise RuntimeError("Inspect padding, logits or cache precision.")
        prefix[i:j] = stem.half().cpu().numpy()
        probe[i:j] = hidden.cpu().numpy()
        base_logits[i:j] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        if i % (batch_size * 40) == 0 or j == n:
            print(f"{j:5d}/{n}  elapsed {time.monotonic() - start:.1f} s", flush=True)
    prefix.flush()
    if not (
        np.isfinite(probe).all()
        and np.isfinite(base_logits).all()
        and all(np.isfinite(prefix[k : k + 256]).all() for k in range(0, n, 256))
    ):
        raise RuntimeError("Nonfinite cache.")
    np.save(folder / "probe.npy", probe, allow_pickle=False)
    np.save(folder / "base_logits.npy", base_logits, allow_pickle=False)
    np.save(folder / "ids.npy", ids_by_row, allow_pickle=False)
    np.save(folder / "last.npy", last.numpy(), allow_pickle=False)
    names = ["prefix.npy", "probe.npy", "base_logits.npy", "ids.npy", "last.npy"]
    meta = dict(
        signature=signature(data),
        device=str(device),
        elapsed_s=round(time.monotonic() - start, 2),
        inputs=len(data),
        unique=n,
        split_max_delta=check_delta,
        fp16_max_delta=cache_delta,
        sha256={k: digest(folder / k) for k in names},
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Cache complete.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--device", default="auto")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    build(args.cache, args.base, choose_device(args.device), args.batch_size)
