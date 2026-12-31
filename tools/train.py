"""Train only PEFT LoRA weights. No test labels enter training or checkpoint choice."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from torch.nn import functional as F

from gaplens.dataset import VIEWS, prompts_for, records
from gaplens.fetch import BASE, REPO, REVISION
from gaplens.model import BLOCKS, answer_ids, choose_device, load_base, readout, select_head

from .cache import CACHE, check_cache

DEFAULT_SEED = 42


def inject(model, tail=BLOCKS):
    depth = len(model.model.layers)
    if not 0 < tail < depth:
        raise ValueError("Invalid number of adapted layers.")
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "o_proj"],
        layers_to_transform=list(range(depth - tail, depth)),
        lora_dropout=0.05,
        bias="none",
    )
    tuned = get_peft_model(model, config)
    if any("lora_" not in k for k, p in tuned.named_parameters() if p.requires_grad):
        raise RuntimeError("The base model must remain frozen.")
    return tuned


def save_adapter(model, directory):
    """Standard PEFT files with public model ID only. No tokenizer, caches or base weights."""
    directory.mkdir(exist_ok=True, parents=True)
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if any("lora_" not in k for k in state):
        raise ValueError("Unexpected adapter key.")
    save_file(
        {k: v.detach().contiguous().cpu() for k, v in state.items()},
        str(directory / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    config = model.peft_config["default"]
    config.save_pretrained(directory)
    path = directory / "adapter_config.json"
    d = json.loads(path.read_text())
    d.update(base_model_name_or_path=REPO, revision=REVISION, inference_mode=True)
    d["target_modules"] = sorted(d["target_modules"])
    path.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")


def partition(rows, split, limit=None):
    if split not in ("train", "val"):
        raise ValueError("Training code only accepts train or validation rows.")
    selected = [(i, r) for i, r in enumerate(rows) if r.split == split]
    if limit is not None:
        chosen = np.random.default_rng(116).permutation(len(selected))[:limit]
        selected = [selected[i] for i in chosen]
    index = np.asarray([2 * i + v for i, _ in selected for v in range(2)])
    label = np.repeat([r.target for _, r in selected], 2)
    return index, label


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.1 + 0.9 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1))) / 2


def train(args):
    started = time.monotonic()
    device = choose_device(args.device)
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new --out directory for every run.")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or (
        args.limit is not None and args.limit < 2
    ):
        raise ValueError(
            "Use positive epochs, batch size and learning rate, and at least two records."
        )
    rows = records()
    cache = check_cache(args.cache, prompts_for(rows))
    out.mkdir(exist_ok=True, parents=True)
    train_ids, y = partition(rows, "train", args.limit)
    val_ids, val_y = partition(rows, "val", args.limit)

    def array(name):
        return np.load(args.cache / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    stem, last, lookup = array("prefix"), array("last"), array("ids")
    if set(lookup[train_ids]) & set(lookup[val_ids]):
        raise RuntimeError("Identical prompts cross partitions.")
    llm, tok = load_base(args.base, device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tuned = inject(llm)
    net = tuned.get_base_model().model
    head = select_head(llm, answer_ids(tok))
    params = [p for p in tuned.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    if n_params != 110592:
        raise RuntimeError(f"Unexpected parameter count: {n_params}")
    print(
        f"Seed {args.seed} | {device} | {n_params:,} trainable | {len(y):,} train and {len(val_y):,} validation prompts",
        flush=True,
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = args.epochs * math.ceil(len(y) / args.batch_size)
    warmup = max(1, int(0.06 * total))

    def forward(ids):
        selected = lookup[ids]
        x = torch.from_numpy(stem[selected]).to(device, dtype=torch.float32)
        idx = torch.from_numpy(last[selected]).to(device)
        return readout(net, x, idx, head)[0]

    def minibatches(order):
        for i in range(0, len(order), args.batch_size):
            yield order[i : i + args.batch_size]

    @torch.no_grad()
    def validate():
        tuned.eval()
        logits = torch.cat([forward(batch).cpu() for batch in minibatches(val_ids)])
        loss = F.cross_entropy(logits, torch.tensor(val_y), reduction="none").numpy()
        pred = logits.argmax(dim=1).numpy()
        return dict(
            logloss=float(loss.mean()),
            by_view={
                view: {
                    "logloss": float(loss[i::2].mean()),
                    "accuracy": float(np.mean(pred[i::2] == val_y[i::2])),
                }
                for i, view in enumerate(VIEWS)
            },
        )

    best = float("inf")
    epoch_best = 0
    history = []
    step = 0
    params_info = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "limit": args.limit,
        "device": str(device),
        "n_params": n_params,
        "base_parameters": sum(p.numel() for p in llm.parameters()) - n_params,
        "train_inputs": len(y),
        "validation_inputs": len(val_y),
        "feature_signature": cache["signature"],
    }
    initial = validate()
    print("Epoch 0 validation", initial, flush=True)
    for epoch in range(1, args.epochs + 1):
        tuned.train()
        train_loss = 0.0
        for batch in minibatches(rng.permutation(len(y))):
            optimizer.param_groups[0]["lr"] = args.lr * lr_factor(step, total, warmup)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(train_ids[batch])
            target = torch.from_numpy(y[batch]).to(device)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_loss += float(loss.detach()) * len(batch)
            step += 1
        val = validate()
        history.append(
            dict(
                epoch=epoch,
                train_logloss=train_loss / len(y),
                validation=val,
                elapsed_s=round(time.monotonic() - started, 2),
            )
        )
        if val["logloss"] < best:
            best = val["logloss"]
            epoch_best = epoch
            save_adapter(tuned, out / "adapter")
        record = dict(config=params_info, initial=initial, epochs=history, best_epoch=epoch_best)
        (out / "history.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(
            f"Epoch {epoch} · {train_loss / len(y):.4f} train · {val['logloss']:.4f} val · best {epoch_best} · {history[-1]['elapsed_s']} s",
            flush=True,
        )
    print("Saved", out, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/seed42"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0006)
    p.add_argument(
        "--limit", type=int, help="Tiny local exercise. Do not compare to the full benchmark."
    )
    return p


if __name__ == "__main__":
    train(parser().parse_args())
