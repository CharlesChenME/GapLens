"""Pinned Qwen2.5 decoder. Right padding cannot attend back into real tokens."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .fetch import verify

SYSTEM = "Is the HSE band gap >= 3 eV? Answer Yes or No."
LABELS = ("No", "Yes")
ADAPTER = Path(__file__).parent / "adapter"
BLOCKS = 3
MAX_TOKENS = 56


def choose_device(name):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal is unavailable. Try --device cpu.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Try --device cpu.")
    if name not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Unknown device {name}")
    if name == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    return torch.device(name)


def load_base(folder, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify(folder)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    llm = AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    llm.config.use_cache = False
    llm.requires_grad_(False)
    llm.to(device).eval()
    return llm, tokenizer


def answer_ids(tokenizer):
    pieces = [tokenizer.encode(t, add_special_tokens=False) for t in LABELS]
    if any(len(x) != 1 for x in pieces):
        raise ValueError("Both verbalizers must be single tokens.")
    return [x[0] for x in pieces]


def render(text):
    """Match the pinned tokenizer's simple chat template, without tool messages."""
    return (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
    )


def encode(tok, texts, width=None):
    if not texts:
        raise ValueError("Empty prompt batch.")
    encoded = tok([render(s) for s in texts], add_special_tokens=False)["input_ids"]
    size = max(map(len, encoded))
    width = size if width is None else width
    if width > MAX_TOKENS or size > width:
        raise ValueError(f"Prompt exceeds the {MAX_TOKENS}-token budget. Simplify the formula.")
    ids = torch.full((len(texts), width), tok.pad_token_id, dtype=torch.long)
    last = torch.empty(len(texts), dtype=torch.long)
    for i, words in enumerate(encoded):
        ids[i, : len(words)] = torch.tensor(words)
        last[i] = len(words) - 1
    return ids, last


def layer_range(net, state, start, stop):
    """Causal SDPA + right padding. The final index explicitly skips the suffix."""
    position = torch.arange(state.shape[1], device=state.device)[None, :]
    rope = net.rotary_emb(state, position)
    for block in net.layers[start:stop]:
        state = block(state, position_ids=position, position_embeddings=rope, use_cache=False)
    return state


def frozen_prefix(net, ids, tail=BLOCKS):
    return layer_range(net, net.embed_tokens(ids), 0, len(net.layers) - tail)


def readout(net, x, last, head, tail=BLOCKS):
    h = layer_range(net, x, len(net.layers) - tail, len(net.layers))
    chosen = h[torch.arange(h.shape[0], device=h.device), last]
    hidden = net.norm(chosen)
    return F.linear(hidden.float(), head.float()), hidden


def select_head(model, tokens):
    return model.get_output_embeddings().weight.detach()[tokens].contiguous()


def score_texts(model, tokenizer, texts, device):
    """Regular full-model forward for inference, independent of the training cache."""
    ids, last = encode(tokenizer, texts)
    bare = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.inference_mode():
        hidden = bare.model(input_ids=ids.to(device), use_cache=False).last_hidden_state
        chosen = hidden[torch.arange(len(texts), device=device), last.to(device)]
        logits = F.linear(chosen.float(), select_head(bare, answer_ids(tokenizer)).float())
        return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def load_adapter(model, folder=ADAPTER):
    from peft import PeftModel

    return PeftModel.from_pretrained(
        model, str(folder), is_trainable=False, local_files_only=True
    ).eval()
