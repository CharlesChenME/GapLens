"""Fast checks on a tiny random decoder. No download or internet."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from gaplens.dataset import records
from gaplens.model import ADAPTER, frozen_prefix, load_adapter, readout, select_head
from tools.train import inject, partition, save_adapter


def tiny():
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        tie_word_embeddings=True,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(config).eval().requires_grad_(False)


def test_split_decoder_padding_and_causality():
    llm = tiny()
    net = llm.model
    ids = torch.tensor([[3, 5, 7, 8, 2, 0], [2, 8, 4, 0, 0, 0]])
    last = torch.tensor([4, 2])
    x = frozen_prefix(net, ids)
    answers = [6, 7]
    s, _ = readout(net, x, last, select_head(llm, answers))
    for k, index in enumerate(last.tolist()):
        ref = llm(input_ids=ids[k : k + 1, : index + 1]).logits[0, -1, answers]
        torch.testing.assert_close(s[k], ref, rtol=1.0e-5, atol=1.0e-5)


def test_peft_gradient_and_save_reload(tmp_path):
    llm = tiny()
    ids = torch.tensor([[2, 8, 4, 3], [2, 7, 6, 6]])
    target = torch.tensor([0, 1])
    bare = llm(input_ids=ids).logits[:, -1, [0, 1]]
    model = inject(llm).eval()
    logits = model(input_ids=ids).logits[:, -1, [0, 1]]
    torch.testing.assert_close(bare, logits)
    assert all(("lora_" in k) == p.requires_grad for k, p in model.named_parameters())
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    torch.nn.functional.cross_entropy(logits, target).backward()
    assert any(
        p.grad is not None and torch.norm(p.grad) > 0 for p in model.parameters() if p.requires_grad
    )
    optim.step()
    changed = model(input_ids=ids).logits[:, -1, [0, 1]]
    assert not torch.allclose(bare, changed)
    save_adapter(model, tmp_path)
    restored = load_adapter(tiny(), tmp_path)
    torch.testing.assert_close(restored(input_ids=ids).logits[:, -1, [0, 1]], changed)


def test_only_train_and_validation_rows_are_accepted():
    rows = records()
    i, y = partition(rows, "train")
    assert len(i) == len(y) == 14600
    np.testing.assert_array_equal(y[::2], y[1::2])
    assert {rows[k // 2].split for k in i} == {"train"}
    with pytest.raises(ValueError, match="only accepts"):
        partition(rows, "test")


def test_small_public_adapter():
    from safetensors.torch import load_file

    weights = load_file(ADAPTER / "adapter_model.safetensors")
    assert len(weights) == 18
    assert all("lora_" in name and torch.isfinite(value).all() for name, value in weights.items())
    assert sum(p.numel() for p in weights.values()) == 110592
    assert sum(p.abs().sum().item() for name, p in weights.items() if "lora_B" in name) > 1.0
    config = json.loads((ADAPTER / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert Path(ADAPTER / "LICENSE-QWEN").is_file()
