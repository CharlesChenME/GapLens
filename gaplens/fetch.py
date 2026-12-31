"""Download only the six named official model files, never executable code."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .dataset import digest

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BASE = Path(
    os.environ.get("GAPLENS_BASE", Path.home() / ".cache" / "gaplens" / REVISION)
).expanduser()
FILES = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


def verify(folder):
    for name, value in FILES.items():
        path = Path(folder) / name
        if not path.is_file() or digest(path) != value:
            raise ValueError(f"Missing or mismatched {name} in {folder}. Run gaplens fetch.")


def fetch(folder=BASE):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in FILES.items():
        dest = folder / name
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"Unexpected pre-existing file: {dest}. Select another folder.")
            print("Verified", name, flush=True)
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / name
            with urllib.request.urlopen(url, timeout=180) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target, length=2**20)
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            path.replace(dest)
    print(f"Base ready at {folder}")
