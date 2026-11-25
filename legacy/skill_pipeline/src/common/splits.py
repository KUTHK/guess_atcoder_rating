"""Reproducible group split: a user never spans train/valid/test."""
import json
import hashlib
import random
from pathlib import Path
from .manifest import contests


def build(manifest, output, *, seed=42, train=0.8, valid=0.1):
    if not (0 < train < 1 and 0 < valid < 1 and train + valid < 1):
        raise ValueError("Expected 0 < train, valid and train + valid < 1")
    users = sorted({name for item in contests(manifest) for name in item["u"]})
    if len(users) < 3:
        raise ValueError("At least three distinct users are required")
    random.Random(seed).shuffle(users)
    n_train = max(1, int(len(users) * train))
    n_valid = max(1, int(len(users) * valid))
    if n_train + n_valid >= len(users):
        n_train = len(users) - n_valid - 1
    split = {"seed": seed, "manifest_file": Path(manifest).name,
             "manifest_path": str(Path(manifest).resolve()),
             "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
             "train": users[:n_train],
             "valid": users[n_train:n_train + n_valid],
             "test": users[n_train + n_valid:]}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return {key: len(split[key]) for key in ("train", "valid", "test")}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
