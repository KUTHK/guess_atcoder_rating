"""Checks for weights-only continuation of the 10-epoch C++ binary experiment."""
import copy
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.binary_rating import SIZES, validate_continuation, draw_training
from src.models.binary_rating.transformer import train_binary_transformer


def make_source(tmp_path, *, models=("bert_raw",)):
    root = tmp_path / "old_run"
    root.mkdir()
    cfg = {"transformer": {"epochs": 10, "lr": 2e-5, "batch_size": 8,
                           "save_all_checkpoints": False}}
    metadata = {
        "task": "supervised binary classification Gray Rating <400 vs Rating >=400",
        "sizes": list(SIZES), "seed": 42, "max_length": 256,
        "class_counts": {str(n): {"train": {"Gray (<400)": 10, "non-Gray (>=400)": 10}} for n in SIZES},
        "sources": {str(n): {"dataset_id": f"dataset_{n}",
                             "manifest_sha256": "manifest_hash",
                             "sample_ids_sha256": {k: f"{n}_{k}_hash" for k in ("train", "valid", "test")}}
                    for n in SIZES},
        "config": cfg,
    }
    (root / "run_info.json").write_text(json.dumps(metadata), encoding="utf-8")
    for n in SIZES:
        for name in models:
            model_root = root / f"n{n}" / name
            model_root.mkdir(parents=True)
            (model_root / "best_model.pt").write_bytes(b"dummy weights")
            (model_root / "metrics.json").write_text("{}", encoding="utf-8")
            (model_root / "model_info.json").write_text(json.dumps({
                "pretrained": "microsoft/codebert-base" if name.startswith("codebert") else "google-bert/bert-base-uncased",
                "max_length": 256,
                "best_epoch": 4,
                "trained_epochs": 10,
            }), encoding="utf-8")
    return root, metadata


def test_continuation_preflight_weight_only(tmp_path):
    source, meta = make_source(tmp_path)
    result = validate_continuation(source, meta, ("bert_raw",), choice="best", extra_epochs=10)
    assert len(result) == 3
    assert result[(6000, "bert_raw")]["source_epoch"] == 4
    assert result[(12000, "bert_raw")]["source_trained_epochs"] == 10
    assert result[(20000, "bert_raw")]["source_checkpoint"].name == "best_model.pt"
    assert result[(6000, "bert_raw")]["resume_kind"].startswith("weights-only")


def test_missing_epoch10_checkpoint_is_clear_error(tmp_path):
    source, meta = make_source(tmp_path)
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        validate_continuation(source, meta, ("bert_raw",), choice="last", extra_epochs=10)
    for n in SIZES:
        ckpt = source / f"n{n}" / "bert_raw" / "checkpoints" / "epoch_010.pt"
        ckpt.parent.mkdir(exist_ok=True)
        ckpt.write_bytes(b"different weights")
    result = validate_continuation(source, meta, ("bert_raw",), choice="last", extra_epochs=10)
    assert result[(20000, "bert_raw")]["source_epoch"] == 10
    # In newly generated runs, the final epoch is always saved under last_model.pt,
    # independent of save_all_checkpoints and the Validation-selected best weights.
    for n in SIZES:
        (source / f"n{n}" / "bert_raw" / "last_model.pt").write_bytes(b"final epoch weights")
    result = validate_continuation(source, meta, ("bert_raw",), choice="last", extra_epochs=10)
    assert result[(6000, "bert_raw")]["source_checkpoint"].name == "last_model.pt"
    assert result[(6000, "bert_raw")]["source_epoch"] == 10


def test_reference_or_config_mismatch_rejected(tmp_path):
    source, meta = make_source(tmp_path)
    changed = copy.deepcopy(meta)
    changed["sources"]["6000"]["dataset_id"] = "different"
    with pytest.raises(ValueError, match="Dataset mismatch"):
        validate_continuation(source, changed, ("bert_raw",), choice="best", extra_epochs=10)
    changed = copy.deepcopy(meta)
    changed["config"]["transformer"]["epochs"] = 20
    validate_continuation(source, changed, ("bert_raw",), choice="best", extra_epochs=10)
    changed["config"]["transformer"]["lr"] = 0.001
    with pytest.raises(ValueError, match="training configurations differ"):
        validate_continuation(source, changed, ("bert_raw",), choice="best", extra_epochs=10)


def test_warm_start_from_best_retains_source_if_no_improvement(tmp_path, monkeypatch):
    import torch
    from torch import nn

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            tokens = [[ord(c) % 20 + 1 for c in t[:8]] for t in texts]
            return {"input_ids": tokens, "attention_mask": [[1] * len(t) for t in tokens]}
        def pad(self, batch, **kwargs):
            maxlen = max(len(p["input_ids"]) for p in batch)
            return {key: torch.tensor([row[key] + [0] * (maxlen - len(row[key])) for row in batch])
                    for key in ("input_ids", "attention_mask")}

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Tokenizer()

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=8)
            self.embed = nn.Embedding(30, 8)
        def forward(self, input_ids=None, attention_mask=None):
            return types.SimpleNamespace(last_hidden_state=self.embed(input_ids))

    class FakeModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Encoder()

    fake = types.ModuleType("transformers")
    fake.AutoModel = FakeModel
    fake.AutoTokenizer = FakeTokenizer
    fake.get_linear_schedule_with_warmup = lambda opt, **kwargs: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    monkeypatch.setitem(sys.modules, "transformers", fake)

    groups, texts = {}, {}
    for split, count in (("train", 8), ("valid", 4), ("test", 4)):
        group = []
        for i in range(count):
            sid = f"{split}/{i}"
            group.append({"sample_id": sid, "rating": 399 if i % 2 == 0 else 400})
            texts[sid] = f"int x{i} = {i};"
        groups[split] = group

    first = tmp_path / "stage1"
    first.mkdir()
    import src.models.binary_rating.transformer as binary_tf
    calls = [0]
    def epoch_f1(*args, **kwargs):
        calls[0] += 1
        return 1.0 if calls[0] == 1 else 0.0  # force best Epoch 1, not final
    monkeypatch.setattr(binary_tf, "f1_score", epoch_f1)
    train_binary_transformer("bert_raw", groups, texts, first,
                             {"epochs": 2, "batch_size": 4, "max_length": 16, "dropout": 0},
                             42, draw_training)
    original_ckpt = torch.load(first / "best.pt", map_location="cpu", weights_only=True)
    final_ckpt = torch.load(first / "last.pt", map_location="cpu", weights_only=True)
    original = original_ckpt['model_state_dict']
    final_epoch = final_ckpt['model_state_dict']
    assert json.loads((first / "model_info.json").read_text())["best_epoch"] == 1
    assert original_ckpt["epoch"] == 1 and final_ckpt["epoch"] == 2
    assert len(final_ckpt["optimizer_state_dict"]["state"]) > 0
    assert any(not torch.equal(original[k], final_epoch[k]) for k in original), (
        "Final-epoch model must be captured BEFORE reloading the best checkpoint")

    second = tmp_path / "stage2"
    second.mkdir()
    cont_info = {"source_epoch": 1, "source_trained_epochs": 2, "additional_epochs": 2}
    pred = train_binary_transformer("bert_raw", groups, texts, second,
                                    {"epochs": 2, "batch_size": 4, "max_length": 16,
                                     "dropout": 0, "lr": 0},
                                    42, draw_training,
                                    initial_checkpoint=first / "best.pt",
                                    continuation_info=cont_info)
    assert pred.shape == (4,)
    restored = torch.load(second / "last.pt", map_location="cpu", weights_only=True)
    assert restored["epoch"] == 3  # original epoch 1 + 2 more
    assert restored["optimizer_state_dict"]["state"]
    first_step = max(float(v["step"]) for v in original_ckpt["optimizer_state_dict"]["state"].values())
    second_step = max(float(v["step"]) for v in restored["optimizer_state_dict"]["state"].values())
    assert second_step > first_step  # optimizer moments/step count were restored
    info = json.loads((second / "model_info.json").read_text())
    assert info["training_stage"] == "additional_full_checkpoint"
    assert info["trained_epochs"] == 2
    assert info["continuation_info"] == cont_info
    assert info["best_epoch_in_stage"] == 0
    assert info["initial_best_was_retained"] is True
    assert len(pd.read_csv(second / "history.csv")) == 2
    assert (second / "last.pt").is_file()
    assert info["last_checkpoint"] == "last.pt"
    new = torch.load(second / "best.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    assert all(torch.equal(original[k], new[k]) for k in original)


def test_preflight_accepts_full_checkpoint_names(tmp_path):
    source, meta = make_source(tmp_path)
    for n in SIZES:
        dest = source / f"n{n}" / "bert_raw"
        (dest / "best.pt").write_bytes(b"new best")
        (dest / "last.pt").write_bytes(b"new last")
    best = validate_continuation(source, meta, ("bert_raw",), choice="best", extra_epochs=10)
    last = validate_continuation(source, meta, ("bert_raw",), choice="last", extra_epochs=10)
    assert all(info["source_checkpoint"].name == "best.pt" for info in best.values())
    assert all(info["source_checkpoint"].name == "last.pt" for info in last.values())
    assert all("full state" in info["resume_kind"] for info in last.values())


def test_continuation_checks_effective_loss(tmp_path):
    source, meta = make_source(tmp_path)
    meta["config"]["transformer"]["loss"] = "cross_entropy"
    assert validate_continuation(source, meta, ("bert_raw",), choice="best", extra_epochs=1)
    meta["config"]["transformer"]["loss"] = "focal"
    with pytest.raises(ValueError, match="training configurations differ"):
        validate_continuation(source, meta, ("bert_raw",), choice="best", extra_epochs=1)
