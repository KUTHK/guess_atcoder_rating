"""Train real 2-logit BERT/CodeBERT classifiers, without regression thresholding.

Gray (<400) is the positive class (1); non-Gray (>=400) is class 0.
Validation selects the checkpoint; Test is only evaluated once afterward.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from src.common.losses import classification_loss, loss_spec


class TokenDataset:
    def __init__(self, rows, texts, tokenizer, length):
        self.labels = np.asarray([int(float(r["rating"]) < 400) for r in rows], dtype=np.int64)
        content = [texts[r["sample_id"]] for r in rows]
        encoding = tokenizer(content, truncation=True, max_length=length, padding=False)
        if len(encoding["input_ids"]) != len(self.labels):
            raise ValueError("Tokenizer returned the wrong number of samples")
        self.encodings = encoding

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return ({k: v[idx] for k, v in self.encodings.items()}, int(self.labels[idx]))


def train_binary_transformer(name, groups, texts, output, cfg, seed, report_fn,
                             *, initial_checkpoint=None, continuation_info=None):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    output = Path(output)
    base_name = name.split("_")[0]
    pretrained = cfg.get("pretrained", {}).get(base_name) or {
        "bert": "google-bert/bert-base-uncased", "codebert": "microsoft/codebert-base"
    }[base_name]
    epochs = int(cfg.get("epochs", 10))
    bs = int(cfg.get("batch_size", 8))
    max_length = int(cfg.get("max_length", 256))
    if min(epochs, bs, max_length) < 1 or max_length > 512:
        raise ValueError("epochs/batch_size must be >=1 and max_length must be 1..512")
    if cfg.get("early_stopping", False):
        raise ValueError("Early stopping is disabled for the fixed-epoch comparison")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(pretrained, use_fast=True)
    datasets = {s: TokenDataset(groups[s], texts, tokenizer, max_length) for s in ("train", "valid", "test")}

    def collate(batch):
        tokens, labels = zip(*batch)
        padded = tokenizer.pad(list(tokens), padding=True, return_tensors="pt")
        return padded, torch.tensor(labels, dtype=torch.long)

    train_generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(datasets[s], batch_size=bs,
                            shuffle=(s == "train"), num_workers=0, collate_fn=collate,
                            generator=(train_generator if s == "train" else None))
               for s in datasets}

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(pretrained)
            self.dropout = nn.Dropout(float(cfg.get("dropout", 0.1)))
            self.classifier = nn.Linear(self.encoder.config.hidden_size, 2)

        def forward(self, data):
            h = self.encoder(**data).last_hidden_state[:, 0, :]
            return self.classifier(self.dropout(h))

    model = Model().to(device)
    initial_payload = None
    full_resume = False
    if initial_checkpoint is not None:
        initial_checkpoint = Path(initial_checkpoint).resolve()
        if not initial_checkpoint.is_file():
            raise FileNotFoundError(f"Source checkpoint missing: {initial_checkpoint}")
        initial_payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        full_resume = (isinstance(initial_payload, dict)
                       and initial_payload.get("format") == "skill_pipeline.binary_rating.training.v1")
        if full_resume:
            for key, expected in (("model_name", name), ("pretrained", pretrained),
                                  ("max_length", max_length), ("seed", seed)):
                if initial_payload.get(key) != expected:
                    raise ValueError(f"Checkpoint {key} differs: {initial_payload.get(key)!r} != {expected!r}")
            model.load_state_dict(initial_payload["model_state_dict"])
        elif isinstance(initial_payload, dict) and "model_state_dict" in initial_payload:
            raise ValueError("Unknown training checkpoint format; refusing an unsafe partial resume")
        else:
            model.load_state_dict(initial_payload)  # legacy weights-only checkpoint
    train_count = np.bincount(datasets["train"].labels, minlength=2)
    if np.min(train_count) <= 0:
        raise ValueError("Both classes are required in Train to train a binary model")
    if cfg.get("class_weights", "balanced") == "balanced":
        weights = len(datasets["train"]) / (2.0 * train_count.astype(float))
    elif cfg.get("class_weights") in ("none", False, None):
        weights = np.ones(2, dtype=float)
    else:
        raise ValueError("class_weights must be 'balanced' or 'none'")
    loss_fn = classification_loss(
        cfg, weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-5)),
                                  weight_decay=float(cfg.get("weight_decay", 0.01)))
    total_steps = len(loaders["train"]) * epochs
    schedule = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * float(cfg.get("warmup_ratio", 0.06))),
        num_training_steps=total_steps)
    amp = device.type == "cuda" and bool(cfg.get("fp16", False))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # A FULL checkpoint can restore AdamW moments, AMP scaler and RNG state.
    # The old linear schedule was designed to end at LR=0 after the ORIGINAL
    # planned epochs. Extending training needs a NEW schedule for the extra stage.
    # It is intentionally NOT an identical 10+10 == original 20-epoch schedule.
    if full_resume:
        optimizer.load_state_dict(initial_payload["optimizer_state_dict"])
        scaler.load_state_dict(initial_payload["scaler_state_dict"])
        previous_scheduler_state = initial_payload["scheduler_state_dict"]
        if not isinstance(previous_scheduler_state, dict):
            raise ValueError("Corrupted scheduler state in checkpoint")
        # Restore the original configured learning rate before applying the
        # newly-created scheduler for the added epochs (do NOT keep LR=0).
        for group in optimizer.param_groups:
            group["lr"] = float(cfg.get("lr", 2e-5))
            group["initial_lr"] = float(cfg.get("lr", 2e-5))
        # Recreate the new extension scheduler now, AFTER AdamW state restore.
        schedule = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(total_steps * float(cfg.get("warmup_ratio", 0.06))),
            num_training_steps=total_steps)
        python_rng = initial_payload["rng_state"]["python"]
        numpy_rng = initial_payload["rng_state"]["numpy"]
        random.setstate(python_rng)
        np.random.set_state((numpy_rng[0], np.asarray(numpy_rng[1], dtype=np.uint32),
                             numpy_rng[2], numpy_rng[3], numpy_rng[4]))
        torch.set_rng_state(initial_payload["rng_state"]["torch_cpu"])
        if device.type == "cuda" and initial_payload["rng_state"].get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all(initial_payload["rng_state"]["torch_cuda"])
        train_generator.set_state(initial_payload["train_generator_state"])
    history = []
    best_epoch = 0
    best_metric = -1.0
    best_valid_loss = float("inf")
    source_epoch = int((continuation_info or {}).get("source_epoch", 0)) if initial_checkpoint is not None else 0

    def training_snapshot(stage_epoch):
        # All fields use torch weights_only-safe primitives and tensors.
        numpy_rng = np.random.get_state()
        return {
            "format": "skill_pipeline.binary_rating.training.v1",
            "model_name": name, "pretrained": pretrained,
            "max_length": max_length, "seed": seed,
            "epoch": source_epoch + stage_epoch,
            "stage_epoch": stage_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": schedule.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": (numpy_rng[0], numpy_rng[1].tolist(),
                          int(numpy_rng[2]), int(numpy_rng[3]), float(numpy_rng[4])),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            "train_generator_state": train_generator.get_state(),
            "best_epoch": source_epoch + best_epoch,
            "best_valid_macro_f1": best_metric,
            "best_valid_loss": best_valid_loss,
            "resume_from": str(initial_checkpoint) if initial_checkpoint is not None else None,
        }

    def inference(split):
        model.eval()
        probs, loss_sum = [], 0.0
        with torch.inference_mode():
            for batch, target in loaders[split]:
                batch = {k: v.to(device) for k, v in batch.items()}
                target = target.to(device)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(batch)
                    loss = loss_fn(logits.float(), target)
                loss_sum += float(loss.detach()) * len(target)
                probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
        return loss_sum / len(datasets[split]), np.asarray(probs, dtype=float)

    if initial_checkpoint is not None:
        base_loss, base_p = inference("valid")
        base_pred = (base_p >= .5).astype(int)
        valid_true = datasets["valid"].labels
        best_epoch = 0  # Stage-2 epoch 0 = original saved checkpoint
        best_metric = float(f1_score(valid_true, base_pred, average="macro", labels=[0, 1], zero_division=0))
        best_valid_loss = base_loss
        torch.save(training_snapshot(0), output / "best.pt")
        state_desc = ("optimizer/scaler/RNG restored; LR schedule reset for extension"
                      if full_resume else "legacy weights only; optimizer/scheduler freshly initialized")
        print(f"{name} WARM START: validation macro-F1={best_metric:.3f} "
              f"from {initial_checkpoint.name}; {state_desc}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct, n = 0, 0
        for batch, target in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(batch)
                loss = loss_fn(logits.float(), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running_loss += float(loss.detach()) * len(target)
            correct += int((logits.argmax(dim=1) == target).sum().item())
            n += len(target)
        valid_loss, valid_probability = inference("valid")
        pred = (valid_probability >= 0.5).astype(int)
        valid_true = datasets["valid"].labels
        valid_f1 = float(f1_score(valid_true, pred, average="macro", labels=[0, 1], zero_division=0))
        point = {"epoch": epoch, "train_loss": running_loss / n,
                 "train_accuracy": correct / n, "valid_loss": valid_loss,
                 "valid_accuracy": float(accuracy_score(valid_true, pred)),
                 "valid_macro_f1": valid_f1,
                 "valid_gray_recall": float(((pred == 1) & (valid_true == 1)).sum() /
                                            max((valid_true == 1).sum(), 1))}
        history.append(point)
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(point))
            writer.writeheader()
            writer.writerows(history)
        # Keep only the best epoch by default to avoid 12 x 10 large checkpoint files.
        if valid_f1 > best_metric or (valid_f1 == best_metric and valid_loss < best_valid_loss):
            best_epoch, best_metric, best_valid_loss = epoch, valid_f1, valid_loss
            torch.save(training_snapshot(epoch), output / "best.pt")
        if cfg.get("save_all_checkpoints", False):
            (output / "checkpoints").mkdir(exist_ok=True)
            torch.save(training_snapshot(epoch), output / "checkpoints" / f"epoch_{epoch:03d}.pt")
        print(f"{name} epoch {epoch}/{epochs}: train_loss={point['train_loss']:.4f} "
              f"valid_loss={valid_loss:.4f} valid_macro_f1={valid_f1:.3f} "
              f"best={best_epoch}", flush=True)

    # Save final training state BEFORE restoring the Validation-selected best.
    torch.save(training_snapshot(epochs), output / "last.pt")
    print(f"{name}: saved epoch {source_epoch + epochs} full training state -> "
          f"{output / 'last.pt'}", flush=True)

    # Select by Validation only; Test is evaluated from best.pt.
    best_payload = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_payload["model_state_dict"])
    _, test_probability = inference("test")
    (output / "model_info.json").write_text(json.dumps({
        "pretrained": pretrained, "best_epoch": best_epoch, "trained_epochs": epochs,
        "cumulative_trained_epochs": source_epoch + epochs,
        "best_global_epoch": source_epoch + best_epoch,
        "best_checkpoint": "best.pt", "last_checkpoint": "last.pt",
        "last_epoch_in_stage": epochs, "last_checkpoint_is_weights_only": False,
        "checkpoint_format": "skill_pipeline.binary_rating.training.v1",
        "optimizer_restored": full_resume,
        "scheduler_restored": False,
        "scheduler_extension_policy": "new_linear_schedule_for_additional_epochs" if initial_checkpoint else "initial_schedule",
        "scaler_rng_restored": full_resume,
        "selection_metric": "validation_macro_f1", "decision_threshold": 0.5,
        "loss": loss_spec(cfg, default="cross_entropy")["name"],
        "loss_config": loss_spec(cfg, default="cross_entropy"),
        "class_weights": cfg.get("class_weights", "balanced"),
        "train_class_counts": train_count.tolist(),
        "train_class_weights": weights.tolist(), "batch_size": bs,
        "max_length": max_length, "device": str(device),
        "early_stopping": False, "saved_all_checkpoints": bool(cfg.get("save_all_checkpoints", False)),
        "training_stage": ("additional_full_checkpoint" if full_resume else
                            "additional_weight_only_warm_start" if initial_checkpoint else "fresh_training"),
        "continuation_info": continuation_info if initial_checkpoint else None,
        "best_epoch_in_stage": best_epoch,
        "initial_best_was_retained": bool(initial_checkpoint is not None and best_epoch == 0),
    }, indent=2), encoding="utf-8")
    report_fn(output, history)
    return test_probability
