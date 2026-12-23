"""Fine-tune BERT/CodeBERT directly for eight AtCoder color categories.

No regression head, no KMeans labels, no early stopping. 25 full epochs
by default; the best validation Macro-F1 epoch is used only for final test.
"""
import random

import numpy as np
from src.common.losses import classification_loss, loss_spec


class CodeDataset:
    """Tokenize texts once on CPU, then dynamically pad each GPU batch."""

    def __init__(self, rows, tokenizer, length):
        self.labels = np.array([min(max(int(r["rating"] // 400), 0), 7)
                                for r in rows], dtype=np.int64)
        texts = [r["path"].read_text(encoding="utf-8", errors="replace") for r in rows]
        self.encodings = tokenizer(texts, truncation=True, max_length=length,
                                   padding=False)
        if len(self.encodings["input_ids"]) != len(self.labels):
            raise ValueError("Token count != sample count")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return ({key: value[index] for key, value in self.encodings.items()},
                int(self.labels[index]))


def collate(tokenizer, rows):
    import torch
    tokens, labels = zip(*rows)
    data = tokenizer.pad(list(tokens), padding=True, return_tensors="pt")
    return data, torch.tensor(labels, dtype=torch.long)


def train_transformer(name, groups, output, cfg, seed, helpers):
    """Train each requested epoch. helpers offers score/save_curve/save_confusion."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    pretrained = cfg.get("pretrained", {"bert": "google-bert/bert-base-uncased",
                                        "codebert": "microsoft/codebert-base"}[name])
    bs = int(cfg.get("batch_size", 8))
    length = int(cfg.get("max_length", 256))
    epochs = int(cfg.get("epochs", 25))
    if not (bs >= 1 and length >= 4 and epochs >= 1):
        raise ValueError("batch_size >=1, max_length >=4, epochs >=1 are required")
    if cfg.get("early_stopping", False):
        raise ValueError("Early stopping is explicitly disabled in this experiment")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    datasets = {split: CodeDataset(groups[split], tokenizer, length)
                for split in ("train", "valid", "test")}
    loaders = {
        split: DataLoader(data, batch_size=bs, shuffle=(split == "train"),
                          num_workers=0,
                          generator=(torch.Generator().manual_seed(seed) if split == "train" else None),
                          collate_fn=lambda rows: collate(tokenizer, rows))
        for split, data in datasets.items()
    }

    class ColorModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(pretrained)
            hidden = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(float(cfg.get("dropout", 0.1)))
            self.head = nn.Linear(hidden, 8)

        def forward(self, batch):
            hidden = self.encoder(**batch).last_hidden_state[:, 0, :]
            return self.head(self.dropout(hidden))

    model = ColorModel().to(device)
    counts = np.bincount(datasets["train"].labels, minlength=8)
    if (counts > 0).sum() < 2:
        raise ValueError("Train contains fewer than two Rating colors; classification impossible")
    # Limit inverse-frequency weights to avoid explosive gradients for rare colors.
    weights = np.zeros(8, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = 1 / np.sqrt(counts[nonzero])
    weights[nonzero] /= weights[nonzero].mean()
    weights[nonzero] = np.clip(weights[nonzero], 0.25, 3.0)
    criterion = classification_loss(
        cfg, weight=(torch.tensor(weights, dtype=torch.float32, device=device)
                     if cfg.get("class_weights", True) else None))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-5)),
                                  weight_decay=float(cfg.get("weight_decay", 0.01)))
    steps = len(loaders["train"]) * epochs
    warmup_steps = int(steps * float(cfg.get("warmup_ratio", 0.06)))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                 num_training_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and bool(cfg.get("fp16", False))))
    fp16 = scaler.is_enabled()
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_loss, best_epoch = -float("inf"), float("inf"), 0
    history = []

    def run_eval(split):
        model.eval()
        summed, num, predictions = 0.0, 0, []
        with torch.inference_mode():
            for data, label in loaders[split]:
                batch = {k: v.to(device) for k, v in data.items()}
                label = label.to(device)
                with torch.autocast(device_type="cuda", enabled=fp16):
                    logits = model(batch)
                    loss = criterion(logits.float(), label)
                summed += float(loss) * len(label)
                num += len(label)
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        return summed / max(num, 1), np.asarray(predictions, dtype=int)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = total = 0
        for data, label in loaders["train"]:
            batch = {key: value.to(device) for key, value in data.items()}
            label = label.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=fp16):
                logits = model(batch)
                loss = criterion(logits.float(), label)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n = len(label)
            total_loss += float(loss.detach()) * n
            correct += int((logits.argmax(dim=1) == label).sum())
            total += n
        val_loss, val_pred = run_eval("valid")
        val_score = helpers["score"](datasets["valid"].labels, val_pred)
        point = {
            "epoch": epoch, "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
            "valid_loss": val_loss, "valid_accuracy": val_score["accuracy"],
            "valid_macro_f1": val_score["macro_f1"],
            "valid_macro_recall_8": val_score["macro_recall_8"],
        }
        history.append(point)
        helpers["save_history"](output, history)
        # Every epoch is saved; never stop early based on the validation result.
        torch.save(model.state_dict(), checkpoint_dir / f"epoch_{epoch:03d}.pt")
        if (val_score["macro_f1"] > best_score or
            (val_score["macro_f1"] == best_score and val_loss < best_loss)):
            best_score, best_loss, best_epoch = val_score["macro_f1"], val_loss, epoch
        print(f"{name} Epoch {epoch}/{epochs}: train loss={point['train_loss']:.4f} "
              f"valid loss={val_loss:.4f} valid acc={point['valid_accuracy']:.3f} "
              f"macro-F1={best_score:.3f} (best={best_epoch})", flush=True)
    # Best epoch selected *only* on Validation, Test evaluated once afterward.
    path = checkpoint_dir / f"epoch_{best_epoch:03d}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    _, predictions = run_eval("test")
    helpers["plot_history"](output, history)
    helpers["save_model_info"](output, {
        "pretrained": pretrained, "best_epoch": best_epoch, "trained_epochs": epochs,
        "selection_metric": "validation_macro_f1",
        "loss": loss_spec(cfg, default="cross_entropy")["name"],
        "loss_config": loss_spec(cfg, default="cross_entropy"),
        "class_weights": weights.tolist() if cfg.get("class_weights", True) else None,
        "checkpoint": str(path), "fp16": fp16, "batch_size": bs, "max_length": length,
        "device": str(device), "early_stopping": False,
    })
    return predictions
