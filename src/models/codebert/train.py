"""CodeBERT fine-tuning: per-epoch checkpoints, metrics and learning curves."""
import random
import numpy as np
from src.common.metrics import COLOR_EDGES, metrics, plot_history, write_history
from src.common.preprocess import represent
from src.common.losses import regression_loss, loss_spec
from .model import build_model


def fit_predict(train, valid, test, cfg, output):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from tqdm.auto import tqdm

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pretrained = cfg.get("pretrained", "microsoft/codebert-base")
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    model = build_model(pretrained)
    device = cfg.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model.to(device)
    batch_size = int(cfg.get("batch_size", 8))
    mean = float(np.mean([s.rating for s in train]))
    std = float(np.std([s.rating for s in train])) or 1.0

    def make_loader(samples, shuffle=False):
        def collate(batch):
            texts = [represent(s, cfg) for s in batch]
            encoded = tokenizer(texts, padding=True, truncation=True,
                                max_length=cfg.get("max_length", 512), return_tensors="pt")
            labels = torch.tensor([(s.rating - mean) / std for s in batch], dtype=torch.float32)
            return encoded["input_ids"], encoded["attention_mask"], labels
        return DataLoader(samples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    train_loader = make_loader(train, True)
    valid_loader = make_loader(valid)
    test_loader = make_loader(test)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 2e-5),
                                  weight_decay=cfg.get("weight_decay", 0.01))
    loss_fn = regression_loss(cfg)

    def predict(loader):
        model.eval()
        predictions, total_loss, total_items = [], 0.0, 0
        with torch.no_grad():
            for ids, mask, labels in loader:
                pred = model(ids.to(device), mask.to(device))
                total_loss += float(loss_fn(pred, labels.to(device)).item()) * len(labels)
                total_items += len(labels)
                predictions.extend((pred.cpu().numpy() * std + mean).tolist())
        return np.asarray(predictions), total_loss / total_items

    best, best_metrics = float("inf"), None
    history = []
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    best_dir = output / "best"
    best_dir.mkdir(exist_ok=True)

    epochs = int(cfg.get("epochs", 25))
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    print(f"Training {epochs} epochs (early stopping disabled)", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, seen, correct = 0.0, 0, 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", unit="batch")
        for ids, mask, labels in progress:
            optimizer.zero_grad()
            pred = model(ids.to(device), mask.to(device))
            loss = loss_fn(pred, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            progress.set_postfix(loss=f"{loss.item():.4f}")
            count = len(labels)
            loss_sum += float(loss.item()) * count
            seen += count
            correct += int(np.sum(np.digitize(pred.detach().cpu().numpy() * std + mean,
                                             COLOR_EDGES) ==
                                  np.digitize(labels.numpy() * std + mean,
                                             COLOR_EDGES)))

        val_pred, val_loss = predict(valid_loader)
        val_metrics = metrics([s.rating for s in valid], val_pred)
        record = {"epoch": epoch, "train_loss": loss_sum / seen,
                  "valid_loss": val_loss, "train_ac": correct / seen * 100,
                  "valid_ac": val_metrics["color_accuracy"],
                  "valid_mae": val_metrics["mae"],
                  "valid_rmse": val_metrics["rmse"],
                  "valid_spearman": val_metrics["spearman"],
                  "lr": optimizer.param_groups[0]["lr"]}
        history.append(record)

        state = {"epoch": epoch, "weights": model.state_dict(),
                 "mean": mean, "std": std, "pretrained": pretrained,
                 "config": cfg, "metrics": val_metrics}
        if cfg.get("save_optimizer", False):
            state["optimizer"] = optimizer.state_dict()  # larger; useful when implementing a resume function
        torch.save(state, checkpoints / f"epoch_{epoch:03d}.pt")
        if val_metrics["mae"] < best:
            best, best_metrics = val_metrics["mae"], val_metrics
            best_epoch = epoch
            (best_dir / "best_epoch.txt").write_text(str(epoch), encoding="utf-8")
        write_history(output, history)  # survive an interruption after any epoch
        print(f"Epoch {epoch:>3} | train loss {record['train_loss']:.4f} | "
              f"valid loss {val_loss:.4f} | valid AC {record['valid_ac']:.1f}% | "
              f"valid MAE {val_metrics['mae']:.1f}", flush=True)

    plot_history(output, history, loss_label=f"{loss_spec(cfg, default='mse')['name'].upper()} (standardized rating)")
    # Safe for checkpoints produced by this project; full dictionaries include optimizer data.
    checkpoint = torch.load(checkpoints / f"epoch_{best_epoch:03d}.pt",
                            map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    return predict(test_loader)[0], best_metrics
