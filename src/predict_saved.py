"""Regenerate predictions from a saved experiment without retraining.

Supports mean, linear (Ridge), random_forest and codebert experiments.

    python -m src.predict_saved outputs/linear_tfidf/<run_id>
    python -m src.run predict --experiment random_forest_ast
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.common.sample_filter import select_samples, sample_fingerprints
from src.common.dataset import load_samples
from src.common.metrics import metrics, save_results
from src.common.preprocess import represent


def get_samples(run, info, data_dir=None):
    """Reload the exact test/validation users and check dataset fingerprints."""
    from src.run import digest

    manifest = Path(info["manifest"])
    split_file = Path(info["split_file"])
    for path, key in ((manifest, "manifest_sha256"), (split_file, "split_sha256")):
        if not path.is_file():
            raise FileNotFoundError(f"Training data no longer available: {path}")
        if info.get(key) and digest(path) != info[key]:
            raise ValueError(f"Training data has changed: {path}")

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8")) or {}
    data = Path(data_dir) if data_dir else root / cfg.get("data_dir", "data")
    group = json.loads(split_file.read_text(encoding="utf-8"))
    snapshot = yaml.safe_load((run / "config_snapshot.yaml").read_text(encoding="utf-8")) or {}
    # Reuse the exact per-experiment selection, not current global settings.
    filtering = snapshot.get("data_filter", {})
    config = snapshot.get("experiment", {})
    raw = {split: load_samples(manifest, data, group[split])
           for split in ("train", "valid", "test")}
    if info.get("sample_ids_file"):
        ids = json.loads(Path(info["sample_ids_file"]).read_text(encoding="utf-8"))
        selected = {}
        for split in ("train", "valid", "test"):
            available = {s.sample_id: s for s in raw[split]}
            if any(sid not in available for sid in ids[split]):
                raise ValueError("Saved sample IDs are missing from current manifest")
            selected[split] = [available[sid] for sid in ids[split]]
    else:
        selected, _ = select_samples(raw, config, filtering.get("languages", []))
    expected = info.get("sample_fingerprints")
    if expected and sample_fingerprints(selected) != expected:
        raise ValueError("Saved run uses a different sample selection; "
                         "check language filters and source metadata")
    samples = {split: selected[split] for split in ("valid", "test")}
    if not all(samples.values()):
        raise ValueError("Validation or test split is empty")
    return samples


def classical_predict(run, info, samples):
    """Predict with the saved feature extractor; do not call fit/fit_transform."""
    kind = info["model"]
    if kind == "mean":
        value = json.loads((run / "model.json").read_text(encoding="utf-8"))["train_mean"]
        return {name: np.full(len(rows), value) for name, rows in samples.items()}
    if kind in ("linear", "random_forest", "ast_mlp"):
        import joblib

        # Only load joblib files that you generated and trust: joblib uses pickle.
        saved = joblib.load(run / "model.joblib")
        extractor, model = saved["features"], saved["model"]
        cfg = saved.get("config", info["training_config"])
        return {name: model.predict(extractor.transform([represent(s, cfg) for s in rows]))
                for name, rows in samples.items()}
    raise ValueError(f"Unknown model: {kind}")


def bert_predict(run, info, samples, device="auto"):
    import torch
    from transformers import AutoTokenizer
    from src.models.codebert.model import build_model

    best_epoch = int((run / "best/best_epoch.txt").read_text(encoding="utf-8"))
    checkpoint = run / "checkpoints" / f"epoch_{best_epoch:03d}.pt"
    # Our own checkpoint. Do not load untrusted model files.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = info["training_config"]
    pretrained = state.get("pretrained", cfg.get("pretrained", "microsoft/codebert-base"))
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    model = build_model(pretrained)
    model.load_state_dict(state["weights"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model.to(device).eval()

    def predict(rows):
        values = []
        batch_size = int(cfg.get("batch_size", 8))
        with torch.inference_mode():
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                texts = [represent(s, cfg) for s in batch]
                inputs = tokenizer(texts, padding=True, truncation=True,
                                   max_length=cfg.get("max_length", 512), return_tensors="pt")
                normalized = model(inputs["input_ids"].to(device),
                                   inputs["attention_mask"].to(device))
                values.extend((normalized.cpu().numpy() * state["std"] + state["mean"]).tolist())
                print(f"Predicting: {min(i + len(batch), len(rows))}/{len(rows)}", end="\r", flush=True)
        print()
        return np.asarray(values)

    return {name: predict(rows) for name, rows in samples.items()}


def predict_saved(run_dir, device="auto", data_dir=None):
    run = Path(run_dir).resolve()
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    path = run / "predictions.csv"
    if path.exists():
        print(f"Predictions already exist (not overwritten): {path}")
        return path

    samples = get_samples(run, info, data_dir=data_dir)
    predictions = (bert_predict(run, info, samples, device) if info["model"] in ("codebert", "bert")
                   else classical_predict(run, info, samples))
    valid_metrics = metrics([s.rating for s in samples["valid"]], predictions["valid"])
    report = save_results(run, samples["test"], predictions["test"],
                          valid_metrics, info["training_config"])
    print(f"Saved: {path}")
    print(f"Saved: {run / 'rating_scatter.png'}")
    print(f"Test MAE: {report['test']['mae']:.1f}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Saved experiment directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", help="Override original code directory")
    args = parser.parse_args()
    predict_saved(args.run_dir, args.device, args.data_dir)


if __name__ == "__main__":
    main()
