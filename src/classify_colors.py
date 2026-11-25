"""Supervised 8-color AtCoder classification using a fixed saved sample selection.

This is NOT K-means clustering or rating regression with thresholding.
Train labels are derived from actual Rating in *train*; test labels are used
only for final evaluation. All models use exactly the same sample IDs.

Run: python -m src.classify_colors --models all
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, classification_report,
                             recall_score)
from sklearn.neural_network import MLPClassifier

from src.cluster import (SPLITS, best_run, code_dir, fetch_records, load_yaml,
                         path_from_info, tfidf_embeddings, ast_embeddings)

COLORS = ("Gray", "Brown", "Green", "Cyan", "Blue", "Yellow", "Orange", "Red")
CLASSES = np.arange(8, dtype=int)
MODELS = ("majority", "tfidf_logreg", "ast_logreg", "ast_random_forest",
          "ast_mlp", "bert", "codebert")


def color_ids(ratings):
    """Direct 8-class target; there is no continuous-rating prediction."""
    values = np.asarray(ratings, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Rating must be a nonnegative finite number")
    return np.clip((values // 400).astype(int), 0, 7)


def scores(true, predicted):
    y = np.asarray(true, dtype=int)
    p = np.asarray(predicted, dtype=int)
    if y.size == 0 or p.size != y.size:
        raise ValueError("True and predicted labels must be nonempty and of equal size")
    if np.any((y < 0) | (y >= 8) | (p < 0) | (p >= 8)):
        raise ValueError("Class labels must be 0..7")
    # Always calculate macro-F1 over all eight colors, including absent ones.
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=CLASSES,
                                        zero_division=0)),
            "weighted_f1": float(f1_score(y, p, average="weighted", labels=CLASSES,
                                           zero_division=0)),
            "macro_recall_8": float(recall_score(y, p, average="macro", labels=CLASSES,
                                                 zero_division=0)),
            "samples": int(len(y))}


def save_history(output, history):
    if not history:
        return
    columns = ["epoch", "train_loss", "train_accuracy", "valid_loss",
               "valid_accuracy", "valid_macro_f1", "valid_macro_recall_8"]
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)


def plot_history(output, history):
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    axes[0].plot(df["epoch"], df["train_loss"], label="Train loss")
    axes[0].plot(df["epoch"], df["valid_loss"], label="Validation loss")
    axes[0].set(title="Cross-entropy", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(df["epoch"], df["train_accuracy"], label="Train")
    axes[1].plot(df["epoch"], df["valid_accuracy"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Fraction", ylim=(0, 1))
    axes[1].legend()
    axes[2].plot(df["epoch"], df["valid_macro_f1"], label="Validation macro-F1")
    axes[2].set(title="Validation Macro-F1 (8 colors)", xlabel="Epoch", ylabel="F1",
                ylim=(0, 1))
    axes[2].legend()
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)


def save_model_info(output, info):
    (output / "model_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def draw_confusion(output, true, predicted, title):
    mat = confusion_matrix(true, predicted, labels=CLASSES)
    totals = mat.sum(axis=1, keepdims=True)
    normalized = np.divide(100.0 * mat, totals, out=np.zeros_like(mat, dtype=float),
                           where=totals != 0)
    pd.DataFrame(mat, index=COLORS, columns=COLORS).to_csv(
        output / "confusion_matrix.csv", index_label="True color", encoding="utf-8-sig")
    pd.DataFrame(normalized, index=COLORS, columns=COLORS).to_csv(
        output / "confusion_matrix_row_pct.csv", index_label="True color",
        encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for ax, values, cmap, heading, suffix in (
            (axes[0], mat, "Blues", "Counts", ""),
            (axes[1], normalized, "YlGnBu", "Row-normalized (%)", "%")):
        im = ax.imshow(values, cmap=cmap, interpolation="nearest",
                       vmin=0, vmax=(100 if suffix == "%" else None))
        ax.set_xticks(range(8), labels=COLORS, rotation=45, ha="right")
        ax.set_yticks(range(8), labels=COLORS)
        ax.set(xlabel="Predicted color", ylabel="Actual color", title=heading)
        maximum = float(np.max(values)) or 1
        for i in range(8):
            for j in range(8):
                value = values[i, j]
                label = f"{value:.1f}%" if suffix else str(int(value))
                ax.text(j, i, label, ha="center", va="center", fontsize=7,
                        color=("white" if value > 0.62 * maximum else "black"))
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(title)
    fig.savefig(output / "confusion_matrix.png", dpi=170)
    plt.close(fig)
    return mat


def label_breakdown(groups):
    return {split: dict(zip(COLORS, np.bincount(color_ids(
        [r["rating"] for r in groups[split]]), minlength=8).tolist()))
            for split in SPLITS}


def validate_selection(groups, sample_ids):
    for split in SPLITS:
        if len(groups[split]) != len(sample_ids[split]) or not groups[split]:
            raise ValueError(f"Missing samples in split {split}")
        if [r["sample_id"] for r in groups[split]] != sample_ids[split]:
            raise ValueError("Sample ordering disagrees with the saved selection")
    all_ids = [r["sample_id"] for split in SPLITS for r in groups[split]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate submission across train/valid/test")
    users = [{r["user_id"] for r in groups[split]} for split in SPLITS]
    if users[0] & users[1] or users[0] & users[2] or users[1] & users[2]:
        raise ValueError("User leakage across splits")


def learn_sklearn(name, xs, ys, config, seed, output):
    y = ys["train"]
    if len(np.unique(y)) < 2 and name != "majority":
        raise ValueError("Training has fewer than two colors; cannot train classifier")
    if name == "majority":
        classifier = DummyClassifier(strategy="most_frequent")
    elif name in ("tfidf_logreg", "ast_logreg"):
        classifier = LogisticRegression(max_iter=int(config.get("max_iter", 1000)),
                                        class_weight="balanced", random_state=seed)
    elif name == "ast_random_forest":
        classifier = RandomForestClassifier(
            n_estimators=int(config.get("trees", 150)), min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    else:
        raise ValueError(f"Unsupported sklearn classifier: {name}")
    classifier.fit(xs["train"], y)
    joblib.dump(classifier, output / "model.joblib")
    return classifier.predict(xs["test"]).astype(int)


def learn_ast_mlp(xs, ys, config, seed, output):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import log_loss

    epochs = int(config.get("epochs", 25))
    if epochs < 1 or config.get("early_stopping", False):
        raise ValueError("AST-MLP requires epochs>=1 and early_stopping=False")
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=min(int(config.get("batch_size", 64)),
                                                                    len(ys["train"])),
                        early_stopping=False, random_state=seed)
    best_score, best_loss, best_epoch = -1.0, float("inf"), 0
    history = []
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.partial_fit(xs["train"], ys["train"], classes=CLASSES)
        train_pred = clf.predict(xs["train"])
        valid_pred = clf.predict(xs["valid"])
        valid_f1 = scores(ys["valid"], valid_pred)["macro_f1"]
        prob = clf.predict_proba(xs["valid"])
        val_loss = float(log_loss(ys["valid"], prob, labels=CLASSES))
        point = {
            "epoch": epoch, "train_loss": float(clf.loss_),
            "train_accuracy": float(accuracy_score(ys["train"], train_pred)),
            "valid_loss": val_loss,
            "valid_accuracy": float(accuracy_score(ys["valid"], valid_pred)),
            "valid_macro_f1": valid_f1,
            "valid_macro_recall_8": scores(ys["valid"], valid_pred)["macro_recall_8"],
        }
        history.append(point)
        save_history(output, history)
        joblib.dump(clf, checkpoint_dir / f"epoch_{epoch:03d}.joblib")
        if (valid_f1 > best_score or (valid_f1 == best_score and val_loss < best_loss)):
            best_score, best_loss, best_epoch = valid_f1, val_loss, epoch
        print(f"AST-MLP Epoch {epoch}/{epochs}: valid macro-F1={valid_f1:.3f}", flush=True)
    plot_history(output, history)
    best = joblib.load(checkpoint_dir / f"epoch_{best_epoch:03d}.joblib")
    joblib.dump(best, output / "model.joblib")
    save_model_info(output, {"best_epoch": best_epoch, "trained_epochs": epochs,
                             "early_stopping": False,
                             "selection_metric": "validation_macro_f1"})
    return best.predict(xs["test"]).astype(int)


def latest_prepared_reference(project):
    """Find the exact subset selected by the CURRENT manifest/split pair.

    Recomputes the halfday dataset fingerprint. This prevents accidentally using
    a 100-contest selection when latest manifest was switched to 50 contests.
    The raw source .txt files are not reopened to calculate this fingerprint.
    """
    artifacts = project / "artifacts"
    def pointer(kind):
        file = artifacts / f"latest_{kind}.txt"
        if not file.is_file():
            raise FileNotFoundError(f"Missing {file}; run the halfday preview first")
        raw = Path(file.read_text(encoding="utf-8").strip())
        resolved = (raw if raw.is_absolute() else artifacts / raw).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Pointer {file} refers to missing file: {resolved}")
        return resolved

    manifest = pointer("manifest")
    split_file = pointer("split")
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    split_hash = hashlib.sha256(split_file.read_bytes()).hexdigest()
    split = json.loads(split_file.read_text(encoding="utf-8"))
    if split.get("manifest_sha256") != manifest_hash:
        raise ValueError("Latest manifest and split do not match; fix artifacts/latest_*.txt")

    # One scan, no submission .txt or .json reads.
    lookup = {}
    with manifest.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "c" not in obj:
                continue
            for user, detail in obj["u"].items():
                rating, entries = detail
                for sub in entries:
                    sid = str(sub[0] if isinstance(sub, (list, tuple)) else sub)
                    lookup[f"{obj['c']}/{user}/{sid}"] = rating
    candidates = sorted((artifacts / "halfday").glob("mixed_ast_*.json"),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    for selection in candidates:
        ids = json.loads(selection.read_text(encoding="utf-8"))
        if not all(isinstance(ids.get(split), list) and ids[split] for split in SPLITS):
            continue
        if any(sid not in lookup for split in SPLITS for sid in ids[split]):
            continue
        fingerprints = {}
        for split in SPLITS:
            h = hashlib.sha256()
            for sid in sorted(ids[split]):
                h.update(json.dumps([sid, lookup[sid]], ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8"))
                h.update(b"\n")
            fingerprints[split] = h.hexdigest()
        dataset_id = hashlib.sha256(json.dumps({
            "manifest": manifest_hash, "split": split_hash,
            "samples": fingerprints}, sort_keys=True).encode("utf-8")).hexdigest()
        if selection.name == f"mixed_ast_{dataset_id[:16]}.json":
            info = {"status": "prepared", "dataset_id": dataset_id,
                    "manifest": str(manifest), "sample_ids_file": str(selection),
                    "split_file": str(split_file)}
            return manifest, selection, info, None
    raise FileNotFoundError("No fixed mixed_ast selection matches the current manifest/split. "
                            "Run .\\preview_25ep_50contests.bat, then try again; "
                            "or specify --run-dir to reuse a completed run.")


def load_reference(project, cfg, args):
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    elif args.manifest and args.selection:
        manifest = Path(args.manifest).resolve()
        selection = Path(args.selection).resolve()
        info = {"dataset_id": hashlib.sha256(selection.read_bytes()).hexdigest(),
                "manifest": str(manifest), "sample_ids_file": str(selection),
                "status": "explicit_manifest_selection"}
        return manifest, selection, info, None
    elif args.latest_prepared:
        return latest_prepared_reference(project)
    else:
        run_dir = best_run(project, cfg.get("reference_experiment", "mixed_ast__codebert_raw"))
    run_info = run_dir / "run_info.json"
    if not run_info.is_file():
        raise FileNotFoundError(f"Missing run_info.json: {run_info}")
    info = json.loads(run_info.read_text(encoding="utf-8"))
    manifest = path_from_info(info.get("manifest"), args.manifest, "manifest")
    selection = path_from_info(info.get("sample_ids_file"), args.selection, "selection")
    return manifest, selection, info, run_dir


def train_suite(groups, output, cfg, selected_models, seed, metadata):
    ys = {split: color_ids([r["rating"] for r in groups[split]]) for split in SPLITS}
    if len(np.unique(ys["train"])) < 2:
        raise ValueError("Train contains fewer than two Rating colors")
    summary = []
    cache = {}
    for model in selected_models:
        dest = output / model
        dest.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        print(f"TRAIN supervised 8-color model: {model}", flush=True)
        try:
            if model in ("bert", "codebert"):
                from src.models.color_classification.transformer import train_transformer
                config = {**cfg.get("transformer", {}), **cfg.get("training", {}).get(model, {})}
                helpers = {"score": scores, "plot_history": plot_history,
                           "save_history": save_history, "save_model_info": save_model_info}
                pred = train_transformer(model, groups, dest, config, seed, helpers)
            else:
                feature_type = "ast" if model.startswith("ast_") else "tfidf"
                if model == "majority":
                    xs = {split: np.zeros((len(groups[split]), 1), dtype=np.float32)
                          for split in SPLITS}
                else:
                    if feature_type not in cache:
                        if feature_type == "ast":
                            cache[feature_type] = ast_embeddings(groups, cfg.get("ast", {}), seed)
                        else:
                            cache[feature_type] = tfidf_embeddings(groups, cfg.get("tfidf", {}), seed)
                        pipeline_path = output / f"{feature_type}_feature_pipeline.joblib"
                        joblib.dump(cache[feature_type][1], pipeline_path)
                    xs = cache[feature_type][0]
                if model == "ast_mlp":
                    pred = learn_ast_mlp(xs, ys, cfg.get("training", {}).get(model, {}), seed, dest)
                else:
                    pred = learn_sklearn(model, xs, ys,
                                         cfg.get("training", {}).get(model, {}), seed, dest)
            result = scores(ys["test"], pred)
            cm = draw_confusion(dest, ys["test"], pred, f"{model} — supervised 8-color test")
            pd.DataFrame([{
                "sample_id": row["sample_id"], "user_id": row["user_id"],
                "contest_id": row["contest_id"], "language": row["language"],
                "rating": row["rating"], "true_color_id": int(actual),
                "true_color": COLORS[int(actual)], "pred_color_id": int(estimated),
                "pred_color": COLORS[int(estimated)], "correct": bool(actual == estimated),
            } for row, actual, estimated in zip(groups["test"], ys["test"], pred)]).to_csv(
                dest / "predictions.csv", index=False, encoding="utf-8-sig")
            report = classification_report(ys["test"], pred, labels=CLASSES,
                                           target_names=COLORS, zero_division=0,
                                           output_dict=True)
            (dest / "classification_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            result.update({"model": model, "dataset_id": metadata.get("dataset_id", "unknown"),
                           "elapsed_seconds": round(time.monotonic()-start, 1),
                           "train": len(groups["train"]), "valid": len(groups["valid"]),
                           "test": len(groups["test"])})
            (dest / "metrics.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            summary.append(result)
            pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False,
                                         encoding="utf-8-sig")
            print(f"DONE {model}: accuracy={result['accuracy']:.3f}, "
                  f"macro-F1={result['macro_f1']:.3f}", flush=True)
        except Exception as error:
            (dest / "ERROR.txt").write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
            raise
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train supervised AtCoder 8-color classifiers")
    parser.add_argument("--config", default="configs/color_classification.yaml")
    parser.add_argument("--run-dir", help="Completed src.halfday run for shared sample IDs")
    parser.add_argument("--manifest", help="Manifest override; pair with --selection")
    parser.add_argument("--selection", help="Saved train/valid/test sample-IDs JSON")
    parser.add_argument("--data-dir", help="Source-code root, e.g. ../scraping/AtCoderScraping/data")
    parser.add_argument("--models", nargs="+", default=["all"], choices=(*MODELS, "all"))
    parser.add_argument("--check-only", action="store_true", help="Show class balance; no model training")
    parser.add_argument("--latest-prepared", action="store_true",
                        help="Use saved sample selection matching current artifacts/latest_manifest+split")
    args = parser.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    root = cfg_path.parent.parent
    cfg = load_yaml(cfg_path)
    if bool(args.manifest) != bool(args.selection) and not args.run_dir:
        raise ValueError("When using manual input, specify both --manifest and --selection")
    manifest, selection, info, reference = load_reference(root, cfg, args)
    data_dir = code_dir(root, cfg, args.data_dir)
    ids = json.loads(selection.read_text(encoding="utf-8"))
    if not all(isinstance(ids.get(split), list) and ids[split] for split in SPLITS):
        raise ValueError("Selection must contain nonempty train/valid/test lists")
    groups = fetch_records(manifest, ids, data_dir)
    validate_selection(groups, ids)
    distribution = label_breakdown(groups)
    models = MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))
    print(f"Reference: {reference or selection} | dataset_id={info.get('dataset_id')}")
    print(f"Sample counts: { {split: len(groups[split]) for split in SPLITS} }")
    print("Rating color counts:")
    for split, breakdown in distribution.items():
        print(f"  {split}: {breakdown}")
    missing = [c for c, n in distribution["train"].items() if n == 0]
    if missing:
        print(f"WARNING: Missing training colors: {missing}. No model can learn those colors.",
              flush=True)
    if args.check_only:
        return None
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    output = root / "outputs" / "color_classification" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "type": "supervised_eight_class_classification", "dataset_id": info.get("dataset_id"),
        "reference": str(reference) if reference else None, "manifest": str(manifest),
        "selection": str(selection), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
        "data_dir": str(data_dir), "seed": seed, "models": list(models),
        "sample_counts": {split: len(groups[split]) for split in SPLITS},
        "label_distribution": distribution, "config": cfg,
        "note": "The 8 colors are directly trained using train labels. "
                "Not K-means; not quantized regression. Best checkpoint chosen on validation macro-F1 only."
    }
    (output / "run_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"color": COLORS, **{split: [distribution[split][c] for c in COLORS]
                                        for split in SPLITS}}).to_csv(
        output / "label_distribution.csv", encoding="utf-8-sig", index=False)
    train_suite(groups, output, cfg, models, seed, metadata)
    print(f"Results: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
