"""C++ raw-source RandomForestClassifier for 8 AtCoder Rating colors.

Reuses fixed 20,000/800/800 study_cpp_n20000_L256 submitted IDs and labels.
TF-IDF + TruncatedSVD + scaler are fit on TRAIN only (without AST parsing).

Run from skill_pipeline root:
  python -m src.raw_cpp20000_color_rf --check-only
  python -m src.raw_cpp20000_color_rf
  python -m src.raw_cpp20000_color_rf --run-dir outputs/study_cpp_n20000_L256__codebert_raw/<date>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
from src.common.studies import study_dir, study_run

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "valid", "test")
COLORS = ("Gray", "Brown", "Green", "Cyan", "Blue", "Yellow", "Orange", "Red")
TRAIN_SIZE = 20000
EXPECTED_DATASET_ID = "62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4"


def color_label(rating):
    """AtCoder color bins; 0-399 gray; 2800+ red. The task is NOT regression."""
    r = float(rating)
    if not np.isfinite(r) or r < 0:
        raise ValueError(f"Invalid AtCoder Rating: {rating!r}")
    return min(int(r // 400), 7)


def _sha_ids(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def load_cpp20k(project, cfg, run_dir=None, data_dir=None):
    """Resolve the already-selected C++ 20k dataset without recomputing splits."""
    try:
        from src.cluster_sizes import load_reference
        from src.cluster import code_dir, fetch_records
    except ImportError as exc:
        raise RuntimeError("Missing existing helpers src.cluster_sizes/src.cluster. "
                           "Install the previous clustering-size patch first.") from exc

    ref = load_reference(project, TRAIN_SIZE, 256, run_dir)
    expected_id = cfg.get("expected_dataset_id", EXPECTED_DATASET_ID)
    if expected_id and ref.get("dataset_id") != expected_id:
        raise ValueError(f"Dataset ID differs: expected {expected_id}, found {ref.get('dataset_id')}. "
                         "Use the original 20k C++ study run or explicitly update config.")
    selection = ref["ids"]
    expected = cfg.get("expected_counts", {"train": 20000, "valid": 800, "test": 800})
    by_user = {}
    for split in SPLITS:
        selected = selection[split]
        if len(selected) != int(expected[split]) or len(selected) != len(set(selected)):
            raise ValueError(f"{split}: required {expected[split]} unique submitted IDs, got {len(selected)}")
        for sid in selected:
            parts = sid.split("/")
            if len(parts) != 3 or not all(parts):
                raise ValueError(f"Unexpected sample ID {sid!r}")
            prev = by_user.setdefault(parts[1], split)
            if prev != split:
                raise ValueError(f"User-leakage: {parts[1]!r} belongs to both {prev} and {split}")
    for a, split in enumerate(SPLITS):
        for other in SPLITS[a + 1:]:
            if set(selection[split]) & set(selection[other]):
                raise ValueError(f"Submission shared across {split} and {other}")
    root = code_dir(project, cfg, data_dir)
    groups = fetch_records(ref["manifest"], selection, root)
    for split in SPLITS:
        by_id = {r["sample_id"]: r for r in groups[split]}
        if len(by_id) != len(groups[split]) or set(by_id) != set(selection[split]):
            raise ValueError(f"Mismatch in {split} manifest/sample IDs")
        groups[split] = [by_id[sid] for sid in selection[split]]
        for row in groups[split]:
            if "c++" not in str(row["language"]).lower():
                raise ValueError(f"Non-C++ input in {split}: {row['sample_id']}, {row['language']}")
            color_label(row["rating"])
            if not Path(row["path"]).is_file():
                raise FileNotFoundError(f"Missing original C++ source: {row['path']}")
    metadata = {
        "dataset_id": ref.get("dataset_id"), "source_run": str(ref["run_dir"]),
        "manifest": str(ref["manifest"]),
        "manifest_sha256": hashlib.sha256(Path(ref["manifest"]).read_bytes()).hexdigest(),
        "selection_sha256": {s: _sha_ids(selection[s]) for s in SPLITS},
        "sample_counts": {s: len(selection[s]) for s in SPLITS},
        "raw_root": str(root),
    }
    return groups, metadata


def extract_features(groups, cfg):
    """Fit raw-source text vectorizer / SVD / scaler on Train only."""
    opts = cfg.get("tfidf", {})
    docs = {}
    for split in SPLITS:
        print(f"Reading {len(groups[split])} C++ submissions from {split}...", flush=True)
        docs[split] = [Path(r["path"]).read_text(encoding="utf-8", errors="replace")
                       for r in groups[split]]
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
        min_df=int(opts.get("min_df", 2)),
        max_features=int(opts.get("max_features", 10000)),
        sublinear_tf=True, dtype=np.float32,
    )
    sparse = vectorizer.fit_transform(docs["train"])
    actual_components = min(int(opts.get("svd_components", 64)),
                            min(sparse.shape) - 1)
    if actual_components < 1:
        raise ValueError("TF-IDF vocabulary or number of Train samples too small for TruncatedSVD")
    svd = TruncatedSVD(n_components=actual_components,
                       n_iter=int(opts.get("svd_iter", 7)),
                       random_state=int(cfg.get("seed", 42)))
    scaler = StandardScaler()
    train = scaler.fit_transform(svd.fit_transform(sparse)).astype(np.float32)
    matrices = {"train": train}
    del sparse
    for split in ("valid", "test"):
        matrices[split] = scaler.transform(svd.transform(vectorizer.transform(docs[split]))).astype(np.float32)
    return matrices, {"tfidf": vectorizer, "svd": svd, "scaler": scaler,
                      "actual_svd_components": actual_components,
                      "fit_split": "train"}


def scores(actual, pred):
    """Explicit 8-class macro-F1; also report present-class macro-F1."""
    y = np.asarray(actual, dtype=int)
    p = np.asarray(pred, dtype=int)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Expected equal-length non-empty 1D labels and predictions")
    if np.any((y < 0) | (y > 7) | (p < 0) | (p > 7)):
        raise ValueError("Color labels must be integers from 0 to 7")
    prec, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=np.arange(8), zero_division=0)
    present = np.unique(y)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1_all8": float(f1_score(y, p, labels=np.arange(8), average="macro", zero_division=0)),
        "macro_f1_observed": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "within_one_color": float(np.mean(np.abs(y - p) <= 1)),
        "color_mae": float(np.mean(np.abs(y - p))),
        "samples": len(y),
        "actual_color_counts": {color: int((y == i).sum()) for i, color in enumerate(COLORS)},
        "predicted_color_counts": {color: int((p == i).sum()) for i, color in enumerate(COLORS)},
        "per_color": {color: {"precision": float(prec[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, color in enumerate(COLORS)},
    }


def save_confusion(folder, actual, pred, heading):
    cm = confusion_matrix(actual, pred, labels=np.arange(8))
    rows = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100., rows, out=np.zeros_like(cm, dtype=float), where=rows != 0)
    pd.DataFrame(cm, index=COLORS, columns=COLORS).to_csv(
        folder / "confusion_matrix.csv", index_label="Actual", encoding="utf-8-sig")
    pd.DataFrame(cm_pct, index=COLORS, columns=COLORS).to_csv(
        folder / "confusion_matrix_row_pct.csv", index_label="Actual", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    for axis, matrix, title, max_v in ((axes[0], cm, "Counts", max(int(cm.max()), 1)),
                                       (axes[1], cm_pct, "Row-normalized %", 100)):
        im = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_v)
        axis.set_xticks(np.arange(8), labels=COLORS, rotation=45, ha="right")
        axis.set_yticks(np.arange(8), labels=COLORS)
        axis.set(xlabel="Predicted", ylabel="Actual", title=title)
        for a in range(8):
            for b in range(8):
                val = matrix[a, b]
                axis.text(b, a, f"{val:.1f}" if title.startswith("Row") else f"{val:d}",
                          ha="center", va="center", fontsize=8,
                          color="white" if val > max_v / 2 else "black")
        fig.colorbar(im, ax=axis, shrink=.8)
    fig.suptitle(heading)
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def run(*, config="configs/raw_cpp20000_color_rf.yaml", run_dir=None,
        data_dir=None, output_dir=None, check_only=False):
    config_file = Path(config).expanduser().resolve()
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8-sig")) or {}
    project = config_file.parent.parent
    groups, reference = load_cpp20k(project, cfg, run_dir, data_dir)
    labels = {split: np.asarray([color_label(row["rating"]) for row in groups[split]], dtype=int)
              for split in SPLITS}
    counts = {split: {c: int(np.sum(labels[split] == i)) for i, c in enumerate(COLORS)}
              for split in SPLITS}
    print(f"C++ 8-class supervised Random Forest | dataset_id={reference['dataset_id']}", flush=True)
    for split in SPLITS:
        print(f"  {split}: {len(groups[split])} submissions | {counts[split]}", flush=True)
    if check_only:
        print("CHECK ONLY: no feature extraction, model training, or results written", flush=True)
        return None

    seed = int(cfg.get("seed", 42))
    params = cfg.get("random_forest", {})
    selected_class_weight = params.get("class_weight", "balanced_subsample")
    if selected_class_weight in ("none", None, False):
        selected_class_weight = None
    elif selected_class_weight not in ("balanced", "balanced_subsample"):
        raise ValueError("class_weight must be 'balanced_subsample', 'balanced', or 'none'")
    model_settings = {
        "n_estimators": int(params.get("n_estimators", 150)),
        "min_samples_leaf": int(params.get("min_samples_leaf", 2)),
        "max_features": params.get("max_features", 1.0),
        "class_weight": selected_class_weight,
        "random_state": seed,
        "n_jobs": int(params.get("n_jobs", -1)),
    }
    metadata = {"task": "8-class supervised AtCoder color prediction",
                "model": "RandomForestClassifier", "language": "C++", "input": "raw code",
                "feature_extractor": "TF-IDF + train-fit SVD + train-fit StandardScaler",
                "rf_parameters": model_settings, "tfidf_parameters": cfg.get("tfidf", {}),
                "classes": list(COLORS), "reference": reference}
    folder = study_dir(project, "color_raw_rf_cpp20000", output_dir)
    if output_dir and folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {folder}. Use a new --output-dir")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({s: counts[s] for s in SPLITS}).to_csv(
        folder / "label_distribution.csv", index_label="Color", encoding="utf-8-sig")
    start = time.monotonic()
    print("Fitting TF-IDF/SVD from raw C++ on Train only...", flush=True)
    xs, feature_objects = extract_features(groups, cfg)
    joblib.dump(feature_objects, folder / "raw_feature_pipeline.joblib")
    metrics = {"valid": {}, "test": {}}
    for method, classifier in (("random_forest", RandomForestClassifier(**model_settings)),
                               ("majority", DummyClassifier(strategy="most_frequent"))):
        baseline = method == "majority"
        with study_run(folder, f"test/{method}", groups=groups, dataset_id=reference["dataset_id"],
                       label=f"study_cpp_n{len(groups['train'])}", task="classification_8color",
                       representation="none" if baseline else "tfidf_svd", model=method,
                       cfg={} if baseline else model_settings, seed=seed,
                       extra={"tfidf": cfg.get("tfidf", {})}) as dest:
            classifier.fit(xs["train"], labels["train"])
            filename = "majority_baseline.joblib" if baseline else "random_forest.joblib"
            joblib.dump(classifier, (folder if output_dir else dest) / filename)
            for split in ("valid", "test"):
                actual = labels[split]
                pred = classifier.predict(xs[split]).astype(int)
                detail = scores(actual, pred)
                metrics[split][method] = detail
                if split == "test":
                    pred_dir = dest
                else:
                    pred_dir = folder / split / method if output_dir else dest / split
                    pred_dir.mkdir(parents=True)
                pd.DataFrame([{
                    "sample_id": r["sample_id"], "user_id": r["user_id"],
                    "rating": r["rating"], "actual_color": int(y),
                    "actual_color_name": COLORS[y], "predicted_color": int(p),
                    "predicted_color_name": COLORS[p], "correct": bool(y == p),
                } for r, y, p in zip(groups[split], actual, pred)]).to_csv(
                    pred_dir / "predictions.csv", index=False, encoding="utf-8-sig")
                (pred_dir / "metrics.json").write_text(
                    json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
                save_confusion(pred_dir, actual, pred,
                               f"C++ raw code / {method} / {split} (Train=20k)")
                print(f"  {split}/{method}: accuracy={detail['accuracy']:.4f}, "
                      f"macro-F1(8)={detail['macro_f1_all8']:.4f}", flush=True)

    summary = []
    for split in ("valid", "test"):
        for method in ("random_forest", "majority"):
            d = metrics[split][method]
            summary.append({"split": split, "model": method,
                            "train_size": len(groups["train"]),
                            "dataset_id": reference["dataset_id"],
                            "accuracy": d["accuracy"], "macro_f1_all8": d["macro_f1_all8"],
                            "macro_f1_observed": d["macro_f1_observed"],
                            "within_one_color": d["within_one_color"], "color_mae": d["color_mae"]})
    pd.DataFrame(summary).to_csv(folder / "comparison.csv", index=False, encoding="utf-8-sig")
    (folder / "timing.json").write_text(
        json.dumps({"elapsed_seconds": round(time.monotonic() - start, 3)}, indent=2),
        encoding="utf-8")
    print(f"RESULTS: {folder}", flush=True)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description="8-color supervised RF on raw C++ 20k, not regression")
    parser.add_argument("--config", default="configs/raw_cpp20000_color_rf.yaml")
    parser.add_argument("--run-dir", help="Existing study_cpp_n20000_L256__codebert_raw experiment folder")
    parser.add_argument("--data-dir", help="Original AtCoderScraping data directory")
    parser.add_argument("--output-dir", help="Fresh output folder")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    run(config=args.config, run_dir=args.run_dir, data_dir=args.data_dir,
        output_dir=args.output_dir, check_only=args.check_only)


if __name__ == "__main__":
    main()
