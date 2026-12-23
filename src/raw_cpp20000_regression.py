"""C++20k RAW-CODE TF-IDF+SVD regression: Ridge, MLP, Random Forest.

The immutable study_cpp_n20000_L256 selections and the original code files are
reused. All models consume exactly the same train-only-fitted TF-IDF+SVD matrix.

Usage (project root):
  python -m src.raw_cpp20000_regression --check-only
  python -m src.raw_cpp20000_regression --methods all
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import warnings

import joblib
from src.common.studies import study_dir, study_path, study_run

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "valid", "test")
METHODS = ("ridge", "mlp", "random_forest")
TRAIN_SIZE = 20000
EXPECTED_DATASET_ID = "62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4"


def metrics(y_true, y_pred, train_median):
    """Rating-point MAE/RMSE; RMAE=MAE/constant train-median baseline MAE."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Predictions and labels must be nonempty 1D arrays of equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("Predictions and ratings must be finite")
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    baseline_mae = float(np.mean(np.abs(y - float(train_median))))
    rmae = mae / baseline_mae if baseline_mae > 0 else None
    if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = float(spearmanr(y, p).statistic)
        if not np.isfinite(rho):
            rho = None
    else:
        rho = None
    return {"mae": mae, "rmse": rmse, "spearman": rho,
            "rmae": rmae, "baseline_median_mae": baseline_mae,
            "samples": int(len(y))}


def _hash_ids(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def load_cpp20k(cfg, project, run_dir=None, data_dir=None):
    """Use exactly the previous immutable 20k C++ study ID selection.

    All grouping checks are independent of the ML models. No new dataset or
    train/test split is generated.
    """
    try:
        from src.cluster import code_dir, fetch_records
        from src.cluster_sizes import load_reference
    except ImportError as e:
        raise RuntimeError(
            "Previous clustering experiment helpers src.cluster and src.cluster_sizes "
            "are required; apply the earlier clustering-size patch first") from e
    length = int(cfg.get("max_length", 256))
    if length != 256:
        raise ValueError("This C++20k comparison uses the stored L256 dataset (max_length=256)")
    ref = load_reference(project, TRAIN_SIZE, length, run_dir)
    expected = cfg.get("expected_dataset_id", EXPECTED_DATASET_ID)
    if expected and ref.get("dataset_id") != expected:
        raise ValueError(f"Dataset ID mismatch: expected {expected}, got {ref.get('dataset_id')}. "
                         "Select the original C++20k study run or explicitly update the config.")
    ids = ref["ids"]
    required = cfg.get("expected_counts", {"train": 20000, "valid": 800, "test": 800})
    for split in SPLITS:
        if len(ids[split]) != int(required[split]):
            raise ValueError(f"{split}: expected {required[split]} IDs, got {len(ids[split])}")
        if len(set(ids[split])) != len(ids[split]):
            raise ValueError(f"Duplicate {split} sample IDs")
    if any(set(ids[a]).intersection(ids[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]):
        raise ValueError("A submission appears in multiple splits")
    users = {}
    for split in SPLITS:
        for sid in ids[split]:
            fields = sid.split("/")
            if len(fields) != 3 or not all(fields):
                raise ValueError(f"Invalid sample ID {sid!r}")
            prior = users.setdefault(fields[1], split)
            if prior != split:
                raise ValueError(f"User {fields[1]!r} appears in both {prior} and {split}")
    root = code_dir(project, cfg, data_dir)
    records = fetch_records(ref["manifest"], ids, root)
    for split in SPLITS:
        rows = records[split]
        by_id = {r["sample_id"]: r for r in rows}
        if len(by_id) != len(rows) or set(by_id) != set(ids[split]):
            raise ValueError(f"{split}: missing or duplicated selected records")
        records[split] = [by_id[sid] for sid in ids[split]]
        for row in records[split]:
            language = str(row["language"])
            if "c++" not in language.lower():
                raise ValueError(f"Non-C++ submission {row['sample_id']}: {language}")
            rating = float(row["rating"])
            if not np.isfinite(rating) or rating < 0:
                raise ValueError(f"Invalid Rating {row['sample_id']}: {rating}")
            if not Path(row["path"]).is_file():
                raise FileNotFoundError(f"Missing source code: {row['path']}")
    info = {
        "source_run": str(ref["run_dir"]),
        "dataset_id": ref.get("dataset_id"),
        "manifest": str(ref["manifest"]),
        "manifest_sha256": hashlib.sha256(Path(ref["manifest"]).read_bytes()).hexdigest(),
        "selected_ids_sha256": {s: _hash_ids(ids[s]) for s in SPLITS},
        "sample_counts": {s: len(ids[s]) for s in SPLITS},
        "raw_code_root": str(root),
    }
    return records, info


def _labels(records):
    return {s: np.asarray([float(r["rating"]) for r in records[s]], dtype=float)
            for s in SPLITS}


def prepare_features(records, cfg):
    """Fit TF-IDF, SVD and scaling on Train *only*, transform held-out samples."""
    params = cfg["features"]
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b", lowercase=False, ngram_range=(1, 2),
        max_features=int(params.get("max_features", 12000)),
        min_df=int(params.get("min_df", 2)),
        sublinear_tf=True, dtype=np.float32)
    doc = {}
    for split in SPLITS:
        print(f"  Reading {len(records[split])} {split} raw C++ source files...", flush=True)
        doc[split] = [Path(r["path"]).read_text(encoding="utf-8", errors="replace")
                      for r in records[split]]
    train_sparse = vectorizer.fit_transform(doc["train"])
    num_features = train_sparse.shape[1]
    requested = int(params.get("svd_components", 128))
    if requested < 1:
        raise ValueError("svd_components must be positive")
    components = min(requested, train_sparse.shape[0] - 1, num_features - 1)
    if components < 1:
        raise ValueError(f"Insufficient TF-IDF features ({num_features}) for TruncatedSVD")
    if components < requested:
        print(f"  NOTE: reducing SVD dimensionality from {requested} to {components} ",
              f"for {num_features} observed features", flush=True)
    svd = TruncatedSVD(n_components=components, n_iter=7,
                       random_state=int(cfg.get("seed", 42)))
    scaler = StandardScaler()
    x_train = scaler.fit_transform(svd.fit_transform(train_sparse)).astype(np.float32)
    features = {"train": x_train}
    del train_sparse
    for split in ("valid", "test"):
        features[split] = scaler.transform(svd.transform(vectorizer.transform(doc[split]))).astype(np.float32)
    encoder = {"tfidf": vectorizer, "svd": svd, "scaler": scaler,
               "svd_components_actual": components}
    return features, encoder


def _new_model(method, cfg):
    seed = int(cfg.get("seed", 42))
    if method == "ridge":
        return Ridge(alpha=float(cfg["ridge"].get("alpha", 10.0)), solver="auto")
    if method == "random_forest":
        opts = cfg["random_forest"]
        return RandomForestRegressor(n_estimators=int(opts.get("trees", 160)),
                                     min_samples_leaf=int(opts.get("min_samples_leaf", 2)),
                                     max_features=float(opts.get("max_features", 1.0)),
                                     random_state=seed, n_jobs=int(opts.get("n_jobs", -1)))
    if method == "mlp":
        opts = cfg["mlp"]
        return MLPRegressor(hidden_layer_sizes=tuple(int(v) for v in opts.get("hidden_layers", [128, 64])),
                            activation="relu", solver="adam",
                            alpha=float(opts.get("alpha", 0.0001)),
                            batch_size=int(opts.get("batch_size", 128)),
                            learning_rate_init=float(opts.get("learning_rate", 0.001)),
                            random_state=seed, early_stopping=False,
                            max_iter=1, tol=0.0)
    raise ValueError(f"Unknown regression method {method!r}")


def _predict_rating(model, xs, ymean, ystd):
    return np.asarray(model.predict(xs), dtype=float) * ystd + ymean


def fit_one(method, xs, ys, cfg, destination):
    """Fit and tune using Train/Validation only; NEVER peek at Test while fitting."""
    started = time.monotonic()
    target_mean = float(ys["train"].mean())
    target_std = float(ys["train"].std())
    target_median = float(np.median(ys["train"]))
    if target_std <= 0:
        raise ValueError("Train Rating standard deviation must be positive")
    target_normalized = ((ys["train"] - target_mean) / target_std).astype(np.float32)
    model = _new_model(method, cfg)
    history = []
    best_epoch = None
    if method == "mlp":
        epochs = int(cfg["mlp"].get("epochs", 25))
        if epochs < 1:
            raise ValueError("mlp.epochs must be positive")
        best_mae = float("inf")
        for epoch in range(1, epochs + 1):
            model.partial_fit(xs["train"], target_normalized)
            valid_pred = _predict_rating(model, xs["valid"], target_mean, target_std)
            score = metrics(ys["valid"], valid_pred, target_median)
            row = {"epoch": epoch, "train_loss": float(model.loss_),
                   "valid_mae": score["mae"], "valid_rmse": score["rmse"],
                   "valid_spearman": score["spearman"]}
            history.append(row)
            if score["mae"] < best_mae:
                best_mae = score["mae"]
                best_epoch = epoch
                joblib.dump(model, destination / "best_model.joblib")
            pd.DataFrame(history).to_csv(destination / "history.csv", index=False,
                                         encoding="utf-8-sig")
            print(f"  MLP epoch {epoch}/{epochs}: validation MAE={score['mae']:.2f} "
                  f"(best={best_epoch}, MAE={best_mae:.2f})", flush=True)
        model = joblib.load(destination / "best_model.joblib")
        draw_mlp_curves(pd.DataFrame(history), destination / "learning_curves.png")
    else:
        model.fit(xs["train"], target_normalized)
        joblib.dump(model, destination / "best_model.joblib")
    # Test labels used for final reporting only.
    valid_pred = _predict_rating(model, xs["valid"], target_mean, target_std)
    test_pred = _predict_rating(model, xs["test"], target_mean, target_std)
    valid = metrics(ys["valid"], valid_pred, target_median)
    test = metrics(ys["test"], test_pred, target_median)
    info = {"model": method,
            "dataset_id": cfg.get("_dataset_id"),
            "train_size": int(len(ys["train"])),
            "valid_size": int(len(ys["valid"])), "test_size": int(len(ys["test"])),
            "valid_mae": valid["mae"], "test_mae": test["mae"],
            "valid_rmse": valid["rmse"], "test_rmse": test["rmse"],
            "valid_spearman": valid["spearman"], "test_spearman": test["spearman"],
            "valid_rmae": valid["rmae"], "test_rmae": test["rmae"],
            "best_epoch": best_epoch,
            "fitted_epochs": int(cfg["mlp"].get("epochs", 25)) if method == "mlp" else None,
            "target_mean_train": target_mean, "target_std_train": target_std,
            "target_median_train": target_median,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "metrics": {"validation": valid, "test": test}}
    return model, test_pred, info


def draw_mlp_curves(history, target):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    axs[0].plot(history.epoch, history.train_loss, label="Train normalized-target loss")
    axs[0].set(xlabel="Epoch", ylabel="MLP training loss", title="Train loss")
    axs[1].plot(history.epoch, history.valid_mae, label="Validation MAE")
    axs[1].set(xlabel="Epoch", ylabel="Rating points", title="Validation MAE")
    for ax in axs:
        ax.grid(alpha=.3)
        ax.legend()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_scatter(y, pred, target, title):
    fig, ax = plt.subplots(figsize=(6.6, 5.5), layout="constrained")
    ax.scatter(y, pred, alpha=.4, s=11)
    lo = min(0., float(min(np.min(y), np.min(pred))))
    hi = max(100., float(max(np.max(y), np.max(pred))))
    ax.plot([lo, hi], [lo, hi], "--", color="gray")
    ax.set(xlabel="Actual Rating", ylabel="Predicted Rating", title=title)
    ax.grid(alpha=.2)
    fig.savefig(target, dpi=160)
    plt.close(fig)


def _write_prediction_files(dest, rows, y, pred, metrics_dict):
    output = pd.DataFrame({
        "sample_id": [r["sample_id"] for r in rows],
        "user_id": [r["user_id"] for r in rows],
        "problem_id": [r["problem_id"] for r in rows],
        "actual_rating": y, "predicted_rating": pred,
        "absolute_error": np.abs(y - pred)})
    output.to_csv(dest / "predictions.csv", index=False, encoding="utf-8-sig")
    (dest / "metrics.json").write_text(json.dumps(metrics_dict, indent=2, ensure_ascii=False,
                                                    allow_nan=False), encoding="utf-8")
    draw_scatter(y, pred, dest / "rating_scatter.png", f"C++20k raw TF-IDF+SVD — {metrics_dict['model']}")


def draw_comparison(scores, path):
    frame = pd.DataFrame(scores)
    if frame.empty:
        return
    frame = frame.sort_values("test_mae")
    fig, ax = plt.subplots(figsize=(9, 5.1), layout="constrained")
    bars = ax.bar(frame.model, frame.test_mae)
    for bar, mae in zip(bars, frame.test_mae):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+3,
                f"{mae:.1f}", ha="center", fontsize=10)
    ax.set(ylabel="Test MAE (Rating points)", xlabel="Model",
           title="C++20k: Raw C++ code — regression MAE")
    ax.set_ylim(0, max(frame.test_mae) * 1.16)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(path / "comparison_mae.png", dpi=160)
    plt.close(fig)


def run(config="configs/raw_cpp20000_regression.yaml", *, methods=METHODS, run_dir=None,
        data_dir=None, output_dir=None, check_only=False):
    config_file = Path(config).expanduser().resolve()
    project = config_file.parent.parent
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8-sig")) or {}
    requested = METHODS if "all" in methods else tuple(dict.fromkeys(methods))
    if any(m not in METHODS for m in requested) or not requested:
        raise ValueError(f"Specify models from {METHODS}")
    records, info = load_cpp20k(cfg, project, run_dir, data_dir)
    labels = _labels(records)
    median = float(np.median(labels["train"]))
    mean = float(np.mean(labels["train"]))
    train_std = float(np.std(labels["train"]))
    if train_std <= 0:
        raise ValueError("Train Rating is constant; cannot fit regressor")
    print("EXPERIMENT: C++20k raw code, TF-IDF+TruncatedSVD, Ridge/MLP/RandomForest", flush=True)
    print(f"  source_run: {info['source_run']}", flush=True)
    print(f"  dataset_id: {info['dataset_id']}", flush=True)
    print(f"  samples: {info['sample_counts']}", flush=True)
    print(f"  train Rating mean={mean:.2f}, median={median:.2f}, std={train_std:.2f}", flush=True)
    for s in ("valid", "test"):
        base = metrics(labels[s], np.full(len(labels[s]), mean), median)
        print(f"  {s} mean-baseline MAE={base['mae']:.2f}", flush=True)
    if check_only:
        print("CHECK ONLY: no model training or result writing", flush=True)
        return None
    out = study_dir(project, "raw_cpp20000_regression", output_dir)
    metadata = {"experiment": "raw C++20k, TF-IDF+SVD, Rating regression",
                "reference": info, "config": cfg,
                "models_supported": list(METHODS)}
    prev = out / "run_info.json"
    if output_dir and out.exists() and any(out.iterdir()):
        if not prev.is_file() or json.loads(prev.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Existing output data/config differ; specify new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    prev.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = out / "comparison.csv"
    current = pd.read_csv(summary).to_dict("records") if summary.is_file() else []
    # Mean and median baselines are evaluated with no feature fitting.
    for name, value in (("mean_baseline", mean), ("median_baseline", median)):
        base = metrics(labels["test"], np.full(len(labels["test"]), value), median)
        base_valid = metrics(labels["valid"], np.full(len(labels["valid"]), value), median)
        result = {"model": name, "dataset_id": info["dataset_id"], "train_size": len(labels["train"]),
                  "test_mae": base["mae"], "test_rmse": base["rmse"],
                  "test_spearman": base["spearman"], "test_rmae": base["rmae"],
                  "valid_mae": base_valid["mae"], "valid_rmse": base_valid["rmse"],
                  "valid_spearman": base_valid["spearman"], "valid_rmae": base_valid["rmae"],
                  "best_epoch": None, "elapsed_seconds": 0.0}
        current = [r for r in current if r.get("model") != name] + [result]
    pd.DataFrame(current).to_csv(summary, index=False, encoding="utf-8-sig")
    # Save/reuse precomputed features only inside an identical run_info folder.
    feats_folder = out / "_features"
    cache = {s: feats_folder / f"{s}.npy" for s in SPLITS}
    pipeline_file = feats_folder / "feature_pipeline.joblib"
    if all(p.is_file() for p in cache.values()) and pipeline_file.is_file():
        print("REUSE train-fitted TF-IDF+SVD features", flush=True)
        xs = {s: np.load(cache[s], allow_pickle=False) for s in SPLITS}
    else:
        if feats_folder.exists() and any(feats_folder.iterdir()):
            raise FileExistsError("Incomplete feature cache; inspect or use a fresh --output-dir")
        feats_folder.mkdir(parents=True, exist_ok=True)
        print("FIT train-only raw-code TF-IDF+SVD", flush=True)
        xs, feature_pipeline = prepare_features(records, cfg)
        for s in SPLITS:
            np.save(cache[s], xs[s], allow_pickle=False)
        joblib.dump(feature_pipeline, pipeline_file)
    cfg["_dataset_id"] = info["dataset_id"]
    for method in requested:
        dest = study_path(out, method)
        if (dest / "metrics.json").is_file() and (dest / "predictions.csv").is_file():
            row = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
            print(f"REUSE {method}: Test MAE={row['test_mae']:.2f}", flush=True)
        else:
            if dest.exists():
                raise FileExistsError(f"Partial previous model output: {dest}; inspect it or use a new run folder")
            print(f"FIT {method} (train={len(labels['train'])})", flush=True)
            with study_run(out, method, groups=records, dataset_id=info["dataset_id"],
                           label=f"study_cpp_n{len(labels['train'])}", task="regression",
                           representation="tfidf_svd", model=method, seed=cfg.get("seed", 42),
                           cfg=cfg.get(method, {}), extra={"features": cfg.get("features", {})}) as dest:
                model, test_preds, row = fit_one(method, xs, labels, cfg, dest)
                _write_prediction_files(dest, records["test"], labels["test"], test_preds, row)
            print(f"DONE {method}: Test MAE={row['test_mae']:.2f}, "
                  f"RMSE={row['test_rmse']:.2f}", flush=True)
        current = [r for r in current if r.get("model") != method] + [
            {key: value for key, value in row.items() if key != "metrics"}]
        pd.DataFrame(current).sort_values("model").to_csv(summary, index=False, encoding="utf-8-sig")
        draw_comparison(current, out)
    print(f"RESULTS: {out}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="C++ 20k raw code regression (Ridge / MLP / RF)")
    ap.add_argument("--config", default="configs/raw_cpp20000_regression.yaml")
    ap.add_argument("--methods", nargs="+", default=["all"], choices=[*METHODS, "all"])
    ap.add_argument("--run-dir", help="C++20k CodeBERT run directory containing run_info.json")
    ap.add_argument("--data-dir", help="Original AtCoder scraping/data directory")
    ap.add_argument("--output-dir", help="Stable output folder; allows resuming completed models")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)
    if "all" in args.methods and len(args.methods) > 1:
        ap.error("Choose --methods all or a subset")
    run(config=args.config, methods=args.methods, run_dir=args.run_dir,
        data_dir=args.data_dir, output_dir=args.output_dir, check_only=args.check_only)


if __name__ == "__main__":
    main()
