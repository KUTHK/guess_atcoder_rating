"""Cluster fixed AtCoder submissions without fitting on Rating labels.

Run from skill_pipeline root::

    python -m src.cluster --config configs/clustering.yaml --models tfidf ast
    python -m src.cluster --config configs/clustering.yaml --models all

A prior src.halfday run provides an immutable sample-ID selection for all models.
Cluster centroids and text transforms are fitted on train only. Ratings are used
only for diagnostics, and (optionally) post-hoc cluster-to-Rating calibration.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
from src.common.studies import selection_id, study_dir, study_run

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             silhouette_score)
from sklearn.preprocessing import Normalizer, StandardScaler

MODELS = ("tfidf", "ast", "bert", "codebert")
SPLITS = ("train", "valid", "test")
PRETRAINED = {"bert": "google-bert/bert-base-uncased",
              "codebert": "microsoft/codebert-base"}


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def best_run(project_root, experiment):
    from src.experiment_index import regression_runs

    for run, info in regression_runs(project_root / "outputs", experiment):
        if info.get("status") == "completed" and info.get("sample_ids_file"):
            return run
    raise FileNotFoundError(f"No completed run with sample_ids_file for {experiment}; "
                            "specify --run-dir pointing to a src.halfday run")


def path_from_info(raw, override, description):
    result = Path(override or raw or "")
    if not result.is_file():
        raise FileNotFoundError(f"{description} not found: {result}. "
                                f"Provide --{description.replace('_', '-')} explicitly.")
    return result.resolve()


def code_dir(project_root, cfg, override):
    raw = override if override is not None else cfg.get("data_dir", "data")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {path}; "
                                "set --data-dir ../scraping/AtCoderScraping/data")
    return path


def rating_color(rating):
    return min(max(int(rating // 400), 0), 7)


def fetch_records(manifest_path, sample_ids, data_root):
    """Scan a compact manifest once, keeping only IDs in saved selection."""
    sought = {sid for group in sample_ids.values() for sid in group}
    located = {}
    with manifest_path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "c" not in obj:
                continue  # compact header
            contest = obj["c"]
            problems, languages = obj.get("p", []), obj.get("l", [])
            for user, details in obj["u"].items():
                rating, submissions = details
                for entry in submissions:
                    if isinstance(entry, (list, tuple)):
                        submission = str(entry[0])
                        problem = (problems[entry[1]] if len(entry) > 1 and
                                   0 <= entry[1] < len(problems) else "")
                        language = (languages[entry[2]] if len(entry) > 2 and
                                    0 <= entry[2] < len(languages) else "")
                    else:
                        submission, problem, language = str(entry), "", ""
                    sample_id = f"{contest}/{user}/{submission}"
                    if sample_id not in sought:
                        continue
                    txt = data_root / contest / user / f"{submission}.txt"
                    if not txt.is_file():
                        raise FileNotFoundError(f"Source code missing: {txt}")
                    if not language:
                        meta = txt.with_suffix(".json")
                        if meta.is_file():
                            content = json.loads(meta.read_text(encoding="utf-8-sig"))
                            language = (content.get("language") or content.get("Language")
                                        or content.get("LanguageName") or "")
                    located[sample_id] = {"sample_id": sample_id, "contest_id": contest,
                                          "user_id": user, "problem_id": problem,
                                          "language": str(language), "rating": float(rating),
                                          "path": txt}
    absent = sought - located.keys()
    if absent:
        raise ValueError(f"{len(absent)} samples from saved selection are absent in manifest. "
                         f"Examples: {sorted(absent)[:4]}")
    return {split: [located[sid] for sid in sample_ids[split]] for split in SPLITS}


def tfidf_embeddings(groups, cfg, seed):
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True,
                          max_features=int(cfg.get("max_features", 10000)),
                          min_df=2, dtype=np.float32)
    texts = {s: [r["path"].read_text(encoding="utf-8", errors="replace")
                 for r in groups[s]] for s in SPLITS}
    train = vec.fit_transform(texts["train"])
    if train.shape[1] < 2:
        raise ValueError("TF-IDF vocabulary is too small")
    n = min(int(cfg.get("svd_components", 64)), min(train.shape) - 1)
    if n < 1:
        raise ValueError("Not enough training samples to reduce TF-IDF features")
    reducer = TruncatedSVD(n_components=n, random_state=seed)
    norm = Normalizer()
    xs = {"train": norm.fit_transform(reducer.fit_transform(train))}
    for split in ("valid", "test"):
        xs[split] = norm.transform(reducer.transform(vec.transform(texts[split])))
    return xs, {"vectorizer": vec, "reducer": reducer, "normalizer": norm}


def ast_embeddings(groups, cfg, seed):
    from src.common.ast import statistics  # reuse project's Tree-sitter implementation

    records = {}
    for split in SPLITS:
        records[split] = [statistics(r["path"].read_text(encoding="utf-8", errors="replace"),
                                    r["language"]) for r in groups[split]]
    if not all(isinstance(item, dict) for item in records["train"]):
        raise TypeError("src.common.ast.statistics must return dict[str, number]")
    dv = DictVectorizer(sparse=False)
    train = dv.fit_transform(records["train"])
    train = np.sign(train) * np.log1p(np.abs(train))
    scaler = StandardScaler()
    xs = {"train": scaler.fit_transform(train).astype(np.float32)}
    for split in ("valid", "test"):
        mat = dv.transform(records[split])
        xs[split] = scaler.transform(np.sign(mat) * np.log1p(np.abs(mat))).astype(np.float32)
    return xs, {"vectorizer": dv, "scaler": scaler}


def transformer_embeddings(groups, model_name, cfg, seed, output):
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install torch and transformers for BERT/CodeBERT embeddings") from exc
    pretrained = cfg.get("models", {}).get(model_name, PRETRAINED[model_name])
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    model = AutoModel.from_pretrained(pretrained)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    bs = int(cfg.get("batch_size", 8))
    length = int(cfg.get("max_length", 256))
    xs = {}
    with torch.inference_mode():
        for split in SPLITS:
            cache = output / f"{model_name}_{split}_embedding.npy"
            if cache.exists():
                mat = np.load(cache)
                if len(mat) != len(groups[split]):
                    raise ValueError(f"Stale embedding cache: {cache}")
                xs[split] = mat
                continue
            pieces = []
            for start in range(0, len(groups[split]), bs):
                rows = groups[split][start:start + bs]
                texts = [r["path"].read_text(encoding="utf-8", errors="replace") for r in rows]
                batch = tokenizer(texts, padding=True, truncation=True,
                                  max_length=length, return_tensors="pt")
                batch = {key: value.to(device) for key, value in batch.items()}
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pieces.append(pooled.float().cpu().numpy())
            mat = np.concatenate(pieces).astype(np.float32)
            np.save(cache, mat)
            xs[split] = mat
            print(f"  {model_name} {split}: {len(mat)} embeddings", flush=True)
    norm = Normalizer()
    return {split: norm.transform(xs[split]) for split in SPLITS}, {"pretrained": pretrained,
                                                                    "pooling": "masked_mean"}




def aggregate_by_user(groups, features):
    """Mean of code embeddings per user; user rating is median across submissions.

    Does not use Rating when forming vectors or clusters. The existing user-wise
    train/valid/test partitions are preserved.
    """
    combined_rows, combined_x = {}, {}
    for split in SPLITS:
        rows = groups[split]
        by_user = {}
        for idx, row in enumerate(rows):
            by_user.setdefault(row["user_id"], []).append(idx)
        out_rows, out_vectors = [], []
        for user, indices in by_user.items():
            chosen = [rows[i] for i in indices]
            out_rows.append({**chosen[0],
                             "sample_id": f"user:{user}",
                             "rating": float(np.median([r["rating"] for r in chosen])),
                             "language": Counter(r["language"] for r in chosen).most_common(1)[0][0],
                             "submission_count": len(chosen)})
            out_vectors.append(np.mean(features[split][indices], axis=0))
        if not out_vectors:
            raise ValueError(f"No users remain in {split}")
        combined_rows[split] = out_rows
        combined_x[split] = np.asarray(out_vectors, dtype=np.float32)
    return combined_rows, combined_x


def fit_clusters(xs, groups, k, seed):
    """Fit only on X_train, then evaluate assignments on held-out splits."""
    if k < 2 or k >= len(groups["train"]):
        raise ValueError(f"Invalid clusters={k}; train count={len(groups['train'])}")
    km = MiniBatchKMeans(n_clusters=k, n_init=5, batch_size=512,
                         random_state=seed)
    km.fit(xs["train"])
    assignment = {split: km.predict(xs[split]) for split in SPLITS}
    # No Rating in clustering. Cluster-to-median calibration IS supervised;
    # report it separately from unsupervised ARI/AMI/silhouette results.
    labels_train = np.array([r["rating"] for r in groups["train"]])
    centers = {idx: float(np.median(labels_train[assignment["train"] == idx]))
               for idx in np.unique(assignment["train"])}
    fallback = float(np.median(labels_train))
    silhouette = float("nan")
    present = np.unique(assignment["train"])
    if len(present) > 1 and len(present) < len(xs["train"]):
        silhouette = float(silhouette_score(xs["train"], assignment["train"],
                                            sample_size=min(800, len(xs["train"])),
                                            random_state=seed))
    result = {}
    for split in ("valid", "test"):
        rows = groups[split]
        actual_colors = np.array([rating_color(r["rating"]) for r in rows])
        labels = assignment[split]
        calibrated = np.array([centers.get(c, fallback) for c in labels])
        actual = np.array([r["rating"] for r in rows])
        result[split] = {
            "ari_rating_color": float(adjusted_rand_score(actual_colors, labels)),
            "ami_rating_color": float(adjusted_mutual_info_score(actual_colors, labels)),
            "cluster_median_mae": float(np.mean(np.abs(actual - calibrated))),
            "train_median_baseline_mae": float(np.mean(np.abs(actual - fallback))),
        }
    return km, assignment, centers, silhouette, result


def plot_scatter(out, embeddings, rows, clusters, seed):
    matrix = np.asarray(embeddings, dtype=np.float32)
    if len(matrix) < 3:
        return
    if matrix.shape[1] == 1:
        xy = np.column_stack([matrix[:, 0], np.zeros(len(matrix))])
    else:
        xy = PCA(n_components=2, random_state=seed).fit_transform(matrix)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, values, cmap, title in (
        (axes[0], clusters, "tab20", "Cluster assignments (test)"),
        (axes[1], np.array([r["rating"] for r in rows]), "viridis", "Actual Rating (test)"),
    ):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap=cmap,
                            s=10, alpha=0.65)
        fig.colorbar(points, ax=ax)
        ax.set(title=title, xlabel="PCA 1", ylabel="PCA 2")
    fig.savefig(out, dpi=160)
    plt.close(fig)


def analyze_model(model_name, groups, out, dataset_id, cfg, seed, unit="submission"):
    if model_name == "tfidf":
        xs, preprocess = tfidf_embeddings(groups, cfg, seed)
    elif model_name == "ast":
        xs, preprocess = ast_embeddings(groups, cfg, seed)
    else:
        xs, preprocess = transformer_embeddings(groups, model_name, cfg, seed, out)
    if model_name in ("tfidf", "ast"):
        joblib.dump(preprocess, out / "feature_pipeline.joblib")
    if unit == "user":
        groups, xs = aggregate_by_user(groups, xs)
    summary = []
    all_assignments = []
    for k in cfg.get("clusters", [4, 8, 12]):
        k = int(k)
        km, ass, medians, sil, results = fit_clusters(xs, groups, k, seed)
        joblib.dump({"model": km, "train_cluster_medians": medians},
                    out / f"kmeans_k{k}.joblib")
        for split in SPLITS:
            for record, label in zip(groups[split], ass[split]):
                all_assignments.append({"sample_id": record["sample_id"],
                                        "user_id": record["user_id"],
                                        "split": split, "model": model_name,
                                        "k": k, "cluster": int(label),
                                        "language": record["language"],
                                        "problem_id": record["problem_id"],
                                        "rating": record["rating"]})
        result = {"model": model_name, "k": k, "dataset_id": dataset_id,
                  "unit": unit, "train_silhouette": sil,
                  **{f"{sp}_{key}": value for sp in ("valid", "test")
                     for key, value in results[sp].items()}}
        summary.append(result)
        test = pd.DataFrame([r for r in all_assignments if r["k"] == k and r["split"] == "test"])
        cluster_summary = test.groupby("cluster").agg(
            samples=("rating", "size"),
            rating_mean=("rating", "mean"),
            rating_median=("rating", "median"),
            rating_std=("rating", "std"),
            rating_min=("rating", "min"), rating_max=("rating", "max"),
        ).reset_index()
        cluster_summary["dominant_language"] = cluster_summary["cluster"].map(
            test.groupby("cluster")["language"].agg(lambda s: s.value_counts().index[0]))
        cluster_summary["dominant_problem"] = cluster_summary["cluster"].map(
            test.groupby("cluster")["problem_id"].agg(lambda s: s.value_counts().index[0]))
        cluster_summary.to_csv(out / f"cluster_rating_k{k}.csv", index=False, encoding="utf-8-sig")
        plot_scatter(out / f"clusters_k{k}.png", xs["test"], groups["test"], ass["test"], seed)
        fig, ax = plt.subplots(figsize=(max(7, k * 0.55), 5), constrained_layout=True)
        grouped_ratings = [test.loc[test["cluster"] == i, "rating"].to_numpy()
                           for i in sorted(test["cluster"].unique())]
        ax.boxplot(grouped_ratings, showfliers=False)
        ax.set_xticks(range(1, len(grouped_ratings) + 1))
        ax.set_xticklabels([str(i) for i in sorted(test["cluster"].unique())])
        ax.set(xlabel="Cluster ID", ylabel="Actual AtCoder Rating",
               title=f"Rating distribution per cluster (k={k}, test)")
        fig.savefig(out / f"rating_by_cluster_k{k}.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(all_assignments).to_csv(out / "assignments.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    # Make the color×cluster heatmaps as part of new clustering runs.
    # Old runs can produce identical heatmaps via `python -m src.cluster_matrix`.
    from src.cluster_matrix import save_from_assignments
    save_from_assignments(out / "assignments.csv")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unsupervised clustering on fixed AtCoder samples")
    parser.add_argument("--config", default="configs/clustering.yaml")
    parser.add_argument("--run-dir", help="Completed src.halfday experiment dir")
    parser.add_argument("--manifest", help="Override recorded manifest")
    parser.add_argument("--selection", help="Override recorded sample_ids_file")
    parser.add_argument("--data-dir", help="Original submission code data directory")
    parser.add_argument("--models", nargs="+", default=["tfidf", "ast"],
                        choices=(*MODELS, "all"))
    parser.add_argument("--unit", choices=("submission", "user"), default="submission",
                        help="Cluster individual codes or per-user mean code embeddings")
    parser.add_argument("--max-train", type=int, default=None,
                        help="Optional quick smoke test; applies to every representation")
    args = parser.parse_args(argv)
    conf = Path(args.config).resolve()
    project = conf.parent.parent
    cfg = load_yaml(conf)
    data_root = code_dir(project, cfg, args.data_dir)
    run_dir = Path(args.run_dir).resolve() if args.run_dir else best_run(
        project, cfg.get("reference_experiment", "mixed_ast__codebert_raw"))
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    manifest = path_from_info(info.get("manifest"), args.manifest, "manifest")
    selection = path_from_info(info.get("sample_ids_file"), args.selection, "selection")
    ids = json.loads(selection.read_text(encoding="utf-8"))
    if not all(k in ids and ids[k] for k in SPLITS):
        raise ValueError("Selection must include nonempty train / valid / test ID lists")
    if args.max_train is not None:
        if args.max_train < 10:
            raise ValueError("--max-train must be >=10")
        ids["train"] = ids["train"][:args.max_train]
    print(f"Selection: {[len(ids[s]) for s in SPLITS]} | reference={run_dir}", flush=True)
    groups = fetch_records(manifest, ids, data_root)
    seed = int(cfg.get("seed", 42))
    all_models = MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))
    output = study_dir(project, "clustering")
    changed = args.manifest or args.selection or args.max_train
    dataset_id = selection_id(groups, None if changed else info.get("dataset_id"))
    result = {"run_dir": str(run_dir), "dataset_id": dataset_id,
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "selection": str(selection), "models": list(all_models), "unit": args.unit,
              "counts": {s: len(groups[s]) for s in SPLITS}, "config": cfg,
              "note": "KMeans fit on training features, not Rating labels"}
    (output / "run_info.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    all_scores = []
    for model_name in all_models:
        print(f"Clustering features: {model_name}", flush=True)
        start = time.monotonic()
        try:
            with study_run(output, model_name, groups=groups, dataset_id=dataset_id,
                           label=info.get("dataset_name") if not changed else None,
                           task="clustering", representation="ast_statistics" if model_name == "ast" else model_name,
                           model="kmeans", cfg=cfg, seed=seed, extra={"unit": args.unit}) as dest:
                scores = analyze_model(model_name, groups, dest, dataset_id, cfg, seed, args.unit)
            all_scores.extend(scores)
            pd.DataFrame(all_scores).to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig")
            print(f"  completed in {time.monotonic()-start:.0f}s", flush=True)
        except Exception:
            print(f"  failed in {model_name}; other completed outputs retained in {output}")
            raise
    print(f"Results: {output}")
    return output


if __name__ == "__main__":
    main()
