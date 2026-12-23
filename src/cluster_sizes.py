"""Compare unsupervised code clustering across 6000/12000/20000 TRAIN samples.

Reuse the immutable selections of the C++ L256 study runs. Validation and Test
must contain identical sample IDs across all sizes. Only TRAIN features fit the
TF-IDF/AST transformations and K-means; ratings are diagnostic labels only.

Run from project root::
    python -m src.cluster_sizes --models tfidf ast
    python -m src.cluster_sizes --models all

"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
from src.common.studies import study_dir, study_path, study_run

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import cluster
from src.cluster_matrix import save_from_assignments

SIZES = (6000, 12000, 20000)
SPLITS = ("train", "valid", "test")
TRANSFORMERS = ("bert", "codebert")


def ids_fingerprint(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _path_in_run(raw: str, ref_file: Path, project: Path) -> Path:
    """Existing runs normally store absolute paths; resolve relative paths safely."""
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    for base in (project, ref_file.parent):
        candidate = (base / p).resolve()
        if candidate.is_file():
            return candidate
    return (project / p).resolve()


def load_reference(project: Path, n: int, max_length: int, specified: str | None = None):
    """Resolve an exact study selection, with verified prepared IDs as fallback."""
    if specified:
        p = Path(specified).expanduser().resolve()
        files = [p / "run_info.json" if p.is_dir() else p]
    else:
        from src.experiment_index import regression_runs

        prefix = f"study_cpp_n{n}_L{max_length}__"
        preferred, others = [], []
        for path, info in regression_runs(project / "outputs"):
            name = info.get("experiment") or path.parent.name
            if path.name.startswith(prefix):  # historical flat study folder
                name = path.name
            if not isinstance(name, str) or not name.startswith(prefix):
                continue
            target = preferred if name == prefix + "codebert_raw" else others
            target.append(path / ("metadata.json" if (path / "metadata.json").is_file() else "run_info.json"))
        files = preferred + others
    rejected = []
    for file in files:
        if not file.is_file():
            rejected.append(str(file))
            continue
        try:
            info = json.loads(file.read_text(encoding="utf-8-sig"))
            if (info.get("schema_version") == 1
                    and int(info.get("training_config", {}).get("max_length", -1)) != max_length):
                continue
            if info.get("status") not in (None, "completed"):
                rejected.append(f"{file}: status={info['status']}")
                continue
            if not info.get("sample_ids_file") or not info.get("manifest"):
                rejected.append(f"{file}: missing sample_ids_file / manifest")
                continue
            selection = _path_in_run(info["sample_ids_file"], file, project)
            manifest = _path_in_run(info["manifest"], file, project)
            if not selection.is_file() or not manifest.is_file():
                rejected.append(f"{file}: missing selection/manifest")
                continue
            ids = json.loads(selection.read_text(encoding="utf-8-sig"))
            if not all(isinstance(ids.get(s), list) and ids[s] for s in SPLITS):
                rejected.append(f"{file}: selection lacks nonempty train/valid/test lists")
                continue
            if len(ids["train"]) != n:
                rejected.append(f"{file}: train={len(ids['train'])} (expected {n})")
                continue
            _validate_selection(ids, n)
            return {
                "size": n, "run_dir": str(file.parent), "run_info": info,
                "manifest": manifest, "selection": selection, "ids": ids,
                "dataset_id": info.get("dataset_id"),
            }
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rejected.append(f"{file}: {exc}")
            if specified:
                raise ValueError(f"Cannot use explicit study run for train={n}: {exc}") from exc
    # A checkout may have verified selections but no local training outputs.
    # Only the standard study is eligible. short512 is a different population.
    pattern = f"language_size_study/selection_cpp_{n}_*.json"
    if not specified and not files and any((project / "artifacts").glob(pattern)):
        from src.prepared import selections

        matches = list(selections(project / "artifacts", (pattern,)))
        if len(matches) == 1:
            _validate_selection(matches[0]["ids"], n)
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Multiple saved selections for n={n}. Specify --run-dir-{n}")
    explanation = "; ".join(rejected[:3]) if rejected else "no matching study run_info.json"
    raise FileNotFoundError(
        f"Could not locate a completed C++ study run for train={n}, L={max_length}: {explanation}. "
        f"Provide --run-dir-{n} <outputs/study_cpp_n{n}_L{max_length}__.../TIMESTAMP>. "
        "This tool does not create or reselect datasets."
    )


def _validate_selection(ids, n):
    if len(ids["train"]) != n:
        raise ValueError(f"Expected {n} train IDs, got {len(ids['train'])}")
    for split in SPLITS:
        if len(ids[split]) != len(set(ids[split])):
            raise ValueError(f"Duplicate sample IDs in {split} of n={n}")
    for i, split in enumerate(SPLITS):
        for other in SPLITS[i + 1:]:
            if set(ids[split]) & set(ids[other]):
                raise ValueError(f"Sample ID leakage between {split}/{other} for n={n}")
    users = {}
    for split in SPLITS:
        for sid in ids[split]:
            parts = sid.split("/", 2)
            if len(parts) != 3:
                raise ValueError(f"Invalid sample_id format: {sid!r}")
            previous = users.setdefault(parts[1], split)
            if previous != split:
                raise ValueError(f"User {parts[1]!r} crosses {previous}/{split} for n={n}")


def check_paired(references, require_val_test=800):
    """Prevent invalid sample-size comparison before expensive code embedding."""
    anchor = references[SIZES[0]]["ids"]
    baseline = {s: set(anchor[s]) for s in ("valid", "test")}
    for n in SIZES:
        ids = references[n]["ids"]
        for s in ("valid", "test"):
            if len(ids[s]) != require_val_test:
                raise ValueError(f"n={n}: {s} has {len(ids[s])} samples, expected {require_val_test}")
            if set(ids[s]) != baseline[s]:
                missing = list(baseline[s] - set(ids[s]))[:3]
                extra = list(set(ids[s]) - baseline[s])[:3]
                raise ValueError(
                    f"n={n}: {s} sample IDs differ from n={SIZES[0]}; "
                    f"missing={missing}, extra={extra}. Exact held-out sets are required."
                )
    nested = all(set(references[a]["ids"]["train"]).issubset(
        references[b]["ids"]["train"]) for a, b in zip(SIZES, SIZES[1:]))
    if not nested:
        print("WARNING: train selections are not nested; sample-size effects may include composition changes.",
              flush=True)
    print(f"VERIFIED: fixed Validation/Test ({require_val_test} each), "
          f"user-independent splits, nested_train={nested}", flush=True)
    return nested


def make_union(groups_by_n):
    """Union of sample IDs so each pretrained transformer encodes each code once."""
    union = {s: [] for s in SPLITS}
    seen = {s: set() for s in SPLITS}
    for n in reversed(SIZES):
        for s in SPLITS:
            for row in groups_by_n[n][s]:
                sid = row["sample_id"]
                if sid not in seen[s]:
                    seen[s].add(sid)
                    union[s].append(row)
    return union


def select_embeddings(union_groups, union_x, groups):
    """Select in each immutable selection's own original order."""
    indices = {s: {row["sample_id"]: i for i, row in enumerate(union_groups[s])}
               for s in SPLITS}
    return {s: np.asarray(union_x[s][[indices[s][r["sample_id"]]
                                   for r in groups[s]]], dtype=np.float32)
            for s in SPLITS}


def _features_for(model, groups, cfg, seed, shared_union=None, shared_x=None):
    if model == "tfidf":
        return cluster.tfidf_embeddings(groups, cfg, seed)
    if model == "ast":
        return cluster.ast_embeddings(groups, cfg, seed)
    if model in TRANSFORMERS and shared_union is not None and shared_x is not None:
        return select_embeddings(shared_union, shared_x, groups), {
            "pretrained": cfg.get("models", {}).get(model, cluster.PRETRAINED[model]),
            "pooling": "masked_mean", "shared_cache": True,
        }
    raise ValueError(f"Unsupported features: {model}")


def run_one_model(name, groups, out, n, dataset_id, cfg, seed, unit, shared_union, shared_x):
    """Same K-means/evaluation as src.cluster, with optional shared BERT features."""
    xs, fitted = _features_for(name, groups, cfg, seed, shared_union, shared_x)
    if name in ("tfidf", "ast"):
        joblib.dump(fitted, out / "feature_pipeline.joblib")
    if unit == "user":
        groups, xs = cluster.aggregate_by_user(groups, xs)
    summaries = []
    assignments = []
    for k in cfg.get("clusters", [4, 8, 12]):
        k = int(k)
        km, split_assignment, medians, sil, diagnostics = cluster.fit_clusters(xs, groups, k, seed)
        joblib.dump({"model": km, "train_cluster_medians": medians},
                    out / f"kmeans_k{k}.joblib")
        for split in SPLITS:
            for r, a in zip(groups[split], split_assignment[split]):
                assignments.append({"sample_id": r["sample_id"], "user_id": r["user_id"],
                                    "split": split, "model": name, "k": k, "cluster": int(a),
                                    "language": r["language"], "problem_id": r["problem_id"],
                                    "rating": r["rating"]})
        summaries.append({"train_size": n, "model": name, "k": k,
                          "dataset_id": dataset_id, "unit": unit,
                          "train_silhouette": sil,
                          **{f"{s}_{key}": value for s in ("valid", "test")
                             for key, value in diagnostics[s].items()}})
        test = pd.DataFrame([r for r in assignments if r["split"] == "test" and r["k"] == k])
        stats = test.groupby("cluster").agg(
            samples=("rating", "size"), rating_mean=("rating", "mean"),
            rating_median=("rating", "median"), rating_std=("rating", "std"),
            rating_min=("rating", "min"), rating_max=("rating", "max")
        ).reset_index()
        for col, dest in (("language", "dominant_language"), ("problem_id", "dominant_problem")):
            stats[dest] = stats["cluster"].map(
                test.groupby("cluster")[col].agg(lambda s: s.value_counts().index[0]))
        stats.to_csv(out / f"cluster_rating_k{k}.csv", index=False, encoding="utf-8-sig")
        cluster.plot_scatter(out / f"clusters_k{k}.png", xs["test"], groups["test"],
                             split_assignment["test"], seed)
        fig, ax = plt.subplots(figsize=(max(7, k * 0.55), 5), constrained_layout=True)
        present = sorted(test["cluster"].unique())
        ax.boxplot([test.loc[test["cluster"] == i, "rating"].to_numpy() for i in present],
                   showfliers=False)
        ax.set_xticks(range(1, len(present) + 1), labels=[str(i) for i in present])
        ax.set(xlabel="Cluster ID", ylabel="Actual AtCoder Rating",
               title=f"Rating distribution (train n={n}, k={k}; test)")
        fig.savefig(out / f"rating_by_cluster_k{k}.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(assignments).to_csv(out / "assignments.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    save_from_assignments(out / "assignments.csv")
    return summaries


def plot_comparison(df, output, k=8):
    """One plot per metric, with model lines across training size."""
    chosen = df.loc[df["k"] == k]
    if chosen.empty:
        return []
    metrics = {
        "test_ari_rating_color": "Test ARI (rating colors; higher is better)",
        "test_ami_rating_color": "Test AMI (rating colors; higher is better)",
        "test_cluster_median_mae": "Test MAE (train-cluster median; lower is better)",
        "train_silhouette": "Train silhouette score (higher is better)",
    }
    created = []
    for key, ylabel in metrics.items():
        if key not in chosen.columns:
            continue
        fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
        for model, rows in chosen.groupby("model", sort=True):
            ordered = rows.sort_values("train_size")
            ax.plot(ordered["train_size"], ordered[key], marker="o", label=model)
        ax.set_xticks(SIZES)
        ax.set(xlabel="Number of TRAIN submissions", ylabel=ylabel,
               title=f"Clustering vs TRAIN size (k={k}, Test fixed)")
        ax.grid(alpha=0.25)
        ax.legend()
        name = f"{key}_k{k}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        created.append(name)
    return created


def _cache_signature(union, refs, cfg, model):
    info = {
        "ids": {s: ids_fingerprint([r["sample_id"] for r in union[s]]) for s in SPLITS},
        "manifest_sha256": {str(n): hashlib.sha256(refs[n]["manifest"].read_bytes()).hexdigest()
                            for n in SIZES},
        "max_length": int(cfg.get("max_length", 256)),
        "batch_size": int(cfg.get("batch_size", 8)),
        "pretrained": cfg.get("models", {}).get(model, cluster.PRETRAINED[model]),
        "pooling": "masked_mean", "model": model,
    }
    return info


def run(*, config="configs/clustering.yaml", max_length=256, models=("tfidf", "ast"),
        output_dir=None, run_dirs=None, unit="submission", require_val_test=800,
        dry_run=False, data_dir=None, clusters=None):
    conf = Path(config).resolve()
    project = conf.parent.parent
    cfg = cluster.load_yaml(conf)
    if clusters is not None:
        if len(clusters) != len(set(clusters)) or min(clusters) < 2:
            raise ValueError("--clusters must contain distinct integers >=2")
        cfg["clusters"] = list(clusters)
    cfg["max_length"] = max_length
    requested = cluster.MODELS if "all" in models else tuple(dict.fromkeys(models))
    if not requested or any(m not in cluster.MODELS for m in requested):
        raise ValueError(f"models must be from {cluster.MODELS}")
    refs = {n: load_reference(project, n, max_length, (run_dirs or {}).get(n)) for n in SIZES}
    nested = check_paired(refs, require_val_test)
    if len({str(refs[n]["manifest"]) for n in SIZES}) > 1:
        print("NOTE: distinct manifests; validating true rating values for held-out IDs next.", flush=True)
    print("STUDY REFERENCES:", flush=True)
    for n in SIZES:
        source = refs[n]["run_dir"] or refs[n]["selection"]
        print(f"  n={n}: {source} | dataset_id={refs[n]['dataset_id']}", flush=True)
    if dry_run:
        print("DRY RUN: no raw source files read; no models fitted; no outputs written.")
        return None
    root = cluster.code_dir(project, cfg, data_dir)
    all_groups = {n: cluster.fetch_records(refs[n]["manifest"], refs[n]["ids"], root)
                  for n in SIZES}
    anchor = {s: {r["sample_id"]: r["rating"] for r in all_groups[SIZES[0]][s]}
              for s in ("valid", "test")}
    for n in SIZES[1:]:
        for s in ("valid", "test"):
            for row in all_groups[n][s]:
                if row["rating"] != anchor[s][row["sample_id"]]:
                    raise ValueError(f"n={n}: Rating mismatch for {row['sample_id']} across studies")
    output = study_dir(project, "clustering_sizes", output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "sizes": list(SIZES), "models": list(requested), "unit": unit,
        "max_length": max_length, "nested_train": nested,
        "validation_sha256": ids_fingerprint(refs[SIZES[0]]["ids"]["valid"]),
        "test_sha256": ids_fingerprint(refs[SIZES[0]]["ids"]["test"]),
        "data_dir": str(root), "config": cfg,
        "references": {str(n): {"run_dir": refs[n]["run_dir"],
                                "dataset_id": refs[n]["dataset_id"],
                                "manifest": str(refs[n]["manifest"]),
                                "selection": str(refs[n]["selection"]),
                                "ids_sha256": {s: ids_fingerprint(refs[n]["ids"][s]) for s in SPLITS},
                                "manifest_sha256": hashlib.sha256(refs[n]["manifest"].read_bytes()).hexdigest(),
                                "counts": {s: len(refs[n]["ids"][s]) for s in SPLITS}}
                       for n in SIZES},
        "note": "K-means does not see Rating. Diagnostics and train-only color mapping use labels post-hoc.",
    }
    metadata_path = output / "run_info.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in ("sizes", "unit", "max_length", "validation_sha256", "test_sha256",
                    "config", "data_dir"):
            if previous.get(key) != metadata.get(key):
                raise ValueError(f"Output folder has an incompatible previous run ({key}); "
                                 "use another --output-dir")
        for n in SIZES:
            old = previous.get("references", {}).get(str(n), {})
            now = metadata["references"][str(n)]
            if (old.get("dataset_id") != now.get("dataset_id") or
                    old.get("selection") != now.get("selection") or
                    old.get("ids_sha256") != now.get("ids_sha256") or
                    old.get("manifest_sha256") != now.get("manifest_sha256")):
                raise ValueError("Output folder has different study reference IDs")
        metadata["models"] = list(dict.fromkeys(previous.get("models", []) + list(requested)))
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    union = make_union(all_groups)
    seed = int(cfg.get("seed", 42))
    all_scores = []
    summary_file = output / "comparison.csv"
    if summary_file.exists():
        all_scores = pd.read_csv(summary_file, encoding="utf-8-sig").to_dict(orient="records")
    for name in requested:
        print(f"FEATURES: {name}", flush=True)
        shared = None
        if name in TRANSFORMERS:
            feature_folder = output / "_shared_embeddings"
            feature_folder.mkdir(exist_ok=True)
            sig_file = feature_folder / f"{name}_cache_signature.json"
            signature = _cache_signature(union, refs, cfg, name)
            if sig_file.exists():
                if json.loads(sig_file.read_text(encoding="utf-8")) != signature:
                    raise ValueError(f"Stale BERT cache signature in {feature_folder}; "
                                     "use different --output-dir")
            else:
                if any(feature_folder.glob(f"{name}_*_embedding.npy")):
                    raise ValueError(f"Unverifiable embedding cache in {feature_folder}")
                sig_file.write_text(json.dumps(signature, indent=2), encoding="utf-8")
            shared, _ = cluster.transformer_embeddings(union, name, cfg, seed, feature_folder)
        for n in SIZES:
            destination = study_path(output, f"n{n}/{name}")
            metrics_file = destination / "metrics.csv"
            if metrics_file.exists() and (destination / "assignments.csv").is_file():
                print(f"  REUSE n={n}/{name}", flush=True)
                summary = pd.read_csv(metrics_file, encoding="utf-8-sig").to_dict(orient="records")
            else:
                if destination.exists():
                    raise FileExistsError(f"Incomplete previous model output: {destination}. "
                                          "Inspect/remove only that model folder before retrying.")
                start = time.monotonic()
                print(f"  K-means n={n} | train={len(all_groups[n]['train'])}", flush=True)
                with study_run(output, f"n{n}/{name}", groups=all_groups[n], dataset_id=refs[n]["dataset_id"],
                               label=f"study_cpp_n{n}", task="clustering", model="kmeans",
                               representation="ast_statistics" if name == "ast" else name, cfg=cfg,
                               seed=seed, extra={"unit": unit, "max_length": max_length}) as destination:
                    summary = run_one_model(name, all_groups[n], destination, n,
                                            refs[n]["dataset_id"], cfg, seed, unit,
                                            union if shared is not None else None, shared)
                print(f"  DONE n={n}/{name} in {time.monotonic()-start:.1f}s", flush=True)
            all_scores = [row for row in all_scores if not (
                row.get("model") == name and int(row.get("train_size", -1)) == n)]
            all_scores.extend(summary)
            pd.DataFrame(all_scores).sort_values(["model", "k", "train_size"]).to_csv(
                summary_file, index=False, encoding="utf-8-sig")
    summary_df = pd.DataFrame(all_scores)
    if not summary_df.empty:
        for k in cfg.get("clusters", [4, 8, 12]):
            plot_comparison(summary_df, output, int(k))
    print(f"RESULTS: {output}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Cluster existing C++ studies with 6000/12000/20000 Train samples")
    parser.add_argument("--config", default="configs/clustering.yaml")
    parser.add_argument("--max-length", type=int, default=256,
                        help="Model length encoded in reference experiment names (default 256)")
    parser.add_argument("--models", nargs="+", choices=(*cluster.MODELS, "all"),
                        default=["tfidf", "ast"])
    parser.add_argument("--clusters", nargs="+", type=int,
                        help="Override K-means k settings, e.g. 4 8 12")
    parser.add_argument("--unit", choices=("submission", "user"), default="submission")
    parser.add_argument("--data-dir", help="Original AtCoder data directory override")
    parser.add_argument("--output-dir", help="Reuse/cache a specific output directory")
    parser.add_argument("--dry-run", action="store_true", help="Verify references without fitting")
    parser.add_argument("--valid-test-size", type=int, default=800)
    for n in SIZES:
        parser.add_argument(f"--run-dir-{n}", help=f"Completed src.halfday run for train size {n}")
    args = parser.parse_args(argv)
    if args.max_length <= 0 or args.valid_test_size <= 0:
        parser.error("--max-length and --valid-test-size must be positive")
    run(config=args.config, max_length=args.max_length, models=args.models,
        output_dir=args.output_dir,
        run_dirs={n: getattr(args, f"run_dir_{n}") for n in SIZES},
        unit=args.unit, require_val_test=args.valid_test_size,
        dry_run=args.dry_run, data_dir=args.data_dir, clusters=args.clusters)


if __name__ == "__main__":
    main()
