"""C++-only binary supervised classification of AtCoder Rating < 400.

Compare BERT/CodeBERT on raw source and C++ AST node-type sequences using the
existing immutable 6k/12k/20k study sample IDs and identical held-out splits.

Train directly with a 2-logit classifier; NEVER discretize a
regression model's predictions and NEVER use K-means cluster labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from src.common.studies import study_dir, study_path, study_run

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from src.common.run_layout import objective
from src.cluster_sizes import SIZES, SPLITS, check_paired, load_reference
from src.cluster import code_dir, fetch_records
from src.models.binary_rating.ast_sequence import cpp_parser, to_ast_text

MODELS = ("bert_raw", "bert_ast", "codebert_raw", "codebert_ast")
NAMES = ("Rating ≥400", "Gray (<400)")


def binary_labels(rows):
    ratings = np.asarray([r["rating"] for r in rows], dtype=float)
    if not np.all(np.isfinite(ratings)) or np.any(ratings < 0):
        raise ValueError("All ratings must be finite and >= 0")
    return (ratings < 400).astype(np.int64)


def check_cpp(groups):
    for split in SPLITS:
        for r in groups[split]:
            lang = str(r["language"])
            if not re.search(r"C\+\+", lang, flags=re.I):
                raise ValueError(f"Selected dataset contains non-C++ or unknown language in {split}: "
                                 f"{r['sample_id']}: {lang!r}. Use the C++ study selections.")


def report_scores(y, probs):
    y = np.asarray(y, dtype=np.int64)
    probs = np.asarray(probs, dtype=float)
    if len(y) != len(probs) or len(y) == 0 or not np.isfinite(probs).all():
        raise ValueError("Nonempty equal-length finite labels/probabilities are required")
    if np.any((y != 0) & (y != 1)) or np.any((probs < 0) | (probs > 1)):
        raise ValueError("Labels must be 0/1 and probabilities in [0,1]")
    pred = (probs >= .5).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": (float(balanced_accuracy_score(y, pred))
                              if len(np.unique(y)) == 2 else None),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "gray_precision": float(precision[1]), "gray_recall": float(recall[1]),
        "gray_f1": float(f1[1]), "gray_support": int(support[1]),
        "non_gray_f1": float(f1[0]), "non_gray_support": int(support[0]),
        "test_samples": len(y),
        "roc_auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else None,
        "pr_auc_gray": float(average_precision_score(y, probs)) if (y == 1).any() else None,
    }
    return result


def draw_confusion(dest, y, prob, title):
    pred = (np.asarray(prob) >= .5).astype(int)
    m = confusion_matrix(y, pred, labels=[0, 1])
    row_total = m.sum(axis=1, keepdims=True)
    normalized = np.divide(m * 100, row_total, where=row_total != 0,
                           out=np.zeros((2, 2), dtype=float))
    pd.DataFrame(m, index=NAMES, columns=NAMES).to_csv(dest / "confusion_matrix.csv", encoding="utf-8-sig", index_label="Actual")
    pd.DataFrame(normalized, index=NAMES, columns=NAMES).to_csv(dest / "confusion_matrix_row_pct.csv", encoding="utf-8-sig", index_label="Actual")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), layout="constrained")
    for ax, values, label, maximum, suffix in (
        (axes[0], m, "Counts", max(int(m.max()), 1), ""),
        (axes[1], normalized, "Row-normalized (%)", 100, "%"),
    ):
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum)
        ax.set_xticks([0, 1], labels=NAMES)
        ax.set_yticks([0, 1], labels=NAMES)
        ax.set(title=label, xlabel="Predicted", ylabel="Actual")
        for i in range(2):
            for j in range(2):
                value = float(values[i, j])
                ax.text(j, i, (f"{value:.1f}%" if suffix else str(int(value))),
                        ha="center", va="center", color=("white" if value > maximum / 2 else "black"))
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.suptitle(title)
    fig.savefig(dest / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def draw_roc_pr(dest, y, prob, title):
    y, prob = np.asarray(y), np.asarray(prob)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, prob)
        axes[0].plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(y, prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend()
    if (y == 1).any():
        precision, recall, _ = precision_recall_curve(y, prob)
        axes[1].plot(recall, precision, label=f"AP = {average_precision_score(y, prob):.3f}")
    axes[1].axhline(float(np.mean(y)), ls="--", color="gray", label="Gray prevalence")
    axes[1].set(xlabel="Recall (Gray)", ylabel="Precision (Gray)", title="Precision–Recall", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend()
    fig.suptitle(title)
    fig.savefig(dest / "roc_pr_curves.png", dpi=160)
    plt.close(fig)


def draw_training(dest, history):
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    axs[0].plot(df.epoch, df.train_loss, label="Train")
    axs[0].plot(df.epoch, df.valid_loss, label="Validation")
    axs[0].set(title="Cross entropy", xlabel="Epoch", ylabel="Loss")
    axs[1].plot(df.epoch, df.train_accuracy, label="Train")
    axs[1].plot(df.epoch, df.valid_accuracy, label="Validation")
    axs[1].set(title="Accuracy", xlabel="Epoch", ylabel="Fraction", ylim=(0, 1))
    axs[2].plot(df.epoch, df.valid_macro_f1, label="Validation Macro-F1")
    axs[2].plot(df.epoch, df.valid_gray_recall, label="Gray recall")
    axs[2].set(title="Validation classification", xlabel="Epoch", ylim=(0, 1))
    for ax in axs:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(dest / "learning_curves.png", dpi=160)
    plt.close(fig)


def save_prediction_results(dest, rows, probabilities, method, n, dataset_id):
    y = binary_labels(rows)
    pred = (np.asarray(probabilities) >= .5).astype(int)
    df = pd.DataFrame([{
        "sample_id": row["sample_id"], "user_id": row["user_id"],
        "contest_id": row["contest_id"], "language": row["language"],
        "rating": row["rating"], "true_gray": int(actual), "pred_gray": int(est),
        "probability_gray": float(p), "correct": bool(actual == est),
    } for row, actual, est, p in zip(rows, y, pred, probabilities)])
    df.to_csv(dest / "predictions.csv", index=False, encoding="utf-8-sig")
    result = report_scores(y, probabilities)
    result.update({"model": method, "train_size": n, "dataset_id": dataset_id})
    (dest / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_confusion(dest, y, probabilities, f"{method} — Test (train={n})")
    draw_roc_pr(dest, y, probabilities, f"{method} — Test (train={n})")
    return result


def build_texts(all_rows, modes, ast_max_nodes=4096):
    """Parse only the selected unique source files; no scraping/manifest rebuild."""
    raw, ast = {}, {}
    parser, backend = (cpp_parser() if "ast" in modes else (None, None))
    syntax_errors, clipped = 0, 0
    for i, row in enumerate(all_rows, 1):
        sid = row["sample_id"]
        source = row["path"].read_text(encoding="utf-8", errors="replace")
        if "raw" in modes:
            raw[sid] = source
        if "ast" in modes:
            ast_text, details = to_ast_text(source, parser, ast_max_nodes)
            ast[sid] = ast_text
            syntax_errors += int(details["has_error"])
            clipped += int(details["node_limit_hit"])
        if i % 5000 == 0:
            print(f"  Read/AST-encoded {i}/{len(all_rows)} C++ submissions", flush=True)
    return {"raw": raw, "ast": ast}, {"ast_parser": backend, "ast_error_samples": syntax_errors,
                                       "ast_node_limit_hit": clipped, "ast_max_nodes": ast_max_nodes}


def plot_comparison(df, root):
    if df.empty:
        return
    for metric in ("macro_f1", "gray_f1", "balanced_accuracy", "roc_auc", "pr_auc_gray"):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for name, data in df.groupby("model"):
            if name == "majority":
                continue
            data = data.sort_values("train_size")
            ax.plot(data.train_size, data[metric], marker="o", label=name)
        ax.set(xlabel="Number of training submissions", ylabel=metric,
               title=f"Gray (<400) vs non-Gray classification: {metric}")
        ax.set_xticks(list(SIZES))
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(root / f"comparison_{metric}.png", dpi=160)
        plt.close(fig)


def _validate_config(cfg):
    objective(cfg.get("transformer", {}), "bert", "classification_binary")
    if int(cfg.get("max_length", 256)) not in (256, 512):
        raise ValueError("Please use max_length 256 or 512 for comparative experiments")
    if int(cfg.get("seed", 42)) < 0:
        raise ValueError("seed must be >=0")


def validate_continuation(source_root, metadata, models, *, choice, extra_epochs):
    """Reject mismatched datasets/settings and missing weights before any training."""
    source_root = Path(source_root).expanduser().resolve()
    info_path = source_root / "run_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Original experiment run_info.json not found: {info_path}")
    previous = json.loads(info_path.read_text(encoding="utf-8"))
    for field in ("task", "sizes", "seed", "max_length", "class_counts"):
        if previous.get(field) != metadata.get(field):
            raise ValueError(f"Continuation mismatch in {field}. Use the ORIGINAL dataset settings")
    for n in SIZES:
        orig_ref = previous.get("sources", {}).get(str(n), {})
        now_ref = metadata["sources"][str(n)]
        for field in ("dataset_id", "manifest_sha256", "sample_ids_sha256"):
            if orig_ref.get(field) != now_ref.get(field):
                raise ValueError(f"Dataset mismatch at n={n}, {field}: refusing to warm-start")
    old_cfg = json.loads(json.dumps(previous.get("config", {})))
    now_cfg = json.loads(json.dumps(metadata.get("config", {})))
    # The extra training duration is set on the command line; all model/data
    # hyperparameters must match the source (except checkpoint retention policy).
    for cfg in (old_cfg, now_cfg):
        transformer = cfg.get("transformer", {})
        transformer["loss"] = objective(transformer, "bert", "classification_binary")
        transformer.pop("epochs", None)
        transformer.pop("save_all_checkpoints", None)
    if old_cfg != now_cfg:
        raise ValueError("Original and current training configurations differ beyond epochs/checkpoint retention")
    selected = {}
    for model in models:
        base = model.split("_")[0]
        expected_pretrained = metadata["config"].get("transformer", {}).get("pretrained", {}).get(base) or {
            "bert": "google-bert/bert-base-uncased", "codebert": "microsoft/codebert-base"
        }[base]
        for n in SIZES:
            source = study_path(source_root, f"n{n}/{model}")
            info_file = source / "model_info.json"
            if not info_file.is_file() or not (source / "metrics.json").is_file():
                raise FileNotFoundError(f"Completed original model not found: {source}")
            model_info = json.loads(info_file.read_text(encoding="utf-8"))
            if (model_info.get("pretrained") != expected_pretrained or
                    int(model_info.get("max_length", -1)) != int(metadata["max_length"])):
                raise ValueError(f"Checkpoint model/tokenizer does not match: {source}")
            trained = int(model_info.get("trained_epochs", 0))
            if trained < 1:
                raise ValueError(f"Source has no completed epochs: {source}")
            if choice == "best":
                source_epoch = int(model_info.get("best_global_epoch", model_info.get("best_epoch", 0)))
                ckpt = source / "best.pt"
                if not ckpt.is_file():
                    ckpt = source / "best_model.pt"  # legacy weights-only
            elif choice == "last":
                source_epoch = int(model_info.get("cumulative_trained_epochs", trained))
                ckpt = source / "last.pt"
                if not ckpt.is_file():
                    ckpt = source / "last_model.pt"  # legacy weights-only
                if not ckpt.is_file():
                    ckpt = source / "checkpoints" / f"epoch_{trained:03d}.pt"
            else:
                raise ValueError(f"Unknown checkpoint choice: {choice}")
            if not ckpt.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found: {ckpt}. "
                    "Old runs may only have best_model.pt; use --checkpoint best if "
                    "the final-epoch weights were never saved. New runs save "
                    "best.pt and last.pt (complete training states).")
            selected[(n, model)] = {
                "source_checkpoint": ckpt, "source_best_epoch": int(model_info.get("best_epoch", 0)),
                "source_epoch": source_epoch, "source_trained_epochs": trained,
                "additional_epochs": extra_epochs, "source_run_dir": str(source_root),
                "checkpoint_choice": choice,
                "resume_kind": ("full state: optimizer/RNG restored, LR schedule restarted"
                                if ckpt.name in ("best.pt", "last.pt")
                                else "weights-only legacy warm start (new optimizer/scheduler)"),
            }
    return selected


def run(*, config, models=MODELS, output_dir=None, run_dirs=None,
        data_dir=None, check_only=False, continue_from=None, additional_epochs=None,
        checkpoint_choice="best"):
    if (continue_from is None) != (additional_epochs is None):
        raise ValueError("Use --continue-from and --additional-epochs together")
    if additional_epochs is not None and additional_epochs < 1:
        raise ValueError("--additional-epochs must be >= 1")
    config_path = Path(config).expanduser().resolve()
    project = config_path.parent.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
    _validate_config(cfg)
    max_length = int(cfg.get("max_length", 256))
    refs = {n: load_reference(project, n, max_length, (run_dirs or {}).get(n)) for n in SIZES}
    nested = check_paired(refs, require_val_test=int(cfg.get("expected_heldout", 800)))
    manifests = {hashlib.sha256(refs[n]["manifest"].read_bytes()).hexdigest() for n in SIZES}
    if len(manifests) != 1:
        raise ValueError("This comparison requires a single shared manifest for all three datasets")
    data_root = code_dir(project, cfg, data_dir)

    # The reference IDs are immutable. Reuse the largest selection to read the source once.
    uid_groups = {s: [] for s in SPLITS}
    seen = set()
    for n in reversed(SIZES):
        for s in SPLITS:
            for sid in refs[n]["ids"][s]:
                if sid not in seen:
                    uid_groups[s].append(sid)
                    seen.add(sid)
    union = fetch_records(refs[SIZES[0]]["manifest"], uid_groups, data_root)
    check_cpp(union)
    lookup = {r["sample_id"]: r for split in SPLITS for r in union[split]}
    by_n = {n: {s: [lookup[sid] for sid in refs[n]["ids"][s]] for s in SPLITS} for n in SIZES}
    anchor = {s: [(r["sample_id"], float(r["rating"])) for r in by_n[SIZES[0]][s]] for s in ("valid", "test")}
    for n in SIZES[1:]:
        for s in ("valid", "test"):
            if sorted(anchor[s]) != sorted((r["sample_id"], float(r["rating"])) for r in by_n[n][s]):
                raise ValueError(f"n={n} has different Rating labels/IDs in {s}")
    summary_counts = {}
    print("BINARY TASK: Gray Rating <400 (positive=1) vs non-Gray >=400 (negative=0)")
    for n in SIZES:
        counts = {s: {"Gray (<400)": int(binary_labels(by_n[n][s]).sum()),
                      "non-Gray (>=400)": int(len(by_n[n][s]) - binary_labels(by_n[n][s]).sum())}
                  for s in SPLITS}
        summary_counts[str(n)] = counts
        print(f"  train={n}: {counts}")
    print(f"  Shared Val/Test, n={int(cfg.get('expected_heldout', 800))} each, nested_train={nested}")
    if check_only:
        print("CHECK ONLY: no models trained; no files written")
        return None

    requested = tuple(dict.fromkeys(models))
    invalid = set(requested) - set(MODELS)
    if invalid or not requested:
        raise ValueError(f"Unsupported model(s): {sorted(invalid)}")
    output = study_dir(project, "binary_rating", output_dir)
    if output_dir and output.exists() and any(output.iterdir()) and not (output / "run_info.json").is_file():
        raise FileExistsError(f"Nonempty unrecognized output directory: {output}")
    metadata = {
        "task": "supervised binary classification Gray Rating <400 vs Rating >=400",
        "positive_label": 1, "positive_name": "Gray (<400)", "negative_label": 0,
        "sizes": list(SIZES), "max_length": max_length, "seed": int(cfg.get("seed", 42)),
        "nested_train": nested, "class_counts": summary_counts,
        "sources": {str(n): {"run_dir": refs[n]["run_dir"],
                             "dataset_id": refs[n]["dataset_id"],
                             "sample_ids_sha256": {s: hashlib.sha256("\n".join(sorted(refs[n]["ids"][s])).encode("utf-8")).hexdigest()
                                                   for s in SPLITS},
                             "manifest_sha256": next(iter(manifests))}
                    for n in SIZES},
        "config": cfg,
    }
    continuation = None
    if continue_from is not None:
        source_root = Path(continue_from).expanduser().resolve()
        if source_root == output or source_root in output.parents:
            raise ValueError("New output must be outside the original experiment directory")
        continuation = validate_continuation(source_root, metadata, requested,
                                             choice=checkpoint_choice, extra_epochs=additional_epochs)
        metadata["continuation"] = {
            "source_run_dir": str(source_root), "checkpoint_choice": checkpoint_choice,
            "additional_epochs": additional_epochs,
            "optimizer_restored": all(info["source_checkpoint"].name in ("best.pt", "last.pt")
                                      for info in continuation.values()),
            "scheduler_restored": False,
            "description": "full model/optimizer/RNG restore where available; fresh LR schedule for added epochs",
        }
        print(f"WARM START: source={source_root}, additional={additional_epochs} epochs, "
              f"checkpoint={checkpoint_choice}; LR scheduler restarts for added epochs", flush=True)
    if (output / "run_info.json").is_file():
        old = json.loads((output / "run_info.json").read_text(encoding="utf-8"))
        if old != metadata:
            raise ValueError("Output run_info differs from current selections/config; choose new --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"train_size": n, "split": s, **count} for n, per in summary_counts.items() for s, count in per.items()]).to_csv(
        output / "class_distribution.csv", index=False, encoding="utf-8-sig")

    texts_needed = {name.split("_")[1] for name in requested}
    rows_unique = [row for split in SPLITS for row in union[split]]
    text_map, parser_info = build_texts(rows_unique, texts_needed, int(cfg.get("ast_max_nodes", 4096)))
    (output / "ast_parser_info.json").write_text(json.dumps(parser_info, indent=2), encoding="utf-8")
    all_results = []
    comparison_file = output / "comparison.csv"
    if comparison_file.is_file():
        all_results = pd.read_csv(comparison_file, encoding="utf-8-sig").to_dict("records")
    seed = int(cfg.get("seed", 42))
    # Majority-class baseline is computed from Train only, never uses Test to fit.
    for n in SIZES:
        baseline_dest = study_path(output, f"n{n}/majority")
        if (baseline_dest / "metrics.json").is_file():
            result = json.loads((baseline_dest / "metrics.json").read_text(encoding="utf-8"))
        else:
            if baseline_dest.exists():
                raise FileExistsError(f"Incomplete baseline folder: {baseline_dest}")
            with study_run(output, f"n{n}/majority", groups=by_n[n], dataset_id=refs[n]["dataset_id"],
                           label=f"study_cpp_n{n}", task="classification_binary", representation="none",
                           model="majority", cfg={}, seed=seed) as baseline_dest:
                count = int(binary_labels(by_n[n]["train"]).sum())
                # Constant prior probability; classification threshold .5 yields majority class.
                prior = count / len(by_n[n]["train"])
                probs = np.full(len(by_n[n]["test"]), prior, dtype=float)
                result = save_prediction_results(baseline_dest, by_n[n]["test"], probs,
                                                 "majority", n, refs[n]["dataset_id"])
        all_results = [r for r in all_results if not (
            r["model"] == "majority" and int(r["train_size"]) == n)]
        all_results.append(result)
    pd.DataFrame(all_results).sort_values(["model", "train_size"]).to_csv(
        comparison_file, index=False, encoding="utf-8-sig")
    for name in requested:
        input_type = name.split("_")[1]
        for n in SIZES:
            dest = study_path(output, f"n{n}/{name}")
            if (dest / "metrics.json").is_file() and (dest / "predictions.csv").is_file():
                print(f"REUSE n={n}/{name}")
                result = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
            else:
                if dest.exists():
                    raise FileExistsError(f"Incomplete output {dest}; do not overwrite partial results. "
                                          "Create a new run folder to retry.")
                started = time.monotonic()
                print(f"TRAIN n={n}/{name}: {n} C++ submissions, input={input_type}", flush=True)
                transformer_cfg = {**cfg.get("transformer", {}), "max_length": max_length}
                extra_kwargs = {}
                if continuation is not None:
                    source = continuation[(n, name)]
                    transformer_cfg["epochs"] = additional_epochs
                    extra_kwargs = {"initial_checkpoint": source["source_checkpoint"],
                                    "continuation_info": {k: str(v) if isinstance(v, Path) else v
                                                          for k, v in source.items()}}
                with study_run(output, f"n{n}/{name}", groups=by_n[n], dataset_id=refs[n]["dataset_id"],
                               label=f"study_cpp_n{n}", task="classification_binary",
                               representation="ast_tokens" if input_type == "ast" else "raw",
                               model=name.split("_")[0], cfg=transformer_cfg, seed=seed,
                               extra={"ast_max_nodes": cfg.get("ast_max_nodes", 4096),
                                      "continuation": metadata.get("continuation")}) as dest:
                    from src.models.binary_rating.transformer import train_binary_transformer
                    predicted_probability = train_binary_transformer(
                        name, by_n[n], text_map[input_type], dest, transformer_cfg, seed,
                        draw_training, **extra_kwargs)
                    result = save_prediction_results(
                        dest, by_n[n]["test"], predicted_probability, name, n, refs[n]["dataset_id"])
                    result["elapsed_seconds"] = round(time.monotonic() - started, 1)
                    (dest / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                    print(f"DONE n={n}/{name}: acc={result['accuracy']:.3f} "
                          f"gray F1={result['gray_f1']:.3f} macro F1={result['macro_f1']:.3f}", flush=True)
            all_results = [r for r in all_results if not (
                r["model"] == name and int(r["train_size"]) == n)]
            all_results.append(result)
            df = pd.DataFrame(all_results).sort_values(["model", "train_size"])
            df.to_csv(comparison_file, index=False, encoding="utf-8-sig")
            plot_comparison(df, output)
    print(f"SAVED comparison: {comparison_file}")
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description="C++ binary <400 vs >=400: BERT/CodeBERT × Raw/AST × n")
    ap.add_argument("--config", default="configs/binary_rating.yaml")
    ap.add_argument("--models", nargs="+", default=["all"], choices=[*MODELS, "all"])
    ap.add_argument("--run-dir-6000", help="Existing C++ 6000 run_info folder")
    ap.add_argument("--run-dir-12000", help="Existing C++ 12000 run_info folder")
    ap.add_argument("--run-dir-20000", help="Existing C++ 20000 run_info folder")
    ap.add_argument("--data-dir", help="AtCoder raw data directory override")
    ap.add_argument("--output-dir", help="Existing run output folder for optional reuse")
    ap.add_argument("--check-only", action="store_true", help="Check IDs/classes/C++ without training")
    ap.add_argument("--continue-from", help="Completed binary_rating experiment root (weights warm-start)")
    ap.add_argument("--additional-epochs", type=int, help="Number of EXTRA training epochs (e.g. 10)")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best",
                    help="Continue from best.pt / last.pt (legacy best_model.pt / last_model.pt still supported)")
    args = ap.parse_args(argv)
    if "all" in args.models and len(args.models) > 1:
        ap.error("Choose --models all or a subset of named models")
    selected = MODELS if args.models == ["all"] else args.models
    run(config=args.config, models=selected,
        output_dir=args.output_dir,
        run_dirs={n: getattr(args, f"run_dir_{n}") for n in SIZES},
        data_dir=args.data_dir, check_only=args.check_only,
        continue_from=args.continue_from, additional_epochs=args.additional_epochs,
        checkpoint_choice=args.checkpoint)


if __name__ == "__main__":
    main()
