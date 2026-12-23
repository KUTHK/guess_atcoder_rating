#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot paired raw-source / AST C++ AtCoder Rating regression results.

Supports a project folder, an outputs folder, or a ZIP made with Windows
Compress-Archive (including ZIP members containing backslashes).

Only existing saved predictions/metrics are read. No model re-training occurs.
"""
from __future__ import annotations

import argparse

if __name__ == "__main__" and not __package__:
    from result_paths import add_result_paths
else:
    from tools.plots.result_paths import add_result_paths
import csv
import io
import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZES = (6000, 12000, 20000)
MODELS = ("BERT", "CodeBERT", "Random Forest", "Ridge")
FEATURES = ("raw", "ast")
FEATURE_LABEL = {"raw": "Raw source", "ast": "AST"}
# Stable model palette shared by Raw and AST charts. Never color by representation.
MODEL_COLORS = {"BERT": "#3168C5", "CodeBERT": "#E37C32", "Random Forest": "#14957A", "Ridge": "#925BB5"}
MODEL_MARKERS = {"BERT": "o", "CodeBERT": "s", "Random Forest": "^", "Ridge": "D"}
LABEL_COLORS = ["Gray", "Brown", "Green", "Cyan", "Blue", "Yellow", "Orange", "Red"]
EDGES = np.array([-np.inf, 400, 800, 1200, 1600, 2000, 2400, 2800, np.inf], dtype=float)
METRIC_LABEL = {"mae": "MAE (rating points; lower is better)", "rmse": "RMSE (rating points; lower is better)", "spearman": "Spearman correlation (higher is better)", "rmae": "RMAE (relative to train-median baseline; lower is better)"}


class PlotError(RuntimeError):
    pass


def normalize_member(name: str) -> str:
    """Remove optional archive prefix; don't unpack untrusted ZIP members."""
    p = name.replace("\\", "/").lstrip("./")
    if p.startswith("outputs/"):
        return p
    if "/outputs/" in p:
        return "outputs/" + p.split("/outputs/", 1)[1]
    return p


class DatasetSource:
    def __init__(self, root: str | Path, *, loss="mse"):
        self.path = Path(root).expanduser().resolve()
        if not self.path.exists():
            raise PlotError(f"--source does not exist: {self.path}")
        self.zip_file = None
        self.mapping: dict[str, object] = {}
        if self.path.is_file():
            if not zipfile.is_zipfile(self.path):
                raise PlotError(f"--source is not a ZIP archive: {self.path}")
            self.zip_file = zipfile.ZipFile(self.path, 'r')
            for entry in self.zip_file.infolist():
                if not entry.is_dir():
                    k = normalize_member(entry.filename)
                    if k.startswith("outputs/"):
                        self.mapping[k] = entry.filename
        else:
            if not self.path.is_dir():
                raise PlotError(f"--source must be a folder or a ZIP: {self.path}")
            base = self.path
            if base.name.lower() == "outputs":
                base = base.parent
            if (base / "outputs").is_dir():
                search = base / "outputs"
                self.mapping = {
                    "outputs/" + p.relative_to(search).as_posix(): p
                    for p in search.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".csv")
                }
            else:
                # supports a folder extracted under an extra analysis_export directory
                dirs = [p for p in base.glob("*/outputs") if p.is_dir()]
                if len(dirs) != 1:
                    raise PlotError(f"No outputs folder found under: {base}")
                search = dirs[0]
                self.mapping = {
                    "outputs/" + p.relative_to(search).as_posix(): p
                    for p in search.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".csv")
                }
        if loss != "mse":
            # Historical Transformer runs had a fixed MSE objective.
            self.mapping = {k: v for k, v in self.mapping.items()
                            if not re.match(r"outputs/study_cpp_n[0-9]+_L256__", k)}
        add_result_paths(self.mapping, self.json, loss=loss)
        if not self.mapping:
            raise PlotError(f"No outputs CSV or JSON files found in: {self.path}")

    def close(self):
        if self.zip_file is not None:
            self.zip_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read_text(self, name: str) -> str:
        item = self.mapping[name]
        if self.zip_file is None:
            return Path(item).read_text(encoding="utf-8-sig")
        return self.zip_file.read(item).decode("utf-8-sig")

    def json(self, name: str) -> dict:
        return json.loads(self.read_text(name))

    def csv(self, name: str) -> list[dict]:
        return list(csv.DictReader(io.StringIO(self.read_text(name))))

    def select(self, pattern: str) -> str:
        matches = sorted(p for p in self.mapping if re.fullmatch(pattern, p))
        if not matches:
            raise PlotError(f"Required saved experiment not found. Pattern:\n  {pattern}\nSource: {self.path}")
        # If multiple completed runs of the same study exist, use latest timestamped run.
        matches = [p for p in matches if p.removesuffix("metrics.json") + "predictions.csv" in self.mapping]
        if not matches:
            raise PlotError(f"Found metrics but no predictions for pattern: {pattern}")
        if len(matches) > 1:
            print(f"[INFO] Multiple matching runs, taking latest: {matches[-1]}")
        return matches[-1]


def metric_pattern(n: int, method: str, rep: str) -> str:
    if method in ("Ridge", "Random Forest") and rep == "raw":
        kind = "ridge" if method == "Ridge" else "random_forest"
        return rf"outputs/raw_cpp_sizes_regression/[^/]+/n{n}/{kind}/metrics\.json"
    if method in ("Ridge", "Random Forest"):
        kind = "ast_ridge" if method == "Ridge" else "ast_random_forest"
        return rf"outputs/study_cpp_n{n}_base__{kind}/[^/]+/metrics\.json"
    kind = method.lower()
    suffix = "raw" if rep == "raw" else "ast_tokens"
    return rf"outputs/study_cpp_n{n}_L256__{kind}_{suffix}/[^/]+/metrics\.json"


def rmae_baseline_mae(source: DatasetSource, n: int) -> float | None:
    patt = r"outputs/raw_cpp_sizes_regression/[^/]+/comparison\.csv"
    candidates = sorted(p for p in source.mapping if re.fullmatch(patt, p))
    for key in reversed(candidates):
        rows = source.csv(key)
        for row in rows:
            if row.get("model") == "median_baseline" and int(row.get("train_size", -1)) == n:
                value = float(row["test_mae"])
                if value > 0 and math.isfinite(value):
                    return value
    return None


@dataclass
class Run:
    train_size: int
    model: str
    representation: str
    source_metrics: str
    dataset_id: str
    sample_ids: list[str]
    actual: np.ndarray
    predicted: np.ndarray
    metrics: dict[str, float]


def load_run(source: DatasetSource, n: int, method: str, rep: str, median_mae: float | None) -> Run:
    metrics_file = source.select(metric_pattern(n, method, rep))
    prefix = metrics_file[:-len("metrics.json")]
    meta = source.json(metrics_file)
    preds = source.csv(prefix + "predictions.csv")
    if not preds:
        raise PlotError(f"Empty predictions: {prefix}")
    cols = set(preds[0])
    if {"label_value", "pred"}.issubset(cols):
        y_col, pred_col = "label_value", "pred"
    elif {"actual_rating", "predicted_rating"}.issubset(cols):
        y_col, pred_col = "actual_rating", "predicted_rating"
    else:
        raise PlotError(f"Unsupported prediction CSV columns in {prefix}: {sorted(cols)}")
    if "sample_id" not in cols:
        raise PlotError(f"No sample_id in {prefix}")
    sample_ids = [row["sample_id"] for row in preds]
    if len(set(sample_ids)) != len(sample_ids):
        raise PlotError(f"Duplicate sample_id in {prefix}")
    actual = np.array([float(row[y_col]) for row in preds], dtype=float)
    predicted = np.array([float(row[pred_col]) for row in preds], dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise PlotError(f"Non-finite Rating found in {prefix}")
    t = meta.get("test") or meta.get("metrics", {}).get("test", {})
    get_val = lambda k: float(t[k] if k in t else meta[f"test_{k}"])
    vals = {k: get_val(k) for k in ("mae", "rmse", "spearman")}
    computed_mae = float(np.mean(np.abs(actual - predicted)))
    computed_rmse = float(np.sqrt(np.mean((actual - predicted)**2)))
    if not np.isclose(computed_mae, vals["mae"], rtol=1e-5, atol=0.01):
        raise PlotError(f"Recorded MAE disagrees with predictions ({prefix}): {vals['mae']} vs {computed_mae}")
    if not np.isclose(computed_rmse, vals["rmse"], rtol=1e-5, atol=0.01):
        raise PlotError(f"Recorded RMSE disagrees with predictions ({prefix})")
    vals["rmae"] = vals["mae"] / median_mae if median_mae else float("nan")
    dataset_id = meta.get("dataset_id")
    if dataset_id is None:
        run_meta = prefix + "run_info.json"
        if run_meta not in source.mapping:
            raise PlotError(f"Cannot verify dataset_id (missing run_info): {prefix}")
        dataset_id = source.json(run_meta).get("dataset_id")
    if not dataset_id:
        raise PlotError(f"No dataset_id: {prefix}")
    return Run(n, method, rep, metrics_file, dataset_id, sample_ids, actual, predicted, vals)


def load_all(source: DatasetSource, sizes: tuple[int,...] = SIZES) -> dict[tuple[int, str, str], Run]:
    runs = {}
    median = {n: rmae_baseline_mae(source, n) for n in sizes}
    for n in sizes:
        for method in MODELS:
            for rep in FEATURES:
                run = load_run(source, n, method, rep, median[n])
                runs[(n, method, rep)] = run
                print(f"  Loaded n={n:5d} {method:13s} {rep:3s}: Test MAE={run.metrics['mae']:.2f}")
    for n in sizes:
        group = [runs[(n, m, rep)] for m in MODELS for rep in FEATURES]
        dataset_ids = set(r.dataset_id for r in group)
        if len(dataset_ids) != 1:
            raise PlotError(f"Mismatched dataset_id at n={n}: {dataset_ids}")
        ref = group[0]
        expected = dict(zip(ref.sample_ids, ref.actual))
        for run in group[1:]:
            got = dict(zip(run.sample_ids, run.actual))
            if got.keys() != expected.keys() or any(not np.isclose(got[k], v, atol=1e-6) for k, v in expected.items()):
                raise PlotError(f"Mismatched Test sample IDs or labels: n={n}, {run.model}, {run.representation}")
    first = dict(zip(runs[(sizes[0], MODELS[0], FEATURES[0])].sample_ids, runs[(sizes[0], MODELS[0], FEATURES[0])].actual))
    for n in sizes[1:]:
        run = runs[(n, MODELS[0], FEATURES[0])]
        cur = dict(zip(run.sample_ids, run.actual))
        if first.keys() != cur.keys() or any(not np.isclose(cur[k], v, atol=1e-6) for k, v in first.items()):
            raise PlotError(f"Test data is not fixed across train sizes: {sizes[0]} vs {n}")
    print(f"[OK] Matched Test sample IDs and Rating labels for all {len(runs)} experiments")
    if any(median[n] is None for n in sizes):
        print('[INFO] Median-baseline MAE unavailable: RMAE charts will be skipped for some sizes')
    return runs


def set_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "savefig.dpi": 160, "figure.dpi": 130, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save_figure(fig, path: Path):
    """Render in memory before writing, avoiding matplotlib's direct Windows path handling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=155, facecolor="white")
        with path.open("wb") as f:
            f.write(buf.getvalue())
        print(f"  saved {path.name}")
    except OSError as exc:
        raise PlotError(f"Cannot write PNG: {path}\n{type(exc).__name__}: {exc}") from exc
    finally:
        plt.close(fig)


def write_csv(path: Path, cols: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def make_summary(runs: dict, out: Path, sizes: tuple[int,...]):
    rows = []
    for n in sizes:
        for model in MODELS:
            for rep in FEATURES:
                r = runs[n, model, rep]
                rows.append({"train_size":n, "model":model, "representation":rep,
                             "test_samples":len(r.actual), "dataset_id":r.dataset_id,
                             "test_mae":r.metrics["mae"], "test_rmse":r.metrics["rmse"],
                             "test_spearman":r.metrics["spearman"], "test_rmae":r.metrics["rmae"],
                             "source_metrics":r.source_metrics})
    write_csv(out/"metrics_summary.csv", list(rows[0]), rows)
    rows20=[]
    if 20000 in sizes:
        for model in MODELS:
            raw=runs[20000,model,"raw"]
            ast=runs[20000,model,"ast"]
            rows20.append({"model":model,
                "raw_mae":raw.metrics["mae"], "ast_mae":ast.metrics["mae"],
                "mae_delta_raw_minus_ast":raw.metrics["mae"]-ast.metrics["mae"],
                "raw_rmse":raw.metrics["rmse"],"ast_rmse":ast.metrics["rmse"],
                "raw_spearman":raw.metrics["spearman"],"ast_spearman":ast.metrics["spearman"],
                "raw_rmae":raw.metrics["rmae"],"ast_rmae":ast.metrics["rmae"]})
        write_csv(out/"comparison_n20000.csv",list(rows20[0]),rows20)
    return rows


# === Version 2: Raw and AST are plotted independently, with consistent model colors. ===

def model_slug(model: str) -> str:
    return model.lower().replace(" ", "_")


def plot_metric_comparison(runs, size: int, representation: str, metric: str, output: Path) -> None:
    """One figure, four models, one representation, one train size, one metric."""
    vals = [runs[size, model, representation].metrics[metric] for model in MODELS]
    if not np.all(np.isfinite(vals)):
        print(f"  [SKIP] Non-finite metric: {metric} / n{size} / {representation}")
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    x = np.arange(len(MODELS))
    bars = ax.bar(x, vals, width=0.59, color=[MODEL_COLORS[model] for model in MODELS])
    ax.set_xticks(x, MODELS)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_title(f"{FEATURE_LABEL[representation]} | Test {metric.upper()} | Train {size:,}")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    low, high = ax.get_ylim()
    if all(v >= 0 for v in vals):
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    elif all(v <= 0 for v in vals):
        ax.set_ylim(min(vals) * 1.18, 0)
    else:
        ax.set_ylim(min(vals) * 1.20, max(vals) * 1.20)
    for bar, val in zip(bars, vals):
        label = f"{val:.3f}" if metric in ("spearman", "rmae") else f"{val:.2f}"
        ax.annotate(label, xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 5 if val >= 0 else -12), textcoords="offset points",
                    ha="center", fontsize=9)
    fig.tight_layout()
    save_figure(fig, output)


def plot_size_trends(runs, sizes, representation: str, metric: str, output: Path,
                     only_model: str | None = None) -> None:
    """Train-size curves; one shared color for each model across both representations."""
    fig, ax = plt.subplots(figsize=(8.8 if only_model is None else 7.8, 5.4))
    models = (only_model,) if only_model else MODELS
    any_plotted = False
    for model in models:
        vals = [runs[size, model, representation].metrics[metric] for size in sizes]
        if not np.all(np.isfinite(vals)):
            continue
        ax.plot(sizes, vals, marker=MODEL_MARKERS[model], linewidth=2.1,
                markersize=7, color=MODEL_COLORS[model], label=model)
        for n, val in zip(sizes, vals):
            ax.annotate(f"{val:.3f}" if metric in ("rmae", "spearman") else f"{val:.1f}",
                        xy=(n, val), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color=MODEL_COLORS[model])
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        print(f"  [SKIP] No finite values for {metric}, {representation}")
        return
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    if len(sizes) == 1:
        ax.set_xlim(sizes[0] - 1000, sizes[0] + 1000)
    ax.set_xlabel("Number of training submissions")
    ax.set_ylabel(METRIC_LABEL[metric])
    mod = f" | {only_model}" if only_model else " | Four models"
    ax.set_title(f"{FEATURE_LABEL[representation]} | Test {metric.upper()} by training size{mod}")
    ax.grid(alpha=.18)
    if only_model is None:
        ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    save_figure(fig, output)


def fit_regression_line(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float] | None:
    """Least-squares straight line through plotted Test predictions: y_pred = a*y_true + b.

    This is a *descriptive* calibration line, not a new trained prediction model.
    The perfect-prediction reference is separately drawn as y = x.
    """
    x = np.asarray(actual, dtype=float)
    y = np.asarray(predicted, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    # Avoid an ill-defined slope for a constant actual Rating.
    if float(np.max(x) - np.min(x)) <= 1e-12:
        return None
    # Center first for improved numerical stability and a clear intercept.
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    denominator = float(np.dot(dx, dx))
    if denominator <= 0:
        return None
    slope = float(np.dot(dx, y - ym) / denominator)
    intercept = float(ym - slope * xm)
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    return slope, intercept


def plot_scatter(ax, run: Run, size: int) -> None:
    lower = min(float(np.min(run.actual)), float(np.min(run.predicted)))
    upper = max(float(np.max(run.actual)), float(np.max(run.predicted)))
    margin = max(50., 0.03 * (upper - lower))
    lower -= margin
    upper += margin
    model_color = MODEL_COLORS[run.model]
    ax.scatter(run.actual, run.predicted, s=13, alpha=.31,
               color=model_color, edgecolors="none", rasterized=True, label="Test predictions")
    # Reference for a perfect predictor; not the data-fitted regression line.
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="#52525B",
            linewidth=1.3, label="Ideal: predicted = actual", zorder=2)
    fit = fit_regression_line(run.actual, run.predicted)
    if fit is not None:
        slope, intercept = fit
        xlo = float(np.min(run.actual))
        xhi = float(np.max(run.actual))
        ax.plot([xlo, xhi], [slope * xlo + intercept, slope * xhi + intercept],
                color=model_color, linewidth=2.6,
                label=f"Fit: y = {slope:.3f}x {intercept:+.1f}", zorder=3)
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("Predicted Rating")
    ax.set_title(f"{run.model} | {FEATURE_LABEL[run.representation]} | Train {size:,}", fontsize=11)
    ax.grid(alpha=.14)
    ax.text(.03, .97, f"MAE = {run.metrics['mae']:.2f}\nSpearman = {run.metrics['spearman']:.3f}",
            ha="left", va="top", transform=ax.transAxes, fontsize=8,
            bbox=dict(facecolor="white", alpha=.90, edgecolor="none", boxstyle="round,pad=.3"))
    ax.legend(loc="lower right", fontsize=7.3, framealpha=.94, handlelength=2.4)


def plot_error_hist(run: Run, size: int, output: Path) -> None:
    errors = run.predicted - run.actual
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.hist(errors, bins=45, color=MODEL_COLORS[run.model], alpha=.79,
            edgecolor="white", linewidth=.3)
    ax.axvline(0, color="#52525B", linestyle="--", linewidth=1.3, label="Zero error")
    mean_error = float(np.mean(errors))
    ax.axvline(mean_error, color="#18181B", linestyle=":", linewidth=1.5,
               label=f"Mean error = {mean_error:.1f}")
    ax.set_xlabel("Prediction error = predicted Rating - actual Rating")
    ax.set_ylabel("Number of submissions")
    ax.set_title(f"{run.model} | {FEATURE_LABEL[run.representation]} | Train {size:,} | Test errors")
    ax.legend()
    ax.grid(axis="y", alpha=.16)
    fig.tight_layout()
    save_figure(fig, output)


def plot_scatter_grid(runs, size: int, rep: str, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for ax, model in zip(axes.flat, MODELS):
        plot_scatter(ax, runs[size, model, rep], size)
    fig.suptitle(f"{FEATURE_LABEL[rep]} | Actual vs Predicted Rating | Train {size:,}", fontsize=14)
    save_figure(fig, out)


def plot_error_box(runs, size: int, rep: str, out: Path) -> None:
    errors = [np.abs(runs[size, model, rep].predicted - runs[size, model, rep].actual)
              for model in MODELS]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    boxes = ax.boxplot(errors, patch_artist=True, showfliers=False, whis=(5, 95))
    ax.set_xticks(range(1, len(MODELS)+1), MODELS)
    for patch, model in zip(boxes['boxes'], MODELS):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_alpha(.75)
    for key in ("whiskers", "caps", "medians"):
        for line in boxes[key]:
            line.set_color("#374151")
    ax.set_ylabel("Absolute error (Rating points)")
    ax.set_title(f"{FEATURE_LABEL[rep]} | Absolute error distribution | Train {size:,}")
    ax.grid(axis="y", alpha=.17)
    fig.tight_layout()
    save_figure(fig, out)


def rating_band_values(run: Run) -> list[dict]:
    idx = np.digitize(run.actual, EDGES[1:-1], right=False)
    rows = []
    for c, color in enumerate(LABEL_COLORS):
        mask = idx == c
        mae = float(np.mean(np.abs(run.predicted[mask] - run.actual[mask]))) if mask.any() else float('nan')
        rows.append({'model': run.model, 'representation': run.representation,
                     'train_size': run.train_size, 'rating_color': color,
                     'test_samples': int(mask.sum()), 'mae': mae})
    return rows


def plot_rating_band_all(runs, size: int, rep: str, out: Path) -> list[dict]:
    summary = [row for model in MODELS for row in rating_band_values(runs[size, model, rep])]
    fig, ax = plt.subplots(figsize=(11.7, 5.0))
    x = np.arange(len(LABEL_COLORS))
    for j, model in enumerate(MODELS):
        ys = [row['mae'] for row in summary if row['model'] == model]
        ax.bar(x + (j - 1.5)*0.195, ys, width=0.19, label=model, color=MODEL_COLORS[model])
    ax.set_xticks(x, LABEL_COLORS)
    ax.set_ylabel("Test MAE (Rating points)")
    ax.set_title(f"{FEATURE_LABEL[rep]} | MAE by true Rating color | Train {size:,}")
    ax.grid(axis="y", alpha=.15)
    ax.legend(ncol=4, fontsize=9)
    ax.text(0, -0.18, 'Rare colors may contain very few Test examples.',
            transform=ax.transAxes, fontsize=9, color='#6B7280')
    fig.tight_layout()
    save_figure(fig, out)
    return summary


def plot_rating_band_individual(run: Run, output: Path) -> None:
    rows = rating_band_values(run)
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    vals = [r['mae'] for r in rows]
    bars = ax.bar(LABEL_COLORS, vals, color=MODEL_COLORS[run.model], alpha=.85)
    for bar, row in zip(bars, rows):
        if row['test_samples'] > 0:
            ax.annotate(f"n={row['test_samples']}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylabel("Test MAE (Rating points)")
    ax.set_title(f"{run.model} | {FEATURE_LABEL[run.representation]} | MAE by true Rating color")
    ax.tick_params(axis="x", labelrotation=20)
    ax.grid(axis="y", alpha=.16)
    fig.tight_layout()
    save_figure(fig, output)


def write_representation_csv(runs, sizes, rep: str, output: Path) -> None:
    rows = []
    for n in sizes:
        for model in MODELS:
            run = runs[n, model, rep]
            rows.append({'train_size': n, 'model': model, 'representation': rep,
                         'color': MODEL_COLORS[model], 'test_n': len(run.actual),
                         'mae': run.metrics['mae'], 'rmse': run.metrics['rmse'],
                         'spearman': run.metrics['spearman'], 'rmae': run.metrics['rmae']})
    write_csv(output, list(rows[0]), rows)


def create_plots(runs: dict, out: Path, sizes: tuple[int, ...] = SIZES) -> None:
    """All analysis lives in either raw/ or ast/, never mixed on an axis."""
    out.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    make_summary(runs, out, sizes)  # contains across-representation numeric comparison only
    # Export the fitted slope/intercept for reproducibility and research reporting.
    line_rows = []
    for n in sizes:
        for rep in FEATURES:
            for model in MODELS:
                fit = fit_regression_line(runs[n, model, rep].actual,
                                          runs[n, model, rep].predicted)
                line_rows.append({"train_size": n, "representation": rep, "model": model,
                                  "fit_slope": fit[0] if fit is not None else "",
                                  "fit_intercept": fit[1] if fit is not None else "",
                                  "fit_definition": "predicted_rating = fit_slope * actual_rating + fit_intercept"})
    write_csv(out / "scatter_regression_lines.csv", list(line_rows[0]), line_rows)
    (out / 'model_colors.json').write_text(
        json.dumps(MODEL_COLORS, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    count = 0
    for rep in FEATURES:
        base = out / rep
        write_representation_csv(runs, sizes, rep, base / 'metrics_summary.csv')
        for size in sizes:
            for metric in METRIC_LABEL:
                plot_metric_comparison(runs, size, rep, metric,
                                       base / 'metric_comparisons' / f'n{size}' / f'{metric}.png')
                count += 1
        for metric in METRIC_LABEL:
            plot_size_trends(runs, sizes, rep, metric,
                             base / 'trends' / f'{metric}_by_train_size.png')
            count += 1
        for model in MODELS:
            folder = base / 'models' / model_slug(model)
            for metric in METRIC_LABEL:
                plot_size_trends(runs, sizes, rep, metric,
                                 folder / f'{metric}_by_train_size.png', only_model=model)
                count += 1
            for size in sizes:
                run = runs[size, model, rep]
                fig, ax = plt.subplots(figsize=(5.5, 5.4))
                plot_scatter(ax, run, size)
                fig.tight_layout()
                save_figure(fig, folder / f'n{size}' / 'actual_vs_predicted.png')
                count += 1
                plot_error_hist(run, size, folder / f'n{size}' / 'prediction_error_histogram.png')
                count += 1
            if 20000 in sizes:
                plot_rating_band_individual(runs[20000, model, rep],
                                            folder / 'n20000' / 'mae_by_rating_color.png')
                count += 1
        if 20000 in sizes:
            plot_scatter_grid(runs, 20000, rep, base / 'overview' / 'scatter_4models_n20000.png')
            plot_error_box(runs, 20000, rep, base / 'overview' / 'absolute_error_boxplot_n20000.png')
            rows = plot_rating_band_all(runs, 20000, rep,
                                        base / 'overview' / 'mae_by_rating_color_n20000.png')
            write_csv(base / 'mae_by_rating_color_n20000.csv', list(rows[0]), rows)
            count += 3
    print(f'\n[OK] Generated {count} PNG charts, separately in {out / "raw"} and {out / "ast"}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Plot C++ Rating regressions separately for Raw and AST, with fixed model colors.')
    parser.add_argument("--loss", choices=("mse", "mae", "huber"), default="mse",
                        help="Select a common Transformer objective for raw and AST runs")
    parser.add_argument('--source', default='.', help='Project root, outputs folder or analysis_results.zip')
    parser.add_argument('--out', default='figures/plots_cpp_regression_raw_ast_separate', help='Output directory')
    parser.add_argument('--sizes', type=int, nargs='+', default=list(SIZES), choices=list(SIZES))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sizes = tuple(sorted(set(args.sizes)))
        with DatasetSource(args.source, loss=args.loss) as src:
            runs = load_all(src, sizes)
        create_plots(runs, Path(args.out).expanduser().resolve(), sizes)
        return 0
    except (PlotError, ValueError, KeyError, OSError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
