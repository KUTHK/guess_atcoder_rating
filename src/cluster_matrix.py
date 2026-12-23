"""Plot AtCoder rating-color x cluster matrices from saved clustering assignments.

No code re-reading, new clustering or neural-network inference is necessary.

    python -m src.cluster_matrix
    python -m src.cluster_matrix --run-dir outputs/clustering/2026... --models ast

For k=8, additionally align cluster IDs to the eight rating colors using TRAIN
labels only, then evaluate a labeled confusion matrix on TEST. The alignment
is post-hoc supervised labeling, not part of K-means fitting.
"""
import argparse
from src.common.studies import members, study_path
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

COLORS = ("Gray", "Brown", "Green", "Cyan", "Blue", "Yellow", "Orange", "Red")
SPLITS = ("train", "valid", "test")


def color_ids(ratings):
    """Convert numeric AtCoder ratings to color classes 0..7."""
    values = np.asarray(ratings, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Rating column has NaN or infinite values")
    return np.clip(np.floor(values / 400).astype(int), 0, 7)


def counts_table(actual_color, cluster, k):
    """Rows are actual color classes; columns are arbitrary cluster numbers."""
    actual_color = np.asarray(actual_color, dtype=int)
    cluster = np.asarray(cluster, dtype=int)
    if len(actual_color) != len(cluster):
        raise ValueError("Different lengths: actual colors and clusters")
    if np.any((actual_color < 0) | (actual_color > 7)):
        raise ValueError("Actual colors must be in 0..7")
    if np.any((cluster < 0) | (cluster >= k)):
        raise ValueError(f"Cluster IDs must be in 0..{k - 1}")
    matrix = np.zeros((8, k), dtype=int)
    np.add.at(matrix, (actual_color, cluster), 1)
    return matrix


def row_percent(matrix):
    row_totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix * 100.0, row_totals, out=np.zeros_like(matrix, dtype=float),
                     where=row_totals > 0)


def plot_pair(counts, out_path, xlabel, title, xlabels):
    """Raw counts (left) and actual-color-normalized percentages (right)."""
    pct = row_percent(counts)
    k = counts.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(max(13, k * 1.22), 6.1),
                             layout="constrained")
    for ax, data, cmap, subtitle, label, fmt in (
        (axes[0], counts, "Blues", "Counts", "Submissions", "d"),
        (axes[1], pct, "YlGnBu", "Row-normalized", "% of actual color", ".1f"),
    ):
        im = ax.imshow(data, cmap=cmap, aspect="auto", interpolation="nearest",
                       vmin=0, vmax=(100 if label.startswith("%") else None))
        ax.set_xticks(np.arange(k), labels=xlabels)
        ax.set_yticks(range(8), labels=COLORS)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Actual rating color")
        ax.set_title(subtitle)
        ax.tick_params(axis="x", labelrotation=45)
        # Label counts and percentages explicitly; blank cells stay visually quiet.
        for i in range(8):
            for j in range(k):
                value = data[i, j]
                text = f"{int(value)}" if fmt == "d" else f"{value:.1f}%"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                        color="white" if value > (0.6 * (np.max(data) or 1)) else "black")
        fig.colorbar(im, ax=ax, shrink=0.83, label=label)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _subset(df, k, split):
    selected = df.loc[(df["k"] == k) & (df["split"] == split)]
    if selected.empty:
        raise ValueError(f"No {split} assignments for k={k}")
    return selected


def save_one(df, out_dir, k):
    """Save unlabeled contingency matrices, and a TRAIN-aligned 8-color CM if k=8."""
    train, test = _subset(df, k, "train"), _subset(df, k, "test")
    test_actual = color_ids(test["rating"])
    test_clusters = test["cluster"].to_numpy(dtype=int)
    test_counts = counts_table(test_actual, test_clusters, k)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xcols = [f"Cluster {j}" for j in range(k)]
    pd.DataFrame(test_counts, index=COLORS, columns=xcols).to_csv(
        out_dir / f"cluster_color_counts_k{k}.csv", encoding="utf-8-sig", index_label="Actual color")
    pd.DataFrame(row_percent(test_counts), index=COLORS, columns=xcols).to_csv(
        out_dir / f"cluster_color_row_percent_k{k}.csv", encoding="utf-8-sig", index_label="Actual color")
    plot_pair(test_counts, out_dir / f"confusion_matrix_k{k}.png", "Cluster ID (not a color)",
              f"Actual rating color × cluster (test, k={k}; unaligned)",
              [str(j) for j in range(k)])
    files = [f"confusion_matrix_k{k}.png"]

    if k == 8:
        train_counts = counts_table(color_ids(train["rating"]),
                                    train["cluster"].to_numpy(dtype=int), 8)
        # Hungarian match: pairs *TRAIN* cluster IDs with color labels, maximizing
        # training agreement. Never use Test ratings to choose this mapping.
        color_index, cluster_index = linear_sum_assignment(-train_counts)
        mapping = {int(cluster): int(color) for color, cluster in zip(color_index, cluster_index)}
        predicted_color = np.asarray([mapping[int(c)] for c in test_clusters], dtype=int)
        aligned = counts_table(test_actual, predicted_color, 8)
        pd.DataFrame(aligned, index=COLORS, columns=COLORS).to_csv(
            out_dir / "aligned_confusion_matrix_k8.csv", encoding="utf-8-sig",
            index_label="Actual color")
        plot_pair(aligned, out_dir / "aligned_confusion_matrix_k8.png",
                  "Mapped predicted color (train mapping)",
                  "Train-aligned cluster → color confusion matrix (test)", COLORS)
        pd.DataFrame([{"cluster": cluster, "mapped_color_id": mapping[cluster],
                       "mapped_color": COLORS[mapping[cluster]]}
                      for cluster in sorted(mapping)]).to_csv(
            out_dir / "cluster_to_color_k8.csv", encoding="utf-8-sig", index=False)
        accuracy = float(np.mean(test_actual == predicted_color))
        (out_dir / "aligned_confusion_matrix_k8_info.json").write_text(json.dumps({
            "mapping_fitted_on": "train", "matrix_evaluated_on": "test",
            "test_accuracy": accuracy, "test_samples": int(len(test)),
            "note": "Color names were assigned post hoc using TRAIN ratings. "
                    "K-means itself did not use ratings; this is a supervised diagnostic, "
                    "not an unsupervised clustering accuracy."
        }, indent=2), encoding="utf-8")
        files += ["aligned_confusion_matrix_k8.png"]
    return files


def save_from_assignments(assignments_file, out_dir=None, ks=None):
    file = Path(assignments_file)
    if not file.is_file():
        raise FileNotFoundError(f"Clustering assignments not found: {file}")
    df = pd.read_csv(file, encoding="utf-8-sig")
    mandatory = {"split", "k", "cluster", "rating"}
    if not mandatory.issubset(df.columns):
        raise ValueError(f"Missing assignment columns: {sorted(mandatory - set(df.columns))}")
    df["k"] = pd.to_numeric(df["k"], errors="raise").astype(int)
    df["cluster"] = pd.to_numeric(df["cluster"], errors="raise").astype(int)
    output = Path(out_dir) if out_dir else file.parent
    ks = sorted(df["k"].unique()) if ks is None else list(ks)
    generated = []
    for k in ks:
        generated.extend(save_one(df, output, int(k)))
    return generated


def newest_clustering(root):
    candidates = [p for base in (root, root.parent / "comparisons" / "clustering")
                  for p in base.glob("*") if p.is_dir()]
    for candidate in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        if list(candidate.glob("*/assignments.csv")) or any(
                (study_path(candidate, k) / "assignments.csv").is_file() for k in members(candidate)):
            return candidate
    raise FileNotFoundError(f"No assignments.csv found in {root}; run src.cluster first")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot cluster × Rating-color confusion heatmaps")
    parser.add_argument("--run-dir", help="outputs/clustering/<run-id>, defaults to latest")
    parser.add_argument("--models", nargs="+", help="Only these model directories (tfidf, ast, bert, codebert)")
    parser.add_argument("--k", nargs="+", type=int, help="Only these cluster counts, e.g. 8")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    directory = Path(args.run_dir).resolve() if args.run_dir else newest_clustering(root / "outputs" / "clustering")
    models = args.models or list(members(directory)) or [p.name for p in sorted(directory.iterdir())
                             if p.is_dir() and (p / "assignments.csv").is_file()]
    if not models:
        raise FileNotFoundError(f"No model assignments.csv found in {directory}")
    for model in models:
        model_dir = study_path(directory, model)
        generated = save_from_assignments(model_dir / "assignments.csv", ks=args.k)
        for filename in generated:
            print(f"Saved: {model_dir / filename}", flush=True)
    return directory


if __name__ == "__main__":
    main()
