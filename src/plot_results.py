"""Plot saved learning curves and rating predictions without retraining.

Usage:
    python -m src.run plot --experiment codebert_raw
    python -m src.run plot --run-dir outputs/codebert_raw/<run_id> --save
    python -m src.plot_results outputs/codebert_raw/<run_id> --save --no-show
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def newest_run(outputs, experiment):
    """Find the latest run containing at least one result CSV."""
    root = Path(outputs) / experiment
    if not root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {root}")
    runs = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)
    for run in runs:
        if (run / "history.csv").exists() or (run / "predictions.csv").exists():
            return run
    raise FileNotFoundError(f"No saved results under: {root}")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def series(rows, key):
    """Numeric column, with absent/invalid entries converted to NaN."""
    result = []
    for row in rows:
        try:
            result.append(float(row.get(key, "")))
        except (TypeError, ValueError):
            result.append(np.nan)
    return np.asarray(result, dtype=float)


def plot_run(run_dir, *, save=False, show=True):
    """Display Loss/AC history and actual-vs-predicted rating for one run.

    Returns the generated matplotlib figures. Callers may close them if needed.
    """
    run = Path(run_dir)
    if not run.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run}")
    figures = []
    info_path = run / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    title = f"{info.get('experiment', run.parent.name)}  /  {run.name}"

    history = run / "history.csv"
    if history.exists():
        rows = read_csv(history)
        if rows:
            epochs = series(rows, "epoch")
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
            loss_unit = "MSE (standardized Rating)" if info.get("model") in ("bert", "codebert") else "MSE (Rating squared)"
            for ax, name, ylabel in ((axes[0], "loss", loss_unit),
                                     (axes[1], "ac", "AtCoder color accuracy (%)")):
                has_data = False
                for col, label in ((f"train_{name}", "Train"), (f"valid_{name}", "Validation")):
                    values = series(rows, col)
                    keep = np.isfinite(epochs) & np.isfinite(values)
                    if keep.any():
                        ax.plot(epochs[keep], values[keep], marker="o", label=label)
                        has_data = True
                ax.set(title="Loss" if name == "loss" else "AC (rating color match)",
                       xlabel="Epoch" if len(rows) > 1 else "Fit step", ylabel=ylabel)
                ax.grid(alpha=0.25)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if name == "ac":
                    ax.set_ylim(-5, 105)
                if has_data:
                    ax.legend()
                else:
                    ax.text(0.5, 0.5, "No history data", ha="center", va="center",
                            transform=ax.transAxes)
            fig.suptitle(f"Learning curves — {title}")
            figures.append(fig)
            if save:
                path = run / "view_learning_curves.png"
                fig.savefig(path, dpi=150)
                print(f"Saved: {path}")
        else:
            print(f"History is empty: {history}")
    else:
        print(f"No learning history: {history}")

    predictions = run / "predictions.csv"
    if predictions.exists():
        rows = read_csv(predictions)
        actual, predicted = series(rows, "label_value"), series(rows, "pred")
        keep = np.isfinite(actual) & np.isfinite(predicted)
        if keep.any():
            actual, predicted = actual[keep], predicted[keep]
            low = float(min(actual.min(), predicted.min()))
            high = float(max(actual.max(), predicted.max()))
            pad = max((high - low) * 0.05, 10.0)
            limits = (low - pad, high + pad)
            fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
            ax.scatter(actual, predicted, s=18, alpha=0.5, label="Predictions")
            ax.plot(limits, limits, "--", label="Ideal (y = x)")
            ax.set(xlim=limits, ylim=limits, aspect="equal",
                   xlabel="Actual Rating", ylabel="Predicted Rating",
                   title=f"Actual vs Predicted — {title}")
            ax.grid(alpha=0.25)
            mae = float(np.mean(np.abs(actual - predicted)))
            rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
            ax.text(0.03, 0.97, f"N = {len(actual):,}\nMAE = {mae:.1f}\nRMSE = {rmse:.1f}",
                    transform=ax.transAxes, va="top",
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})
            ax.legend(loc="lower right")
            figures.append(fig)
            if save:
                path = run / "view_rating_scatter.png"
                fig.savefig(path, dpi=150)
                print(f"Saved: {path}")
        else:
            print(f"No usable ratings in: {predictions}")
    else:
        print(f"No predictions (training may still be running): {predictions}")

    if not figures:
        raise ValueError(f"No plottable results in: {run}")
    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)
    return figures


def main():
    parser = argparse.ArgumentParser(description="Plot results saved by the experiment pipeline")
    parser.add_argument("run", type=Path, help="Run directory with history.csv/predictions.csv")
    parser.add_argument("--save", action="store_true", help="Also save figures as PNG")
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI windows")
    args = parser.parse_args()
    plot_run(args.run, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
