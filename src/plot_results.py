"""Plot saved learning curves and rating predictions without retraining.

Usage:
    python -m src.run plot --experiment codebert_raw
    python -m src.run plot --run-dir outputs/codebert_raw/<run_id> --save
    python -m src.plot_results outputs/codebert_raw/<run_id> --save --no-show
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


from src.experiment_index import read_json, regression_runs, run_time


def newest_run(outputs, experiment, *, for_prediction=False):
    """Use run timestamps across layouts. Permit live plots while training."""
    root = Path(outputs) / experiment
    candidates = []
    for run, info in regression_runs(outputs, experiment):
        if info.get("status") == "failed":
            continue
        if for_prediction:
            if info.get("status") != "completed" or not info.get("training_config"):
                continue
        elif not any((run / name).is_file() for name in ("history.csv", "predictions.csv")):
            continue
        candidates.append((run_time(run, info), run))
    if not for_prediction and root.is_dir():
        for run in root.iterdir():
            if (not (run / "run_info.json").exists() and not (run / "metadata.json").exists()
                    and any((run / f).is_file() for f in ("history.csv", "predictions.csv"))):
                candidates.append((run_time(run, {}), run))
    if candidates:
        return max(candidates)[1]
    raise FileNotFoundError(f"No saved results for {experiment} under {outputs}")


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
    info = read_json(run / "metadata.json") or read_json(info_path)
    title = f"{info.get('experiment', run.parent.name)}  /  {run.name}"

    history = run / "history.csv"
    if history.exists():
        rows = read_csv(history)
        if rows:
            epochs = series(rows, "epoch")
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
            loss_name = info.get("loss", "mse").upper()
            loss_unit = (f"{loss_name} (standardized Rating)"
                         if info.get("model") in ("bert", "codebert")
                         else "MSE (Rating squared)")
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
