"""Shared regression metrics and experiment plots."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

# AtCoder's eight rating colors: gray, brown, green, cyan, blue, yellow, orange, red.
COLOR_EDGES = [400, 800, 1200, 1600, 2000, 2400, 2800]


def color_accuracy(y_true, y_pred):
    """Percentage of predictions in the same AtCoder rating-color band."""
    return float(np.mean(np.digitize(y_true, COLOR_EDGES) ==
                         np.digitize(y_pred, COLOR_EDGES)) * 100)


def metrics(y_true, y_pred):
    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if len(actual) != len(predicted) or not len(actual):
        raise ValueError("Expected matching nonempty ratings and predictions")
    corr = None
    if len(actual) > 1 and np.std(actual) > 0 and np.std(predicted) > 0:
        corr = float(spearmanr(actual, predicted).statistic)
        if not np.isfinite(corr):
            corr = None
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "spearman": corr,
            "color_accuracy": color_accuracy(actual, predicted),
            "samples": len(actual)}


def write_history(output, rows):
    """Store one record per epoch (or one fit step for classical models)."""
    output = Path(output)
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_history(output, rows, *, loss_label="MSE"):
    """Save the requested accuracy and loss curves; classical models have one fit step."""
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for axis, train_key, valid_key, title, ylabel in (
        (axes[0], "train_loss", "valid_loss", "Loss", loss_label),
        (axes[1], "train_ac", "valid_ac", "AC (AtCoder color accuracy)", "Accuracy (%)"),
    ):
        for key, label in ((train_key, "Train"), (valid_key, "Validation")):
            if all(r.get(key) is not None for r in rows):
                axis.plot(x, [r[key] for r in rows], marker="o", label=label)
        axis.set(title=title, xlabel="Epoch" if len(rows) > 1 else "Fit step", ylabel=ylabel)
        axis.set_xticks(x)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(Path(output) / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_scatter(output, samples, predictions):
    """True vs predicted rating for unseen test users, with the ideal diagonal."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actual = np.array([s.rating for s in samples], dtype=float)
    pred = np.asarray(predictions, dtype=float)
    lower = min(actual.min(), pred.min())
    upper = max(actual.max(), pred.max())
    padding = max((upper - lower) * 0.05, 10)
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.scatter(actual, pred, alpha=0.5, s=15)
    ax.plot([lower - padding, upper + padding], [lower - padding, upper + padding],
            "--", color="gray", label="Ideal prediction")
    ax.set(xlabel="Actual AtCoder Rating", ylabel="Predicted AtCoder Rating",
           title="Actual vs predicted rating", xlim=(lower - padding, upper + padding),
           ylim=(lower - padding, upper + padding))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(Path(output) / "rating_scatter.png", dpi=150)
    plt.close(fig)


def save_results(output, samples, predictions, valid_metrics, experiment):
    if len(samples) != len(predictions):
        raise ValueError("Prediction count does not match test sample count")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("sample_id", "user_id", "label_value", "pred"))
        for sample, value in zip(samples, predictions):
            writer.writerow((sample.sample_id, sample.user, sample.rating, float(value)))
    report = {"validation": valid_metrics,
              "test": metrics([s.rating for s in samples], predictions),
              "experiment": experiment}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_scatter(output, samples, predictions)
    return report
