"""Store a one-step training summary for models with no epoch-based training."""
import numpy as np
from .metrics import metrics, plot_history, write_history


def save_fit_history(output, train, pred_train, valid, pred_valid):
    train_y = np.asarray([s.rating for s in train])
    valid_y = np.asarray([s.rating for s in valid])
    train_metrics, valid_metrics = metrics(train_y, pred_train), metrics(valid_y, pred_valid)
    # A single fit call is NOT an epoch; no iterative learning curve exists here.
    row = {"epoch": 1,
           "train_loss": float(np.mean((train_y - pred_train) ** 2)),
           "valid_loss": float(np.mean((valid_y - pred_valid) ** 2)),
           "train_ac": train_metrics["color_accuracy"],
           "valid_ac": valid_metrics["color_accuracy"],
           "valid_mae": valid_metrics["mae"]}
    write_history(output, [row])
    plot_history(output, [row], loss_label="MSE (Rating squared)")
    return valid_metrics
