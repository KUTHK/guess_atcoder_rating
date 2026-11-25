"""Constant-mean baseline: all other models should beat this."""
import json
import numpy as np
from src.common.reporting import save_fit_history


def fit_predict(train, valid, test, cfg, output):
    mean = float(np.mean([sample.rating for sample in train]))
    (output / "model.json").write_text(json.dumps({"train_mean": mean}), encoding="utf-8")
    val_metrics = save_fit_history(output, train, np.full(len(train), mean),
                                   valid, np.full(len(valid), mean))
    return np.full(len(test), mean), val_metrics
