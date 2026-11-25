"""AST-statistic MLP with fixed epochs, no early stopping and per-epoch history."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.features import vectorize
from src.common.metrics import metrics, plot_history, write_history


def fit_predict(train, valid, test, cfg, output):
    import joblib

    extractor, x_train, x_valid, x_test = vectorize(train, valid, test, cfg)
    train_y = np.array([s.rating for s in train], dtype=float)
    valid_y = np.array([s.rating for s in valid], dtype=float)
    epochs = int(cfg.get("epochs", cfg.get("iterations", 25)))
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=1, warm_start=True,
            early_stopping=False, batch_size=min(int(cfg.get("batch_size", 64)), len(train)),
            random_state=int(cfg.get("seed", 42)),
        ),
    )
    history = []
    best_mae, best_metrics = float("inf"), None
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    print(f"AST MLP: {epochs} epochs (early stopping disabled)", flush=True)

    for epoch in range(1, epochs + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # max_iter=1 by design
            model.fit(x_train, train_y)
        p_train, p_valid = model.predict(x_train), model.predict(x_valid)
        score = metrics(valid_y, p_valid)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean((train_y - p_train) ** 2)),
            "valid_loss": float(np.mean((valid_y - p_valid) ** 2)),
            "train_ac": metrics(train_y, p_train)["color_accuracy"],
            "valid_ac": score["color_accuracy"],
            "valid_mae": score["mae"],
            "valid_rmse": score["rmse"],
            "valid_spearman": score["spearman"],
        })
        saved = {"features": extractor, "model": model, "config": cfg, "epoch": epoch}
        joblib.dump(saved, checkpoint_dir / f"epoch_{epoch:03d}.joblib")
        if score["mae"] < best_mae:
            best_mae, best_metrics = score["mae"], score
            joblib.dump(saved, output / "model.joblib")
            (output / "best_epoch.txt").write_text(str(epoch), encoding="utf-8")
        write_history(output, history)
        print(f"AST MLP epoch {epoch}/{epochs}: validation MAE={score['mae']:.1f}", flush=True)

    plot_history(output, history)
    saved_best = joblib.load(output / "model.joblib")
    return saved_best["model"].predict(x_test), best_metrics
