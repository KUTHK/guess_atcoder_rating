"""Random Forest baseline: same shared features and splits as other models."""
from sklearn.ensemble import RandomForestRegressor
from src.common.features import vectorize
from src.common.reporting import save_fit_history


def fit_predict(train, valid, test, cfg, output):
    import joblib
    extractor, x_train, x_valid, x_test = vectorize(train, valid, test, cfg)
    model = RandomForestRegressor(n_estimators=cfg.get("trees", 200),
                                  min_samples_leaf=cfg.get("min_samples_leaf", 2),
                                  random_state=cfg.get("seed", 42), n_jobs=-1)
    model.fit(x_train, [s.rating for s in train])
    joblib.dump({"features": extractor, "model": model, "config": cfg}, output / "model.joblib")
    val_pred = model.predict(x_valid)
    val_metrics = save_fit_history(output, train, model.predict(x_train), valid, val_pred)
    return model.predict(x_test), val_metrics
