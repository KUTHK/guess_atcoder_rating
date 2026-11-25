"""Ridge regression baseline for TF-IDF or AST-derived numerical features."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.common.features import vectorize
from src.common.reporting import save_fit_history


def fit_predict(train, valid, test, cfg, output):
    import joblib
    extractor, x_train, x_valid, x_test = vectorize(train, valid, test, cfg)
    model = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=cfg.get("alpha", 10.0)))
    model.fit(x_train, [s.rating for s in train])
    joblib.dump({"features": extractor, "model": model, "config": cfg}, output / "model.joblib")
    val_pred = model.predict(x_valid)
    val_metrics = save_fit_history(output, train, model.predict(x_train), valid, val_pred)
    return model.predict(x_test), val_metrics
