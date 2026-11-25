"""Reuse the same regression head and training routine as CodeBERT for fairness."""
from src.models.codebert.train import fit_predict as transformer_fit_predict


def fit_predict(train, valid, test, cfg, output):
    return transformer_fit_predict(
        train, valid, test,
        {**cfg, "pretrained": cfg.get("pretrained", "google-bert/bert-base-uncased")},
        output,
    )
