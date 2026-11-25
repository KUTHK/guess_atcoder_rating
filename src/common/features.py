"""Fit feature extractors ONLY on the training split to prevent leakage."""
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocess import represent


def vectorize(train, valid, test, cfg):
    name = cfg.get("features", "tfidf")
    if name in ("tfidf", "ast_tokens"):
        extractor = TfidfVectorizer(max_features=cfg.get("max_features", 20000),
                                    token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    elif name == "ast_statistics":
        extractor = DictVectorizer(sparse=False)
    else:
        raise ValueError(f"Unsupported classical feature type: {name}")
    train_x = extractor.fit_transform([represent(s, cfg) for s in train])
    valid_x = extractor.transform([represent(s, cfg) for s in valid])
    test_x = extractor.transform([represent(s, cfg) for s in test])
    return extractor, train_x, valid_x, test_x
