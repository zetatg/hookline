"""Training, evaluation, export and scoring for the URL classifier.

The deployed model is a logistic regression: it is small, fast and fully
explainable (each feature's push toward "phishing" is coef * scaled value),
which is what the browser demo shows. A gradient-boosting model is trained
alongside as a benchmark so the README can report what the simpler model
gives up.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np

from .features import FEATURE_NAMES, extract

# Long-tailed counts get log1p so a 2,000-char URL doesn't dominate.
LOG_FEATURES = (
    "url_length", "host_length", "path_length", "query_length", "special_chars",
    "query_params", "path_depth", "longest_token", "percent_encoded",
)


def featurize(urls) -> np.ndarray:
    X = np.array([extract(u) for u in urls], dtype=float)
    for i, name in enumerate(FEATURE_NAMES):
        if name in LOG_FEATURES:
            X[:, i] = np.log1p(X[:, i])
    return X


def train(urls, labels, test_size: float = 0.2, seed: int = 42, benchmark: bool = True) -> tuple[dict, dict]:
    """Fit the model. Returns (exportable model dict, metrics dict)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(labels, dtype=int)
    X = featurize(urls)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

    scaler = StandardScaler().fit(X_tr)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)  # constant features
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit((X_tr - scaler.mean_) / scale, y_tr)

    def report(name, proba):
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        return {
            "model": name,
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "precision": round(precision_score(y_te, pred, zero_division=0), 4),
            "recall": round(recall_score(y_te, pred, zero_division=0), 4),
            "f1": round(f1_score(y_te, pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_te, proba), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    results = [report("logistic_regression", clf.predict_proba((X_te - scaler.mean_) / scale)[:, 1])]
    if benchmark:
        gb = HistGradientBoostingClassifier(random_state=seed).fit(X_tr, y_tr)
        results.append(report("gradient_boosting (benchmark)", gb.predict_proba(X_te)[:, 1]))

    model = {
        "format": "hookline-logreg-v1",
        "feature_names": list(FEATURE_NAMES),
        "log_features": list(LOG_FEATURES),
        "mean": [round(float(v), 8) for v in scaler.mean_],
        "scale": [round(float(v), 8) for v in scale],
        "coef": [round(float(v), 8) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "train_size": int(len(y_tr)),
        "test_size": int(len(y_te)),
        "phishing_share": round(float(y.mean()), 4),
        "metrics": results[0],
    }
    metrics = {"results": results, "n_urls": int(len(y))}
    return model, metrics


def score(model: dict, url: str) -> dict:
    """Probability of phishing plus each feature's contribution (same maths as docs/features.js)."""
    raw = extract(url)
    contributions = []
    for i, name in enumerate(model["feature_names"]):
        x = math.log1p(raw[i]) if name in model["log_features"] else raw[i]
        z = (x - model["mean"][i]) / model["scale"][i]
        contributions.append({"name": name, "value": raw[i], "z": z, "weight": model["coef"][i] * z})
    logit = model["intercept"] + sum(c["weight"] for c in contributions)
    return {"probability": 1 / (1 + math.exp(-logit)), "contributions": contributions}


def save(model: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(model, fh, indent=1)


def load(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        model = json.load(fh)
    if model.get("format") != "hookline-logreg-v1" or model.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("model.json doesn't match this version's features; retrain with train.py")
    return model
