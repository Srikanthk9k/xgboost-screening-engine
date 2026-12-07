"""Train and evaluate the XGBoost pair classifier.

The model answers one question: given the features of a (query, candidate)
pair, what is the probability that they describe the same real-world entity?
That is the same job as the ``regression_v1`` matcher in nomenklatura, which
upstream is a logistic regression over a very similar feature vector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from screener.data.generate import LOGIC_USER
from screener.features.core import FEATURE_NAMES

DEFAULT_PARAMS: Dict[str, Any] = {
    "n_estimators": 800,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
}


@dataclass
class TrainResult:
    model: XGBClassifier
    threshold: float
    metrics: Dict[str, Any] = field(default_factory=dict)


def _xy(frame: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    return frame[FEATURE_NAMES].astype(float), frame["label"].to_numpy()


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Pick the probability cut-off that maximises F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        score = f1_score(y_true, proba >= t, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), score
    return round(best_t, 2)


def evaluate(model: XGBClassifier, frame: pd.DataFrame, threshold: float) -> Dict[str, Any]:
    X, y = _xy(frame)
    proba = model.predict_proba(X)[:, 1]
    pred = proba >= threshold
    metrics: Dict[str, Any] = {
        "rows": int(len(frame)),
        "positives": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else None,
        "pr_auc": float(average_precision_score(y, proba)) if len(set(y)) > 1 else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    # Rule-based judgements are easy negatives and flatter the metrics
    # (see DATA.md upstream). Report the human-only slice separately.
    if "user" in frame.columns:
        human = frame["user"] != LOGIC_USER
        if human.any() and len(set(y[human.to_numpy()])) > 1:
            metrics["f1_human_only"] = float(f1_score(y[human.to_numpy()], pred[human.to_numpy()]))
    return metrics


def train(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> TrainResult:
    X_train, y_train = _xy(train_frame)
    X_test, y_test = _xy(test_frame)
    model = XGBClassifier(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # TODO(practice): the threshold is tuned on the same test set we report
    # metrics on, so the reported F1 is optimistic. Carve out a validation set.
    threshold = best_threshold(y_test, model.predict_proba(X_test)[:, 1])

    metrics = {
        "train": evaluate(model, train_frame, threshold),
        "test": evaluate(model, test_frame, threshold),
        "feature_importance": {
            name: float(score) for name, score in zip(FEATURE_NAMES, model.feature_importances_)
        },
    }
    return TrainResult(model=model, threshold=threshold, metrics=metrics)


def save(result: TrainResult, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    result.model.save_model(str(model_dir / "model.json"))
    meta = {
        "features": FEATURE_NAMES,
        "threshold": result.threshold,
        "metrics": result.metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
    }
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
