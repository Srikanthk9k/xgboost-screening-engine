"""Load a trained model and score (query, candidate) pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from xgboost import XGBClassifier

from screener.features.core import compute_features
from screener.schema import Entity


class ModelNotFound(FileNotFoundError):
    pass


@dataclass
class Scorer:
    model: XGBClassifier
    features: List[str]
    threshold: float
    version: str

    @classmethod
    def load(cls, model_dir: Path) -> "Scorer":
        model_path = Path(model_dir) / "model.json"
        meta_path = Path(model_dir) / "metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise ModelNotFound(f"No trained model in {model_dir}. Run `screener train` first.")
        model = XGBClassifier()
        model.load_model(str(model_path))
        meta = json.loads(meta_path.read_text())
        return cls(
            model=model,
            features=list(meta["features"]),
            threshold=float(meta["threshold"]),
            version=str(meta.get("model_version", "unknown")),
        )

    def feature_rows(self, pairs: Sequence[Tuple[Entity, Entity]]) -> List[Dict[str, float]]:
        return [compute_features(q, c) for q, c in pairs]

    def score_features(self, rows: List[Dict[str, float]]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        # Column order must be the training order recorded in metadata.json.
        missing = set(self.features) - set(rows[0])
        if missing:
            raise ValueError(f"feature rows lack model features: {sorted(missing)}")
        X = np.array([[row[name] for name in self.features] for row in rows], dtype=float)
        return self.model.predict_proba(X)[:, 1]

    def score(self, pairs: Sequence[Tuple[Entity, Entity]]) -> List[Dict[str, Any]]:
        rows = self.feature_rows(pairs)
        scores = self.score_features(rows)
        return [
            {"score": float(s), "match": bool(s >= self.threshold), "features": f}
            for s, f in zip(scores, rows)
        ]
