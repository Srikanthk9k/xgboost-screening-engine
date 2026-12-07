"""Pandas feature pipeline: judgement pairs -> feature matrix.

Good for local runs and for the API, which scores a handful of pairs at a time.
For the full batch job see :mod:`screener.features.spark_features`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from screener.features.core import FEATURE_NAMES, compute_features
from screener.schema import Entity

META_COLUMNS = ["left_id", "right_id", "left_cluster", "right_cluster", "judgement", "user"]


def pair_features(left: Dict, right: Dict) -> Dict[str, float]:
    return compute_features(Entity.from_dict(left), Entity.from_dict(right))


def build_feature_frame(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per pair: metadata columns, the features, and ``label``."""
    rows: List[Dict] = []
    for record in pairs.itertuples(index=False):
        feats = pair_features(record.left, record.right)
        row = {
            "left_id": record.left.get("id"),
            "right_id": record.right.get("id"),
            "left_cluster": record.left_cluster,
            "right_cluster": record.right_cluster,
            "judgement": record.judgement,
            "user": getattr(record, "user", None),
        }
        row.update(feats)
        if "label" in pairs.columns:
            row["label"] = record.label
        rows.append(row)
    frame = pd.DataFrame(rows)
    ordered = [c for c in META_COLUMNS if c in frame.columns] + FEATURE_NAMES
    if "label" in frame.columns:
        ordered.append("label")
    return frame[ordered]


def write_features(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
