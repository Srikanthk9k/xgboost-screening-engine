"""Loading ``pairs.jsonl`` / ``sources.jsonl`` and splitting them for training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd

from screener.schema import Entity

LABELS = {"positive": 1, "negative": 0}


def read_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_sources(path: Path) -> List[Entity]:
    return [Entity.from_dict(row) for row in read_jsonl(path)]


def load_pairs(path: Path) -> pd.DataFrame:
    """Load judgement pairs into a DataFrame with a binary ``label`` column.

    The ``left`` / ``right`` columns keep the raw entity dicts; the feature
    pipelines turn them into :class:`screener.schema.Entity` objects.
    """
    df = pd.DataFrame(list(read_jsonl(path)))
    required = {"left", "right", "judgement", "left_cluster", "right_cluster"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"pairs file is missing columns: {sorted(missing)}")
    # TODO(practice): DATA.md in opensanctions/contrib/matcher_training says the
    # handling of "unsure" is an explicit consumer decision. Here it is silently
    # folded into the negative class. Decide: drop, map, or down-weight?
    df["label"] = (df["judgement"] == "positive").astype(int)
    return df


def split_pairs(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split judgement pairs into train and test sets.

    The same real-world entity appears in many rows (every pair of its source
    records, plus every negative it was compared against).

    Assign whole clusters to train or test, keep rows whose two sides fall in the
    same partition and drop the cross-partition rows (see DATA.md upstream).
    """
    clusters = sorted(set(df["left_cluster"]) | set(df["right_cluster"]))
    rng = np.random.default_rng(seed)
    n_test = int(round(len(clusters) * test_size))
    test_clusters = set(rng.choice(clusters, size=n_test, replace=False))
    left_test = df["left_cluster"].isin(test_clusters)
    right_test = df["right_cluster"].isin(test_clusters)
    train, test = df[~left_test & ~right_test], df[left_test & right_test]
    return train.reset_index(drop=True), test.reset_index(drop=True)
