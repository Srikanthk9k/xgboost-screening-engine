import json

import numpy as np
import pandas as pd
import pytest

from screener.features.core import FEATURE_NAMES
from screener.model.predict import ModelNotFound, Scorer

pytestmark = pytest.mark.integration


def test_pipeline_produces_model_files(workspace):
    meta = json.loads((workspace / "model" / "metadata.json").read_text())
    assert meta["features"] == FEATURE_NAMES
    assert 0.0 < meta["threshold"] < 1.0
    assert meta["metrics"]["test"]["roc_auc"] > 0.9


def test_scorer_missing_model(tmp_path):
    with pytest.raises(ModelNotFound):
        Scorer.load(tmp_path)


def test_serving_matches_training(workspace):
    """Training/serving skew check: the API's scorer must reproduce the model's
    own predictions on the training feature table."""
    scorer = Scorer.load(workspace / "model")
    frame = pd.read_parquet(workspace / "data" / "features" / "pairs_features.parquet").head(200)
    expected = scorer.model.predict_proba(frame[FEATURE_NAMES].astype(float))[:, 1]
    rows = frame[FEATURE_NAMES].to_dict(orient="records")
    actual = scorer.score_features(rows)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
