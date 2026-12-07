"""The Spark and Pandas pipelines must produce identical training tables.

Skipped unless PySpark and a Java runtime are available (use the Docker
``spark`` target, or ``make test-spark``).
"""

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from screener.features.core import FEATURE_NAMES

pytestmark = [pytest.mark.integration, pytest.mark.spark]


def _java_ok() -> bool:
    if shutil.which("java") is None:
        return False
    return subprocess.run(["java", "-version"], capture_output=True).returncode == 0


pyspark = pytest.importorskip("pyspark")
if not _java_ok():
    pytest.skip("no Java runtime", allow_module_level=True)


@pytest.fixture(scope="module")
def spark():
    from screener.features.spark_features import get_spark

    session = get_spark(master="local[2]")
    yield session
    session.stop()


def test_spark_matches_pandas(spark, workspace):
    from screener.features.spark_features import build_feature_frame_spark

    pairs_path = workspace / "data" / "raw" / "pairs.jsonl"
    sdf = build_feature_frame_spark(spark, pairs_path).toPandas()
    pdf = pd.read_parquet(workspace / "data" / "features" / "pairs_features.parquet")

    key = ["left_id", "right_id"]
    merged = pdf.merge(sdf, on=key, suffixes=("_pd", "_sp"))
    assert len(merged) == len(pdf)
    for name in FEATURE_NAMES:
        np.testing.assert_allclose(
            merged[f"{name}_pd"].astype(float),
            merged[f"{name}_sp"].astype(float),
            equal_nan=True,
            err_msg=name,
        )
    assert (merged["label_pd"] == merged["label_sp"]).all(), "labels differ between pipelines"
