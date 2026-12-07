"""PySpark feature pipeline: the same features as the Pandas path, for big batches.

OpenSanctions compares millions of candidate pairs during cross-referencing
(``zavod xref``), which is where a distributed batch job earns its keep.
Here the job reads ``pairs.jsonl``, computes every feature with a Python UDF
that calls the shared functions in :mod:`screener.features.core`, and writes
Parquet with the same columns as :func:`build_feature_frame`.

Needs Java 17+ and ``pip install -e '.[spark]'`` (or the ``spark`` Docker target).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from screener.features.core import FEATURE_NAMES, compute_features, is_missing
from screener.schema import Entity

if TYPE_CHECKING:  # pragma: no cover
    from pyspark.sql import DataFrame, SparkSession


def get_spark(app_name: str = "screener-features", master: str = "local[*]") -> "SparkSession":
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def _features_from_json(line: str) -> Optional[dict]:
    row = json.loads(line)
    feats = compute_features(Entity.from_dict(row["left"]), Entity.from_dict(row["right"]))
    # Spark has no NaN-vs-null distinction we want to rely on: send None.
    return {k: (None if is_missing(v) else float(v)) for k, v in feats.items()}


def build_feature_frame_spark(spark: "SparkSession", pairs_path: Path) -> "DataFrame":
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    feature_struct = T.StructType([T.StructField(n, T.DoubleType(), True) for n in FEATURE_NAMES])
    features_udf = F.udf(_features_from_json, feature_struct)

    meta_schema = T.StructType(
        [
            T.StructField("left", T.StructType([T.StructField("id", T.StringType())])),
            T.StructField("right", T.StructType([T.StructField("id", T.StringType())])),
            T.StructField("left_cluster", T.StringType()),
            T.StructField("right_cluster", T.StringType()),
            T.StructField("judgement", T.StringType()),
            T.StructField("user", T.StringType()),
        ]
    )
    raw = spark.read.text(str(pairs_path)).withColumnRenamed("value", "line")
    parsed = raw.withColumn("meta", F.from_json("line", meta_schema)).withColumn(
        "f", features_udf("line")
    )
    return parsed.select(
        F.col("meta.left.id").alias("left_id"),
        F.col("meta.right.id").alias("right_id"),
        F.col("meta.left_cluster").alias("left_cluster"),
        F.col("meta.right_cluster").alias("right_cluster"),
        F.col("meta.judgement").alias("judgement"),
        F.col("meta.user").alias("user"),
        *[F.col(f"f.{n}").alias(n) for n in FEATURE_NAMES],
        (F.col("meta.judgement") != F.lit("negative")).cast("int").alias("label"),
    )


def run_job(pairs_path: Path, out_path: Path, master: str = "local[*]") -> int:
    spark = get_spark(master=master)
    try:
        frame = build_feature_frame_spark(spark, pairs_path)
        frame.write.mode("overwrite").parquet(str(out_path))
        return frame.count()
    finally:
        spark.stop()
