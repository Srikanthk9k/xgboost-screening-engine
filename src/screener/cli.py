"""Command line entry point: ``screener <command>`` or ``python -m screener <command>``.

screener generate          # synthetic sources.jsonl + pairs.jsonl
screener features          # Pandas feature pipeline -> parquet
screener features --spark  # same, with PySpark
screener train             # XGBoost model -> artifacts/model/
screener pipeline          # all of the above, in order
screener serve             # FastAPI on :8000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from screener.config import load_settings

log = logging.getLogger("screener")


def cmd_generate(args: argparse.Namespace) -> None:
    from screener.data.generate import run

    s = load_settings()
    counts = run(s.raw_dir, n_entities=args.n_entities or s.n_entities, seed=s.seed)
    log.info("generated %s", json.dumps(counts))


def cmd_features(args: argparse.Namespace) -> None:
    s = load_settings()
    if args.spark:
        from screener.features.spark_features import run_job

        out = s.features_path.with_suffix("").with_name("pairs_features_spark")
        n = run_job(s.pairs_path, out)
        log.info("spark: wrote %d rows to %s", n, out)
        return
    from screener.data.io import load_pairs
    from screener.features.pandas_features import build_feature_frame, write_features

    frame = build_feature_frame(load_pairs(s.pairs_path))
    write_features(frame, s.features_path)
    log.info("pandas: wrote %d rows to %s", len(frame), s.features_path)


def cmd_train(args: argparse.Namespace) -> None:
    import pandas as pd

    from screener.data.io import split_pairs
    from screener.model.train import save, train

    s = load_settings()
    frame = pd.read_parquet(s.features_path)
    train_df, test_df = split_pairs(frame, test_size=s.test_size, seed=s.seed)
    result = train(train_df, test_df, params=s.xgb_params)
    save(result, s.model_dir)
    log.info("threshold=%.2f test=%s", result.threshold, json.dumps(result.metrics["test"]))


def cmd_pipeline(args: argparse.Namespace) -> None:
    cmd_generate(args)
    cmd_features(args)
    cmd_train(args)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("screener.api.main:app", host=args.host, port=args.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="screener", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate synthetic data")
    gen.add_argument("--n-entities", type=int, default=None)
    gen.set_defaults(func=cmd_generate)

    feat = sub.add_parser("features", help="compute pair features")
    feat.add_argument("--spark", action="store_true", help="use the PySpark pipeline")
    feat.set_defaults(func=cmd_features)

    tr = sub.add_parser("train", help="train the XGBoost model")
    tr.set_defaults(func=cmd_train)

    pipe = sub.add_parser("pipeline", help="generate + features + train")
    pipe.add_argument("--n-entities", type=int, default=None)
    pipe.add_argument("--spark", action="store_true")
    pipe.set_defaults(func=cmd_pipeline)

    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
