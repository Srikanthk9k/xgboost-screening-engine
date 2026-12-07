"""Settings, read from ``configs/config.yaml`` and overridable by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model_dir: Path
    n_entities: int
    seed: int
    test_size: float
    candidate_limit: int
    xgb_params: Dict[str, Any]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def features_path(self) -> Path:
        return self.data_dir / "features" / "pairs_features.parquet"

    @property
    def sources_path(self) -> Path:
        return self.raw_dir / "sources.jsonl"

    @property
    def pairs_path(self) -> Path:
        return self.raw_dir / "pairs.jsonl"


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    cfg: Dict[str, Any] = {}
    config_path = Path(os.environ.get("SCREENER_CONFIG", str(path)))
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text()) or {}
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    api = cfg.get("api", {})
    return Settings(
        data_dir=Path(os.environ.get("SCREENER_DATA_DIR", data.get("dir", PROJECT_ROOT / "data"))),
        model_dir=Path(
            os.environ.get(
                "SCREENER_MODEL_DIR", model.get("dir", PROJECT_ROOT / "artifacts" / "model")
            )
        ),
        n_entities=int(os.environ.get("SCREENER_N_ENTITIES", data.get("n_entities", 1500))),
        seed=int(data.get("seed", 42)),
        test_size=float(model.get("test_size", 0.2)),
        candidate_limit=int(api.get("candidate_limit", 30)),
        xgb_params=dict(model.get("xgb_params", {})),
    )
