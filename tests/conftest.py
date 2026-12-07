from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterator

import pytest

from screener.schema import Entity


def make(schema: str = "Person", **props) -> Entity:
    """Build an Entity from keyword properties: make(name="A", birthDate="1975")."""
    return Entity(id="test", schema=schema, properties={k: v for k, v in props.items()})


@pytest.fixture
def person():
    return make


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> Path:
    """A small generated dataset + trained model, shared by integration tests."""
    from screener.data.generate import run
    from screener.data.io import load_pairs, split_pairs
    from screener.features.pandas_features import build_feature_frame, write_features
    from screener.model.train import save, train

    root = tmp_path_factory.mktemp("workspace")
    data_dir = root / "data"
    model_dir = root / "model"
    run(data_dir / "raw", n_entities=300, seed=7)
    frame = build_feature_frame(load_pairs(data_dir / "raw" / "pairs.jsonl"))
    write_features(frame, data_dir / "features" / "pairs_features.parquet")
    train_df, test_df = split_pairs(frame, test_size=0.25, seed=7)
    save(train(train_df, test_df, params={"n_estimators": 60}), model_dir)
    return root


@pytest.fixture
def api_env(workspace: Path, monkeypatch) -> Iterator[Path]:
    monkeypatch.setenv("SCREENER_DATA_DIR", str(workspace / "data"))
    monkeypatch.setenv("SCREENER_MODEL_DIR", str(workspace / "model"))
    yield workspace


@pytest.fixture
def api_env_without_model(workspace: Path, tmp_path: Path, monkeypatch) -> Iterator[Path]:
    shutil.copytree(workspace / "data", tmp_path / "data")
    monkeypatch.setenv("SCREENER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SCREENER_MODEL_DIR", str(tmp_path / "no-model-here"))
    yield tmp_path
