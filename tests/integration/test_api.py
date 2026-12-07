import json

import pytest
from fastapi.testclient import TestClient

from screener.api.main import app

pytestmark = pytest.mark.integration


@pytest.fixture
def client(api_env):
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _first_source(workspace):
    with (workspace / "data" / "raw" / "sources.jsonl").open() as fh:
        return json.loads(fh.readline())


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_readyz_when_ready(client):
    body = client.get("/readyz").json()
    assert body["model_loaded"] is True
    assert body["index_size"] > 0


def test_readyz_without_model_is_not_ready(api_env_without_model):
    with TestClient(app) as c:
        resp = c.get("/readyz")
    assert resp.status_code == 503


def test_match_finds_the_listed_entity(client, api_env):
    src = _first_source(api_env)
    body = {"queries": {"q1": {"schema": src["schema"], "properties": src["properties"]}}}
    resp = client.post("/match", json=body)
    assert resp.status_code == 200, resp.text
    results = resp.json()["responses"]["q1"]["results"]
    assert results[0]["id"] == src["id"]
    assert results[0]["match"] is True


def test_match_explain_returns_features(client, api_env):
    src = _first_source(api_env)
    body = {
        "queries": {"q": {"schema": src["schema"], "properties": src["properties"]}},
        "explain": True,
        "limit": 1,
    }
    result = client.post("/match", json=body).json()["responses"]["q"]["results"][0]
    assert "name_match" in result["features"]


@pytest.mark.parametrize(
    "query",
    [
        {"schema": "Spaceship", "properties": {"name": ["X"]}},
        {"schema": "Person", "properties": {"birthDate": ["1975"]}},
        {"schema": "Person", "properties": {"name": ["  "]}},
        {"schema": "Person", "properties": {"name": ["X"], "favouriteColour": ["red"]}},
        {"schema": "Person", "properties": {"name": ["X"], "birthDate": ["12/03/75"]}},
        {"schema": "Person", "properties": {"name": ["X"], "birthDate": ["1975-13-45"]}},
    ],
)
def test_match_rejects_invalid_queries(client, query):
    resp = client.post("/match", json={"queries": {"q": query}})
    assert resp.status_code == 422, resp.text


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_match_rejects_out_of_range_threshold(client, threshold):
    body = {
        "queries": {"q": {"schema": "Person", "properties": {"name": ["X"]}}},
        "threshold": threshold,
    }
    assert client.post("/match", json=body).status_code == 422


def test_match_company_named_only_by_legal_form(client):
    body = {
        "queries": {
            "q": {
                "schema": "Company",
                "properties": {"name": ["Global Trading LLC"], "alias": ["LLC"]},
            }
        }
    }
    resp = client.post("/match", json=body)
    assert resp.status_code == 200, resp.text


def test_score_pair(client):
    body = {
        "left": {
            "schema": "Person",
            "properties": {"name": ["Sergei Ivanov"], "birthDate": ["1975-03-12"]},
        },
        "right": {
            "schema": "Person",
            "properties": {"name": ["Sergey IVANOV"], "birthDate": ["1975"]},
        },
    }
    resp = client.post("/score-pair", json=body)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["score"] <= 1.0
