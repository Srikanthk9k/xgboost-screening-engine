"""FastAPI service: real-time screening against the synthetic sanctions list.

uvicorn screener.api.main:app --reload
curl -s localhost:8000/match -H 'content-type: application/json' -d @examples/match.json
"""

from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, Request

from screener import __version__
from screener.api.schemas import (
    EntityQuery,
    MatchRequest,
    MatchResponse,
    MatchResult,
    PairRequest,
    PairResponse,
    QueryResponse,
)
from screener.config import load_settings
from screener.data.io import load_sources
from screener.index import BlockingIndex
from screener.model.predict import ModelNotFound, Scorer
from screener.schema import Entity

log = logging.getLogger("screener.api")


def _to_entity(query: EntityQuery, entity_id: str = "query") -> Entity:
    return Entity(id=entity_id, schema=query.schema_, properties=query.properties)


def _clean(features: Dict[str, float]) -> Dict[str, Optional[float]]:
    """JSON has no NaN: send missing features as null."""
    return {k: (None if (v is None or math.isnan(v)) else v) for k, v in features.items()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    app.state.settings = settings
    app.state.scorer = None
    app.state.index = None
    try:
        app.state.scorer = Scorer.load(settings.model_dir)
    except ModelNotFound as exc:
        log.warning("%s", exc)
    if settings.sources_path.exists():
        app.state.index = BlockingIndex(load_sources(settings.sources_path))
        log.info("indexed %d list entries", len(app.state.index))
    else:
        log.warning("no sources at %s; run `screener generate`", settings.sources_path)
    yield


app = FastAPI(
    title="screener",
    version=__version__,
    description="XGBoost entity screening, modelled on OpenSanctions / yente.",
    lifespan=lifespan,
)


@app.get("/healthz")
def healthz() -> Dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz(request: Request) -> Dict[str, object]:
    """Readiness: can this instance serve /match?"""
    state = request.app.state
    if state.scorer is None or state.index is None:
        raise HTTPException(status_code=503, detail="model or index not loaded")
    return {
        "status": "ok",
        "model_loaded": state.scorer is not None,
        "index_size": len(state.index) if state.index is not None else 0,
    }


@app.get("/model")
def model_info(request: Request) -> Dict[str, object]:
    scorer: Optional[Scorer] = request.app.state.scorer
    if scorer is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"version": scorer.version, "threshold": scorer.threshold, "features": scorer.features}


@app.post("/match", response_model=MatchResponse, response_model_by_alias=True)
def match(body: MatchRequest, request: Request) -> MatchResponse:
    scorer: Optional[Scorer] = request.app.state.scorer
    index: Optional[BlockingIndex] = request.app.state.index
    if scorer is None or index is None:
        raise HTTPException(status_code=503, detail="model or index not loaded")
    threshold = scorer.threshold if body.threshold is None else body.threshold

    responses: Dict[str, QueryResponse] = {}
    for key, query in body.queries.items():
        entity = _to_entity(query, key)
        candidates = index.candidates(entity, limit=request.app.state.settings.candidate_limit)
        scored = scorer.score([(entity, cand) for cand, _ in candidates])
        results = []
        for (cand, _), res in zip(candidates, scored):
            results.append(
                MatchResult(
                    id=cand.id,
                    caption=cand.caption,
                    schema=cand.schema,
                    datasets=cand.datasets,
                    score=round(res["score"], 4),
                    match=res["score"] >= threshold,
                    features=_clean(res["features"]) if body.explain else None,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        responses[key] = QueryResponse(results=results[: body.limit], total=len(results))
    return MatchResponse(responses=responses, model_version=scorer.version, threshold=threshold)


@app.post("/score-pair", response_model=PairResponse)
def score_pair(body: PairRequest, request: Request) -> PairResponse:
    scorer: Optional[Scorer] = request.app.state.scorer
    if scorer is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    res = scorer.score([(_to_entity(body.left, "left"), _to_entity(body.right, "right"))])[0]
    return PairResponse(score=res["score"], match=res["match"], features=_clean(res["features"]))
