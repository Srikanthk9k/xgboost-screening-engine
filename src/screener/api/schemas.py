"""Request and response models for the screening API.

The request shape copies yente's ``POST /match/{dataset}``: a batch of named
queries, each an FtM-style entity with a schema and list-valued properties.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from screener.normalize import parse_date
from screener.schema import ALL_PROPS, MATCHABLE

_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


class EntityQuery(BaseModel):
    schema_: str = Field(..., alias="schema", examples=["Person"])
    properties: Dict[str, List[str]] = Field(
        ...,
        examples=[{"name": ["Sergei Ivanov"], "birthDate": ["1975-03-12"], "nationality": ["ru"]}],
    )

    model_config = {"populate_by_name": True}

    @field_validator("schema_")
    @classmethod
    def schema_is_matchable(cls, value: str) -> str:
        if value not in MATCHABLE:
            raise ValueError(f"schema must be one of {sorted(MATCHABLE)}")
        return value

    @field_validator("properties")
    @classmethod
    def properties_are_known(cls, value: Dict[str, List[str]]) -> Dict[str, List[str]]:
        unknown = set(value) - set(ALL_PROPS)
        if unknown:
            raise ValueError(f"unknown properties: {sorted(unknown)}")
        names = [n for n in value.get("name", []) if n.strip()]
        if not names:
            raise ValueError("at least one non-empty 'name' is required")
        for prop, values in value.items():
            if len(values) > 20:
                raise ValueError(f"too many values for {prop!r} (max 20)")
        for raw in value.get("birthDate", []):
            if not _DATE_RE.match(raw) or parse_date(raw) is None:
                raise ValueError(
                    f"birthDate {raw!r} is not an ISO date (YYYY, YYYY-MM, YYYY-MM-DD)"
                )
        return value


class MatchRequest(BaseModel):
    queries: Dict[str, EntityQuery] = Field(..., min_length=1, max_length=20)
    threshold: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Override the model's decision threshold (0..1)."
    )
    limit: int = Field(5, ge=1, le=50)
    explain: bool = Field(False, description="Include the feature vector of every result.")


class MatchResult(BaseModel):
    id: str
    caption: str
    schema_: str = Field(..., alias="schema")
    datasets: List[str]
    score: float
    match: bool
    features: Optional[Dict[str, Optional[float]]] = None

    model_config = {"populate_by_name": True}


class QueryResponse(BaseModel):
    status: int = 200
    results: List[MatchResult]
    total: int


class MatchResponse(BaseModel):
    responses: Dict[str, QueryResponse]
    model_version: str
    threshold: float


class PairRequest(BaseModel):
    left: EntityQuery
    right: EntityQuery


class PairResponse(BaseModel):
    score: float
    match: bool
    features: Dict[str, Optional[float]]
