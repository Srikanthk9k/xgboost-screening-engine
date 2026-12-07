"""Pairwise matching features: the heart of the screener.

Each feature takes two entities (a *query* and a *candidate*) and returns a float.
``NaN`` means "no evidence either way" (e.g. one side has no birth date). XGBoost
handles missing values natively, so we never invent a 0 for "unknown".

The feature set follows the matchers in ``nomenklatura`` (used by OpenSanctions
and yente): the ``regression_v1`` model combines name similarity, birth-date,
country, identifier and gender evidence, and ``logic_v2`` adds hard rules such
as "different numbers in a vessel name means a different vessel".

Both the Pandas and the PySpark pipelines call these same functions, so a fix
here fixes both.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.fuzz import token_sort_ratio

from screener.normalize import (
    clean_countries,
    clean_dates,
    dates_compatible,
    name_numbers,
    name_tokens,
    normalize_identifier,
    normalize_name,
)
from screener.schema import (
    COUNTRY_PROPS,
    DATE_PROPS,
    GENDER_PROPS,
    IDENTIFIER_PROPS,
    Entity,
    is_compatible,
)

NAN = float("nan")
FeatureFn = Callable[[Entity, Entity], float]


def _names(entity: Entity) -> List[str]:
    out: List[str] = []
    for name in entity.names:
        norm = normalize_name(name, entity.schema)
        if norm and norm not in out:
            out.append(norm)
    return out


def _name_pairs(query: Entity, candidate: Entity) -> List[Tuple[str, str]]:
    return [(q, c) for q in _names(query) for c in _names(candidate)]


# ---------------------------------------------------------------------------
# Name features
# ---------------------------------------------------------------------------


def name_match(query: Entity, candidate: Entity) -> float:
    """1.0 if any normalised name (or alias) is identical on both sides."""
    left, right = set(_names(query)), set(_names(candidate))
    if not left or not right:
        return NAN
    return 1.0 if left & right else 0.0


def name_levenshtein(query: Entity, candidate: Entity) -> float:
    """Best normalised Levenshtein similarity across all name pairs (0..1)."""
    pairs = _name_pairs(query, candidate)
    if not pairs:
        return NAN
    return max(Levenshtein.normalized_similarity(q, c) for q, c in pairs)


def name_jaro_winkler(query: Entity, candidate: Entity) -> float:
    """Best Jaro-Winkler similarity across all name pairs (0..1)."""
    pairs = _name_pairs(query, candidate)
    if not pairs:
        return NAN
    return max(JaroWinkler.normalized_similarity(q, c) for q, c in pairs)


def name_token_sort(query: Entity, candidate: Entity) -> float:
    """Best token-sorted similarity, robust to "Ivanov Sergei" vs "Sergei Ivanov"."""
    pairs = _name_pairs(query, candidate)
    if not pairs:
        return NAN
    return max(token_sort_ratio(q, c) for q, c in pairs) / 100.0


def name_token_overlap(query: Entity, candidate: Entity) -> float:
    """Share of the shorter name's tokens that also appear in the other name."""
    best = NAN
    for q_name in query.names:
        q_tokens = set(name_tokens(q_name, query.schema))
        for c_name in candidate.names:
            c_tokens = set(name_tokens(c_name, candidate.schema))
            if not q_tokens or not c_tokens:
                continue
            overlap = len(q_tokens & c_tokens) / min(len(q_tokens), len(c_tokens))
            best = overlap if math.isnan(best) else max(best, overlap)
    return best


def name_numbers_mismatch(query: Entity, candidate: Entity) -> float:
    """1.0 if both names contain numbers and the numbers differ ("Star 7" vs "Star 8")."""
    q_nums = set().union(*[name_numbers(n) for n in query.names]) if query.names else set()
    c_nums = set().union(*[name_numbers(n) for n in candidate.names]) if candidate.names else set()
    if not q_nums or not c_nums:
        return NAN
    return 0.0 if q_nums & c_nums else 1.0


# ---------------------------------------------------------------------------
# Birth date features
# ---------------------------------------------------------------------------


def dob_exact(query: Entity, candidate: Entity) -> float:
    """1.0 if both sides share an identical full birth date."""
    left = set(clean_dates(query.get(*DATE_PROPS)))
    right = set(clean_dates(candidate.get(*DATE_PROPS)))
    if not left or not right:
        return NAN
    return 1.0 if left & right else 0.0


def dob_year_match(query: Entity, candidate: Entity) -> float:
    """1.0 if both sides share a birth year."""
    left = {d[:4] for d in clean_dates(query.get(*DATE_PROPS))}
    right = {d[:4] for d in clean_dates(candidate.get(*DATE_PROPS))}
    if not left or not right:
        return NAN
    return 1.0 if left & right else 0.0


def dob_disjoint(query: Entity, candidate: Entity) -> float:
    """1.0 if both sides have birth dates and none of them can be the same day.

    Strong negative evidence: two people born on different days are different
    people, whatever their names are.
    """
    left = clean_dates(query.get(*DATE_PROPS))
    right = clean_dates(candidate.get(*DATE_PROPS))
    if not left or not right:
        return NAN
    for q in left:
        for c in right:
            if dates_compatible(q, c):
                return 0.0
    return 1.0


# ---------------------------------------------------------------------------
# Country, identifier, gender, schema features
# ---------------------------------------------------------------------------


def country_match(query: Entity, candidate: Entity) -> float:
    left = clean_countries(query.get(*COUNTRY_PROPS))
    right = clean_countries(candidate.get(*COUNTRY_PROPS))
    if not left or not right:
        return NAN
    return 1.0 if left & right else 0.0


def identifier_match(query: Entity, candidate: Entity) -> float:
    """1.0 if any passport / registration / IMO number is shared."""
    left = {normalize_identifier(v) for v in query.get(*IDENTIFIER_PROPS)}
    right = {normalize_identifier(v) for v in candidate.get(*IDENTIFIER_PROPS)}
    left.discard("")
    right.discard("")
    if not left or not right:
        return NAN
    return 1.0 if left & right else 0.0


def gender_mismatch(query: Entity, candidate: Entity) -> float:
    left = {g.lower() for g in query.get(*GENDER_PROPS)}
    right = {g.lower() for g in candidate.get(*GENDER_PROPS)}
    if not left or not right:
        return NAN
    return 0.0 if left & right else 1.0


def schema_compatible(query: Entity, candidate: Entity) -> float:
    return 1.0 if is_compatible(query.schema, candidate.schema) else 0.0


#: The model's feature vector, IN THIS ORDER. Training and serving must agree.
FEATURES: Dict[str, FeatureFn] = {
    "name_match": name_match,
    "name_levenshtein": name_levenshtein,
    "name_jaro_winkler": name_jaro_winkler,
    "name_token_sort": name_token_sort,
    "name_token_overlap": name_token_overlap,
    "name_numbers_mismatch": name_numbers_mismatch,
    "dob_exact": dob_exact,
    "dob_year_match": dob_year_match,
    "dob_disjoint": dob_disjoint,
    "country_match": country_match,
    "identifier_match": identifier_match,
    "gender_mismatch": gender_mismatch,
    "schema_compatible": schema_compatible,
}
FEATURE_NAMES: List[str] = list(FEATURES)


def compute_features(query: Entity, candidate: Entity) -> Dict[str, float]:
    """All features for one pair, as a name -> value dict."""
    return {name: fn(query, candidate) for name, fn in FEATURES.items()}


def is_missing(value: float) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))
