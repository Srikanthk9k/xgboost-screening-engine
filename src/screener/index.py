"""Candidate blocking: find the few list entries worth scoring for a query.

Scoring every query against every list entry does not scale. yente (the
OpenSanctions API) first asks Elasticsearch for candidates that share name
tokens or identifiers, then runs the matcher on that short list. This module
does the same with an in-memory inverted index weighted by IDF.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from screener.normalize import name_tokens, normalize_identifier
from screener.schema import IDENTIFIER_PROPS, Entity, is_compatible


class BlockingIndex:
    def __init__(self, entities: Iterable[Entity]) -> None:
        self.entities: Dict[str, Entity] = {}
        self.postings: Dict[str, Set[str]] = defaultdict(set)
        for entity in entities:
            self.add(entity)

    def _keys(self, entity: Entity) -> Set[str]:
        keys: Set[str] = set()
        for name in entity.names:
            keys.update(f"n:{t}" for t in name_tokens(name, entity.schema) if len(t) > 1)
        for ident in entity.get(*IDENTIFIER_PROPS):
            norm = normalize_identifier(ident)
            if norm:
                keys.add(f"i:{norm}")
        return keys

    def add(self, entity: Entity) -> None:
        self.entities[entity.id] = entity
        for key in self._keys(entity):
            self.postings[key].add(entity.id)

    def __len__(self) -> int:
        return len(self.entities)

    def candidates(self, query: Entity, limit: int = 30) -> List[Tuple[Entity, float]]:
        """Return up to ``limit`` schema-compatible entities, best blocking score first."""
        total = max(len(self.entities), 1)
        scores: Counter = Counter()
        for key in self._keys(query):
            ids = self.postings.get(key, set())
            if not ids:
                continue
            idf = math.log(1 + total / len(ids))
            weight = idf * (3.0 if key.startswith("i:") else 1.0)
            for entity_id in ids:
                scores[entity_id] += weight
        out: List[Tuple[Entity, float]] = []
        for entity_id, score in scores.most_common():
            entity = self.entities[entity_id]
            if not is_compatible(query.schema, entity.schema):
                continue
            out.append((entity, score))
            if len(out) >= limit:
                break
        return out
