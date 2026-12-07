"""A tiny slice of the FollowTheMoney (FtM) data model.

OpenSanctions stores every record as an FtM entity::

    {"id": "...", "schema": "Person", "properties": {"name": ["..."], "birthDate": ["1975"]}}

Properties are always *lists of strings*: a source can give several names, several
birth dates, several nationalities. Schemata form a hierarchy: ``Person``,
``Organization`` and ``Company`` all inherit from ``LegalEntity``. Two entities can
only be the same thing if their schemata are compatible, i.e. one is a parent of
the other (``LegalEntity`` vs ``Company``) or they are equal.

Upstream reference: ``followthemoney`` (``ftm ref schemata`` in the opensanctions repo).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# child -> parent. "Thing" is the implicit root.
SCHEMA_PARENTS: Dict[str, Optional[str]] = {
    "Thing": None,
    "LegalEntity": "Thing",
    "Person": "LegalEntity",
    "Organization": "LegalEntity",
    "Company": "Organization",
    "Vessel": "Thing",
}

#: Schemata a screening query may use. Mirrors FtM's "matchable" flag.
MATCHABLE = {"LegalEntity", "Person", "Organization", "Company", "Vessel"}

#: Properties the screener understands, grouped by FtM property *type*.
NAME_PROPS = ("name", "alias", "weakAlias", "previousName")
DATE_PROPS = ("birthDate",)
COUNTRY_PROPS = ("nationality", "citizenship", "country", "jurisdiction")
IDENTIFIER_PROPS = (
    "idNumber",
    "passportNumber",
    "registrationNumber",
    "taxNumber",
    "imoNumber",
)
GENDER_PROPS = ("gender",)

ALL_PROPS = NAME_PROPS + DATE_PROPS + COUNTRY_PROPS + IDENTIFIER_PROPS + GENDER_PROPS


def ancestors(schema: str) -> List[str]:
    """Return ``schema`` and all of its parents, nearest first."""
    if schema not in SCHEMA_PARENTS:
        raise ValueError(f"Unknown schema: {schema!r}")
    chain: List[str] = []
    current: Optional[str] = schema
    while current is not None:
        chain.append(current)
        current = SCHEMA_PARENTS[current]
    return chain


def is_compatible(left: str, right: str) -> bool:
    """True if one schema is the same as, or an ancestor of, the other.

    ``Person`` vs ``LegalEntity`` -> True, ``Person`` vs ``Company`` -> False.
    """
    if left == "Thing" or right == "Thing":
        # Too generic to be a screening target on either side.
        return False
    return left in ancestors(right) or right in ancestors(left)


@dataclass
class Entity:
    """An FtM-style entity: an id, a schema and multi-valued string properties."""

    id: str
    schema: str
    properties: Dict[str, List[str]] = field(default_factory=dict)
    datasets: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.schema not in SCHEMA_PARENTS:
            raise ValueError(f"Unknown schema: {self.schema!r}")
        clean: Dict[str, List[str]] = {}
        for prop, values in self.properties.items():
            if isinstance(values, str):
                values = [values]
            kept = [v.strip() for v in values if v is not None and str(v).strip()]
            if kept:
                clean[prop] = sorted(set(kept))
        self.properties = clean

    def get(self, *props: str) -> List[str]:
        """All values of the given properties, de-duplicated, in a stable order."""
        out: List[str] = []
        for prop in props:
            for value in self.properties.get(prop, []):
                if value not in out:
                    out.append(value)
        return out

    @property
    def names(self) -> List[str]:
        return self.get(*NAME_PROPS)

    @property
    def caption(self) -> str:
        names = self.get("name") or self.names
        return names[0] if names else self.id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "schema": self.schema,
            "properties": self.properties,
            "datasets": self.datasets,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Entity":
        return cls(
            id=str(data.get("id") or ""),
            schema=data["schema"],
            properties=dict(data.get("properties") or {}),
            datasets=list(data.get("datasets") or []),
        )


def entities_from_dicts(rows: Iterable[Dict[str, Any]]) -> List[Entity]:
    return [Entity.from_dict(row) for row in rows]
