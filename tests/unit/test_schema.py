import pytest

from screener.schema import Entity, ancestors, is_compatible


def test_ancestors():
    assert ancestors("Company") == ["Company", "Organization", "LegalEntity", "Thing"]


def test_unknown_schema_raises():
    with pytest.raises(ValueError):
        ancestors("Spaceship")
    with pytest.raises(ValueError):
        Entity(id="x", schema="Spaceship")


@pytest.mark.parametrize(
    "left, right, ok",
    [
        ("Person", "Person", True),
        ("Person", "LegalEntity", True),
        ("LegalEntity", "Company", True),
        ("Organization", "Company", True),
        ("Person", "Company", False),
        ("Vessel", "Person", False),
        ("Thing", "Person", False),
    ],
)
def test_is_compatible(left, right, ok):
    assert is_compatible(left, right) is ok


def test_entity_cleans_properties():
    e = Entity(
        id="x",
        schema="Person",
        properties={"name": ["  B ", "A", "A", ""], "alias": "Solo", "gender": []},
    )
    assert e.properties == {"name": ["A", "B"], "alias": ["Solo"]}
    assert e.names == ["A", "B", "Solo"]
    assert e.caption == "A"


def test_entity_roundtrip():
    e = Entity(id="x", schema="Company", properties={"name": ["Acme"]}, datasets=["eu_fsf"])
    assert Entity.from_dict(e.to_dict()) == e
