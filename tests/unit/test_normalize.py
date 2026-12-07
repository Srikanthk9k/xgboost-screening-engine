import pytest

from screener.normalize import (
    ascii_text,
    clean_countries,
    dates_compatible,
    name_numbers,
    normalize_country,
    normalize_identifier,
    normalize_name,
    parse_date,
)


def test_ascii_text_lowercases_and_strips_punctuation():
    assert ascii_text("  AL-RASHID,  Omar ") == "al rashid omar"


def test_ascii_text_folds_diacritics():
    # OFAC writes "Gonzalez", the EU writes "González": they must compare equal.
    assert ascii_text("José González") == "jose gonzalez"
    assert ascii_text("Müller-Lüdenscheidt") == "muller ludenscheidt"


def test_normalize_name_drops_org_types_for_companies():
    assert normalize_name("Global Petro Trading LLC", "Company") == "global petro trading"
    assert normalize_name("EASTERN METALS LIMITED", "Company") == "eastern metals"


def test_normalize_name_keeps_org_words_for_people():
    # "Co" is a legal form for a company but could be part of a person's name.
    assert normalize_name("Co Van Minh", "Person") == "co van minh"


def test_normalize_name_drops_titles_for_people():
    assert normalize_name("Dr. Sergei Ivanov", "Person") == "sergei ivanov"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1975", "1975"),
        ("1975-03", "1975-03"),
        ("1975-03-12", "1975-03-12"),
        ("12.03.1975", "1975-03-12"),
        ("2.3.1975", "1975-03-02"),
        ("1975-13-01", None),
        ("1975-02-30", None),
        ("not a date", None),
        ("", None),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


@pytest.mark.parametrize(
    "left, right, ok",
    [
        ("1975", "1975-03-12", True),
        ("1975-03", "1975-03-12", True),
        ("1975-03-12", "1975-03-12", True),
        ("1975-04", "1975-03-12", False),
        ("1976", "1975-03-12", False),
    ],
)
def test_dates_compatible(left, right, ok):
    assert dates_compatible(left, right) is ok
    assert dates_compatible(right, left) is ok


@pytest.mark.parametrize("raw", ["ru", "RU", "RUS", "Russia", "Russian Federation"])
def test_normalize_country_variants(raw):
    assert normalize_country(raw) == "ru"


def test_normalize_country_unknown():
    assert normalize_country("Atlantis") is None
    assert clean_countries(["Atlantis", "IRN"]) == {"ir"}


def test_normalize_identifier():
    assert normalize_identifier("ab-123 456") == "AB123456"
    assert normalize_identifier("IMO 9123456") == "IMO9123456"


def test_name_numbers():
    assert name_numbers("Ocean Star 7") == {"7"}
    assert name_numbers("No numbers") == set()
