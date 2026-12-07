import math

import pytest

from screener.features.core import (
    FEATURE_NAMES,
    compute_features,
    country_match,
    dob_disjoint,
    dob_exact,
    dob_year_match,
    gender_mismatch,
    identifier_match,
    name_jaro_winkler,
    name_levenshtein,
    name_match,
    name_numbers_mismatch,
    name_token_overlap,
    name_token_sort,
    schema_compatible,
)
from tests.conftest import make


def test_name_match_uses_aliases():
    q = make(name=["Sergei Ivanov"])
    c = make(name=["Ivanov S."], alias=["Sergei Ivanov"])
    assert name_match(q, c) == 1.0


def test_name_match_normalises_case_and_punctuation():
    assert name_match(make(name=["AL-RASHID Omar"]), make(name=["Al Rashid, Omar"])) == 1.0


def test_name_similarities_are_bounded():
    q, c = make(name=["Mohammed Hussein"]), make(name=["Muhammad Husein"])
    for fn in (name_levenshtein, name_jaro_winkler, name_token_sort):
        value = fn(q, c)
        assert 0.6 < value < 1.0, fn.__name__


def test_token_sort_handles_reordering():
    assert name_token_sort(make(name=["Ivanov Sergei"]), make(name=["Sergei Ivanov"])) == 1.0


def test_token_overlap_uses_shorter_name():
    q = make(name=["Sergei Ivanov"])
    c = make(name=["Sergei Petrovich Ivanov"])
    assert name_token_overlap(q, c) == 1.0


def test_token_overlap_when_a_name_normalises_to_nothing():
    # A company listed only by its legal form ("LLC") has no comparable tokens.
    q = make("Company", name=["LLC"])
    c = make("Company", name=["Golden Steel LLC"])
    assert math.isnan(name_token_overlap(q, c))


def test_name_numbers_mismatch():
    assert (
        name_numbers_mismatch(
            make("Vessel", name=["Ocean Star 7"]), make("Vessel", name=["OCEAN STAR 8"])
        )
        == 1.0
    )
    assert (
        name_numbers_mismatch(
            make("Vessel", name=["Ocean Star 7"]), make("Vessel", name=["OCEAN STAR 7"])
        )
        == 0.0
    )
    assert math.isnan(name_numbers_mismatch(make(name=["A"]), make(name=["B"])))


def test_dob_exact_parses_formats():
    assert (
        dob_exact(
            make(name=["A"], birthDate=["12.03.1975"]), make(name=["A"], birthDate=["1975-03-12"])
        )
        == 1.0
    )


def test_dob_year_match_with_partial_dates():
    assert (
        dob_year_match(
            make(name=["A"], birthDate=["1975"]), make(name=["A"], birthDate=["1975-03-12"])
        )
        == 1.0
    )


def test_dob_disjoint_different_days():
    assert (
        dob_disjoint(
            make(name=["A"], birthDate=["1975-03-12"]), make(name=["A"], birthDate=["1975-03-13"])
        )
        == 1.0
    )


def test_dob_disjoint_respects_date_precision():
    # One list only knows the year. That is not a contradiction.
    assert (
        dob_disjoint(
            make(name=["A"], birthDate=["1975"]), make(name=["A"], birthDate=["1975-03-12"])
        )
        == 0.0
    )


@pytest.mark.parametrize("fn", [dob_exact, dob_year_match, dob_disjoint])
def test_dob_features_missing_is_nan(fn):
    assert math.isnan(fn(make(name=["A"]), make(name=["A"], birthDate=["1975"])))


def test_country_match_across_spellings():
    assert (
        country_match(
            make(name=["A"], nationality=["RUS"]),
            make(name=["A"], citizenship=["Russian Federation"]),
        )
        == 1.0
    )
    assert (
        country_match(make(name=["A"], nationality=["ir"]), make(name=["A"], nationality=["sy"]))
        == 0.0
    )


def test_identifier_match_ignores_formatting():
    assert (
        identifier_match(
            make(name=["A"], passportNumber=["P-1234567"]), make(name=["A"], idNumber=["p1234567"])
        )
        == 1.0
    )


def test_gender_mismatch():
    assert (
        gender_mismatch(make(name=["A"], gender=["male"]), make(name=["A"], gender=["female"]))
        == 1.0
    )
    assert math.isnan(gender_mismatch(make(name=["A"]), make(name=["A"], gender=["male"])))


def test_schema_compatible():
    assert schema_compatible(make("Person", name=["A"]), make("LegalEntity", name=["A"])) == 1.0
    assert schema_compatible(make("Person", name=["A"]), make("Company", name=["A"])) == 0.0


def test_compute_features_returns_every_feature_in_order():
    feats = compute_features(make(name=["A"]), make(name=["A"]))
    assert list(feats) == FEATURE_NAMES
