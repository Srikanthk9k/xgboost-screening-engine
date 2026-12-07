"""Text, date, country and identifier cleaning.

Upstream, OpenSanctions does this with the ``rigour`` library
(https://rigour.followthemoney.tech/): ``rigour.text.ascii_text``,
``rigour.names.remove_org_types``, ``rigour.territories``, and FtM's date type,
which stores dates as ISO *prefixes* (``1975``, ``1975-03``, ``1975-03-12``) so the
precision of the source is kept.

This module is a small, dependency-free stand-in for those helpers.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Iterable, List, Optional, Set

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
_NUMBERS = re.compile(r"\d+")

#: Legal-form tokens dropped from organisation names before comparison.
ORG_TYPES = {
    "llc",
    "ltd",
    "limited",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "gmbh",
    "ag",
    "sa",
    "plc",
    "llp",
    "bv",
    "nv",
    "ooo",
    "oao",
    "zao",
    "pao",
    "jsc",
    "ojsc",
    "pjsc",
    "cjsc",
    "fze",
    "fzco",
    "sarl",
    "srl",
}

#: Honorifics and titles dropped from person names.
TITLES = {"mr", "mrs", "ms", "dr", "sheikh", "general", "gen", "col", "haji", "prof"}


def ascii_text(text: str) -> str:
    """Lower-case and fold ``text`` to plain ASCII-ish word characters.

    ``"José  Müller-Lüdenscheidt"`` should become ``"jose muller ludenscheidt"``.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def normalize_name(name: str, schema: Optional[str] = None) -> str:
    """Normalise a name for comparison.

    Person names lose titles, organisation names lose legal-form suffixes.
    """
    text = ascii_text(name)
    tokens = text.split(" ")
    if schema in ("Organization", "Company", "LegalEntity"):
        tokens = [t for t in tokens if t not in ORG_TYPES]
    if schema in ("Person", "LegalEntity"):
        tokens = [t for t in tokens if t not in TITLES]
    return " ".join(t for t in tokens if t)


def name_tokens(name: str, schema: Optional[str] = None) -> List[str]:
    norm = normalize_name(name, schema)
    return norm.split(" ") if norm else []


def name_numbers(name: str) -> Set[str]:
    """Numbers that appear in a name, e.g. vessel ``"Ocean Star 7"`` -> ``{"7"}``."""
    return set(_NUMBERS.findall(name))


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_ISO = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_DMY = re.compile(r"^(\d{1,2})[./](\d{1,2})[./](\d{4})$")


def parse_date(value: str) -> Optional[str]:
    """Parse a date into an FtM-style ISO prefix, keeping its precision.

    ``"1975"`` -> ``"1975"``, ``"1975-03"`` -> ``"1975-03"``,
    ``"12.03.1975"`` -> ``"1975-03-12"``. Invalid dates return ``None``.
    """
    value = value.strip()
    m = _ISO.match(value)
    if m is not None:
        year, month, day = m.group(1), m.group(2), m.group(3)
    else:
        m = _DMY.match(value)
        if m is None:
            return None
        day, month, year = m.group(1).zfill(2), m.group(2).zfill(2), m.group(3)
    try:
        if day is not None:
            date(int(year), int(month), int(day))
            return f"{year}-{month}-{day}"
        if month is not None:
            date(int(year), int(month), 1)
            return f"{year}-{month}"
        date(int(year), 1, 1)
        return year
    except ValueError:
        return None


def dates_compatible(left: str, right: str) -> bool:
    """True if two ISO-prefix dates could describe the same day.

    ``"1975"`` is compatible with ``"1975-03-12"``; ``"1975-04"`` is not.
    """
    shorter, longer = sorted((left, right), key=len)
    return longer.startswith(shorter)


def clean_dates(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        parsed = parse_date(value)
        if parsed is not None and parsed not in out:
            out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# Countries and identifiers
# ---------------------------------------------------------------------------

COUNTRY_NAMES = {
    "afghanistan": "af",
    "belarus": "by",
    "china": "cn",
    "cuba": "cu",
    "germany": "de",
    "iran": "ir",
    "iraq": "iq",
    "lebanon": "lb",
    "libya": "ly",
    "mali": "ml",
    "myanmar": "mm",
    "burma": "mm",
    "north korea": "kp",
    "dprk": "kp",
    "russia": "ru",
    "russian federation": "ru",
    "somalia": "so",
    "syria": "sy",
    "turkey": "tr",
    "turkiye": "tr",
    "ukraine": "ua",
    "united arab emirates": "ae",
    "uae": "ae",
    "united kingdom": "gb",
    "uk": "gb",
    "united states": "us",
    "usa": "us",
    "venezuela": "ve",
    "yemen": "ye",
    "panama": "pa",
    "cyprus": "cy",
    "india": "in",
    "pakistan": "pk",
}
ISO3 = {
    "afg": "af",
    "blr": "by",
    "chn": "cn",
    "cub": "cu",
    "deu": "de",
    "irn": "ir",
    "irq": "iq",
    "lbn": "lb",
    "lby": "ly",
    "prk": "kp",
    "rus": "ru",
    "syr": "sy",
    "tur": "tr",
    "ukr": "ua",
    "are": "ae",
    "gbr": "gb",
    "usa": "us",
    "ven": "ve",
    "yem": "ye",
    "pan": "pa",
    "cyp": "cy",
    "ind": "in",
    "pak": "pk",
}
ISO2 = set(COUNTRY_NAMES.values())


def normalize_country(value: str) -> Optional[str]:
    """Map a country name or ISO code to a lower-case ISO 3166-1 alpha-2 code."""
    text = ascii_text(value)
    if text in ISO2:
        return text
    if text in ISO3:
        return ISO3[text]
    return COUNTRY_NAMES.get(text)


def clean_countries(values: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for value in values:
        code = normalize_country(value)
        if code is not None:
            out.add(code)
    return out


def normalize_identifier(value: str) -> str:
    """``"AB-123 456"`` -> ``"AB123456"``: identifiers compare on alphanumerics only."""
    return re.sub(r"[^0-9A-Za-z]", "", value).upper()
