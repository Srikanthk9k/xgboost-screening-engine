"""Synthetic sanctions lists and judgement pairs.

Real OpenSanctions data is licensed CC BY-NC and the human judgements behind the
matcher live in a private resolver database, so this sandbox generates its own.
The *shape* follows OpenSanctions exactly:

* ``sources.jsonl``: FtM entities, one per source record, each from a "dataset"
  (``us_ofac_sdn``, ``eu_fsf`` ...). The same real-world person appears in several
  lists with different spellings, date precision and country formats.
* ``pairs.jsonl``: one row per judgement, in the ``format_version 1`` layout of
  ``contrib/matcher_training`` in the opensanctions repo: ``left``, ``right``,
  ``judgement`` (positive / negative / unsure), ``left_cluster``,
  ``right_cluster``, ``user`` (hashed decider), ``created_at``.

Run it with ``python -m screener generate``.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from screener.schema import Entity

DATASETS = ["us_ofac_sdn", "eu_fsf", "gb_hmt_sanctions", "un_sc_sanctions", "ch_seco_sanctions"]

# canonical spelling -> transliteration variants seen across lists
FIRST_NAMES: Dict[str, List[str]] = {
    "Mohammed": ["Muhammad", "Mohamed", "Mohammad"],
    "Aleksandr": ["Alexander", "Aleksander", "Alexandr"],
    "Sergei": ["Sergey", "Serguei"],
    "Yevgeny": ["Evgeny", "Evgenii", "Yevgeniy"],
    "Dmitry": ["Dmitri", "Dmitriy"],
    "Ahmed": ["Ahmad", "Ahmet"],
    "Hossein": ["Hussein", "Husain", "Hosein"],
    "Yusuf": ["Yousef", "Youssef"],
    "Abdullah": ["Abdallah", "Abdulla"],
    "Omar": ["Umar"],
    "Nikolai": ["Nikolay"],
    "Viktor": ["Victor"],
    "Natalia": ["Natalya", "Nataliya"],
    "Olga": ["Olha"],
    "José": ["Jose"],
    "Jorge": ["George"],
    "Igor": ["Ihor"],
    "Ali": ["Aly"],
    "Hassan": ["Hasan"],
    "Wei": ["Wey"],
    "Jong Un": ["Jong-un", "Jong-Un"],
    "Irina": ["Iryna"],
}
LAST_NAMES: Dict[str, List[str]] = {
    "Ivanov": ["Ivanoff"],
    "Petrov": ["Petroff"],
    "Al-Rashid": ["Al Rashid", "Alrashid", "El-Rashid"],
    "Hussein": ["Husein", "Hussain"],
    "Kim": [],
    "Smirnov": ["Smirnoff"],
    "Kuznetsov": ["Kuznetzov"],
    "Rahimi": ["Rahimy"],
    "Karimov": ["Karimoff"],
    "Haddad": ["Hadad"],
    "Nasser": ["Nasir", "Naser"],
    "Chen": [],
    "Wang": [],
    "Müller": ["Mueller", "Muller"],
    "González": ["Gonzalez"],
    "Shevchenko": ["Shevchenco"],
    "Kovalenko": ["Kovalenco"],
    "Mansour": ["Mansur", "Mansoor"],
    "Tehrani": [],
    "Popov": ["Popoff"],
    "Volkov": ["Volkoff"],
    "Abdullahi": ["Abdulahi"],
}
NATIONALITIES = ["ru", "ir", "sy", "kp", "by", "iq", "ye", "ve", "ua", "ae", "cn", "lb"]
COUNTRY_SPELLINGS = {
    "ru": ["ru", "RUS", "Russia", "Russian Federation"],
    "ir": ["ir", "IRN", "Iran"],
    "sy": ["sy", "SYR", "Syria"],
    "kp": ["kp", "PRK", "North Korea", "DPRK"],
    "by": ["by", "BLR", "Belarus"],
    "iq": ["iq", "IRQ", "Iraq"],
    "ye": ["ye", "YEM", "Yemen"],
    "ve": ["ve", "VEN", "Venezuela"],
    "ua": ["ua", "UKR", "Ukraine"],
    "ae": ["ae", "ARE", "United Arab Emirates", "UAE"],
    "cn": ["cn", "CHN", "China"],
    "lb": ["lb", "LBN", "Lebanon"],
}
COMPANY_WORDS_A = ["Global", "Eastern", "Golden", "United", "Northern", "Pacific", "Royal", "Prime"]
COMPANY_WORDS_B = [
    "Petro",
    "Shipping",
    "Metals",
    "Energy",
    "Logistics",
    "Finance",
    "Trade",
    "Steel",
]
COMPANY_WORDS_C = ["Trading", "Holdings", "Group", "Services", "Industries", "Partners"]
ORG_SUFFIXES = [
    ["LLC", "L.L.C.", "Limited Liability Company"],
    ["Ltd", "Limited"],
    ["JSC", "OJSC"],
    ["FZE", "FZCO"],
    ["GmbH"],
    ["Inc", "Incorporated"],
]
VESSEL_WORDS = ["Ocean", "Star", "Sea", "Pearl", "Horizon", "Atlas", "Grace", "Dawn"]
GENDERS = ["male", "female"]

LOGIC_USER = hashlib.sha256(b"zavod/logic").hexdigest()[:12]
HUMAN_USERS = [hashlib.sha256(f"analyst-{i}".encode()).hexdigest()[:12] for i in range(4)]


@dataclass
class TrueEntity:
    """The real-world thing a cluster of source records describes."""

    cluster: str
    schema: str
    first: str = ""
    last: str = ""
    middle: Optional[str] = None
    company_parts: Tuple[str, str, str] = ("", "", "")
    suffix_group: int = 0
    vessel_name: str = ""
    birth_date: Optional[date] = None
    country: str = "ru"
    gender: Optional[str] = None
    identifier: Optional[str] = None
    records: List[Entity] = field(default_factory=list)


def _typo(rng: random.Random, text: str) -> str:
    if len(text) < 4:
        return text
    i = rng.randrange(1, len(text) - 1)
    op = rng.choice(["swap", "drop", "double"])
    if op == "swap":
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    if op == "drop":
        return text[:i] + text[i + 1 :]
    return text[:i] + text[i] + text[i:]


def _spell(rng: random.Random, canonical: str, variants: Dict[str, List[str]]) -> str:
    options = [canonical] + variants.get(canonical, [])
    return rng.choice(options)


def _date_string(rng: random.Random, value: date) -> str:
    """Render a birth date the way different lists do: full, partial or dotted."""
    style = rng.random()
    if style < 0.45:
        return value.isoformat()
    if style < 0.65:
        return f"{value.day:02d}.{value.month:02d}.{value.year}"
    if style < 0.85:
        return str(value.year)
    return f"{value.year}-{value.month:02d}"


def _make_true_entity(rng: random.Random, idx: int) -> TrueEntity:
    roll = rng.random()
    cluster = f"c-{idx:06d}"
    country = rng.choice(NATIONALITIES)
    if roll < 0.7:
        first = rng.choice(list(FIRST_NAMES))
        last = rng.choice(list(LAST_NAMES))
        middle = rng.choice(list(FIRST_NAMES)) if rng.random() < 0.3 else None
        born = date(1940, 1, 1) + timedelta(days=rng.randrange(0, 365 * 55))
        return TrueEntity(
            cluster=cluster,
            schema="Person",
            first=first,
            last=last,
            middle=middle,
            birth_date=born,
            country=country,
            gender=rng.choice(GENDERS),
            identifier=f"{rng.choice('ABCKP')}{rng.randrange(1000000, 9999999)}",
        )
    if roll < 0.9:
        parts = (
            rng.choice(COMPANY_WORDS_A),
            rng.choice(COMPANY_WORDS_B),
            rng.choice(COMPANY_WORDS_C),
        )
        return TrueEntity(
            cluster=cluster,
            schema="Company",
            company_parts=parts,
            suffix_group=rng.randrange(len(ORG_SUFFIXES)),
            country=country,
            identifier=str(rng.randrange(10**9, 10**10)),
        )
    name = f"{rng.choice(VESSEL_WORDS)} {rng.choice(VESSEL_WORDS)} {rng.randrange(1, 9)}"
    return TrueEntity(
        cluster=cluster,
        schema="Vessel",
        vessel_name=name,
        country=country,
        identifier=f"IMO {rng.randrange(9000000, 9999999)}",
    )


def _person_record(rng: random.Random, te: TrueEntity) -> Dict[str, List[str]]:
    first = _spell(rng, te.first, FIRST_NAMES)
    last = _spell(rng, te.last, LAST_NAMES)
    tokens = [first] + ([te.middle] if te.middle and rng.random() < 0.5 else []) + [last]
    if rng.random() < 0.25:
        tokens = [last] + tokens[:-1]  # "Ivanov Sergei" ordering
    name = " ".join(tokens)
    if rng.random() < 0.1:
        name = _typo(rng, name)
    if rng.random() < 0.1:
        name = "Dr. " + name
    if rng.random() < 0.2:
        name = name.upper()
    props: Dict[str, List[str]] = {"name": [name]}
    if rng.random() < 0.3:
        props["alias"] = [
            f"{_spell(rng, te.first, FIRST_NAMES)} {_spell(rng, te.last, LAST_NAMES)}"
        ]
    if te.birth_date is not None and rng.random() < 0.85:
        props["birthDate"] = [_date_string(rng, te.birth_date)]
    if rng.random() < 0.8:
        props["nationality"] = [rng.choice(COUNTRY_SPELLINGS[te.country])]
    if te.gender is not None and rng.random() < 0.6:
        props["gender"] = [te.gender]
    if te.identifier is not None and rng.random() < 0.35:
        ident = te.identifier
        props["passportNumber"] = [ident if rng.random() < 0.5 else f"{ident[:3]}-{ident[3:]}"]
    return props


def _company_record(rng: random.Random, te: TrueEntity) -> Dict[str, List[str]]:
    a, b, c = te.company_parts
    base = f"{a} {b} {c}" if rng.random() < 0.8 else f"{a} {b}"
    suffix = rng.choice(ORG_SUFFIXES[te.suffix_group])
    name = f"{base} {suffix}"
    if rng.random() < 0.3:
        name = name.upper()
    if rng.random() < 0.08:
        name = _typo(rng, name)
    props: Dict[str, List[str]] = {"name": [name]}
    if rng.random() < 0.7:
        props["jurisdiction"] = [rng.choice(COUNTRY_SPELLINGS[te.country])]
    if te.identifier is not None and rng.random() < 0.4:
        props["registrationNumber"] = [te.identifier]
    return props


def _vessel_record(rng: random.Random, te: TrueEntity) -> Dict[str, List[str]]:
    name = te.vessel_name.upper() if rng.random() < 0.5 else te.vessel_name
    props: Dict[str, List[str]] = {"name": [name]}
    if te.identifier is not None and rng.random() < 0.6:
        props["imoNumber"] = [
            te.identifier if rng.random() < 0.5 else te.identifier.replace("IMO ", "")
        ]
    if rng.random() < 0.5:
        props["country"] = [rng.choice(COUNTRY_SPELLINGS[te.country])]
    return props


def _records_for(rng: random.Random, te: TrueEntity) -> List[Entity]:
    n = rng.choice([1, 2, 2, 3, 3, 4])
    datasets = rng.sample(DATASETS, n)
    builders = {"Person": _person_record, "Company": _company_record, "Vessel": _vessel_record}
    records = []
    for ds in datasets:
        props = builders[te.schema](rng, te)
        rid = hashlib.sha1(f"{ds}:{te.cluster}:{len(records)}".encode()).hexdigest()[:10]
        records.append(Entity(id=f"{ds}-{rid}", schema=te.schema, properties=props, datasets=[ds]))
    return records


def _hard_negative(rng: random.Random, te: TrueEntity, idx: int) -> TrueEntity:
    """A different entity that looks like ``te``: a namesake or a relative.

    These are the cases a sanctions analyst actually spends time on, and the
    ones where birth dates and countries decide the outcome.
    """
    other = _make_true_entity(rng, idx)
    if te.schema == "Person" and other.schema == "Person":
        other.last = te.last
        other.country = te.country
        if rng.random() < 0.5:
            other.first = te.first  # full namesake, only DOB / country differ
            other.country = rng.choice(NATIONALITIES)
    elif te.schema == "Company" and other.schema == "Company":
        a, b, _ = te.company_parts
        other.company_parts = (a, b, rng.choice(COMPANY_WORDS_C))
    elif te.schema == "Vessel" and other.schema == "Vessel":
        words = te.vessel_name.rsplit(" ", 1)[0]
        other.vessel_name = f"{words} {rng.randrange(1, 9)}"
    return other


def _pair_row(
    rng: random.Random,
    left: Entity,
    right: Entity,
    lc: str,
    rc: str,
    judgement: str,
    user: str,
    when: datetime,
) -> Dict:
    return {
        "left": left.to_dict(),
        "right": right.to_dict(),
        "judgement": judgement,
        "left_cluster": lc,
        "right_cluster": rc,
        "user": user,
        "created_at": when.isoformat(timespec="seconds"),
        "left_datasets": left.datasets,
        "right_datasets": right.datasets,
        "score": None,
    }


def generate(n_entities: int = 1500, seed: int = 42) -> Tuple[List[Entity], List[Dict]]:
    """Build source records and judgement pairs. Deterministic for a given seed."""
    rng = random.Random(seed)
    world: List[TrueEntity] = []
    for i in range(n_entities):
        te = _make_true_entity(rng, i)
        world.append(te)
        if rng.random() < 0.5:
            world.append(_hard_negative(rng, te, n_entities + i))

    for te in world:
        te.records = _records_for(rng, te)

    sources = [r for te in world for r in te.records]
    pairs: List[Dict] = []
    clock = datetime(2023, 1, 1)

    def tick() -> datetime:
        nonlocal clock
        clock += timedelta(minutes=rng.randrange(1, 90))
        return clock

    for i, te in enumerate(world):
        recs = te.records
        # positives: records of the same entity across lists
        for a in range(len(recs)):
            for b in range(a + 1, len(recs)):
                user = rng.choice(HUMAN_USERS)
                pairs.append(
                    _pair_row(
                        rng, recs[a], recs[b], te.cluster, te.cluster, "positive", user, tick()
                    )
                )
        # hard negatives: the namesake / relative created right after te
        if (
            i + 1 < len(world)
            and world[i + 1].cluster.startswith("c-")
            and int(world[i + 1].cluster[2:]) >= n_entities
        ):
            other = world[i + 1]
            for rec in recs[:2]:
                o_rec = rng.choice(other.records)
                no_dates = "birthDate" not in rec.properties or "birthDate" not in o_rec.properties
                judgement = "unsure" if (no_dates and rng.random() < 0.3) else "negative"
                pairs.append(
                    _pair_row(
                        rng,
                        rec,
                        o_rec,
                        te.cluster,
                        other.cluster,
                        judgement,
                        rng.choice(HUMAN_USERS),
                        tick(),
                    )
                )
        # easy negatives: same schema, random other entity (rule-based decider)
        for _ in range(4):
            other = rng.choice(world)
            if other.cluster == te.cluster or other.schema != te.schema:
                continue
            pairs.append(
                _pair_row(
                    rng,
                    rng.choice(recs),
                    rng.choice(other.records),
                    te.cluster,
                    other.cluster,
                    "negative",
                    LOGIC_USER,
                    tick(),
                )
            )
    rng.shuffle(pairs)
    return sources, pairs


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def run(out_dir: Path, n_entities: int = 1500, seed: int = 42) -> Dict[str, int]:
    sources, pairs = generate(n_entities=n_entities, seed=seed)
    write_jsonl(out_dir / "sources.jsonl", [s.to_dict() for s in sources])
    write_jsonl(out_dir / "pairs.jsonl", pairs)
    counts: Dict[str, int] = {"sources": len(sources), "pairs": len(pairs)}
    for row in pairs:
        counts[row["judgement"]] = counts.get(row["judgement"], 0) + 1
    (out_dir / "summary.json").write_text(json.dumps(counts, indent=2, sort_keys=True))
    return counts
