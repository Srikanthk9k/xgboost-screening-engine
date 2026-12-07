# What this sandbox borrows from OpenSanctions

Notes from reading the opensanctions repo (commit `c6494e59a`, Dec 2026) and the
libraries it builds on. Nothing below is copied code: the sandbox re-implements
the ideas in a small, readable form.

## 1. The data model: FollowTheMoney (FtM)

* Every record is an **entity**: `{"id", "schema", "properties", "datasets"}`.
* **Properties are lists of strings.** A sanctions record often has several
  names, several birth dates and several nationalities, and FtM keeps them all.
* **Schemata form a hierarchy.** `Person`, `Organization` and `Company` inherit from
  `LegalEntity`, which inherits from `Thing`. Two entities can only be the same
  if one schema is the same as, or an ancestor of, the other (`Person` vs
  `LegalEntity` is fine, `Person` vs `Company` is not).
* **Properties have types** (`name`, `date`, `country`, `identifier`, `gender`).
  Matching logic works per type, not per property.
* **Dates are ISO prefixes** that keep the source's precision: `1975`, `1975-03`,
  `1975-03-12`. `1975` and `1975-03-12` do not contradict each other.

Sandbox: `src/screener/schema.py`, `src/screener/normalize.py`.
Upstream: `followthemoney` (`ftm ref schemata` in the opensanctions repo).

## 2. Crawlers and datasets

In OpenSanctions, `datasets/` holds about 590 crawlers. Each one turns a
government list (`us_ofac_sdn`, `eu_fsf`, `gb_hmt_sanctions`...) into FtM
entities with the `zavod` framework, using `rigour` for cleaning: ASCII folding,
removing org types (`LLC`, `OOO`), mapping country names to ISO codes, and parsing dates.
The same real person shows up in many lists, spelled differently each time.

Sandbox: `src/screener/data/generate.py` creates that situation with synthetic
people, companies and vessels across five fake "lists", with
transliteration variants, typos, reordered names, partial dates and different
country spellings.

## 3. Deduplication judgements: `pairs.jsonl`

`contrib/matcher_training/` replays the deduplication resolver's history into
`pairs.jsonl`: one row per human (or rule-based) judgement of whether two
entities are the same. Its `DATA.md` is the most important reference for this
sandbox:

* fields: `left`, `right`, `judgement` (positive / negative / unsure),
  `left_cluster`, `right_cluster`, `user` (hashed), `created_at`
* **split by cluster, not by row**, or the model sees the same real-world entity
  in train and test (leakage)
* `unsure` handling is an explicit decision you have to make
* rule-based `zavod/logic` judgements are easy negatives, so weigh or slice them
  separately

Sandbox: the generator writes the same format, and `split_pairs` /
`load_pairs` in `src/screener/data/io.py` are where those rules apply. Two of the
practice issues come straight from `DATA.md`.

## 4. Matching features and the model

OpenSanctions scores candidate pairs with matchers from `nomenklatura`
(`logic_v2`, `regression_v1`, and an experimental `er-unstable` model trained on the pairs
above). They combine:

* name evidence: exact normalised match, string similarity, token overlap,
  numbers in names (`Ocean Star 7` is not `Ocean Star 8`)
* birth date evidence: exact match, same year, contradiction
* country, identifier (passport, registration, IMO) and gender evidence
* schema compatibility

Sandbox: `src/screener/features/core.py` defines 13 such features, and the model
is an XGBoost classifier (`src/screener/model/train.py`) instead of a logistic
regression. Missing evidence is `NaN`, which XGBoost handles natively.

## 5. Serving: yente

`yente` is OpenSanctions' screening API. `POST /match/{dataset}` takes a batch
of named FtM-shaped queries, finds candidates with Elasticsearch (blocking),
scores them with a matcher, and returns ranked results with a `match` flag.

Sandbox: `src/screener/index.py` (an in-memory, IDF-weighted inverted index) and
`src/screener/api/` (FastAPI, Pydantic models with the same request shape).
