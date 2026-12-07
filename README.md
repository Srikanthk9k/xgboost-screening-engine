# screener: an XGBoost entity-screening sandbox

A small, end-to-end sanctions screening system for practicing data engineering,
ML and DevOps. It is modelled on [OpenSanctions](https://github.com/opensanctions/opensanctions):
the same FollowTheMoney-style entities, the same `pairs.jsonl` judgement format,
the same kinds of matching features, and a yente-style `/match` API.

**It runs end to end, and it is broken on purpose.** About 25 realistic bugs,
gaps and bad practices are planted across the code, tests, Docker setup, CI and
git history. Ten tests fail on a fresh checkout. Your job is to make them pass
and to work through the [practice issues](#practice-issues) below.

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Setup](#setup)
- [Using it](#using-it)
- [Tests](#tests)
- [Practice issues](#practice-issues)
- [Git workflow](#git-workflow)

## What it does

Given a query like "Omar Ivanov, born 1975-07-05, Lebanese", find the entries
on a sanctions list that are the same person, despite different spellings
("IVANOV OMAR", "Umar Ivanov"), partial dates (`1975`), country formats
(`LBN`, `lb`, `Lebanon`) and namesakes.

1. **Generate** synthetic source lists and human judgements
   (`data/raw/sources.jsonl`, `data/raw/pairs.jsonl`).
2. **Build features** for every judged pair with Pandas or PySpark
   (`data/features/pairs_features.parquet`).
3. **Train** an XGBoost classifier on the features (`artifacts/model/`).
4. **Serve** a FastAPI app that blocks candidates from the list, scores them
   with the model and returns ranked matches.

See [docs/OPENSANCTIONS_CONCEPTS.md](docs/OPENSANCTIONS_CONCEPTS.md) for which
OpenSanctions ideas each part adapts.

## Architecture

```
                 ┌──────────────────────┐
                 │ data/generate.py     │  synthetic lists + judgements
                 │ (FtM entities)       │  (OpenSanctions pairs.jsonl format)
                 └──────────┬───────────┘
              sources.jsonl │ pairs.jsonl
          ┌─────────────────┴──────────────────┐
          ▼                                    ▼
┌────────────────────┐              ┌──────────────────────┐
│ features/          │              │ features/            │
│ pandas_features.py │              │ spark_features.py    │   both call
│ (local, API)       │              │ (batch, Docker)      │   features/core.py
└─────────┬──────────┘              └──────────┬───────────┘
          └──────────────┬─────────────────────┘
                         ▼ pairs_features.parquet
               ┌─────────────────────┐
               │ model/train.py      │  cluster split → XGBoost → threshold
               └─────────┬───────────┘
                         ▼ artifacts/model/{model.json, metadata.json}
   ┌───────────────────────────────────────────────────────┐
   │ api/main.py (FastAPI)                                 │
   │  POST /match  → index.py (blocking) → model/predict.py │
   │  POST /score-pair, GET /healthz /readyz /model        │
   └───────────────────────────────────────────────────────┘
```

```
xgboost-screening-engine/
├── src/screener/
│   ├── schema.py            FtM-lite: Entity, schema hierarchy, property groups
│   ├── normalize.py         names, dates, countries, identifiers (rigour-style)
│   ├── data/generate.py     synthetic sanctions lists and judgement pairs
│   ├── data/io.py           load pairs, label them, train/test split
│   ├── features/core.py     the 13 pairwise features (shared)
│   ├── features/pandas_features.py
│   ├── features/spark_features.py
│   ├── model/train.py       XGBoost training, threshold, metrics
│   ├── model/predict.py     Scorer used by the API
│   ├── index.py             IDF-weighted blocking index (yente/ES stand-in)
│   ├── api/                 FastAPI app and Pydantic schemas
│   ├── config.py, cli.py    settings and the `screener` command
├── tests/unit/              feature logic, normalisation, data, schema
├── tests/integration/       pipeline, API, Spark/Pandas parity
├── configs/config.yaml
├── data/                    snapshot: raw lists, judgement pairs, features
├── artifacts/model/         snapshot: trained XGBoost model + metadata
├── Dockerfile               multi-stage: builder, test, runtime, spark
├── docker-compose.yml       pipeline → api; spark and test profiles
├── .github/workflows/ci.yml lint, test matrix, docker build
├── docs/issues/             one file per practice issue (for GitHub issues)
└── Makefile
```

## Setup

### Local (Pandas path)

Needs Python 3.9+ (Docker and CI use 3.12).

```bash
cd xgboost-screening-engine
make install        # creates .venv inside this folder and installs .[api,dev]
make serve          # http://localhost:8000/docs, using the committed snapshot
make pipeline       # regenerate data → features → model
```

Everything the app needs is in this folder. The repo includes a snapshot of the
generated data (`data/`) and the trained model (`artifacts/model/`), so the API
runs straight after `make install`. `make pipeline` rebuilds both from scratch
(and shows up in `git status`, since the model files get a new timestamp).

**macOS:** the xgboost wheel needs the OpenMP runtime (`libomp`). Either
`brew install libomp`, or let the Makefile point `DYLD_FALLBACK_LIBRARY_PATH`
at the copy that ships inside scikit-learn. That's automatic for `make`
targets. For bare commands, export it yourself:

```bash
export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.9/site-packages/sklearn/.dylibs
```

### Docker (everything, including Spark)

```bash
docker compose up --build                          # pipeline, then API on :8000
docker compose --profile spark run --rm spark-features
docker compose --profile test run --rm tests
```

The Spark path needs Java, so on a Mac it is easiest in Docker.

## Using it

```bash
curl -s localhost:8000/match -H 'content-type: application/json' \
     -d @examples/match.json | python3 -m json.tool
```

The request shape follows yente:

```json
{
  "queries": {
    "q1": {"schema": "Person",
           "properties": {"name": ["Omar Ivanov"], "birthDate": ["1975-07-05"],
                          "nationality": ["Lebanon"]}}
  },
  "limit": 3,
  "explain": true
}
```

`explain: true` returns the feature vector of every result. Other endpoints are
`POST /score-pair` (score two entities directly), `GET /model`, `GET /healthz`
and `GET /readyz`. Interactive docs are at `/docs`.

CLI: `screener generate | features [--spark] | train | pipeline | serve`.

## Tests

```bash
make test               # everything (Spark tests skip without Java)
make test-unit
make test-integration
make lint
```

On a fresh checkout you should see **10 failed, 70 passed, 1 skipped**. The failures are the
first practice issues. Don't change a test to make it pass unless the issue
says the test is wrong.

## Practice issues

Each issue has a file in [`docs/issues/`](docs/issues/), so you can turn them
into GitHub issues with `scripts/create_github_issues.sh` once the repo is on
GitHub (needs the GitHub CLI). Difficulty: ★ quick, ★★ some digging, ★★★ design work.

### A. Feature logic and data

| # | Issue | Where it shows up | ★ |
|---|---|---|---|
| 01 | **Accents are not folded.** `José González` and `Jose Gonzalez` don't compare equal, which quietly weakens every name feature. | `test_ascii_text_folds_diacritics` · `normalize.py` | ★ |
| 02 | **Partial birth dates are treated as contradictions.** A list that only knows `1975` "disagrees" with `1975-03-12`. There is a correct helper in `normalize.py` that nobody calls. | `test_dob_disjoint_respects_date_precision` · `features/core.py` | ★ |
| 03 | **A name that normalises to nothing crashes the token-overlap feature.** A company alias of just `"LLC"` raises `ZeroDivisionError`, and the API returns a 500. | `test_token_overlap_when_a_name_normalises_to_nothing`, `test_match_company_named_only_by_legal_form` | ★ |
| 04 | **The train/test split leaks.** Rows are split at random, so the same real-world entity is in both sets and the metrics are too good to be true. Split by cluster as `DATA.md` upstream describes. Expect the fix to drop many cross-cluster negatives from the test set and move the threshold. Then check `examples/match.json` again and see who now counts as a match. | `test_split_has_no_cluster_leakage` · `data/io.py` | ★★ |
| 05 | **`unsure` judgements are silently made negative.** Decide whether to drop, map or down-weight them, and measure the effect. | `TODO(practice)` in `data/io.py` | ★★ |
| 06 | **The threshold is tuned on the test set.** Add a validation split and report honest test metrics. | `TODO(practice)` in `model/train.py` | ★★ |
| 07 | **Spark and Pandas disagree on labels.** The Spark job treats `unsure` as positive and the Pandas one as negative. Make one source of truth for labelling. | `test_spark_matches_pandas` (Docker) · `features/spark_features.py` | ★★ |
| 08 | **Rule-based negatives dominate.** Most negatives come from the `zavod/logic` user and are easy. Try `sample_weight`, and track `f1_human_only`. | `model/train.py`, `metadata.json` | ★★★ |

### B. Serving

| # | Issue | Where it shows up | ★ |
|---|---|---|---|
| 09 | **Training/serving skew.** The API builds its feature matrix in a different column order from training. Try `examples/match.json`: "IVANOV OMAR", same birth date, scores 0.003. | `test_serving_matches_training` · `model/predict.py` | ★★ |
| 10 | **Impossible birth dates pass validation.** `1975-13-45` is accepted. | `test_match_rejects_invalid_queries[query5]` · `api/schemas.py` | ★ |
| 11 | **The threshold override isn't bounded.** `threshold: 1.5` is accepted. | `test_match_rejects_out_of_range_threshold` | ★ |
| 12 | **`/readyz` always says ready**, even with no model loaded, so a load balancer would send traffic to a broken pod. | `test_readyz_without_model_is_not_ready` · `api/main.py` | ★ |
| 13 | **Results aren't grouped by real-world entity.** The same person shows up three times (once per list). Group by cluster or merge the records first, as OpenSanctions does. | `/match` output | ★★★ |
| 14 | **No request logging, timing or metrics.** Add a middleware and a `/metrics` endpoint. | `api/main.py` | ★★ |

### C. Docker

| # | Issue | ★ |
|---|---|---|
| 15 | **No layer caching for dependencies.** `COPY . .` comes before `pip install`, so every code change reinstalls everything. Copy `pyproject.toml` first. | ★ |
| 16 | **`.dockerignore` only lists `.git`.** `.venv/`, `data/` and `artifacts/` are sent into the build context. | ★ |
| 17 | **The runtime image runs as root.** Add a non-root user. | ★ |
| 18 | **The Spark image hard-codes an amd64 `JAVA_HOME`.** On Apple Silicon the path is `...-arm64`, and Spark fails to start. | ★★ |
| 19 | **No healthchecks.** Add `HEALTHCHECK` to the image and `healthcheck:` to the compose `api` service. | ★ |
| 20 | **The runtime image carries the whole source tree.** It only needs the venv and `configs/`. Measure the image size before and after. | ★★ |

### D. CI (`.github/workflows/ci.yml`)

| # | Issue | ★ |
|---|---|---|
| 21 | **Lint fails:** there's an unused import. | ★ |
| 22 | **The pip cache points at `requirements.txt`**, which doesn't exist, so `setup-python` errors out. | ★ |
| 23 | **The docker job builds `docker/Dockerfile`**, which is the wrong path. | ★ |
| 24 | **Spark tests never run in CI.** Add a job with `actions/setup-java` that runs `pytest -m spark`. | ★★ |
| 25 | **No image is published.** Push to GHCR on `main` with a commit-SHA tag. | ★★ |

## Git workflow

This is a standalone repository. It doesn't depend on the opensanctions code;
that was only the reference it was modelled on. Push it to a GitHub repo of your
own and the workflow in `.github/workflows/` runs on every push.

```bash
cd xgboost-screening-engine
git log --oneline --all --graph
```

Branches:

- `main`: the broken starting point.
- `practice/tune-depth` and `practice/tune-lr`: two "experiments" that edit the
  same lines of `DEFAULT_PARAMS`. Merge both into `main` and resolve the conflict.
  Then try the same with `git rebase`.
- `solutions/reference`: one possible fix for issues 01–04, 09–12 and 21. Try
  first, then compare with `git diff main solutions/reference -- <file>`.

Suggested flow per issue: `git switch -c fix/02-partial-dates`, write the fix,
run `make test lint`, commit with a message that names the issue, open a PR
against your own repo, and watch CI.

Suggested order: 21–23 (green CI first), 01–03, 10–12, 04, 09, 15–19, then the ★★★ items.

## Data and licensing

All data is synthetic, generated by `screener generate`. No OpenSanctions data
is included (theirs is CC BY-NC). The code is MIT and written for this sandbox.
It follows the ideas in OpenSanctions, nomenklatura and yente, but doesn't copy
their code.
