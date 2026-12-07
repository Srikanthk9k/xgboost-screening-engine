SHELL := /bin/bash
PY ?= .venv/bin/python
VENV_BIN := .venv/bin

# macOS: the xgboost wheel needs libomp. If Homebrew's libomp is not installed,
# borrow the copy that ships inside the scikit-learn wheel.
ifeq ($(shell uname -s),Darwin)
SKLEARN_OMP := $(firstword $(wildcard .venv/lib/python3*/site-packages/sklearn/.dylibs))
ifneq ($(SKLEARN_OMP),)
export DYLD_FALLBACK_LIBRARY_PATH := $(CURDIR)/$(SKLEARN_OMP)
endif
endif

.PHONY: venv install generate features features-spark train pipeline serve \
        test test-unit test-integration lint format docker-build up down test-docker \
        spark-docker clean

venv:
	python3 -m venv .venv
	$(VENV_BIN)/pip install --upgrade pip

install: venv
	$(VENV_BIN)/pip install -e ".[api,dev]"

generate:
	$(VENV_BIN)/screener generate

features:
	$(VENV_BIN)/screener features

features-spark:
	$(VENV_BIN)/screener features --spark

train:
	$(VENV_BIN)/screener train

pipeline:
	$(VENV_BIN)/screener pipeline

serve:
	$(VENV_BIN)/uvicorn screener.api.main:app --reload --port 8000

test:
	$(VENV_BIN)/pytest

test-unit:
	$(VENV_BIN)/pytest tests/unit

test-integration:
	$(VENV_BIN)/pytest tests/integration

lint:
	$(VENV_BIN)/ruff check .
	$(VENV_BIN)/ruff format --check .

format:
	$(VENV_BIN)/ruff check --fix .
	$(VENV_BIN)/ruff format .

docker-build:
	docker build --target runtime -t screener:runtime .

up:
	docker compose up --build

down:
	docker compose down

test-docker:
	docker compose --profile test run --rm --build tests

spark-docker:
	docker compose --profile spark run --rm --build spark-features

clean:
	rm -rf data artifacts .pytest_cache .ruff_cache spark-warehouse
