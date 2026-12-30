.PHONY: install lint format typecheck test check simulate simulate-chaos simulate-drift inspect ingest transform views-deploy views-audit features-catalog features-build online-sync online-parity ml-train ml-models ml-top-risk pipeline clean

PYTHON ?= /Library/Frameworks/Python.framework/Versions/3.11/bin/python3

install:
	uv sync --extra dev --python $(PYTHON)

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

typecheck:
	uv run mypy src tests

test:
	uv run pytest --cov=feature_lakehouse --cov-report=term-missing

check: lint typecheck test

simulate:
	uv run lakehouse simulate --days 60 --tenants 150 --profile baseline --seed 42

simulate-chaos:
	uv run lakehouse simulate --days 60 --tenants 150 --profile chaos --seed 42

simulate-drift:
	uv run lakehouse simulate --days 90 --tenants 150 --profile drift --seed 42

inspect:
	uv run lakehouse inspect

ingest:
	uv run lakehouse ingest

transform:
	uv run lakehouse transform

views-deploy:
	uv run lakehouse views deploy

views-audit:
	uv run lakehouse views audit --fail-on-drift

features-catalog:
	uv run lakehouse features catalog

features-build:
	uv run lakehouse features build --warmup-days 7 --horizon-days 14

online-sync:
	uv run lakehouse online sync

online-parity:
	uv run lakehouse online verify-parity --fail-on-mismatch

ml-train:
	uv run lakehouse ml train

ml-models:
	uv run lakehouse ml models

ml-top-risk:
	uv run lakehouse ml top-risk --limit 10

pipeline: simulate-chaos ingest transform views-deploy views-audit features-build online-sync online-parity ml-train ml-top-risk

clean:
	rm -rf data/ .pytest_cache/ .mypy_cache/ .ruff_cache/ .coverage htmlcov/
