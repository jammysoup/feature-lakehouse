.PHONY: install lint format typecheck test check simulate inspect clean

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

clean:
	rm -rf data/ .pytest_cache/ .mypy_cache/ .ruff_cache/ .coverage htmlcov/
