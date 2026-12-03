.PHONY: install test test-all run bench lint

install:
	uv sync

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

run:
	uv run python -m portfolio_sim run

bench:
	@echo "bench not implemented yet (lands in Phase 11)"

lint:
	uv run ruff check .
