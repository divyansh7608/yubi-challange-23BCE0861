.PHONY: install test run bench lint

install:
	uv sync

test:
	uv run pytest -m "not slow"

run:
	uv run python -m portfolio_sim.cli

bench:
	@echo "bench not implemented yet (lands in Phase 11)"

lint:
	uv run ruff check .
