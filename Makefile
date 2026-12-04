.PHONY: install test test-all run record replay bench lint dashboard

# Model used by `make record` (override: make record LLM_MODEL=qwen2.5:7b)
RECORD_MODEL := $(or $(LLM_MODEL),qwen2.5:3b)
REPLAY_FILE ?= data/llm_replay/default.jsonl

install:
	uv sync

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

run:
	uv run python -m portfolio_sim run

record: export LLM_MODEL := $(RECORD_MODEL)
record:
	uv run python -m portfolio_sim run --backend llm --record $(REPLAY_FILE)

replay:
	uv run python -m portfolio_sim run --backend replay --replay $(REPLAY_FILE)

bench:
	uv run python -m portfolio_sim bench

lint:
	uv run ruff check .

# Streamlit dashboard on http://localhost:8501 (Ctrl+C to stop)
dashboard:
	uv run python -m portfolio_sim dashboard
