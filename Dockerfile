FROM python:3.12.16-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    MPLCONFIGDIR=/tmp/matplotlib \
    DASHBOARD_ADDRESS=0.0.0.0

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY data ./data
RUN uv sync --frozen --no-dev

# Runtime must not touch the network: --no-sync forbids any re-resolve/install.
# Extra arguments are passed to the CLI: `docker run img --seed 7` runs `... portfolio_sim --seed 7`
# (`run` is the default subcommand). Dashboard: `docker run -p 8501:8501 <img> dashboard`.
EXPOSE 8501
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "python", "-m", "portfolio_sim"]
CMD ["run"]
