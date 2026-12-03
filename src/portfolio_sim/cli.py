"""CLI entry point. Real argument parsing (--seed, --backend, --scenario) lands in Phase 8."""

from portfolio_sim.orchestrator import run_simulation


def main() -> None:
    run_simulation()


if __name__ == "__main__":
    main()
