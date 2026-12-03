"""Sanity plot of simulated market paths (BUILD_PLAN Phase 3 "Done when" check).

Usage: ``uv run python scripts/plot_market.py [--seed N]`` -> ``reports/market_paths.png``.
One row per world (baseline + each shipped scenario); crisis/volatile regimes are shaded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import AssetClass
from portfolio_sim.market import (
    Regime,
    Scenario,
    load_market_config,
    load_scenario,
    load_universe,
    simulate_market,
)

ROOT = Path(__file__).resolve().parents[1]
SERIES = ("GSEC_10Y", "BBB_CORP_3", "AA_CORP_2", "LEAFCO_EQ", "GOLD_ETF", "LIQUID_FUND")
SHADE = {Regime.VOLATILE: "#f2d98c", Regime.CRISIS: "#f2a0a0"}


def main() -> None:
    """Simulate baseline + scenarios for one seed and save a grid of rebased price paths."""
    parser = argparse.ArgumentParser()
    sim = load_yaml(ROOT / "config" / "simulation.yaml")
    parser.add_argument("--seed", type=int, default=int(sim["seed"]))
    args = parser.parse_args()

    cfg = load_market_config(ROOT / "config" / "simulation.yaml")
    universe = load_universe(ROOT / "config" / "universe.yaml", cfg.factors)
    equities = [i for i, a in universe.assets.items() if a.asset_class is AssetClass.EQUITY]
    worlds: list[Scenario | None] = [None] + [
        load_scenario(p) for p in sorted((ROOT / "config" / "scenarios").glob("*.yaml"))
    ]

    fig, axes = plt.subplots(len(worlds), 1, figsize=(12, 3.2 * len(worlds)), sharex=True)
    for ax, sc in zip(axes, worlds, strict=True):
        path = simulate_market(universe, cfg, seed=args.seed, n_days=int(sim["trading_days"]),
                               scenario=sc)
        h = path.history(path.n_days - 1)
        for t, regime in enumerate(path.regime_path()):
            if regime in SHADE:
                ax.axvspan(t - 0.5, t + 0.5, color=SHADE[regime], lw=0)
        ax.plot(h.equal_weight_index(equities), lw=2, color="black", label="EQUITY EW index")
        for iid in SERIES:
            col = h.column(iid)
            ax.plot(100 * col / col[0], lw=1, label=iid)
        ax.set_title(f"{sc.name if sc else 'baseline'} (seed {args.seed}); "
                     "shading: yellow=volatile, red=crisis")
        ax.set_ylabel("rebased = 100")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("trading day")
    out = ROOT / "reports" / "market_paths.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
