"""Matplotlib charts returned as base64 PNG strings (embedded in the static report).

Colours: a validated colour-blind-safe set; strategy and profile colours are fixed, never
cycled. Every chart's numbers also appear in a table or caption of the report.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

# A non-writable home (containers) makes matplotlib warn and rebuild its cache on every import.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "portfolio_sim_mpl"))

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (BLUE, ORANGE, AQUA)
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_DPI = 110


def _style(ax: Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def _title(ax: Axes, text: str) -> None:
    ax.set_title(text, fontsize=9.5, color=INK, loc="left")


def _png(fig: Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=_DPI, metadata={"Software": None})
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def account_curves(returns: pd.DataFrame, profiles: pd.Series, order: Sequence[str]) -> str:
    """Growth of 1 for every account, one panel per profile; the median account is bold."""
    present = [p for p in order if (profiles == p).any()]
    fig = Figure(figsize=(11, 3.2), layout="constrained")
    for i, profile in enumerate(present):
        ax = fig.add_subplot(1, len(present), i + 1)
        members = [c for c in returns.columns if profiles[c] == profile]
        growth = (1.0 + returns[members]).cumprod()
        ax.plot(growth.index, growth.to_numpy(), color=BLUE, linewidth=0.7, alpha=0.3)
        ax.plot(growth.index, growth.median(axis=1), color=INK, linewidth=1.8)
        _title(ax, f"{profile} ({len(members)} accounts, median in black)")
        ax.set_xlabel("trading day", fontsize=8, color=MUTED)
        _style(ax)
    return _png(fig)


def strategy_curves(indexes: Mapping[str, pd.DataFrame]) -> str:
    """Per profile: growth of 1 of each strategy (``{label: profile_index table}``)."""
    profiles = list(next(iter(indexes.values())).columns)
    fig = Figure(figsize=(11, 3.3), layout="constrained")
    axes = []
    for i, profile in enumerate(profiles):
        ax = fig.add_subplot(1, len(profiles), i + 1)
        axes.append(ax)
        for (label, table), colour in zip(indexes.items(), SERIES, strict=False):
            ax.plot(table.index, table[profile], color=colour, linewidth=1.6, label=label)
        _title(ax, f"{profile}: average account, growth of 1")
        ax.set_xlabel("trading day", fontsize=8, color=MUTED)
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(indexes), frameon=False, fontsize=8.5)
    return _png(fig)


def allocation_vs_bands(samples: Sequence[tuple[str, pd.DataFrame, Mapping[str, pd.DataFrame]]],
                        classes: Sequence[str]) -> str:
    """One row per sample account, one panel per asset class: weight against its IPS band.

    ``samples``: ``(label, daily rows indexed by day, {class: min/max/target by day})``.
    """
    fig = Figure(figsize=(11, 2.1 * len(samples)), layout="constrained")
    axes = fig.subplots(len(samples), len(classes), squeeze=False)
    for r, (label, daily, bands) in enumerate(samples):
        for c, cls in enumerate(classes):
            ax, band = axes[r][c], bands[cls]
            ax.fill_between(band.index, band["min"], band["max"], color=GRID, linewidth=0,
                            step="post")
            ax.plot(band.index, band["target"], color=MUTED, linewidth=0.8, linestyle="--",
                    drawstyle="steps-post")
            ax.plot(daily.index, daily[f"w_{cls}"], color=BLUE, linewidth=1.2)
            _title(ax, f"{label}: {cls}" if c == 0 else cls)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_ylim(bottom=0)
            _style(ax)
    return _png(fig)


def bars(counts: Mapping[str, int], title: str) -> str:
    """Horizontal bars of counts, largest on top, each labelled with its value."""
    items = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
    fig = Figure(figsize=(5.4, 0.9 + 0.32 * max(len(items), 1)), layout="constrained")
    ax = fig.add_subplot()
    _title(ax, title)
    _style(ax)
    if not items:
        ax.text(0.5, 0.5, "none", ha="center", va="center", color=MUTED, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return _png(fig)
    drawn = ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.6)
    ax.bar_label(drawn, fmt="%d", padding=3, fontsize=8, color=INK)
    ax.margins(x=0.15)
    ax.grid(False, axis="y")
    return _png(fig)


def cure_histogram(cure_days: Sequence[int], window: int) -> str:
    """Number of cured passive breaches by cure time, with the cure window marked."""
    counts: dict[int, int] = {}
    for d in cure_days:
        counts[d] = counts.get(d, 0) + 1
    fig = Figure(figsize=(5.4, 2.8), layout="constrained")
    ax = fig.add_subplot()
    _title(ax, f"Passive breaches by cure time (window K = {window} days)")
    if counts:
        drawn = ax.bar(list(counts), list(counts.values()), color=BLUE, width=0.7)
        ax.bar_label(drawn, fmt="%d", padding=2, fontsize=8, color=INK)
        ax.set_xticks(range(min(counts), max(counts) + 1))
        ax.margins(y=0.15)
    ax.axvline(window + 0.5, color=INK, linewidth=1, linestyle="--")
    ax.set_xlabel("trading days to cure", fontsize=8, color=MUTED)
    _style(ax)
    return _png(fig)
