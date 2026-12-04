"""Small statistics helpers (no scipy): percentiles and Student-t confidence intervals."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

# Two-sided 95% critical values of Student's t for 1..30 degrees of freedom (standard table).
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t_critical(df: int) -> float:
    """95% two-sided critical value (1.96 beyond 30 degrees of freedom)."""
    if df < 1:
        raise ValueError("df must be >= 1")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def mean_ci(values: Sequence[float | None]) -> tuple[float | None, float | None, int]:
    """``(mean, 95% half-width, n)`` over the non-missing values (half-width None if n < 2)."""
    known = [float(v) for v in values if v is not None and not math.isnan(v)]
    n = len(known)
    if n == 0:
        return None, None, 0
    mean = statistics.fmean(known)
    if n < 2:
        return mean, None, n
    return mean, t_critical(n - 1) * statistics.stdev(known) / math.sqrt(n), n


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, ``q`` in (0, 1] (None for no values)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]
