"""Stationary-bootstrap percentile confidence intervals (task S2; PLAN §2.1, N19).

Politis-Romano stationary bootstrap via `arch`, with the Politis-White (2004, corrected 2009)
optimal expected block length. P5 ledger ruling: block = ceil(stationary estimate), at least 1,
and for paired / multi-column data the max over columns (the most persistent series sets the
block). Percentile CIs; 10,000 reps by default (ROADMAP S2).

Paired CIs resample the *same days* for both series, which is what makes a Sharpe *difference*
testable when two strategies share market noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap, optimal_block_length

from edge_autopsy.stats.sharpe import PERIODS_PER_YEAR, _excess

DEFAULT_REPS = 10_000


def block_length(*series: np.ndarray) -> int:
    """ceil(Politis-White stationary block length), min 1; max over all series given."""
    best = 1
    for s in series:
        arr = np.asarray(s, dtype=float)
        cols = arr.reshape(len(arr), -1)
        for j in range(cols.shape[1]):
            b = float(optimal_block_length(cols[:, j])["stationary"].iloc[0])
            best = max(best, math.ceil(b))
    return best


def stationary_bootstrap_ci(
    x: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    alpha: float = 0.05,
    block: int | None = None,
    return_draws: bool = False,
) -> dict:
    """Percentile CI for stat_fn(x). x is 1-D, or 2-D with one column per paired series
    (rows = days, resampled jointly)."""
    arr = np.asarray(x, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("NaN in bootstrap input; slice to the evaluation window first")
    b = block_length(arr) if block is None else int(block)
    bs = StationaryBootstrap(b, arr, seed=seed)
    draws = bs.apply(lambda a: np.atleast_1d(stat_fn(a)), reps)[:, 0]
    out = {
        "estimate": float(stat_fn(arr)),
        "lo": float(np.quantile(draws, alpha / 2)),
        "hi": float(np.quantile(draws, 1 - alpha / 2)),
        "alpha": alpha,
        "block": b,
        "reps": reps,
        "seed": seed,
    }
    if return_draws:
        out["draws"] = draws
    return out


def _sr(a: np.ndarray) -> float:
    return float(a.mean() / a.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR))


def _sr_diff(a: np.ndarray) -> float:
    return _sr(a[:, 0]) - _sr(a[:, 1])


def sharpe_ci(
    r: pd.Series, rf: pd.Series, reps: int = DEFAULT_REPS, seed: int = 0, alpha: float = 0.05
) -> dict:
    """CI for the annualised (sqrt(252)) Sharpe of excess returns r - rf."""
    return stationary_bootstrap_ci(_excess(r, rf), _sr, reps=reps, seed=seed, alpha=alpha)


def sharpe_diff_ci(
    r_a: pd.Series,
    r_b: pd.Series,
    rf: pd.Series,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired CI for Sharpe(a) - Sharpe(b): both series resampled on the same days."""
    if not r_a.index.equals(r_b.index):
        raise ValueError("paired Sharpe difference needs identical date indices")
    x = np.column_stack([_excess(r_a, rf), _excess(r_b, rf)])
    return stationary_bootstrap_ci(x, _sr_diff, reps=reps, seed=seed, alpha=alpha)
