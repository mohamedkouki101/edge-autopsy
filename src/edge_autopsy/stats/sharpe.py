"""Sharpe inference (tasks S1, S3; PLAN §2.1).

Conventions (P5 ledger ruling): `sr` is the per-period (daily) Sharpe ratio of excess returns,
mean / std (ddof 1), *not* annualised; T is the number of periods; kurtosis is Pearson
(normal = 3). Annualised Sharpe is for display only.

- `psr`: Probabilistic Sharpe Ratio, P(true SR > sr_star) given non-normal returns
  (Bailey & Lopez de Prado 2012, N21).
- `lo_factor` / `lo_adjusted_sharpe`: Lo (2002) annualisation that accounts for serial
  correlation (S32): SR(q) = q / sqrt(q + 2 sum_{k<q} (q-k) rho_k) x SR.
- `expected_max_sr` / `deflated_sharpe`: Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014,
  S3): PSR against SR0 = E[max of N trial Sharpes under the null], with V[SR] taken from the
  trials actually run and N passed separately (P5 ledger ruling).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

PERIODS_PER_YEAR = 252
EULER_GAMMA = 0.5772156649015329


def _excess(r: pd.Series, rf: pd.Series) -> np.ndarray:
    x = (r - rf.reindex(r.index)).to_numpy(dtype=float)
    if np.isnan(x).any():
        raise ValueError("returns or rf contain NaN; slice to the evaluation window first")
    return x


def moments(r: pd.Series, rf: pd.Series) -> dict:
    """Per-period Sharpe, T, sample skewness and Pearson kurtosis of excess returns."""
    x = _excess(r, rf)
    return {
        "sr": float(x.mean() / x.std(ddof=1)),
        "T": len(x),
        "skew": float(stats.skew(x, bias=False)),
        "kurt": float(stats.kurtosis(x, fisher=False, bias=False)),
    }


def psr(sr: float, T: int, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: Phi((sr - sr*) sqrt(T-1) / sqrt(1 - g3 sr + (g4-1)/4 sr^2))."""
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom <= 0:
        raise ValueError(f"PSR variance term is not positive ({denom:.4g}); check moments")
    z = (sr - sr_star) * math.sqrt(T - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z))


def lo_factor(rho: np.ndarray, q: int) -> float:
    """Lo (2002) eta(q): q / sqrt(q + 2 sum_{k=1}^{q-1} (q-k) rho_k). sqrt(q) if rho = 0."""
    rho = np.asarray(rho, dtype=float)[: q - 1]
    if len(rho) != q - 1:
        raise ValueError(f"need q-1 = {q - 1} autocorrelations, got {len(rho)}")
    k = np.arange(1, q)
    inner = q + 2.0 * float(np.sum((q - k) * rho))
    return q / math.sqrt(inner)


def autocorrelations(x: np.ndarray, n_lags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    den = float(x @ x)
    return np.array([float(x[k:] @ x[:-k]) / den for k in range(1, n_lags + 1)])


def lo_adjusted_sharpe(r: pd.Series, rf: pd.Series, q: int = PERIODS_PER_YEAR) -> float:
    """Annualised Sharpe with Lo's autocorrelation-adjusted factor (all q-1 sample lags)."""
    x = _excess(r, rf)
    sr = x.mean() / x.std(ddof=1)
    return float(sr * lo_factor(autocorrelations(x, q - 1), q))


def expected_max_sr(var_sr: float, n_trials: int) -> float:
    """SR0 = sqrt(V[SR]) ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))), g = Euler-Mascheroni."""
    if n_trials < 2:
        raise ValueError(f"need at least 2 trials for the false-strategy benchmark, got {n_trials}")
    g = EULER_GAMMA
    z = (1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * z)


def deflated_sharpe(
    sr: float,
    T: int,
    skew: float,
    kurt: float,
    sr_trials: np.ndarray,
    n_trials: int | None = None,
) -> float:
    """DSR = PSR(sr, T, skew, kurt, sr_star = SR0). All Sharpes per-period.

    V[SR] is the sample variance (ddof 1) of `sr_trials`; N defaults to len(sr_trials) but can be
    larger (pre-registered N counts trials that have no Sharpe of their own, e.g. inner fits).
    """
    sr_trials = np.asarray(sr_trials, dtype=float)
    if len(sr_trials) < 2:
        raise ValueError("need at least 2 trial Sharpes to estimate V[SR]")
    n = len(sr_trials) if n_trials is None else int(n_trials)
    sr0 = expected_max_sr(float(np.var(sr_trials, ddof=1)), n)
    return psr(sr, T, skew, kurt, sr_star=sr0)
