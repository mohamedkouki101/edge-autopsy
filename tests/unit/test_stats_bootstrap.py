"""S2: stationary-bootstrap percentile CIs (arch, Politis-White block length, N19)."""

import math

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.stats.bootstrap import (
    block_length,
    sharpe_ci,
    sharpe_diff_ci,
    stationary_bootstrap_ci,
)


def ar1(n, phi, mu, sigma, rng):
    e = rng.normal(0, sigma, n + 200)
    x = np.empty(n + 200)
    x[0] = e[0]
    for t in range(1, n + 200):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:] + mu


def test_block_length_is_ceil_of_politis_white_stationary_min_one_and_max_over_series():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=5000)
    persistent = ar1(5000, 0.8, 0.0, 1.0, rng)
    b_iid, b_pers = block_length(iid), block_length(persistent)
    assert isinstance(b_iid, int) and b_iid >= 1
    assert b_pers > b_iid  # more dependence -> longer blocks
    assert block_length(iid, persistent) == b_pers  # paired: the most persistent series wins
    assert block_length(persistent, iid) == b_pers  # ... whatever the order
    assert block_length(np.column_stack([persistent, iid])) == b_pers  # 2-D: max over columns
    from arch.bootstrap import optimal_block_length

    assert b_pers == max(1, math.ceil(optimal_block_length(persistent)["stationary"].iloc[0]))


def test_ci_is_reproducible_brackets_estimate_and_narrows_with_more_data():
    rng = np.random.default_rng(1)
    x = rng.normal(0.05, 1.0, 4000)
    a = stationary_bootstrap_ci(x, np.mean, reps=2000, seed=7)
    b = stationary_bootstrap_ci(x, np.mean, reps=2000, seed=7)
    assert a == b
    assert a["lo"] < a["estimate"] < a["hi"]
    assert a["estimate"] == pytest.approx(x.mean())
    assert a["reps"] == 2000 and a["block"] >= 1
    # i.i.d. mean: CI width ~ 2 * 1.96 / sqrt(n)
    assert a["hi"] - a["lo"] == pytest.approx(2 * 1.96 / math.sqrt(4000), rel=0.2)
    short = stationary_bootstrap_ci(x[:1000], np.mean, reps=2000, seed=7)
    assert short["hi"] - short["lo"] > a["hi"] - a["lo"]


def test_ci_uses_percentiles_of_the_bootstrap_distribution():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 500)
    out = stationary_bootstrap_ci(x, np.mean, reps=1000, seed=3, alpha=0.10, return_draws=True)
    assert out["lo"] == pytest.approx(np.quantile(out["draws"], 0.05))
    assert out["hi"] == pytest.approx(np.quantile(out["draws"], 0.95))


def test_sharpe_ci_is_annualised_on_excess_returns_and_rejects_nan():
    idx = pd.bdate_range("2000-01-03", periods=3000)
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0006, 0.01, 3000), idx)
    rf = pd.Series(0.0001, idx)
    out = sharpe_ci(r, rf, reps=1000, seed=0)
    x = r - rf
    assert out["estimate"] == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))
    assert out["lo"] < out["estimate"] < out["hi"]
    with pytest.raises(ValueError):
        sharpe_ci(r.where(r.index != idx[5]), rf, reps=10, seed=0)


def test_paired_sharpe_difference_uses_the_same_resampled_days():
    """Two strategies sharing a common noise term: the paired CI for the difference must be
    much narrower than the one you would get from bootstrapping them independently."""
    idx = pd.bdate_range("2000-01-03", periods=4000)
    rng = np.random.default_rng(5)
    common = rng.normal(0, 0.01, 4000)
    a = pd.Series(common + rng.normal(0.0004, 0.002, 4000), idx)
    b = pd.Series(common + rng.normal(0.0002, 0.002, 4000), idx)
    rf = pd.Series(0.0, idx)
    d = sharpe_diff_ci(a, b, rf, reps=1000, seed=0)
    ca, cb = sharpe_ci(a, rf, reps=1000, seed=0), sharpe_ci(b, rf, reps=1000, seed=1)
    assert d["estimate"] == pytest.approx(ca["estimate"] - cb["estimate"])
    paired_width = d["hi"] - d["lo"]
    indep_width = math.hypot(ca["hi"] - ca["lo"], cb["hi"] - cb["lo"])
    assert paired_width < 0.5 * indep_width
    assert d["lo"] > 0  # the planted 2 bp/day gap is detected only because of pairing
    with pytest.raises(ValueError):
        sharpe_diff_ci(a, b.iloc[1:], rf, reps=10, seed=0)


@pytest.mark.slow
def test_sharpe_ci_covers_the_true_sharpe_about_95_percent_on_ar1():
    """S2 acceptance. AR(1) phi = 0.2: true per-period Sharpe = mu / (sigma / sqrt(1 - phi^2))."""
    phi, mu, sigma, n, sims = 0.2, 0.0005, 0.01, 2000, 300
    true_sr = mu / (sigma / math.sqrt(1 - phi**2)) * math.sqrt(252)
    idx = pd.bdate_range("2000-01-03", periods=n)
    rf = pd.Series(0.0, idx)
    rng = np.random.default_rng(10)
    hits = 0
    for s in range(sims):
        r = pd.Series(ar1(n, phi, mu, sigma, rng), idx)
        ci = sharpe_ci(r, rf, reps=1000, seed=s)
        hits += ci["lo"] <= true_sr <= ci["hi"]
    coverage = hits / sims
    print(f"coverage {coverage:.3f} over {sims} sims")
    assert 0.90 <= coverage <= 0.99  # binomial sd at 0.95 with 300 sims = 0.013
