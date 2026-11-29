"""S1 (and S3 below): Sharpe inference. Per-period (daily) Sharpe ratios throughout; kurtosis
is Pearson (normal = 3). Sources: Lo (2002) S32; Bailey & Lopez de Prado PSR (N21), DSR (S3)."""

import math

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.stats.sharpe import (
    deflated_sharpe,
    expected_max_sr,
    lo_adjusted_sharpe,
    lo_factor,
    moments,
    psr,
)

# ---------------------------------------------------------------- PSR


def test_psr_hand_example_normal_returns():
    # SR 0.1 per period, T = 101, skew 0, kurt 3:
    # z = 0.1 * sqrt(100) / sqrt(1 - 0 + (3 - 1)/4 * 0.01) = 0.99751 -> Phi(z) = 0.84074
    assert psr(0.1, 101, 0.0, 3.0) == pytest.approx(0.8407413278, abs=1e-9)


def test_psr_hand_example_with_negative_skew_and_fat_tails():
    # z = 0.1 * 10 / sqrt(1 + 0.1 + 5/4 * 0.01) = 0.94809 -> 0.82846
    assert psr(0.1, 101, -1.0, 6.0) == pytest.approx(0.8284584164, abs=1e-9)


def test_psr_is_one_half_at_the_benchmark_in_the_symmetric_case():
    """S1 acceptance: PSR(sr = 0) = 0.5 when skew = 0 (any kurtosis)."""
    for kurt in (3.0, 5.0, 12.0):
        assert psr(0.0, 500, 0.0, kurt) == 0.5
    assert psr(0.05, 500, 0.0, 3.0, sr_star=0.05) == 0.5


def test_psr_rises_with_sr_and_sample_length_and_falls_with_bad_tails():
    assert psr(0.05, 1000, 0, 3) > psr(0.02, 1000, 0, 3) > 0.5
    assert psr(0.05, 2000, 0, 3) > psr(0.05, 1000, 0, 3)
    assert psr(0.05, 1000, -2, 3) < psr(0.05, 1000, 0, 3)
    assert psr(0.05, 1000, 0, 20) < psr(0.05, 1000, 0, 3)
    assert psr(-0.05, 1000, 0, 3) < 0.5


def test_moments_returns_per_period_sharpe_T_skew_and_pearson_kurtosis():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 200_000))
    rf = pd.Series(0.0002, index=r.index)
    m = moments(r, rf)
    assert m["sr"] == pytest.approx(0.0008 / 0.01, rel=0.05)
    assert m["T"] == 200_000
    assert m["skew"] == pytest.approx(0.0, abs=0.03)
    assert m["kurt"] == pytest.approx(3.0, abs=0.05)  # Pearson, not excess


# ---------------------------------------------------------------- Lo (2002)


def test_lo_factor_hand_examples():
    assert lo_factor(np.array([]), 1) == 1.0
    assert lo_factor(np.zeros(251), 252) == pytest.approx(math.sqrt(252))
    # q = 2, rho1 = 0.5: 2 / sqrt(2 + 2*1*0.5) = 2/sqrt(3)
    assert lo_factor(np.array([0.5]), 2) == pytest.approx(1.1547005384, abs=1e-10)
    # q = 3, rho = (0.5, 0.25): 3 / sqrt(3 + 2*(2*0.5 + 1*0.25)) = 3/sqrt(5.5)
    assert lo_factor(np.array([0.5, 0.25]), 3) == pytest.approx(1.2792042981, abs=1e-10)


def test_lo_factor_matches_the_ar1_closed_form():
    q, rho = 252, 0.1
    r = rho ** np.arange(1, q)
    inner = q + 2 * rho / (1 - rho) * ((q - 1) - rho * (1 - rho ** (q - 1)) / (1 - rho))
    assert lo_factor(r, q) == pytest.approx(q / math.sqrt(inner), rel=1e-12)


def test_lo_adjusted_sharpe_shrinks_with_positive_autocorrelation():
    rng = np.random.default_rng(1)
    n, phi = 40_000, 0.3
    e = rng.normal(0, 0.01, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    r = pd.Series(x + 0.0004)
    rf = pd.Series(0.0, index=r.index)
    naive = moments(r, rf)["sr"] * math.sqrt(252)
    lo = lo_adjusted_sharpe(r, rf)
    assert lo < naive  # positively autocorrelated returns: sqrt(252) overstates
    iid = pd.Series(e + 0.0004)
    assert lo_adjusted_sharpe(iid, rf) == pytest.approx(
        moments(iid, rf)["sr"] * math.sqrt(252), rel=0.1
    )


def test_lo_adjusted_sharpe_uses_every_lag_up_to_q_minus_1():
    """AR(1) phi = 0.5, q = 5: eta = 5 / sqrt(5 + 2(4*.5 + 3*.25 + 2*.125 + 1*.0625)) =
    5/sqrt(11.125). Using lag 1 only would give 5/sqrt(9): 11 % off."""
    rng = np.random.default_rng(2)
    n, phi = 400_000, 0.5
    e = rng.normal(0, 0.01, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    r = pd.Series(x + 0.0005)
    rf = pd.Series(0.0, index=r.index)
    sr = moments(r, rf)["sr"]
    assert lo_adjusted_sharpe(r, rf, q=5) == pytest.approx(sr * 5 / math.sqrt(11.125), rel=0.02)


# ---------------------------------------------------------------- DSR (S3)


def trials_with_variance(var, n, centre=0.0):
    z = np.random.default_rng(0).normal(size=n)
    z = (z - z.mean()) / z.std(ddof=1)
    return centre + math.sqrt(var) * z


def test_expected_max_sr_matches_bailey_lopez_de_prado_example():
    # Bailey & Lopez de Prado (2014) sec. 5: N = 100, V[SR] = 0.5 annualised -> 0.5/250 daily
    assert expected_max_sr(0.5 / 250, 100) == pytest.approx(0.1132, abs=1e-4)
    assert expected_max_sr(0.002, 10) < expected_max_sr(0.002, 100) < expected_max_sr(0.002, 1000)
    assert expected_max_sr(0.0, 100) == 0.0


def test_dsr_reproduces_the_paper_worked_example():
    """SR 2.5 annualised (/sqrt 250), T = 1250, skew -3, kurt 10, N = 100, V = 0.5/250:
    the paper reports DSR = 0.9004."""
    sr_trials = trials_with_variance(0.5 / 250, 100)
    dsr = deflated_sharpe(2.5 / math.sqrt(250), 1250, -3.0, 10.0, sr_trials)
    assert dsr == pytest.approx(0.9004, abs=1e-4)


def test_dsr_is_at_most_psr_and_falls_as_n_rises():
    """S3 acceptance."""
    sr, T, sk, ku = 0.05, 2500, -0.5, 6.0
    trials = trials_with_variance(0.0004, 20)
    p = psr(sr, T, sk, ku)
    values = [deflated_sharpe(sr, T, sk, ku, trials, n_trials=n) for n in (2, 10, 50, 200, 1000)]
    assert all(v <= p for v in values)
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    # default N = number of trials given
    assert deflated_sharpe(sr, T, sk, ku, trials) == deflated_sharpe(
        sr, T, sk, ku, trials, n_trials=20
    )


def test_dsr_variance_comes_from_the_trials_and_more_dispersion_deflates_more():
    sr, T = 0.05, 2500
    tight = deflated_sharpe(sr, T, 0, 3, trials_with_variance(0.0001, 20))
    wide = deflated_sharpe(sr, T, 0, 3, trials_with_variance(0.0009, 20))
    assert wide < tight
    # V[SR] uses ddof = 1 and ignores the trials' centre
    shifted = deflated_sharpe(sr, T, 0, 3, trials_with_variance(0.0001, 20, centre=0.03))
    assert shifted == pytest.approx(tight, abs=1e-12)


def test_dsr_rejects_too_few_trials():
    with pytest.raises(ValueError):
        deflated_sharpe(0.05, 2500, 0, 3, np.array([0.05]))
    with pytest.raises(ValueError):
        deflated_sharpe(0.05, 2500, 0, 3, np.array([0.05, 0.04]), n_trials=1)


def test_dsr_rarely_certifies_the_best_of_n_pure_noise_strategies():
    """S6 (PLAN §9.2 "noise: DSR < 0.5"). The best of N noise strategies sits near
    SR0 = E[max] by construction, so its DSR is centred near 0.5 and one draw can land on
    either side. What must hold: the deflation bites (DSR < PSR of the best) and DSR almost
    never reaches the pre-registered H3 bar of 0.95. 500 worlds of N = 20 i.i.d. strategies."""
    rng = np.random.default_rng(42)
    sims, n, t = 500, 20, 1000
    dsrs, psrs = [], []
    for _ in range(sims):
        x = rng.normal(0, 0.01, (t, n))
        srs = x.mean(0) / x.std(0, ddof=1)
        best = x[:, int(np.argmax(srs))]
        m = moments(pd.Series(best), pd.Series(0.0, index=range(t)))
        dsrs.append(deflated_sharpe(m["sr"], t, m["skew"], m["kurt"], srs))
        psrs.append(psr(m["sr"], t, m["skew"], m["kurt"]))
    dsrs, psrs = np.array(dsrs), np.array(psrs)
    print(
        f"null DSR: median {np.median(dsrs):.3f}, share >= 0.95 {np.mean(dsrs >= 0.95):.3f}, "
        f"share < 0.5 {np.mean(dsrs < 0.5):.3f}; best-of-N PSR >= 0.95 {np.mean(psrs >= 0.95):.3f}"
    )
    assert (dsrs < psrs).all()
    assert np.mean(dsrs >= 0.95) <= 0.05  # false certification at the H3 bar
    assert np.mean(psrs >= 0.95) > 0.4  # ... which the undeflated PSR hands out freely
    assert 0.3 <= np.median(dsrs) <= 0.6
