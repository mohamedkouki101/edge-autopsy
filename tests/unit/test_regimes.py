"""P8 R1: regimes (PLAN §8.3). States are known before the outcome they classify (K12):
vol terciles use thresholds from the expanding distribution up to t-1, and a day's return is
classified by the state at the previous close; a weekly IC at t by the state at t."""

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.metrics import hit_rate_vs, sharpe
from edge_autopsy.regimes import (
    HOLDOUT_WINDOWS,
    NAMED_WINDOWS,
    NBER_RECESSIONS,
    VOL_WINDOW,
    day_labels,
    nber_state,
    regime_table,
    states,
    trend_state,
    vol_state,
)
from edge_autopsy.stats.bootstrap import sharpe_ci

IDX = pd.bdate_range("1975-01-01", "1992-12-31", name="date")


def _mkt(seed=0):
    rng = np.random.default_rng(seed)
    vol = np.where((IDX.year >= 1982) & (IDX.year < 1984), 0.02, 0.008)  # a high-vol spell
    return pd.Series(rng.normal(0.0003, 1.0, len(IDX)) * vol, index=IDX)


def test_regime_thresholds_expanding():
    """ROADMAP R1 acceptance: terciles at t come from realised vol on days < t only."""
    mkt = _mkt()
    s = vol_state(mkt)
    v = mkt.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()
    for t in IDX[[400, 1500, 2600, 4000]]:
        past = v.loc[: t - pd.Timedelta(days=1)].dropna()
        lo, hi = past.quantile(1 / 3), past.quantile(2 / 3)
        expect = "low" if v[t] <= lo else ("high" if v[t] > hi else "mid")
        assert s[t] == expect, t
    # no look-ahead: rewriting everything after t leaves the states up to t unchanged
    t = IDX[2000]
    poisoned = mkt.copy()
    poisoned.loc[poisoned.index > t] *= 50
    pd.testing.assert_series_equal(vol_state(poisoned).loc[:t], s.loc[:t])
    # not enough history -> no state (NaN), never a guess
    assert s.iloc[: VOL_WINDOW + 200].isna().all()
    assert set(s.dropna().unique()) == {"low", "mid", "high"}
    assert (s.loc["1982-06":"1983-06"] == "high").mean() > 0.9


def test_trend_state_is_the_sign_of_the_trailing_252_day_market_return():
    mkt = _mkt(1)
    s = trend_state(mkt)
    t = IDX[3000]
    trail = float(np.prod(1 + mkt.loc[:t].iloc[-252:]) - 1)
    assert s[t] == ("bull" if trail > 0 else "bear")
    assert s.iloc[:251].isna().all()


def test_nber_dates_are_the_published_peak_trough_months_and_descriptive():
    idx = pd.DatetimeIndex(
        ["1980-01-15", "1980-02-01", "1980-07-31", "1980-08-01", "2008-10-15", "2009-07-01"]
    )
    s = nber_state(idx)
    assert s.tolist() == [
        "expansion", "recession", "recession", "expansion", "recession", "expansion"
    ]  # fmt: skip
    # recession = month after the peak .. trough month (NBER convention)
    assert ("1980-01", "1980-07") in NBER_RECESSIONS and ("2007-12", "2009-06") in NBER_RECESSIONS


def test_named_windows_stay_in_dev_and_holdout_windows_wait_for_p9():
    for _, hi in NAMED_WINDOWS.values():
        assert pd.Timestamp(hi) <= pd.Timestamp("2016-12-31")
    for lo, _ in HOLDOUT_WINDOWS.values():
        assert pd.Timestamp(lo) >= pd.Timestamp("2017-01-02")


def test_day_labels_classify_a_return_by_the_previous_close_state():
    mkt = _mkt(2)
    st = states(mkt)
    d = day_labels(mkt)
    t1, t2 = IDX[3000], IDX[3001]
    assert d.loc[t2, "vol"] == st.loc[t1, "vol"] and d.loc[t2, "market"] == st.loc[t1, "market"]
    assert d.loc[t2, "decade"] == "1980s" and d.loc[t2, "nber"] == nber_state(IDX[[3001]]).iloc[0]
    assert d.loc[pd.Timestamp("1987-10-19"), "named"] == "1987 crash (Oct 1987)"


def test_regime_table_equals_direct_computations():
    mkt = _mkt(3)
    rng = np.random.default_rng(9)
    rf = pd.Series(0.0001, index=IDX)
    b0 = mkt + rf
    strat = b0 + rng.normal(0.0001, 0.003, len(IDX))
    weekly = IDX[IDX.day_of_week == 4]
    ic = pd.Series(rng.normal(0.03, 0.1, len(weekly)), index=weekly)
    ev = slice("1980-01-01", "1992-12-31")
    t = regime_table({"s": strat.loc[ev]}, b0.loc[ev], rf.loc[ev], {"s": ic}, mkt, reps=200, seed=3)
    days = day_labels(mkt).loc[ev]
    row = t.set_index(["strategy", "kind", "regime"]).loc[("s", "vol", "high")]
    m = days["vol"] == "high"
    s, b, r = strat.loc[ev][m], b0.loc[ev][m], rf.loc[ev][m]
    assert row["n_days"] == m.sum()
    assert row["sharpe"] == pytest.approx(sharpe(s, r), rel=1e-12)
    ci = sharpe_ci(s, r, reps=200, seed=3)
    assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((ci["lo"], ci["hi"]), rel=1e-12)
    assert row["active_ann"] == pytest.approx(float((s - b).mean() * 252), rel=1e-12)
    assert row["hit_rate"] == pytest.approx(hit_rate_vs(s, b))
    wk = states(mkt)["vol"].reindex(ic.loc[ev].index) == "high"
    assert row["ic_mean"] == pytest.approx(float(ic.loc[ev][wk].mean()), rel=1e-12)
    assert row["n_weeks"] == wk.sum()
    full = t.set_index(["strategy", "kind", "regime"]).loc[("s", "all", "all")]
    assert full["sharpe"] == pytest.approx(sharpe(strat.loc[ev], rf.loc[ev]), rel=1e-12)
    kinds = set(t["kind"])
    assert kinds == {"all", "vol", "market", "nber", "decade", "named"}
