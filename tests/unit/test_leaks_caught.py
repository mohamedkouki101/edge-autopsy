"""P6 L2: the guard tests have teeth (ROADMAP L2, PLAN §8.2 "each leak must be caught by its
test"). Every check below is the property an existing guard test asserts (K1, K2, K3, K5).
It runs once on the honest component (must pass) and once per leak with the leak switched on
(must fail: `xfail(strict=True)`, so a check that stops catching its leak turns the suite red).
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from edge_autopsy import leaklab
from edge_autopsy.backtest import run_backtest
from edge_autopsy.config import SplitCfg, load_config
from edge_autopsy.data.calendar import rebalance_dates
from edge_autopsy.data.load import Universe
from edge_autopsy.features import universe_features
from edge_autopsy.splits import label_end, walk_forward
from edge_autopsy.tuning import tune

CFG = load_config("configs/base.yaml")
caught = pytest.mark.xfail(strict=True, raises=AssertionError, reason="leak must be caught")


# ---------------------------------------------------------------- K1: execution timing (L1)


def check_signal_day_return_not_earned(to_fills, lag):
    """K1: a +500 % return on the signal day itself must never be earned."""
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=8), name="date")
    r = pd.DataFrame(0.0, index=idx, columns=["A"])
    r.iloc[4, 0] = 5.0  # the signal day
    w = pd.DataFrame({"A": [1.0]}, index=idx[[4]])
    res = run_backtest(to_fills(w, idx), r, pd.Series(0.0, index=idx), lag=lag)
    assert res.gross.max() < 1.0, "the signal day's own return was earned"


def test_k1_honest():
    check_signal_day_return_not_earned(lambda w, idx: w, lag=CFG.lag)


@caught
def test_k1_catches_l1_same_bar():
    lk = leaklab.leak("L1")
    check_signal_day_return_not_earned(lk.weights_hook, lag=lk.cfg_update["lag"])


# ---------------------------------------------------------------- K2: features <= t (L2, L3)


def _u(rets, mkt):
    return Universe(rets, rets.notna(), mkt * 0, mkt, rets * np.nan)


def check_features_use_only_the_past(feature_fn, seed=0):
    """K2: rewrite every return after a rebalance date t; features on dates <= t unchanged."""
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(pd.bdate_range("1964-01-06", periods=800), name="date")
    mkt = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    rets = pd.DataFrame(mkt.to_numpy()[:, None] + rng.normal(0, 0.01, (len(idx), 8)), index=idx)
    rets.columns = [f"A{i}" for i in range(8)]
    t = rebalance_dates(idx, CFG.rebalance_freq)[120]
    before = feature_fn(_u(rets, mkt), CFG)
    r2, m2 = rets.copy(), mkt.copy()
    r2.loc[r2.index > t] = rng.normal(0, 0.05, r2.loc[r2.index > t].shape)
    m2.loc[m2.index > t] = rng.normal(0, 0.05, int((m2.index > t).sum()))
    after = feature_fn(_u(r2, m2), CFG)
    pd.testing.assert_frame_equal(before.loc[:t], after.loc[:t], check_exact=True)


def test_k2_honest():
    check_features_use_only_the_past(universe_features)


@caught
def test_k2_catches_l2_future_return_feature():
    check_features_use_only_the_past(leaklab.leak("L2").features)


@caught
def test_k2_catches_l2b_earned_return_feature():
    check_features_use_only_the_past(leaklab.leak("L2b").features)


@caught
def test_k2_catches_l3_full_sample_normalisation():
    check_features_use_only_the_past(leaklab.leak("L3").features)


# ---------------------------------------------------------------- K5: tuning (L4)


def _split(purge_days=6, embargo_weeks=1):
    return SplitCfg(
        scheme="expanding", dev_test_start=dt.date(2000, 1, 1), dev_test_end=dt.date(2001, 12, 31),
        holdout_start=dt.date(2002, 1, 2), holdout_end=dt.date(2002, 12, 31), min_train_years=4,
        rolling_years=4, refit_every=52, purge_days=purge_days, embargo_weeks=embargo_weeks,
        inner_folds=3, inner_fold_years=1,
    )  # fmt: skip


class Spy:
    log: list = []

    def __init__(self, params):
        self.col = params["col"]

    def fit(self, X, y, X_val, y_val):
        dates = lambda df: df.index.get_level_values("date").unique()  # noqa: E731
        Spy.log.append((dates(X), dates(X_val)))

    def predict(self, X):
        return X[self.col]


def _tuning_data(daily=False):
    cal = pd.DatetimeIndex(pd.bdate_range("1994-01-03", "2001-12-31"), name="date")
    dates = cal if daily else rebalance_dates(cal)
    idx = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "asset"])
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=len(idx)), "b": rng.normal(size=len(idx))}, index=idx)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    return cal, X, y


def check_tuning_never_sees_test(tuner):
    """K5: no fit or validation row of any tuning split comes from the outer test block."""
    cal, X, y = _tuning_data()
    for outer in walk_forward(rebalance_dates(cal), cal, _split()):
        Spy.log = []
        tuner(Spy, X, y, outer, cal, _split(), [{"col": "a"}, {"col": "b"}])
        for fit_dates, val_dates in Spy.log:
            assert not fit_dates.isin(outer.test_dates).any()
            assert not val_dates.isin(outer.test_dates).any(), "validated on the outer test block"


def test_k5_honest():
    check_tuning_never_sees_test(tune)


@caught
def test_k5_catches_l4_tune_on_test():
    check_tuning_never_sees_test(leaklab.leak("L4").tuner)


# ---------------------------------------------------------------- K3: purge (L5)


def check_training_labels_end_before_validation(split, fold_hook, daily):
    """K3: every training label (lag + horizon days) ends before the block it is scored on,
    in the outer fold and in every inner tuning fold."""
    cal, X, y = _tuning_data(daily=daily)
    reach = CFG.lag + CFG.horizon
    for outer in walk_forward(rebalance_dates(cal), cal, split):
        fold = fold_hook(outer, cal)
        assert label_end(fold.train_dates, cal, reach).max() < fold.test_dates.min(), "outer"
        Spy.log = []
        tune(Spy, X, y, fold, cal, split, [{"col": "a"}])
        for fit_dates, val_dates in Spy.log:
            assert label_end(fit_dates, cal, reach).max() < val_dates.min(), "inner fold"


def test_k3_honest():
    check_training_labels_end_before_validation(_split(), lambda f, cal: f, daily=False)


@caught
def test_k3_catches_l5_unpurged_daily_labels():
    lk = leaklab.leak("L5")
    check_training_labels_end_before_validation(
        _split(**lk.split_update), leaklab.unpurged_daily_fold, daily=True
    )


# ---------------------------------------------------------------- selection (L6)


def check_selection_ignores_evaluation_data(select):
    """The model reported for an evaluation window must be fixed before that window's
    returns are seen: redraw them and the choice must not move (PREREGISTRATION §6)."""
    rng = np.random.default_rng(0)
    first = select(rng.normal(0, 0.01, (1250, 24)))
    for _ in range(10):
        assert select(rng.normal(0, 0.01, (1250, 24))) == first, "chosen on the evaluation data"


def test_selection_honest():
    check_selection_ignores_evaluation_data(lambda perf: 0)  # the pre-registered primary


@caught
def test_selection_catches_l6_best_of_n_on_the_evaluation_window():
    check_selection_ignores_evaluation_data(leaklab.select_on_window)
