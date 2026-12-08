"""P6 L1: leak injections (PLAN §8.2). Each leak does exactly what its name says, and nothing
else; the runner accepts a leak only with phase = "leaklab", and "leaklab" only with a leak."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy import leaklab
from edge_autopsy.config import SplitCfg, load_config
from edge_autopsy.data.calendar import rebalance_dates
from edge_autopsy.data.load import Universe
from edge_autopsy.features import FEATURES, universe_features
from edge_autopsy.runner import RuleModel, run_experiment
from edge_autopsy.splits import Fold, walk_forward

CFG = load_config("configs/base.yaml")


def _universe(n=700, m=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(pd.bdate_range("1964-01-06", periods=n), name="date")
    mkt = pd.Series(rng.normal(0.0004, 0.01, n), index=idx, name="mkt")
    r = mkt.to_numpy()[:, None] + rng.normal(0, 0.01, (n, m))
    rets = pd.DataFrame(r, index=idx, columns=[f"A{i}" for i in range(m)])
    return Universe(rets, rets.notna(), mkt * 0, mkt, rets * np.nan)


def test_registry_lists_every_leak_and_nothing_is_pending():
    """Kouki 2026-11-10: L6 on a dev pseudo-hold-out (option a), and add L2b."""
    assert set(leaklab.LEAKS) == {"L1", "L2", "L2b", "L3", "L4", "L5", "L6"}
    assert leaklab.PENDING == {}
    with pytest.raises(ValueError):
        leaklab.leak("L9")


def test_l1_same_bar_redates_weights_to_the_previous_close_with_lag_zero():
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=6), name="date")
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=idx[[2, 4]])
    out = leaklab.same_bar(w, idx)
    assert out.index.tolist() == [idx[1], idx[3]]
    assert out.to_numpy().tolist() == w.to_numpy().tolist()
    # a weight row on the first calendar day has no previous close and is dropped
    assert leaklab.same_bar(w.set_axis(idx[[0, 4]]), idx).index.tolist() == [idx[3]]
    lk = leaklab.leak("L1")
    assert lk.cfg_update == {"lag": 0} and lk.weights_hook is leaklab.same_bar


def test_l2_adds_the_next_day_return_rank_as_one_extra_feature():
    u = _universe()
    f = leaklab.future_return_feature(u, CFG)
    dates = rebalance_dates(u.returns.index, CFG.rebalance_freq)
    d = dates[100]
    nxt = u.returns.index[u.returns.index.get_loc(d) + 1]
    expect = u.returns.loc[nxt].rank()
    expect = (expect - 1) / (len(expect) - 1) - 0.5
    np.testing.assert_allclose(f.xs(d, level="date").to_numpy(), expect.to_numpy())
    X = leaklab.leak("L2").features(u, CFG)
    assert list(X.columns) == [*FEATURES, "leak_ret_next_1"]
    pd.testing.assert_frame_equal(X[FEATURES], universe_features(u, CFG))


def test_l2b_adds_the_first_earned_days_return_rank():
    u = _universe()
    f = leaklab.earned_return_feature(u, CFG)
    d = rebalance_dates(u.returns.index, CFG.rebalance_freq)[100]
    earned = u.returns.index[u.returns.index.get_loc(d) + CFG.lag + 1]  # fill t+1, earns t+2
    expect = u.returns.loc[earned].rank()
    expect = (expect - 1) / (len(expect) - 1) - 0.5
    np.testing.assert_allclose(f.xs(d, level="date").to_numpy(), expect.to_numpy())
    X = leaklab.leak("L2b").features(u, CFG)
    assert list(X.columns) == [*FEATURES, "leak_ret_earned_1"]


def test_l6_specs_are_the_24_configs_on_the_pseudo_holdout():
    from edge_autopsy.models.xgb import xgb_model

    honest = xgb_model(CFG)
    specs = leaklab.best_of_n_specs(CFG, honest)
    assert len(specs) == 24
    lo, hi = leaklab.PSEUDO_HOLDOUT
    for c, m in specs:
        assert (str(c.split.dev_test_start), str(c.split.dev_test_end)) == (lo, hi)
        assert m.name == "xgb+L6" and len(m.configs) == 1
    for scheme in ("expanding", "rolling"):
        cfgs = [m.configs[0] for c, m in specs if c.split.scheme == scheme]
        assert cfgs == honest.configs  # every config of the pre-registered grid, once


def test_l6_selects_the_best_net_sharpe():
    rows = [
        {"run_id": k, "metrics": {"sharpe_net": v}} for k, v in [("a", 0.2), ("b", 0.9), ("c", 0.5)]
    ]
    assert leaklab.select_best(rows)["run_id"] == "b"
    m = np.random.default_rng(0).normal(0, 0.01, (500, 4))
    m[:, 2] += 0.002
    assert leaklab.select_on_window(m) == 2


def test_l3_z_scores_each_feature_over_the_full_sample_per_asset():
    u = _universe()
    X = leaklab.full_sample_z_features(u, CFG)
    assert list(X.columns) == FEATURES
    # every asset's time series of every asset feature has mean 0 / std 1 over the sample
    s = X["ret_21"].unstack("asset").dropna()
    np.testing.assert_allclose(s.mean().to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(s.std(ddof=1).to_numpy(), 1.0, rtol=1e-12)
    m = X["mkt_vol_21"].xs("A0", level="asset").dropna()
    assert m.mean() == pytest.approx(0.0, abs=1e-12) and m.std() == pytest.approx(1.0)


def _split():
    return SplitCfg(
        scheme="expanding", dev_test_start=dt.date(2000, 1, 1), dev_test_end=dt.date(2001, 12, 31),
        holdout_start=dt.date(2002, 1, 2), holdout_end=dt.date(2002, 12, 31), min_train_years=4,
        rolling_years=4, refit_every=52, purge_days=6, embargo_weeks=1, inner_folds=3,
        inner_fold_years=1,
    )  # fmt: skip


class Recorder:
    seen: list = []

    def __init__(self, params):
        self.c = params["c"]

    def fit(self, X, y, X_val, y_val):
        Recorder.seen.append((X.index, X_val.index))

    def predict(self, X):
        return X["s"] * self.c


def test_l4_tunes_on_the_outer_test_block():
    cal = pd.DatetimeIndex(pd.bdate_range("1994-01-03", "2001-12-31"), name="date")
    weekly = rebalance_dates(cal)
    idx = pd.MultiIndex.from_product([weekly, ["A", "B", "C"]], names=["date", "asset"])
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"s": rng.normal(size=len(idx))}, index=idx)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    fold = walk_forward(weekly, cal, _split())[0]
    Recorder.seen = []
    res = leaklab.tune_on_test(Recorder, X, y, fold, cal, _split(), [{"c": 1}, {"c": -1}])
    assert len(Recorder.seen) == 2  # one split per config: train window -> outer test
    for fit_idx, val_idx in Recorder.seen:
        assert fit_idx.get_level_values("date").isin(fold.train_dates).all()
        assert val_idx.get_level_values("date").isin(fold.test_dates).all()
        assert len(val_idx.get_level_values("date").unique()) == len(fold.test_dates)
    assert res.best_params in ({"c": 1}, {"c": -1}) and len(res.trials) == 2
    assert leaklab.leak("L4").tuner is leaklab.tune_on_test


def test_l5_trains_on_every_day_up_to_the_test_block_with_no_purge():
    cal = pd.DatetimeIndex(pd.bdate_range("1994-01-03", "2001-12-31"), name="date")
    fold = Fold(cal[100:900:5], cal[1000:1100:5], cal[:0], cal[:0])
    out = leaklab.unpurged_daily_fold(fold, cal)
    assert out.train_dates.equals(cal[100:1000])  # every day, right up to the test start
    assert out.test_dates.equals(fold.test_dates)
    lk = leaklab.leak("L5")
    assert lk.daily_train and lk.split_update == {"purge_days": 0, "embargo_weeks": 0}
    cfg = leaklab.leaky_cfg(CFG, lk)
    assert cfg.split.purge_days == 0 and cfg.split.embargo_weeks == 0 and cfg.lag == 1


def test_leaky_cfg_bypasses_validation_only_through_leaklab():
    """The honest loader still refuses an unpurged config; leaklab builds it with model_copy."""
    from edge_autopsy.config import ExperimentCfg

    cfg = leaklab.leaky_cfg(CFG, leaklab.leak("L5"))
    with pytest.raises(ValueError, match="purge_days"):
        ExperimentCfg.model_validate(cfg.model_dump())


def _rule():
    return RuleModel("r", {}, lambda u: u.returns.rolling(5).sum())


def test_runner_accepts_a_leak_only_in_the_leaklab_phase(tmp_path):
    kw = dict(panel_path=tmp_path / "p", log_path=tmp_path / "e.jsonl", results_dir=tmp_path,
              data_version="x", config_path="x")  # fmt: skip
    with pytest.raises(ValueError, match="leaklab"):
        run_experiment(CFG, _rule(), phase="dev", leak=leaklab.leak("L1"), **kw)
    with pytest.raises(ValueError, match="leak"):
        run_experiment(CFG, _rule(), phase="leaklab", **kw)
    assert not (tmp_path / "e.jsonl").exists()  # refused before anything ran or was logged


# ---------------------------------------------------------------- runner wiring (end to end)

from tests.unit.test_run_experiment import (  # noqa: E402
    LEARN_START,
    LEARNED,
    OLS,
    _cfg,
    _run,
    panel,  # noqa: F401  (module fixture)
)


def test_runner_applies_the_l1_weights_hook(panel, tmp_path):  # noqa: F811
    """A score that *is* the signal day's return: honest earns nothing from it, L1 earns it."""
    today = RuleModel("today", {}, lambda u: u.returns)
    honest = _run(today, panel, tmp_path / "h", phase="exploratory")
    lk = leaklab.leak("L1")
    leaky = _run(today, panel, tmp_path / "l", cfg=leaklab.leaky_cfg(_cfg(), lk), phase="leaklab",
                 leak=lk)  # fmt: skip
    assert leaky["leak"]["kind"] == "L1" and leaky["phase"] == "leaklab" and leaky["lag"] == 0
    assert "leak" not in honest
    assert leaky["metrics"]["sharpe_gross"] > honest["metrics"]["sharpe_gross"] + 3


def test_runner_uses_the_leaks_tuner(panel, tmp_path):  # noqa: F811
    import dataclasses

    calls = []

    def spy(*a, **k):
        calls.append(a[3])  # the outer fold
        return leaklab.tune_on_test(*a, **k)

    lk = dataclasses.replace(leaklab.leak("L4"), tuner=spy)
    row = _run(LEARNED, panel, tmp_path, cfg=_cfg(LEARN_START), phase="leaklab", leak=lk)
    assert len(calls) == row["split"]["n_folds"] == 3
    trials = json.loads((tmp_path / row["results_path"] / "trials.json").read_text())
    # full folds: one split (validated on the outer test block); the final 1-week stub has no
    # labelled test rows, so tune_on_test falls back to honest tuning (3 inner folds)
    assert [len(f["trials"][0]["inner_ic"]) for f in trials] == [1, 1, 3]


def test_runner_trains_l5_on_every_day_up_to_the_test_block(panel, tmp_path):  # noqa: F811
    import dataclasses

    lk = dataclasses.replace(leaklab.leak("L5"), features=None)  # keep the toy features
    OLS.calls = []
    _run(LEARNED, panel, tmp_path, cfg=leaklab.leaky_cfg(_cfg(LEARN_START), lk), phase="leaklab",
         leak=lk)  # fmt: skip
    refits = [(i, c) for i, c in enumerate(OLS.calls) if c[0] == "fit" and c[2]]
    assert len(refits) == 3
    cal = pd.bdate_range("1960-01-01", "2016-12-31")
    for k, (i, (_, fit_dates, _)) in enumerate(refits):
        test_dates = OLS.calls[i + 1][1]
        assert fit_dates.day_of_week.nunique() == 5  # daily samples, not Fridays only
        assert set(test_dates.day_of_week) <= {3, 4}  # still trades on weekly rebalance dates
        if k < 2:  # no purge: trains right up to the day before the test block
            assert fit_dates.max() == cal[cal.get_loc(test_dates.min()) - 1]
        else:  # final stub: up to the last day whose 5-day label is inside the data
            assert fit_dates.max() == cal[-1 - (1 + 5)]


def test_replaying_a_learned_runs_scores_reproduces_it_exactly(panel, tmp_path):  # noqa: F811
    """L1 reuses the honest XGB scores instead of refitting (identical by M3 determinism).
    The replay through the rule path must give the honest run's daily returns bit for bit."""
    honest = _run(LEARNED, panel, tmp_path, cfg=_cfg(LEARN_START), phase="exploratory")
    replay = leaklab.replay_model(tmp_path, honest)
    assert replay.name == "ols_toy" and replay.params == {"replay_of": honest["run_id"]}
    again = _run(replay, panel, tmp_path, cfg=_cfg(LEARN_START), phase="exploratory")
    a = pd.read_parquet(tmp_path / honest["results_path"] / "daily.parquet")
    b = pd.read_parquet(tmp_path / again["results_path"] / "daily.parquet")
    lo, hi = honest["split"]["eval"]
    pd.testing.assert_frame_equal(a.loc[lo:hi], b.loc[lo:hi], check_exact=True)
    assert again["metrics"]["ic_mean"] == honest["metrics"]["ic_mean"]


def test_honest_row_and_logged_leaks_are_read_from_the_log(tmp_path):
    log = tmp_path / "e.jsonl"
    rows = [
        {"run_id": "a", "phase": "dev", "model": "xgb", "split": {"scheme": "rolling"}},
        {"run_id": "b", "phase": "dev", "model": "xgb", "split": {"scheme": "expanding"}},
        {"run_id": "c", "phase": "leaklab", "model": "xgb+L2", "leak": {"kind": "L2"}},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert leaklab.honest_row(log)["run_id"] == "b"
    assert leaklab.logged_leaks(log) == {"L2": ["c"]}
    log.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="honest"):
        leaklab.honest_row(log)


def test_honest_row_ignores_ablation_and_sensitivity_rows(tmp_path):
    """Review finding 2: P8 XGB ablations are dev / xgb / expanding rows too."""
    log = tmp_path / "e.jsonl"
    rows = [
        {"run_id": "p", "phase": "dev", "model": "xgb", "split": {"scheme": "expanding"}},
        {"run_id": "a10", "phase": "dev", "model": "xgb", "split": {"scheme": "expanding"},
         "ablation": "A10"},
    ]  # fmt: skip
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert leaklab.honest_row(log)["run_id"] == "p"
