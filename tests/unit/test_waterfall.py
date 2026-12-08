"""P9 F1 waterfall (PREREG §10, PLAN §8): gross at lag 0 -> gross at lag 1 -> after costs ->
after borrow -> DSR probability, for the frozen primary run, plus the B0 reference."""

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.backtest import run_backtest
from edge_autopsy.config import load_config
from edge_autopsy.costs import CostModel
from edge_autopsy.metrics import sharpe
from edge_autopsy.portfolio import construct_weights
from edge_autopsy.reports.waterfall import waterfall

CFG = load_config("configs/base.yaml")
DAYS = pd.bdate_range("2017-01-02", periods=400, name="date")
ASSETS = [f"I{k}" for k in range(10)]
EV = slice(DAYS[20], DAYS[-1])
RNG = np.random.default_rng(3)
RET = pd.DataFrame(RNG.normal(0.0004, 0.01, (len(DAYS), 10)), index=DAYS, columns=ASSETS)
AV = pd.DataFrame(True, index=DAYS, columns=ASSETS)
RF = pd.Series(0.0001, index=DAYS)
WEEKS = DAYS[DAYS.day_of_week == 4]
SCORES = RET.rolling(5).sum().loc[WEEKS] + RNG.normal(0, 0.01, (len(WEEKS), 10))


def _logged():
    w = construct_weights(SCORES, AV.loc[WEEKS], CFG.portfolio)
    bt = run_backtest(w, RET, RF, cost=CostModel.from_cfg(CFG.costs), lag=CFG.lag)
    return pd.DataFrame({"gross": bt.gross, "net": bt.net, "cost": bt.cost}), w


def test_waterfall_steps_are_direct_sharpes_of_the_frozen_run():
    logged, w = _logged()
    b0 = pd.Series(RNG.normal(0.0003, 0.009, len(DAYS)), index=DAYS)
    t = waterfall(SCORES, RET, AV, RF, CFG, logged, EV, b0_net=b0, dsr=0.42, n_trials=29803)
    v = t.set_index("step")["value"]
    lag0 = run_backtest(w, RET, RF, cost=CostModel.from_cfg(CFG.costs), lag=0)
    rf = RF.loc[EV]
    assert list(t["step"]) == ["gross, lag 0 (infeasible reference)", "gross, lag 1",
                               "after 10 bps/side costs", "after borrow", "DSR probability",
                               "B0 net (benchmark)"]  # fmt: skip
    assert v["gross, lag 0 (infeasible reference)"] == pytest.approx(sharpe(lag0.gross.loc[EV], rf))
    assert v["gross, lag 1"] == pytest.approx(sharpe(logged["gross"].loc[EV], rf))
    costs_only = logged["gross"] - logged["cost"]
    assert v["after 10 bps/side costs"] == pytest.approx(sharpe(costs_only.loc[EV], rf))
    assert v["after borrow"] == pytest.approx(sharpe(logged["net"].loc[EV], rf))
    assert v["DSR probability"] == 0.42 and "29803" in t.set_index("step").loc[
        "DSR probability", "note"]  # fmt: skip
    assert v["B0 net (benchmark)"] == pytest.approx(sharpe(b0.loc[EV], rf))
    assert "long-only" in t.set_index("step").loc["after borrow", "note"]


def test_waterfall_refuses_scores_that_do_not_reproduce_the_logged_run():
    logged, _ = _logged()
    logged.loc[DAYS[100], "gross"] += 0.01
    with pytest.raises(ValueError, match="reproduce"):
        waterfall(SCORES, RET, AV, RF, CFG, logged, EV, b0_net=RF, dsr=0.5, n_trials=2)
