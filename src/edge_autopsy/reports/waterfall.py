"""P9 F1: the "where the edge dies" waterfall for the frozen primary run (PREREG §10, PLAN §8):
gross at lag 0 (infeasible same-bar fill, reference only) -> gross at lag 1 -> after costs ->
after borrow -> Deflated Sharpe probability, with B0's net Sharpe as the bar to beat.

The lag-0 bar re-executes the run's own saved scores with a same-day fill; it fits nothing
new. Guard: re-executing the same scores at the logged lag must reproduce the logged daily
gross, cost and net exactly, or the bars would not describe the logged run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edge_autopsy.backtest import run_backtest
from edge_autopsy.costs import CostModel
from edge_autopsy.metrics import sharpe
from edge_autopsy.portfolio import construct_weights


def waterfall(
    scores: pd.DataFrame,
    returns: pd.DataFrame,
    available: pd.DataFrame,
    rf: pd.Series,
    cfg,
    logged: pd.DataFrame,
    ev: slice,
    *,
    b0_net: pd.Series,
    dsr: float,
    n_trials: int,
) -> pd.DataFrame:
    cost = CostModel.from_cfg(cfg.costs)
    w = construct_weights(scores, available.loc[scores.index], cfg.portfolio)
    replay = run_backtest(w, returns, rf, cost=cost, lag=cfg.lag)
    for col, s in (("gross", replay.gross), ("cost", replay.cost), ("net", replay.net)):
        a, b = s.loc[ev], logged[col].loc[ev]
        if not (a.index.equals(b.index) and np.allclose(a, b, rtol=0, atol=1e-12)):
            raise ValueError(f"the saved scores do not reproduce the logged daily {col!r}")
    lag0 = run_backtest(w, returns, rf, cost=cost, lag=0)
    r = rf.loc[ev]
    s = lambda x: sharpe(x.loc[ev], r)  # noqa: E731
    long_only = cfg.portfolio.kind == "long_only"
    rows = [
        ("gross, lag 0 (infeasible reference)", s(lag0.gross), "sharpe",
         "same-bar fill at the signal close; not tradable"),
        ("gross, lag 1", s(logged["gross"]), "sharpe", "fill at close t+1 (the frozen timing)"),
        (f"after {cost.per_side_bps:g} bps/side costs", s(logged["gross"] - logged["cost"]),
         "sharpe", "half-spread + slippage on traded notional"),
        ("after borrow", s(logged["net"]), "sharpe",
         "long-only: no short leg, no borrow" if long_only
         else f"borrow {cost.borrow_bps:g} bps/yr on short notional"),
        ("DSR probability", float(dsr), "probability", f"Deflated Sharpe with N = {n_trials}"),
        ("B0 net (benchmark)", s(b0_net), "sharpe", "equal-weight buy-and-hold"),
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=["step", "value", "unit", "note"])
