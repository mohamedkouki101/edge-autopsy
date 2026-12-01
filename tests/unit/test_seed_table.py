"""P7 N3: seed spread table (mean and range over seeds, and the seed-average portfolio)."""

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.seed_table import seed_table
from tests.unit.test_dev_table import RF, _run

EV = slice("2000-06-01", "2002-03-29")


def _net(gross, traded):
    return gross - traded * 10 / 1e4


def test_mean_range_and_seed_average_portfolio_per_model_and_scheme(tmp_path):
    lstm = [_run(tmp_path, f"l{s}", "lstm", "expanding", 10 + s, log_seed=s) for s in range(3)]
    xgb = _run(tmp_path, "x", "xgb", "expanding", 1, log_seed=20261106)
    _run(tmp_path, "m", "mlp", "expanding", 2, log_seed=0, ablation="A9")
    _run(tmp_path, "b", "momentum_12_1", "none (rule)", 3)  # rules have no seeds: left out
    t = seed_table(tmp_path / "e.jsonl", tmp_path, RF).set_index("label")
    assert list(t.index) == ["lstm (expanding)", "xgb (expanding)", "mlp (expanding) [A9]"]
    r = t.loc["lstm (expanding)"]
    assert r["n_seeds"] == 3 and r["seeds"] == "0,1,2"
    nets = [_net(g, tr).loc[EV] for g, tr in lstm]
    srs = [sharpe(n, RF.loc[EV]) for n in nets]
    assert r["sharpe_net_mean"] == pytest.approx(np.mean(srs), rel=1e-12)
    assert (r["sharpe_net_min"], r["sharpe_net_max"]) == pytest.approx((min(srs), max(srs)))
    avg = sum(nets) / 3
    assert r["avg_sharpe_net"] == pytest.approx(sharpe(avg, RF.loc[EV]), rel=1e-12)
    gross_avg = sum(g.loc[EV] for g, _ in lstm) / 3
    assert r["avg_sharpe_gross"] == pytest.approx(sharpe(gross_avg, RF.loc[EV]), rel=1e-12)
    x = t.loc["xgb (expanding)"]
    sx = sharpe(_net(*xgb).loc[EV], RF.loc[EV])
    assert x["n_seeds"] == 1 and x["sharpe_net_min"] == x["sharpe_net_max"] == pytest.approx(sx)
    assert x["avg_sharpe_net"] == pytest.approx(sx)
    assert (
        r["ic_mean_mean"] == pytest.approx(0.01) and t.loc["mlp (expanding) [A9]", "n_seeds"] == 1
    )


def test_refuses_a_log_that_does_not_match_its_daily_file(tmp_path):
    _run(tmp_path, "l0", "lstm", "expanding", 1, log_seed=0)
    d = pd.read_parquet(tmp_path / "results" / "l0" / "daily.parquet")
    d["net"] += 0.001
    d.to_parquet(tmp_path / "results" / "l0" / "daily.parquet")
    with pytest.raises(ValueError, match="logged sharpe_net"):
        seed_table(tmp_path / "e.jsonl", tmp_path, RF)
