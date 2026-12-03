"""P8 tables T4 (ablations), T5 (costs / borrow / lag / rebalance day), T6 inputs and T7
(attribution): every number equals a direct computation on the saved files."""

import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.attribution import FACTORS, factor_attribution
from edge_autopsy.metrics import rank_ic, sharpe
from edge_autopsy.reports.p8_tables import (
    BORROW_GRID,
    DEGENERATE,
    ablation_table,
    attribution_table,
    cost_borrow_table,
    headline,
    sensitivity_table,
)
from edge_autopsy.reports.tables import break_even_vs
from edge_autopsy.stats.bootstrap import sharpe_diff_ci

IDX = pd.bdate_range("2001-01-01", periods=520, name="date")
EVAL = ["2001-03-01", "2002-12-31"]
EV = slice(*EVAL)
RF = pd.Series(0.0001, index=IDX)
WEEKS = IDX[IDX.day_of_week == 4]
ASSETS = [f"I{k}" for k in range(8)]
REPS = 200
LABELS = pd.Series(
    np.random.default_rng(0).normal(0, 0.02, len(WEEKS) * len(ASSETS)),
    index=pd.MultiIndex.from_product([WEEKS, ASSETS], names=["date", "asset"]),
)


def _scores(seed):
    rng = np.random.default_rng(seed)
    lab = LABELS.unstack("asset")
    return lab * 0.3 + pd.DataFrame(rng.normal(0, 0.02, lab.shape), index=lab.index, columns=ASSETS)


def _row(root, rid, model, scheme, seed, drift=0.0005, ablation=None, log_seed=20261106,
         kind="long_only", borrow_bps=25.0, trades=0.3, scores=True):  # fmt: skip
    rng = np.random.default_rng(seed)
    gross = pd.Series(rng.normal(drift, 0.01, len(IDX)), index=IDX)
    traded = pd.Series(np.where(np.arange(len(IDX)) % 5 == 0, trades, 0.0), index=IDX)
    cost = traded * 10 / 1e4
    borrow = pd.Series(0.00004 if kind == "long_short" else 0.0, index=IDX)
    net = gross - cost - borrow
    out = root / "results" / rid
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gross": gross, "net": net, "cost": cost, "traded": traded}).to_parquet(
        out / "daily.parquet"
    )
    ic = None
    if scores:
        sc = _scores(seed)
        sc.to_parquet(out / "scores.parquet")
        ic = float(rank_ic(sc.stack(), LABELS).loc[EV].mean())
    row = {
        "run_id": rid, "config_hash": rid, "phase": "dev", "model": model,
        "split": {"scheme": scheme, "eval": EVAL}, "results_path": f"results/{rid}/",
        "seed": log_seed, "borrow_bps": borrow_bps, "portfolio": {"kind": kind},
        "n_inner_trials": 0, "n_inner_fits": 0,
        "metrics": {"sharpe_net": sharpe(net.loc[EV], RF.loc[EV]), "ic_mean": ic,
                    "ic_t_nw": None if ic is None else 2.0, "turnover_ann": 10.0},
    }  # fmt: skip
    if ablation:
        row["ablation"] = ablation
    with (root / "e.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return net.loc[EV]


@pytest.fixture
def log(tmp_path):
    n = {
        "b0": _row(tmp_path, "b0", "equal_weight_bh", "none (rule)", 1, trades=0.01, scores=False),
        "mom": _row(tmp_path, "mom", "momentum_12_1", "none (rule)", 2, scores=False),
        "ridge": _row(tmp_path, "ridge", "ridge", "expanding", 3),
        "xgb": _row(tmp_path, "xgb", "xgb", "expanding", 4, drift=0.0009),
        "xgbr": _row(tmp_path, "xgbr", "xgb", "rolling", 5),
        "l0": _row(tmp_path, "l0", "lstm", "expanding", 6, log_seed=0),
        "l1": _row(tmp_path, "l1", "lstm", "expanding", 7, log_seed=1),
        "a3": _row(tmp_path, "a3", "xgb", "expanding", 8, ablation="A3"),
        "a7": _row(tmp_path, "a7", "xgb", "expanding", 9, ablation="A7", kind="long_short"),
        "a9": _row(tmp_path, "a9", "lstm_l1", "expanding", 10, ablation="A9", log_seed=0),
        "s0x": _row(tmp_path, "s0x", "xgb", "expanding", 11, ablation="S-lag0"),
        "s0m": _row(tmp_path, "s0m", "momentum_12_1", "none (rule)", 12, ablation="S-lag0",
                    scores=False),
    }  # fmt: skip
    return tmp_path, n


def test_headline_averages_seeds_and_checks_ics_against_the_log(log):
    root, n = log
    series, ics = headline(root / "e.jsonl", root, RF, LABELS)
    assert list(series) == [
        "B0 equal weight", "B3 momentum", "Ridge (expanding)", "XGBoost primary (expanding)",
        "LSTM (expanding, seed average)",
    ]  # fmt: skip
    lstm = series["LSTM (expanding, seed average)"]
    pd.testing.assert_series_equal(
        lstm, (n["l0"] + n["l1"]) / 2, check_names=False, check_freq=False
    )
    pd.testing.assert_series_equal(
        series["XGBoost primary (expanding)"], n["xgb"], check_names=False, check_freq=False
    )
    expect = rank_ic(_scores(4).stack(), LABELS).loc[EV]
    pd.testing.assert_series_equal(
        ics["XGBoost primary (expanding)"], expect, check_names=False, check_freq=False
    )
    ic_avg = (rank_ic(_scores(6).stack(), LABELS) + rank_ic(_scores(7).stack(), LABELS)) / 2
    pd.testing.assert_series_equal(ics["LSTM (expanding, seed average)"], ic_avg.loc[EV],
                                   check_names=False, check_freq=False)  # fmt: skip
    assert ics["B0 equal weight"] is None and ics["B3 momentum"] is None
    rows = [json.loads(x) for x in (root / "e.jsonl").read_text().splitlines()]
    rows[3]["metrics"]["ic_mean"] += 0.01
    (root / "e.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="logged"):
        headline(root / "e.jsonl", root, RF, LABELS)


def _b0(root):
    d = pd.read_parquet(root / "results" / "b0" / "daily.parquet").loc[EV]
    return {"gross": d["gross"], "traded": d["traded"], "borrow": d["gross"] - d["net"] - d["cost"]}


def test_ablation_table_pairs_each_variant_with_its_comparator(log):
    root, n = log
    t = ablation_table(root / "e.jsonl", root, RF, reps=REPS, seed=3)
    assert t["id"].tolist() == ["base", "A1", "A3", "A7", "A8", "A9", "A9"]
    a3 = t[t["id"] == "A3"].iloc[0]
    d = sharpe_diff_ci(n["a3"], n["xgb"], RF.loc[EV], reps=REPS, seed=3)
    assert (a3["diff"], a3["diff_lo"], a3["diff_hi"]) == pytest.approx(
        (d["estimate"], d["lo"], d["hi"]), rel=1e-12
    )
    assert a3["vs"] == "XGB primary" and a3["sharpe_net"] == pytest.approx(
        sharpe(n["a3"], RF.loc[EV])
    )
    l1 = t[t["variant"].str.startswith("LSTM L = 1")].iloc[0]
    d9 = sharpe_diff_ci(n["a9"], (n["l0"] + n["l1"]) / 2, RF.loc[EV], reps=REPS, seed=3)
    assert l1["vs"] == "LSTM L 4/12" and l1["diff"] == pytest.approx(d9["estimate"], rel=1e-12)
    ref = t[t["variant"].str.startswith("LSTM L 4/12")].iloc[0]
    assert ref["n_seeds"] == 2 and pd.isna(ref["diff"])
    d = pd.read_parquet(root / "results" / "a3" / "daily.parquet").loc[EV]
    p = {"gross": d["gross"], "traded": d["traded"], "borrow": d["gross"] - d["net"] - d["cost"]}
    assert a3["break_even_bps"] == pytest.approx(break_even_vs(p, _b0(root), RF.loc[EV]))


def test_sensitivity_rows_are_compared_with_the_same_model_at_lag_1_friday(log):
    root, n = log
    t = sensitivity_table(root / "e.jsonl", root, RF, reps=REPS, seed=3)
    assert t["model"].tolist() == ["xgb", "xgb", "momentum_12_1", "momentum_12_1"]
    m = t.iloc[3]
    assert m["sensitivity"].startswith("S-lag0") and "INFEASIBLE" in m["sensitivity"]
    d = sharpe_diff_ci(n["s0m"], n["mom"], RF.loc[EV], reps=REPS, seed=3)
    assert m["diff"] == pytest.approx(d["estimate"], rel=1e-12)


def test_cost_and_borrow_grids_rebuild_net_exactly(log):
    root, n = log
    t = cost_borrow_table(root / "e.jsonl", root, RF).set_index("strategy")
    d = pd.read_parquet(root / "results" / "a7" / "daily.parquet").loc[EV]
    borrow = d["gross"] - d["net"] - d["cost"]
    ls = t.loc["XGB long-short [A7]"]
    for b in BORROW_GRID:
        expect = sharpe(d["gross"] - d["traded"] * 10 / 1e4 - borrow * b / 25, RF.loc[EV])
        assert ls[f"net_borrow_{b}bps"] == pytest.approx(expect, rel=1e-12)
    assert ls["net_borrow_25bps"] == pytest.approx(sharpe(n["a7"], RF.loc[EV]), rel=1e-12)
    x = t.loc["XGBoost primary (expanding)"]
    assert x["net_10bps"] == pytest.approx(sharpe(n["xgb"], RF.loc[EV]), rel=1e-12)
    assert np.isnan(x["net_borrow_100bps"]) and pd.isna(t.loc["B0 equal weight", "break_even_bps"])


def test_attribution_rows_are_direct_factor_regressions(log):
    root, _ = log
    series, _ = headline(root / "e.jsonl", root, RF, LABELS)
    rng = np.random.default_rng(5)
    f = pd.DataFrame(rng.normal(0, 0.01, (len(IDX), 4)), index=IDX, columns=FACTORS)
    t = attribution_table(series, "B0 equal weight", f, RF)
    assert len(t) == 2 * len(series) - 1
    x = series["XGBoost primary (expanding)"]
    act = t[(t["strategy"] == "XGBoost primary (expanding)") & (t["return"] == "active vs B0")]
    expect = factor_attribution(x - series["B0 equal weight"], f)
    assert act.iloc[0]["alpha_t"] == pytest.approx(expect["alpha_t"], rel=1e-12)
    exc = t[(t["strategy"] == "B0 equal weight") & (t["return"] == "excess")].iloc[0]
    b0 = series["B0 equal weight"]
    assert exc["beta_mkt_rf"] == pytest.approx(
        factor_attribution(b0 - RF.reindex(b0.index), f)["beta_mkt_rf"], rel=1e-12
    )


def test_a8_is_a_degenerate_row_without_metrics_and_cannot_also_be_logged(log):
    """Ruling 2026-12-03 (Kouki): A8 is reported as degenerate (no config has a defined inner
    IC on the raw label), with no Sharpe: any number would come from the name tie-break."""
    root, _ = log
    t = ablation_table(root / "e.jsonl", root, RF, reps=REPS, seed=3)
    a8 = t[t["id"] == "A8"].iloc[0]
    assert "degenerate" in a8["variant"] and a8["note"] == DEGENERATE["A8"]
    for c in ("sharpe_net", "sharpe_gross", "ic_mean", "diff", "break_even_bps"):
        assert pd.isna(a8[c]), c
    assert t[t["id"] != "A8"]["note"].isna().all()
    _row(root, "a8", "xgb", "expanding", 13, ablation="A8")  # a logged A8 row contradicts it
    with pytest.raises(ValueError, match="A8"):
        ablation_table(root / "e.jsonl", root, RF, reps=REPS, seed=3)
