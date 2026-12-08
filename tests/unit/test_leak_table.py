"""P6 L3: leak-lab inflation table (PLAN §8.2 output; T3). Built from the run log only: the
honest XGBoost primary dev row vs each leaklab row; DSR deflated with the dev trial set."""

import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.leak_table import leak_table
from edge_autopsy.stats.sharpe import deflated_sharpe, moments

IDX = pd.bdate_range("2000-01-03", periods=700, name="date")
RF = pd.Series(0.0001, index=IDX)
EVAL = ["2000-06-01", "2002-06-28"]


def _row(root, rid, model, edge, seed, phase="dev", scheme="expanding", leak=None, ic=0.02,
         trials=0, fits=0, ablation=None):  # fmt: skip
    rng = np.random.default_rng(seed)
    gross = pd.Series(0.0003 + edge + rng.normal(0, 0.01, len(IDX)), index=IDX)
    net = gross - 0.00005
    out = root / "results" / rid
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gross": gross, "net": net, "cost": 0.00005, "traded": 0.1}).to_parquet(
        out / "daily.parquet"
    )
    ev = slice(*EVAL)
    row = {
        "run_id": rid, "config_hash": rid, "phase": phase, "model": model,
        "split": {"scheme": scheme, "eval": EVAL}, "results_path": f"results/{rid}/",
        "n_inner_trials": trials, "n_inner_fits": fits,
        "metrics": {"sharpe_net": sharpe(net.loc[ev], RF.loc[ev]),
                    "sharpe_gross": sharpe(gross.loc[ev], RF.loc[ev]),
                    "ic_mean": ic, "ic_t_nw": ic * 100},
    }  # fmt: skip
    if leak:
        row["leak"] = {"kind": leak, "description": f"{leak} desc"}
    if ablation:
        row["ablation"] = ablation
    with (root / "e.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return net.loc[ev]


@pytest.fixture
def log(tmp_path):
    nets = {
        "b0": _row(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)"),
        "xgb": _row(tmp_path, "xgb", "xgb", 0.0012, 2, trials=12, fits=1368),
        "xgbr": _row(tmp_path, "xgbr", "xgb", 0.0001, 3, scheme="rolling", trials=12, fits=1368),
        "L2": _row(tmp_path, "l2", "xgb+L2", 0.002, 4, phase="leaklab", leak="L2", ic=0.3),
        "L1": _row(tmp_path, "l1", "xgb+L1", 0.004, 5, phase="leaklab", leak="L1", ic=0.02),
    }
    return tmp_path, nets


def test_rows_are_honest_first_then_leaks_in_kind_order(log):
    root, _ = log
    t = leak_table(root / "e.jsonl", root, RF)
    assert t["row"].tolist() == ["honest", "L1", "L2"]
    assert t["run_id"].tolist() == ["xgb", "l1", "l2"]
    assert t.loc[1, "description"] == "L1 desc"
    logged = {json.loads(x)["run_id"]: json.loads(x)["metrics"]
              for x in (root / "e.jsonl").read_text().splitlines()}  # fmt: skip
    for _, r in t.iterrows():
        assert r["sharpe_net"] == pytest.approx(logged[r["run_id"]]["sharpe_net"], rel=1e-12)
        assert r["sharpe_gross"] == pytest.approx(logged[r["run_id"]]["sharpe_gross"], rel=1e-12)


def test_inflation_factors_are_leaky_over_honest(log):
    root, _ = log
    t = leak_table(root / "e.jsonl", root, RF).set_index("row")
    for col in ("sharpe_gross", "sharpe_net", "ic_mean"):
        assert t.loc["honest", f"x_{col}"] == pytest.approx(1.0)
        assert t.loc["L2", f"x_{col}"] == pytest.approx(t.loc["L2", col] / t.loc["honest", col])
    assert t.loc["L2", "ic_mean"] == pytest.approx(0.3)


def test_dsr_deflates_every_row_with_the_dev_trial_set(log):
    root, nets = log
    t = leak_table(root / "e.jsonl", root, RF).set_index("row")
    rf = RF.loc[slice(*EVAL)]
    srs = np.array([moments(nets[k], rf)["sr"] for k in ("b0", "xgb", "xgbr")])  # dev rows only
    n_cfg, n_fit = 3 + 24, 3 + 2736
    for row, key in (("honest", "xgb"), ("L1", "L1"), ("L2", "L2")):
        mo = moments(nets[key], rf)
        for col, n in (("dsr_n_configs", n_cfg), ("dsr_n_fits", n_fit)):
            expect = deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], srs, n_trials=n)
            assert t.loc[row, col] == pytest.approx(expect, rel=1e-12)


def test_inflation_is_blank_when_the_honest_value_is_not_positive(tmp_path):
    _row(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)")
    _row(tmp_path, "xgb", "xgb", 0.0, 2, ic=-0.01)
    _row(tmp_path, "xgbr", "xgb", 0.0, 3, scheme="rolling")
    _row(tmp_path, "l2", "xgb+L2", 0.001, 4, phase="leaklab", leak="L2", ic=0.3)
    t = leak_table(tmp_path / "e.jsonl", tmp_path, RF).set_index("row")
    assert pd.isna(t.loc["L2", "x_ic_mean"])


def test_logged_sharpe_must_match_the_daily_file(log):
    root, _ = log
    d = pd.read_parquet(root / "results" / "l2" / "daily.parquet")
    d["net"] += 0.001
    d.to_parquet(root / "results" / "l2" / "daily.parquet")
    with pytest.raises(ValueError, match="logged sharpe_net"):
        leak_table(root / "e.jsonl", root, RF)


# ---------------------------------------------------------------- L6 (pseudo-hold-out)

WIN = ["2001-07-02", "2002-06-28"]


def _labels_and_scores(root):
    from edge_autopsy.data.calendar import rebalance_dates

    weekly = rebalance_dates(IDX)
    assets = ["A", "B", "C", "D", "E"]
    rng = np.random.default_rng(9)
    scores = pd.DataFrame(rng.normal(size=(len(weekly), 5)), index=weekly, columns=assets)
    scores.index.name = "date"
    idx = pd.MultiIndex.from_product([weekly, assets], names=["date", "asset"])
    s_long = scores.stack().reindex(idx).to_numpy()
    labels = pd.Series(0.5 * s_long + rng.normal(size=len(idx)), index=idx)
    scores.to_parquet(root / "results" / "xgb" / "scores.parquet")
    # a real run logs the IC of its own scores over its eval window: make the fixture agree
    from edge_autopsy.metrics import ic_summary, rank_ic

    ic = ic_summary(rank_ic(scores.stack(), labels).loc[EVAL[0] : EVAL[1]], nw_lags=4)
    rows = [json.loads(x) for x in (root / "e.jsonl").read_text().splitlines()]
    for r in rows:
        if r["run_id"] == "xgb":
            r["metrics"]["ic_mean"], r["metrics"]["ic_t_nw"] = ic["ic_mean"], ic["ic_t_nw"]
    (root / "e.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    return labels


def _l6(root, rid, edge, seed):
    _row(root, rid, "xgb+L6", edge, seed, phase="leaklab", leak="L6")
    # restrict the logged eval window and Sharpe to the pseudo-hold-out
    rows = [json.loads(x) for x in (root / "e.jsonl").read_text().splitlines()]
    r = rows[-1]
    r["split"]["eval"] = WIN
    d = pd.read_parquet(root / "results" / rid / "daily.parquet").loc[WIN[0] : WIN[1]]
    r["metrics"]["sharpe_net"] = sharpe(d["net"], RF.reindex(d.index))
    (root / "e.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    return d["net"]


@pytest.fixture
def log6(log):
    root, nets = log
    labels = _labels_and_scores(root)
    l6 = {
        k: _l6(root, k, e, s)
        for k, e, s in [("l6a", 0.0, 11), ("l6b", 0.003, 12), ("l6c", 0.001, 13)]
    }
    return root, nets, labels, l6


def test_l6_reports_the_best_of_its_trials_against_honest_on_the_same_window(log6):
    from edge_autopsy.metrics import ic_summary, rank_ic

    root, nets, labels, l6 = log6
    t = leak_table(root / "e.jsonl", root, RF, labels=labels).set_index("row")
    assert list(t.index) == ["honest", "L1", "L2", "honest (pseudo-hold-out)", "L6"]
    best = max(l6, key=lambda k: sharpe(l6[k], RF.reindex(l6[k].index)))
    assert t.loc["L6", "run_id"] == best
    h = t.loc["honest (pseudo-hold-out)"]
    win = nets["xgb"].loc[WIN[0] : WIN[1]]
    assert h["sharpe_net"] == pytest.approx(sharpe(win, RF.reindex(win.index)), rel=1e-12)
    pred = pd.read_parquet(root / "results" / "xgb" / "scores.parquet").stack()
    ic = ic_summary(rank_ic(pred, labels).loc[WIN[0] : WIN[1]], nw_lags=4)
    assert h["ic_mean"] == pytest.approx(ic["ic_mean"], rel=1e-12)
    assert t.loc["L6", "x_sharpe_net"] == pytest.approx(t.loc["L6", "sharpe_net"] / h["sharpe_net"])
    assert t.loc["L6", "window"] == f"{WIN[0]}..{WIN[1]}"


def test_l6_selection_dsr_deflates_against_its_own_trials(log6):
    root, _, labels, l6 = log6
    t = leak_table(root / "e.jsonl", root, RF, labels=labels).set_index("row")
    srs = np.array([moments(v, RF.reindex(v.index))["sr"] for v in l6.values()])
    mo = moments(l6[t.loc["L6", "run_id"]], RF.reindex(l6["l6a"].index))
    expect = deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], srs, n_trials=3)
    assert t.loc["L6", "dsr_selection"] == pytest.approx(expect, rel=1e-12)
    assert pd.isna(t.loc["L1", "dsr_selection"])


def test_a_shorter_window_needs_labels_for_the_honest_ic(log6):
    root, *_ = log6
    with pytest.raises(ValueError, match="labels"):
        leak_table(root / "e.jsonl", root, RF)


def test_recomputed_honest_ic_must_match_the_log(log6):
    root, _, labels, _ = log6
    rows = [json.loads(x) for x in (root / "e.jsonl").read_text().splitlines()]
    next(r for r in rows if r["run_id"] == "xgb")["metrics"]["ic_mean"] += 0.01
    (root / "e.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    with pytest.raises(ValueError, match="recomputed honest IC"):
        leak_table(root / "e.jsonl", root, RF, labels=labels)


def test_dsr_n_matches_dev_stats_when_ablation_rows_are_logged(log):
    """Review finding 4: T3 uses the same N as T2 (P8-3: ablation rows count toward N);
    the honest row and V[SR] are unchanged by them."""
    from edge_autopsy.reports.tables import trial_counts

    root, nets = log
    before = leak_table(root / "e.jsonl", root, RF).set_index("row")
    _row(root, "a3", "xgb", 0.0, 9, trials=12, fits=1368, ablation="A3")
    t = leak_table(root / "e.jsonl", root, RF).set_index("row")
    n_cfg, n_fit, n_abl = trial_counts(root / "e.jsonl", "dev")
    assert (n_cfg, n_fit, n_abl) == (3 + 24 + 1 + 12, 3 + 2736 + 1 + 1368, 1)
    rf = RF.loc[slice(*EVAL)]
    srs = np.array([moments(nets[k], rf)["sr"] for k in ("b0", "xgb", "xgbr")])
    mo = moments(nets["xgb"], rf)
    expect = deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], srs, n_trials=n_fit)
    assert t.loc["honest", "dsr_n_fits"] == pytest.approx(expect, rel=1e-12)
    assert t.loc["honest", "sharpe_net"] == before.loc["honest", "sharpe_net"]
