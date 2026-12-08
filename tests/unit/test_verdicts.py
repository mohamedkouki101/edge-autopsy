"""P9 H2 (ROADMAP): H1-H5 verdicts applied mechanically to the logged rows (PREREG §8, §10);
H6 waits for P10. Every number equals a direct call; the markdown is byte-identical on rerun."""

import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.reports.tables import _paths, break_even_vs
from edge_autopsy.reports.verdicts import evaluate, markdown
from edge_autopsy.stats.bootstrap import sharpe_diff_ci

IDX = pd.bdate_range("2017-01-02", periods=500, name="date")
HO = [f"{IDX[0]:%Y-%m-%d}", f"{IDX[-1]:%Y-%m-%d}"]
RF = pd.Series(0.0001, index=IDX)
REPS = 300


def _row(root, rid, model, phase, gross=None, traded=0.0, scheme="none (rule)", **metrics):
    r = {"run_id": rid, "config_hash": rid, "phase": phase, "model": model,
         "split": {"scheme": scheme, "eval": HO}, "results_path": f"results/{rid}/",
         "metrics": metrics}  # fmt: skip
    if gross is not None:
        tr = pd.Series(np.where(np.arange(len(IDX)) % 5 == 0, traded, 0.0), index=IDX)
        cost = tr * 10 / 1e4
        out = root / "results" / rid
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gross": gross, "net": gross - cost, "cost": cost, "traded": tr}).to_parquet(
            out / "daily.parquet"
        )
    return r


def _study(root, edge, xgb_traded, ho_ic, dev_t=5.0):
    rng = np.random.default_rng(7)
    b0 = pd.Series(rng.normal(0.0003, 0.01, len(IDX)), index=IDX)
    mom = b0 + rng.normal(0, 0.002, len(IDX))
    xgb = b0 + edge + rng.normal(0, 0.002, len(IDX))
    rows = [
        _row(root, "dx", "xgb", "dev", scheme="expanding", ic_mean=0.03, ic_t_nw=dev_t),
        _row(root, "b0", "equal_weight_bh", "holdout", b0, traded=0.01),
        _row(root, "mom", "momentum_12_1", "holdout", mom, traded=0.1),
        _row(root, "hx", "xgb", "holdout", xgb, traded=xgb_traded, scheme="expanding",
             ic_mean=ho_ic, ic_t_nw=3.5 if ho_ic > 0 else -1.0),
    ]  # fmt: skip
    with (root / "e.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def _table(dsr):
    return pd.DataFrame(
        {"label": ["xgb (expanding)"], "dsr_n_fits": [dsr], "dsr_n_configs": [dsr + 0.01]}
    )


DEV = {"pbo": 0.147, "N_fits": 29803, "N_configs": 269}


def _v(rows, root, dsr):
    return evaluate(rows, root, RF, _table(dsr), DEV, reps=REPS, seed=1)


def test_a_real_edge_passes_h1_to_h5_and_is_called_a_strategy(tmp_path):
    rows = _study(tmp_path, edge=0.003, xgb_traded=0.05, ho_ic=0.03)
    v = _v(rows, tmp_path, dsr=0.97)
    h = {x["id"]: x for x in v["hypotheses"]}
    assert [x["id"] for x in v["hypotheses"]] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert [h[k]["verdict"] for k in ("H1", "H2", "H3", "H4", "H5")] == ["PASS"] * 5
    assert h["H6"]["verdict"].startswith("PENDING")
    assert v["has_signal"] and v["is_strategy"] and v["outcome"] == "positive"
    nets = {r["run_id"]: _paths(tmp_path, r) for r in rows[1:]}
    net = lambda k: nets[k]["gross"] - nets[k]["traded"] * 10 / 1e4  # noqa: E731
    d2 = sharpe_diff_ci(net("hx"), net("mom"), RF, reps=REPS, seed=1)
    assert (h["H2"]["estimate"], h["H2"]["lo"], h["H2"]["hi"]) == pytest.approx(
        (d2["estimate"], d2["lo"], d2["hi"]), rel=1e-12
    )
    assert h["H5"]["estimate"] == pytest.approx(break_even_vs(nets["hx"], nets["b0"], RF))
    assert h["H3"]["dsr"] == 0.97 and h["H4"]["estimate"] == 0.147


def test_no_edge_is_a_null_or_negative_and_never_a_strategy(tmp_path):
    rows = _study(tmp_path, edge=0.0, xgb_traded=0.4, ho_ic=-0.01)
    v = _v(rows, tmp_path, dsr=0.30)
    h = {x["id"]: x for x in v["hypotheses"]}
    assert h["H1"]["verdict"] == "FAIL"  # dev t passes, hold-out IC <= 0
    assert h["H3"]["verdict"] == "FAIL" and not v["has_signal"] and not v["is_strategy"]
    d3 = h["H3"]
    assert v["outcome"] == ("negative" if d3["hi"] < 0 else "null")


def test_h3_needs_both_the_paired_test_and_the_dsr_bar(tmp_path):
    rows = _study(tmp_path, edge=0.003, xgb_traded=0.05, ho_ic=0.03)
    h = {x["id"]: x for x in _v(rows, tmp_path, dsr=0.90)["hypotheses"]}
    assert h["H3"]["lo"] > 0 and h["H3"]["verdict"] == "FAIL"


def test_markdown_is_deterministic_and_states_the_result(tmp_path):
    rows = _study(tmp_path, edge=0.0, xgb_traded=0.4, ho_ic=-0.01)
    a, b = markdown(_v(rows, tmp_path, 0.3)), markdown(_v(rows, tmp_path, 0.3))
    assert a == b and a.startswith("# Verdicts")
    assert "H6" in a and "PENDING" in a and "not a strategy" in a


def test_h1_needs_the_dev_t_bar_as_well_as_a_positive_holdout_ic(tmp_path):
    rows = _study(tmp_path, edge=0.003, xgb_traded=0.05, ho_ic=0.03, dev_t=1.5)
    v = _v(rows, tmp_path, dsr=0.97)
    h1 = v["hypotheses"][0]
    assert h1["id"] == "H1" and h1["verdict"] == "FAIL"
    assert not v["has_signal"] and not v["is_strategy"]


def test_f5_null_wording_names_only_the_clauses_that_failed(tmp_path):
    rows = _study(tmp_path, edge=0.003, xgb_traded=0.05, ho_ic=0.03)
    v = _v(rows, tmp_path, dsr=0.90)  # beats B0 clearly, but DSR below the bar
    text = markdown(v)
    assert v["outcome"] == "null" and "DSR 0.900 < 0.95" in text
    assert "includes 0" not in text and "not distinguishable" not in text
    rows = _study(tmp_path, edge=0.0, xgb_traded=0.4, ho_ic=-0.01)
    text = markdown(_v(rows, tmp_path, dsr=0.30))
    assert "H1 fails" in text
