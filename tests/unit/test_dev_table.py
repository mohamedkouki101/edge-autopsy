"""M4: the dev-OOS comparison table is generated from the run log + saved daily results
(never typed by hand). Net Sharpe at each cost is rebuilt exactly: costs are linear and the
gross path does not depend on them."""

import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.tables import cost_grid_table, to_markdown

IDX = pd.bdate_range("2000-01-03", periods=600, name="date")
RF = pd.Series(0.0001, index=IDX)


def _run(
    root, rid, model, scheme, seed, cost_bps=10.0, phase="dev", chash=None, log_seed=None,
    drift=0.0006, trade=(5, 0.4), **extra
):  # fmt: skip
    rng = np.random.default_rng(seed)
    gross = pd.Series(rng.normal(drift, 0.01, len(IDX)), index=IDX)
    every, size = trade
    traded = pd.Series(np.where(np.arange(len(IDX)) % every == 0, size, 0.0), index=IDX)
    cost = traded * cost_bps / 1e4
    out = root / "results" / rid
    out.mkdir(parents=True)
    pd.DataFrame({"gross": gross, "net": gross - cost, "cost": cost, "traded": traded}).to_parquet(
        out / "daily.parquet"
    )
    ev = slice("2000-06-01", "2002-03-29")
    row = {
        "run_id": rid, "config_hash": chash or rid, "phase": phase, "model": model,
        "split": {"scheme": scheme, "eval": ["2000-06-01", "2002-03-29"]},
        "cost_bps": cost_bps, "n_inner_trials": 0, "results_path": f"results/{rid}/",
        "metrics": {"sharpe_net": sharpe((gross - cost).loc[ev], RF.loc[ev]),
                    "sharpe_gross": sharpe(gross.loc[ev], RF.loc[ev]), "ic_mean": 0.01,
                    "ic_t_nw": 1.0, "oos_r2": None, "turnover_ann": 20.0},
    }  # fmt: skip
    row.update(extra)
    if log_seed is not None:
        row["seed"] = log_seed
    with (root / "e.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return gross, traded


def test_net_sharpe_on_the_cost_grid_is_rebuilt_exactly(tmp_path):
    gross, traded = _run(tmp_path, "r1", "xgb", "expanding", 0)
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [0, 5, 25])
    ev = slice("2000-06-01", "2002-03-29")
    for c in (0, 5, 25):
        expect = sharpe((gross - traded * c / 1e4).loc[ev], RF.loc[ev])
        assert t.loc[0, f"sharpe_net_{c}bps"] == pytest.approx(expect, rel=1e-12)
    assert t.loc[0, "sharpe_net_0bps"] == pytest.approx(t.loc[0, "sharpe_gross"])


def test_zero_sharpe_cost_sets_net_excess_return_to_zero(tmp_path):
    """Secondary column (not H5): the cost at which net Sharpe = 0."""
    gross, traded = _run(tmp_path, "r1", "xgb", "expanding", 0)
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10])
    c = t.loc[0, "break_even_bps_zero"]
    ev = slice("2000-06-01", "2002-03-29")
    assert sharpe((gross - traded * c / 1e4).loc[ev], RF.loc[ev]) == pytest.approx(0, abs=1e-12)


def test_rows_identified_by_model_and_scheme_and_reruns_deduplicated(tmp_path):
    _run(tmp_path, "a", "ridge", "expanding", 1, chash="h1")
    _run(tmp_path, "b", "ridge", "expanding", 1, chash="h1")  # identical re-run
    _run(tmp_path, "c", "ridge", "rolling", 2)
    _run(tmp_path, "d", "momentum_12_1", "none (rule)", 3)
    _run(tmp_path, "e", "xgb", "expanding", 4, phase="exploratory")  # not a dev result
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10])
    assert t["label"].tolist() == ["ridge (expanding)", "ridge (rolling)", "momentum_12_1"]
    assert t.loc[0, "run_id"] == "b"  # latest of the identical runs


def test_table_refuses_a_log_that_does_not_match_its_daily_file(tmp_path):
    _run(tmp_path, "r1", "xgb", "expanding", 0)
    rows = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    rows[0]["metrics"]["sharpe_net"] += 0.01  # a hand-edited number
    (tmp_path / "e.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="does not match"):
        cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10])


def test_markdown_has_one_line_per_row_and_shows_missing_as_a_dash(tmp_path):
    _run(tmp_path, "r1", "xgb", "expanding", 0)
    md = to_markdown(cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10]))
    lines = md.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("| ") and "—" in lines[2]


def test_ablation_rows_stay_out_of_the_dev_table_and_seeds_are_labelled(tmp_path):
    """P7: LSTM seeds are separate dev rows (labelled by seed); A9 rows are ablations."""
    _run(tmp_path, "a", "lstm", "expanding", 1, log_seed=0)
    _run(tmp_path, "b", "lstm", "expanding", 2, log_seed=1)
    _run(tmp_path, "c", "xgb", "expanding", 3, log_seed=20261106)
    _run(tmp_path, "d", "mlp", "expanding", 4, log_seed=0, ablation="A9")
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10])
    assert t["label"].tolist() == [
        "lstm (expanding, seed 0)", "lstm (expanding, seed 1)", "xgb (expanding)"]  # fmt: skip


EV = slice("2000-06-01", "2002-03-29")


def test_break_even_cost_is_where_net_sharpe_meets_b0_at_the_same_cost(tmp_path):
    """PREREGISTRATION §6: break-even = cost at which net Sharpe = B0 Sharpe (H5 reads it).
    B0 pays the same per-side cost on its own (small) turnover. ROADMAP R4: reproduces
    within 0.1 bps on rerun."""
    gross, traded = _run(tmp_path, "s", "xgb", "expanding", 0, drift=0.0012)
    bg, bt = _run(tmp_path, "b0", "equal_weight_bh", "none (rule)", 1, trade=(21, 0.02))
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10]).set_index("label")
    c = t.loc["xgb (expanding)", "break_even_bps"]

    def s(g, tr):
        return sharpe((g - tr * c / 1e4).loc[EV], RF.loc[EV])

    assert 0 < c < t.loc["xgb (expanding)", "break_even_bps_zero"]
    assert s(gross, traded) == pytest.approx(s(bg, bt), abs=1e-9)
    assert pd.isna(t.loc["equal_weight_bh", "break_even_bps"])
    again = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10]).set_index("label")
    assert abs(again.loc["xgb (expanding)", "break_even_bps"] - c) < 0.1


def test_break_even_is_zero_when_b0_already_wins_at_zero_cost_and_none_without_b0(tmp_path):
    _run(tmp_path, "s", "xgb", "expanding", 0, drift=-0.0002)
    _run(tmp_path, "b0", "equal_weight_bh", "none (rule)", 1, drift=0.0010, trade=(21, 0.02))
    t = cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10]).set_index("label")
    assert t.loc["xgb (expanding)", "break_even_bps"] == 0.0
    other = tmp_path / "o"
    other.mkdir()
    _run(other, "s", "xgb", "expanding", 0)
    assert pd.isna(cost_grid_table(other / "e.jsonl", other, RF, [10]).loc[0, "break_even_bps"])


def test_rows_of_one_model_and_scheme_must_differ_by_seed_to_be_grouped(tmp_path):
    """Review finding 3: two different configs with the same (model, scheme, seed) are not
    seeds of one model; grouping them (labels, seed averages, seed table) must refuse."""
    from edge_autopsy.reports.seed_table import seed_table

    _run(tmp_path, "a", "xgb", "expanding", 1, log_seed=7)
    _run(tmp_path, "b", "xgb", "expanding", 2, log_seed=7)  # another config, same seed
    with pytest.raises(ValueError, match="same seed"):
        cost_grid_table(tmp_path / "e.jsonl", tmp_path, RF, [10])
    with pytest.raises(ValueError, match="same seed"):
        seed_table(tmp_path / "e.jsonl", tmp_path, RF)
