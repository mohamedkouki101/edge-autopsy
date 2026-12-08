"""S6: dev statistics table (CIs, PSR, Lo, DSR under both N readings, PBO, SPA vs B0), built
from the run log + saved daily files only, and every number equal to a direct S1-S5 call."""

import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.stats_table import dev_stats
from edge_autopsy.stats.bootstrap import sharpe_ci, sharpe_diff_ci
from edge_autopsy.stats.pbo import pbo_cscv
from edge_autopsy.stats.sharpe import deflated_sharpe, lo_adjusted_sharpe, moments, psr
from edge_autopsy.stats.spa import spa_test

IDX = pd.bdate_range("2000-01-03", periods=700, name="date")
RF = pd.Series(0.0001, index=IDX)
EVAL = ["2000-06-01", "2002-06-28"]
EV = slice(*EVAL)
REPS = 200


def _run(root, rid, model, edge, seed, trials=0, fits=0, chash=None, ev=EVAL, scheme="x", **extra):
    rng = np.random.default_rng(seed)
    common = np.random.default_rng(99).normal(0.0004, 0.01, len(IDX))
    gross = pd.Series(common + edge + rng.normal(0, 0.004, len(IDX)), index=IDX)
    traded = pd.Series(np.where(np.arange(len(IDX)) % 5 == 0, 0.4, 0.0), index=IDX)
    cost = traded * 10 / 1e4
    net = gross - cost
    out = root / "results" / rid
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gross": gross, "net": net, "cost": cost, "traded": traded}).to_parquet(
        out / "daily.parquet"
    )
    sl = slice(*ev)
    row = {
        "run_id": rid, "config_hash": chash or rid, "phase": "dev", "model": model,
        "split": {"scheme": scheme, "eval": ev}, "cost_bps": 10.0,
        "n_inner_trials": trials, "n_inner_fits": fits, "results_path": f"results/{rid}/",
        "metrics": {"sharpe_net": sharpe(net.loc[sl], RF.loc[sl])},
    }  # fmt: skip
    row.update({("seed" if k == "log_seed" else k): v for k, v in extra.items()})
    with (root / "e.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return net.loc[EV]


@pytest.fixture
def log(tmp_path):
    nets = {
        "B0": _run(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)"),
        "mom": _run(tmp_path, "mom", "momentum_12_1", 0.0001, 2, scheme="none (rule)"),
        "ridge": _run(tmp_path, "ridge", "ridge", 0.0002, 3, trials=5, fits=570),
        "xgb": _run(tmp_path, "xgb", "xgb", 0.0, 4, trials=12, fits=1368),
    }
    _run(tmp_path, "xgb2", "xgb", 0.0, 4, trials=12, fits=1368, chash="xgb")  # identical re-run
    return tmp_path, nets


def _go(log):
    root, _ = log
    return dev_stats(root / "e.jsonl", root, RF, reps=REPS, seed=7)


def test_trial_counts_follow_both_n_readings_and_ignore_reruns(log):
    table, summary = _go(log)
    assert len(table) == 4
    assert summary["n_rows"] == 4
    assert summary["N_configs"] == 4 + 5 + 12  # distinct configs + inner configs
    assert summary["N_fits"] == 4 + 570 + 1368  # distinct configs + inner fits
    assert summary["T"] == len(RF.loc[EV]) and summary["eval"] == EVAL


def test_row_statistics_equal_direct_calls(log):
    root, nets = log
    table, summary = _go(log)
    t = table.set_index("run_id")
    rf = RF.loc[EV]
    srs = np.array([moments(nets[k], rf)["sr"] for k in ("B0", "mom", "ridge", "xgb")])
    for key, rid in [("B0", "b0"), ("mom", "mom"), ("ridge", "ridge"), ("xgb", "xgb2")]:
        r, mo = t.loc[rid], moments(nets[key], rf)
        ci = sharpe_ci(nets[key], rf, reps=REPS, seed=7)
        assert r["sharpe_net"] == pytest.approx(ci["estimate"], rel=1e-12)
        assert (r["ci_lo"], r["ci_hi"]) == pytest.approx((ci["lo"], ci["hi"]), rel=1e-12)
        assert r["sharpe_lo"] == pytest.approx(lo_adjusted_sharpe(nets[key], rf), rel=1e-12)
        assert r["psr"] == pytest.approx(psr(mo["sr"], mo["T"], mo["skew"], mo["kurt"]))
        for col, n in (("dsr_n_configs", summary["N_configs"]), ("dsr_n_fits", summary["N_fits"])):
            expect = deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], srs, n_trials=n)
            assert r[col] == pytest.approx(expect, rel=1e-12)
        assert r["dsr_n_fits"] <= r["dsr_n_configs"] <= r["psr"]


def test_sharpe_difference_vs_b0_is_paired_and_blank_for_b0(log):
    _, nets = log
    table, _ = _go(log)
    t = table.set_index("run_id")
    assert pd.isna(t.loc["b0", "diff_vs_b0"])
    d = sharpe_diff_ci(nets["ridge"], nets["B0"], RF.loc[EV], reps=REPS, seed=7)
    assert t.loc["ridge", "diff_vs_b0"] == pytest.approx(d["estimate"], rel=1e-12)
    assert t.loc["ridge", "diff_lo"] == pytest.approx(d["lo"], rel=1e-12)
    assert t.loc["ridge", "diff_hi"] == pytest.approx(d["hi"], rel=1e-12)


def test_pbo_and_spa_use_all_rows_and_b0_as_benchmark(log):
    _, nets = log
    _, summary = _go(log)
    rf = RF.loc[EV]
    order = ["B0", "mom", "ridge", "xgb"]
    m = pd.DataFrame({k: nets[k] - rf for k in order})
    p = pbo_cscv(m.to_numpy())
    assert summary["pbo"] == pytest.approx(p["pbo"])
    assert summary["pbo_paper"] == pytest.approx(p["pbo_paper"])
    models = pd.DataFrame({k: nets[k] for k in order[1:]})
    models.columns = ["momentum_12_1", "ridge (x)", "xgb (x)"]
    s = spa_test(nets["B0"], models, reps=REPS, seed=7)
    assert summary["spa_pvalue"] == pytest.approx(s["pvalue"])
    assert summary["spa_superior"] == s["superior_models"]


def test_rejects_mismatched_windows_missing_benchmark_and_stale_logs(tmp_path):
    _run(tmp_path, "b0", "equal_weight_bh", 0.0, 1)
    _run(tmp_path, "m", "ridge", 0.0, 2, ev=["2000-07-03", "2002-06-28"])
    with pytest.raises(ValueError, match="eval window"):
        dev_stats(tmp_path / "e.jsonl", tmp_path, RF, reps=10)
    other = tmp_path / "o"
    other.mkdir()
    _run(other, "m", "ridge", 0.0, 2)
    _run(other, "n", "xgb", 0.0, 3)
    with pytest.raises(ValueError, match="benchmark"):
        dev_stats(other / "e.jsonl", other, RF, reps=10)
    stale = tmp_path / "s"
    stale.mkdir()
    _run(stale, "b0", "equal_weight_bh", 0.0, 1)
    _run(stale, "m", "ridge", 0.0, 2)
    d = pd.read_parquet(stale / "results" / "m" / "daily.parquet")
    d["net"] += 0.001
    d.to_parquet(stale / "results" / "m" / "daily.parquet")
    with pytest.raises(ValueError, match="logged sharpe_net"):
        dev_stats(stale / "e.jsonl", stale, RF, reps=10)


def test_seed_groups_enter_pbo_and_spa_as_their_seed_average(tmp_path):
    """P7 (Q3 default): each seed is a row with its own CI/DSR; PBO and SPA see one series per
    (model, scheme), the seed-average portfolio. Ablation rows are not in the trial set."""
    b0 = _run(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)")
    ridge = _run(tmp_path, "ridge", "ridge", 0.0002, 3, trials=5)
    seeds = [
        _run(tmp_path, f"l{s}", "lstm", 0.0001, 10 + s, trials=4, scheme="expanding", log_seed=s)
        for s in range(3)
    ]
    _run(tmp_path, "a9", "mlp", 0.0, 20, trials=2, scheme="expanding", log_seed=0, ablation="A9")
    table, summary = dev_stats(tmp_path / "e.jsonl", tmp_path, RF, reps=REPS, seed=7)
    assert table["label"].tolist() == [
        "equal_weight_bh", "ridge (x)",
        "lstm (expanding, seed 0)", "lstm (expanding, seed 1)", "lstm (expanding, seed 2)",
        "lstm (expanding, 3-seed average)",
    ]  # fmt: skip
    assert summary["n_rows"] == 5 and summary["n_groups"] == 3
    rf = RF.loc[EV]
    avg = (seeds[0] + seeds[1] + seeds[2]) / 3
    p = pbo_cscv(pd.DataFrame({"b": b0 - rf, "r": ridge - rf, "l": avg - rf}).to_numpy())
    assert summary["pbo"] == pytest.approx(p["pbo"])
    cols = ["ridge (x)", "lstm (expanding, 3-seed average)"]
    s = spa_test(b0, pd.DataFrame(dict(zip(cols, [ridge, avg], strict=True))), reps=REPS, seed=7)
    assert summary["spa_pvalue"] == pytest.approx(s["pvalue"])
    assert summary["pbo_spa_series"] == ["equal_weight_bh", *cols]


def test_ablation_rows_count_toward_n_but_stay_out_of_table_pbo_and_spa(log):
    """P8-3: ablation / sensitivity rows are dev-phase trials for DSR N (distinct hash +
    inner trials, re-runs once), never selection candidates (table, PBO, SPA)."""
    root, _ = log
    _, before = _go(log)
    _run(root, "a3", "xgb", 0.0, 30, trials=12, fits=1368, ablation="A3")
    _run(root, "a3r", "xgb", 0.0, 30, trials=12, fits=1368, chash="a3", ablation="A3")
    _run(root, "sl0", "momentum_12_1", 0.0, 31, scheme="none (rule)", ablation="S-lag0")
    table, summary = _go(log)
    assert len(table) == 4 and summary["n_rows"] == 4
    assert summary["n_ablation_rows"] == 2
    assert summary["N_configs"] == 4 + 5 + 12 + 2 + 12
    assert summary["N_fits"] == 4 + 570 + 1368 + 2 + 1368
    for k in ("pbo", "spa_pvalue", "pbo_spa_series", "var_sr_daily"):
        assert summary[k] == before[k], k


def test_multi_seed_groups_get_a_seed_average_row_with_its_own_statistics(tmp_path):
    """P8-2: the LSTM headline (CI, PSR, DSR, diff vs B0) is read on the seed-average
    portfolio. The average row is not a trial: V[SR] and N come from the logged rows."""
    b0 = _run(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)")
    ridge = _run(tmp_path, "ridge", "ridge", 0.0002, 3, trials=5, fits=50)
    seeds = [
        _run(tmp_path, f"l{s}", "lstm", 0.0001, 10 + s, trials=4, fits=40, scheme="expanding",
             log_seed=s)
        for s in range(3)
    ]  # fmt: skip
    table, summary = dev_stats(tmp_path / "e.jsonl", tmp_path, RF, reps=REPS, seed=7)
    rf = RF.loc[EV]
    avg = sum(seeds) / 3
    row = table.set_index("label").loc["lstm (expanding, 3-seed average)"]
    assert row["run_id"] == "l0,l1,l2"
    ci = sharpe_ci(avg, rf, reps=REPS, seed=7)
    assert row["sharpe_net"] == pytest.approx(ci["estimate"], rel=1e-12)
    assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((ci["lo"], ci["hi"]), rel=1e-12)
    mo = moments(avg, rf)
    srs = np.array([moments(s, rf)["sr"] for s in [b0, ridge, *seeds]])
    assert summary["n_rows"] == 5 and summary["N_fits"] == 5 + 50 + 3 * 40
    for col, n in (("dsr_n_configs", summary["N_configs"]), ("dsr_n_fits", summary["N_fits"])):
        expect = deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], srs, n_trials=n)
        assert row[col] == pytest.approx(expect, rel=1e-12)
    assert row["psr"] == pytest.approx(psr(mo["sr"], mo["T"], mo["skew"], mo["kurt"]))
    d = sharpe_diff_ci(avg, b0, rf, reps=REPS, seed=7)
    assert row["diff_vs_b0"] == pytest.approx(d["estimate"], rel=1e-12)
    assert summary["var_sr_daily"] == pytest.approx(float(np.var(srs, ddof=1)))


def test_markdown_names_the_series_pbo_and_spa_ran_on(tmp_path):
    """Review finding 5: PBO ran on n_groups series (seed averages), not n_rows rows."""
    from edge_autopsy.reports.stats_table import markdown

    _run(tmp_path, "b0", "equal_weight_bh", 0.0, 1, scheme="none (rule)")
    for s in range(3):
        _run(tmp_path, f"l{s}", "lstm", 0.0001, 10 + s, trials=4, scheme="expanding", log_seed=s)
    table, summary = dev_stats(tmp_path / "e.jsonl", tmp_path, RF, reps=REPS, seed=7)
    md = markdown(table, summary)
    assert "2 series (4 dev rows" in md
    assert f"fits N = {summary['N_fits']} (headline" in md


HO_EV = ["2002-07-01", "2002-09-06"]


def test_holdout_table_deflates_with_the_dev_trials_not_the_holdout_rows(log):
    """P9 T1: on the hold-out, DSR uses the dev trial count N and the dev trials' V[SR]
    (the hold-out rows are the frozen choice, not trials)."""
    root, dev = log
    for rid, model, edge, seed, scheme in (("hb0", "equal_weight_bh", 0.0, 11, "none (rule)"),
                                           ("hx", "xgb", 0.0003, 12, "x")):  # fmt: skip
        _run(root, rid, model, edge, seed, ev=HO_EV, scheme=scheme, phase="holdout")
    t, s = dev_stats(root / "e.jsonl", root, RF, reps=REPS, phase="holdout", trials_from="dev")
    _, sd = dev_stats(root / "e.jsonl", root, RF, reps=REPS)
    assert s["phase"] == "holdout" and s["trials_from"] == "dev" and s["eval"] == HO_EV
    assert (s["N_fits"], s["N_configs"], s["var_sr_daily"]) == (
        sd["N_fits"],
        sd["N_configs"],
        sd["var_sr_daily"],
    )
    sl = slice(*HO_EV)
    net = pd.read_parquet(root / "results" / "hx" / "daily.parquet")["net"].loc[sl]
    mo = moments(net, RF.loc[sl])
    dev_sr = [moments(n, RF.loc[EV])["sr"] for n in dev.values()]
    x = t.set_index("label").loc["xgb (x)"]
    assert x["dsr_n_fits"] == pytest.approx(
        deflated_sharpe(mo["sr"], mo["T"], mo["skew"], mo["kurt"], np.array(dev_sr),
                        n_trials=sd["N_fits"]), rel=1e-12)  # fmt: skip
    assert list(t["label"]) == ["equal_weight_bh", "xgb (x)"]
    from edge_autopsy.reports.stats_table import markdown

    assert markdown(t, s).startswith("Hold-out 2002-07-01 .. 2002-09-06")
