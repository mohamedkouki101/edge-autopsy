"""P9 (ROADMAP H1-H2): the single hold-out run, on the synthetic panel (1960 .. 2017-06-30).
In these tests the hold-out is 2017-01-02 .. 2017-06-30. UNSEAL=I_ACCEPT is set against the
real, verified pre-registration; the real panel is never loaded."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.baselines_dev import BASELINES, run_baselines
from edge_autopsy.config import load_config
from edge_autopsy.dev_models import run_dev_models
from edge_autopsy.splits import HoldoutSealedError
from tests.unit.test_baselines_dev import _synthetic_panel
from tests.unit.test_run_experiment import LEARNED

HO = ["2017-01-02", "2017-06-30"]


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    p = tmp_path_factory.mktemp("panel") / "panel.parquet"
    _synthetic_panel(p)
    df = pd.read_parquet(p)  # a varying market return: B1 (the index) needs a variance
    dates = df["date"].drop_duplicates().sort_values()
    mkt = pd.Series(np.random.default_rng(5).normal(0.0004, 0.01, len(dates)), index=dates)
    df["mkt"] = df["date"].map(mkt)
    df.to_parquet(p, index=False)
    return p


def _cfg(dev_start=dt.date(2015, 1, 1)):
    cfg = load_config("configs/base.yaml")
    sp = cfg.split.model_copy(
        update={"dev_test_start": dev_start, "holdout_end": dt.date(2017, 6, 30)}
    )
    return cfg.model_copy(update={"split": sp})


@pytest.fixture
def unsealed(monkeypatch):
    monkeypatch.setenv("UNSEAL", "I_ACCEPT")


def _rows(log):
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]


def test_baselines_run_on_the_holdout_window_with_their_dev_hashes(panel, tmp_path, unsealed):
    log, res = tmp_path / "e.jsonl", tmp_path / "results"
    run_baselines(_cfg(), panel, log, res, data_version="test")
    run_baselines(_cfg(), panel, log, res, data_version="test", phase="holdout")
    dev, ho = _rows(log)[:5], _rows(log)[5:]
    assert [r["model"] for r in ho] == list(BASELINES)
    assert [r["config_hash"] for r in ho] == [r["config_hash"] for r in dev]
    for r in ho:
        assert r["phase"] == "holdout" and r["split"]["eval"] == HO
        assert r["pre_registered"] is True
        assert r["metrics"]["start"] >= HO[0] and r["metrics"]["end"] <= HO[1]
        daily = pd.read_parquet(tmp_path / r["results_path"] / "daily.parquet")
        assert daily.index.max() <= pd.Timestamp(HO[1])
    assert all(r["phase"] == "dev" and r["metrics"]["end"] <= "2016-12-31" for r in dev)


def test_baselines_holdout_stays_sealed_without_unseal(panel, tmp_path, monkeypatch):
    monkeypatch.delenv("UNSEAL", raising=False)
    with pytest.raises(HoldoutSealedError):
        run_baselines(_cfg(), panel, tmp_path / "e.jsonl", tmp_path / "results",
                      data_version="test", phase="holdout")  # fmt: skip
    assert not (tmp_path / "e.jsonl").exists() and not (tmp_path / "results").exists()


def test_learned_models_run_walk_forward_on_the_holdout_with_their_dev_hash(
    panel, tmp_path, unsealed
):
    log, res = tmp_path / "e.jsonl", tmp_path / "results"
    kw = {"models": (lambda c: LEARNED,), "schemes": ("expanding",), "data_version": "test"}
    (dev,) = run_dev_models(_cfg(), panel, log, res, **kw)
    (ho,) = run_dev_models(_cfg(), panel, log, res, phase="holdout", **kw)
    assert ho["phase"] == "holdout" and ho["config_hash"] == dev["config_hash"]
    assert ho["split"]["eval"] == HO and ho["split"]["n_folds"] == 1
    trials = json.loads((tmp_path / ho["results_path"] / "trials.json").read_text())
    assert trials[0]["test_start"] >= HO[0] and trials[0]["train_end"] < HO[0]


# ---------------------------------------------------------------- Task 2: the runner

import dataclasses  # noqa: E402
import shutil  # noqa: E402

from edge_autopsy.freeze import FreezeError, build_final, write_final  # noqa: E402
from edge_autopsy.holdout import (  # noqa: E402
    HoldoutError,
    holdout_jobs,
    merge_holdout,
    run_holdout,
)
from edge_autopsy.prereg import freeze  # noqa: E402

TOYS = {n: dataclasses.replace(LEARNED, name=n) for n in ("xgb", "lstm")}
BUILDERS = {n: (lambda c, m=m: m) for n, m in TOYS.items()}


@pytest.fixture(scope="module")
def study(panel, tmp_path_factory):
    """Dev study on the synthetic panel (5 baselines, toy xgb, toy lstm x 2 seeds), frozen."""
    mp = pytest.MonkeyPatch()
    mp.setenv("UNSEAL", "I_ACCEPT")
    root = tmp_path_factory.mktemp("study")
    base = root / "base.yaml"
    text = open("configs/base.yaml", encoding="utf-8").read()
    for a, b in (("dev_test_start: 1980-01-01", "dev_test_start: 2015-01-01"),
                 ("holdout_end: 2026-09-30", "holdout_end: 2017-06-30")):  # fmt: skip
        assert a in text
        text = text.replace(a, b)
    base.write_text(text, encoding="utf-8")
    cfg = load_config(base)
    log, res = root / "experiments.jsonl", root / "results"
    run_baselines(cfg, panel, log, res, data_version="test")
    run_dev_models(cfg, panel, log, res, models=(BUILDERS["xgb"],), schemes=("expanding",),
                   data_version="test")  # fmt: skip
    run_dev_models(cfg, panel, log, res, models=(BUILDERS["lstm"],), schemes=("expanding",),
                   seeds=(0, 1), data_version="test")  # fmt: skip
    doc, lock = root / "PREREGISTRATION.md", root / "PREREGISTRATION.lock"
    doc.write_text("# Pre-registration\n", encoding="utf-8")
    freeze(doc, lock)
    paths = {"base_path": base, "prereg_doc": doc, "prereg_lock": lock, "data_version": "test"}
    final = root / "final.yaml"
    write_final(final, build_final(log_path=log, **paths))
    mp.undo()
    return root, final, paths


@pytest.fixture
def run(study, panel, tmp_path):
    """Copies of the study's log and final.yaml + a run_holdout bound to them."""
    root, final, paths = study
    main = tmp_path / "experiments.jsonl"
    shutil.copy(root / "experiments.jsonl", main)
    kw = {"final_path": final, "main_log": main, "panel_path": panel, "builders": BUILDERS,
          "results_dir": root / "results", **paths}  # fmt: skip
    return main, kw


def test_jobs_cover_every_pinned_run_and_refuse_a_hash_the_code_no_longer_plans(study):
    root, final, paths = study
    import yaml

    spec = yaml.safe_load(final.read_text(encoding="utf-8"))
    cfg = load_config(paths["base_path"])
    jobs = holdout_jobs(spec, cfg, BUILDERS)
    assert [j.key for j in jobs] == ["baselines", "xgb:expanding:20261106",
                                     "lstm:expanding:0", "lstm:expanding:1"]  # fmt: skip
    assert sorted(h for j in jobs for h in j.hashes) == sorted(
        r["config_hash"] for r in spec["holdout_runs"]
    )
    spec["holdout_runs"][-1]["config_hash"] = "0" * 64
    with pytest.raises(HoldoutError, match="lstm:expanding:1"):
        holdout_jobs(spec, cfg, BUILDERS)


def test_holdout_runs_each_pinned_config_once_then_merges_in_final_order(run, tmp_path, unsealed):
    main, kw = run
    root = kw["results_dir"].parent
    w1, w2 = tmp_path / "w1.jsonl", tmp_path / "w2.jsonl"
    run_holdout(log_path=w1, only=["baselines", "lstm:expanding:1"], **kw)
    run_holdout(log_path=w2, only=["xgb:expanding:20261106", "lstm:expanding:0"], **kw)
    assert len(_rows(w1)) == 6 and len(_rows(w2)) == 2
    assert run_holdout(log_path=w1, **kw) == []  # everything logged somewhere: nothing reruns
    with pytest.raises(HoldoutError, match="missing"):
        merge_holdout(kw["final_path"], [w1], main, root=root)  # w2 not given: incomplete
    added = merge_holdout(kw["final_path"], [w1, w2], main, root=root)
    import yaml

    pinned = yaml.safe_load(kw["final_path"].read_text(encoding="utf-8"))["holdout_runs"]
    ho = [r for r in _rows(main) if r["phase"] == "holdout"]
    assert [r["config_hash"] for r in ho] == [p["config_hash"] for p in pinned] == added
    assert all(r["split"]["eval"] == HO for r in ho)
    with pytest.raises(HoldoutError, match="already"):
        merge_holdout(kw["final_path"], [w1, w2], main, root=root)
    assert run_holdout(log_path=tmp_path / "w3.jsonl", **kw) == []


def test_holdout_refuses_a_stale_freeze_before_touching_the_holdout(run, tmp_path, unsealed):
    main, kw = run
    row = json.loads(main.read_text(encoding="utf-8").splitlines()[5])
    row["config_hash"] = "1" * 64  # one more dev trial logged after the freeze
    with main.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    with pytest.raises(FreezeError):
        run_holdout(log_path=tmp_path / "w.jsonl", **kw)
    assert not (tmp_path / "w.jsonl").exists()


def test_holdout_refuses_a_logged_holdout_row_that_is_not_pinned(run, tmp_path, unsealed):
    main, kw = run
    stray = json.loads(main.read_text(encoding="utf-8").splitlines()[0])
    stray |= {"phase": "holdout", "config_hash": "2" * 64}
    (tmp_path / "w.jsonl").write_text(json.dumps(stray) + "\n", encoding="utf-8")
    with pytest.raises(HoldoutError, match="not in final.yaml"):
        run_holdout(log_path=tmp_path / "w.jsonl", **kw)
    assert len(_rows(tmp_path / "w.jsonl")) == 1


def test_holdout_stays_sealed_without_unseal(run, tmp_path, monkeypatch):
    _, kw = run
    monkeypatch.delenv("UNSEAL", raising=False)
    with pytest.raises(HoldoutSealedError):
        run_holdout(log_path=tmp_path / "w.jsonl", **kw)
    assert not (tmp_path / "w.jsonl").exists()


def test_unknown_only_keys_are_refused(run, tmp_path, unsealed):
    _, kw = run
    with pytest.raises(HoldoutError, match="lstm:rolling:0"):
        run_holdout(log_path=tmp_path / "w.jsonl", only=["lstm:rolling:0"], **kw)


def test_the_committed_final_yaml_is_runnable_by_todays_code():
    """The real freeze: every pinned learned run is planned with its pinned hash (configs and
    code only; no data is read). Fails if code or base.yaml drift between freeze and unseal."""
    import yaml

    from edge_autopsy.holdout import default_builders

    spec = yaml.safe_load(open("configs/final.yaml", encoding="utf-8"))
    jobs = holdout_jobs(spec, load_config("configs/base.yaml"), default_builders())
    assert len(jobs) == 15 and sum(len(j.hashes) for j in jobs) == 19
    assert jobs[0].key == "baselines" and len(jobs[0].hashes) == 5


def test_end_to_end_run_merge_report_is_reproducible(run, panel, tmp_path, unsealed):
    """P9 end to end on the synthetic study: unseal -> merge -> T1, waterfall, F1, VERDICTS.md;
    a second report run writes byte-identical files (ROADMAP H2: script output = file)."""
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.reports.holdout_report import build_holdout_report

    main, kw = run
    root = kw["results_dir"].parent
    w = tmp_path / "logs"
    w.mkdir()
    run_holdout(log_path=w / "w1.jsonl", **kw)
    merge_holdout(kw["final_path"], [w / "w1.jsonl"], main, root=root)
    cfg = load_config(kw["base_path"])
    u = load_universe(panel, cfg.universe, end=cfg.split.holdout_end,
                      holdout_start=cfg.split.holdout_start)  # fmt: skip
    out = tmp_path / "out"
    files = build_holdout_report(
        main, root, u, cfg, out, reps=200, seed=1, final_path=kw["final_path"]
    )
    first = {p.name: p.read_bytes() for p in files}
    assert set(first) >= {"VERDICTS.md", "holdout_stats.md", "waterfall.md", "f1_waterfall.png"}
    text = first["VERDICTS.md"].decode()
    assert text.startswith("# Verdicts") and "PENDING (P10)" in text
    files2 = build_holdout_report(
        main, root, u, cfg, out, reps=200, seed=1, final_path=kw["final_path"]
    )
    second = {p.name: p.read_bytes() for p in files2}
    assert {k: v for k, v in first.items() if k.endswith(".md")} == {
        k: v for k, v in second.items() if k.endswith(".md")
    }


# ---------------------------------------------------------------- review fix pass


def test_f3_jobs_refuse_a_baseline_whose_rule_no_longer_matches_its_pin(study):
    import yaml

    _, final, paths = study
    spec = yaml.safe_load(final.read_text(encoding="utf-8"))
    spec["holdout_runs"][0]["config_hash"] = "3" * 64
    with pytest.raises(HoldoutError, match="equal_weight_bh"):
        holdout_jobs(spec, load_config(paths["base_path"]), BUILDERS)


def test_f3_preflight_runs_sealed_and_catches_a_changed_baseline_rule(run, tmp_path, monkeypatch):
    from edge_autopsy import baselines_dev
    from edge_autopsy.holdout import preflight

    monkeypatch.delenv("UNSEAL", raising=False)
    _, kw = run
    args = {k: kw[k] for k in ("final_path", "main_log", "panel_path", "builders", "base_path",
                               "prereg_doc", "prereg_lock", "data_version")}  # fmt: skip
    report = preflight(scratch_dir=tmp_path / "pf", **args)
    assert report["n_runs"] == 8 and report["baselines_reproduced"] == 5
    orig = baselines_dev.reversal_1w_score
    monkeypatch.setattr(baselines_dev, "reversal_1w_score", lambda r, d: -orig(r, d))
    with pytest.raises(HoldoutError, match="reversal_1w"):
        preflight(scratch_dir=tmp_path / "pf2", **args)


def test_f2_baselines_log_all_five_or_none(panel, tmp_path, unsealed, monkeypatch):
    from edge_autopsy import baselines_dev

    calls = []
    real = baselines_dev.run_backtest

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(baselines_dev, "run_backtest", flaky)
    with pytest.raises(RuntimeError, match="disk full"):
        run_baselines(_cfg(), panel, tmp_path / "e.jsonl", tmp_path / "results",
                      data_version="test", phase="holdout")  # fmt: skip
    assert not (tmp_path / "e.jsonl").exists()


def test_f1_a_claimed_job_is_never_started_twice(run, tmp_path, unsealed):
    _, kw = run
    run_holdout(log_path=tmp_path / "w1.jsonl", only=["baselines"], **kw)
    assert (tmp_path / "baselines.claim").exists()
    (tmp_path / "lstm_expanding_0.claim").write_text("worker w9", encoding="utf-8")
    with pytest.raises(HoldoutError, match="claim"):
        run_holdout(log_path=tmp_path / "w2.jsonl", only=["lstm:expanding:0"], **kw)
    assert not (tmp_path / "w2.jsonl").exists()


def test_f7_worker_logs_are_names_inside_the_one_worker_directory(tmp_path):
    from edge_autopsy.holdout import worker_log

    assert worker_log(tmp_path, "w1") == tmp_path / "w1.jsonl"
    for bad in ("../w1", "a/b", "", "w1.jsonl"):
        with pytest.raises(HoldoutError, match="worker name"):
            worker_log(tmp_path, bad)


def test_f4_merge_refuses_two_code_versions_or_another_data_version(run, tmp_path, unsealed):
    main, kw = run
    root = kw["results_dir"].parent
    w = tmp_path / "w1.jsonl"
    run_holdout(log_path=w, **kw)
    rows = _rows(w)
    for field, match in (("code_hash", "code_hash"), ("data_manifest_hash", "data_manifest_hash")):
        bad = [dict(r) for r in rows]
        bad[-1][field] = "f" * 64
        b = tmp_path / f"bad_{field}" / "w1.jsonl"
        b.parent.mkdir()
        b.write_text("".join(json.dumps(r) + "\n" for r in bad), encoding="utf-8")
        with pytest.raises(HoldoutError, match=match):
            merge_holdout(kw["final_path"], [b], main, root=root)
    assert not any(r["phase"] == "holdout" for r in _rows(main))


def test_f6_holdout_rows_keep_the_first_run_of_each_config(tmp_path):
    from edge_autopsy.reports.tables import _dev_rows

    log = tmp_path / "e.jsonl"
    rows = [{"run_id": "first", "config_hash": "h", "phase": "holdout"},
            {"run_id": "later", "config_hash": "h", "phase": "holdout"},
            {"run_id": "d1", "config_hash": "d", "phase": "dev"},
            {"run_id": "d2", "config_hash": "d", "phase": "dev"}]  # fmt: skip
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [r["run_id"] for r in _dev_rows(log, "holdout")] == ["first"]
    assert [r["run_id"] for r in _dev_rows(log, "dev")] == ["d2"]  # identical dev re-run


def test_f8_report_refuses_until_all_pinned_rows_are_merged(run, panel, unsealed):
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.reports.holdout_report import build_holdout_report

    main, kw = run
    cfg = load_config(kw["base_path"])
    u = load_universe(panel, cfg.universe, end=cfg.split.holdout_end,
                      holdout_start=cfg.split.holdout_start)  # fmt: skip
    with pytest.raises(HoldoutError, match="missing"):
        build_holdout_report(main, kw["results_dir"].parent, u, cfg, main.parent / "out",
                             reps=50, seed=1, final_path=kw["final_path"])  # fmt: skip
