"""M3/M4: pre-registered model runs on the dev period, one row per (model, scheme)."""

import datetime as dt
import json

from edge_autopsy.config import load_config
from edge_autopsy.dev_models import run_dev_models
from edge_autopsy.models.linear import ridge_model
from tests.unit.test_baselines_dev import _synthetic_panel


def test_run_dev_models_logs_one_preregistered_dev_row_per_scheme(tmp_path):
    panel = tmp_path / "panel.parquet"
    _synthetic_panel(panel)
    cfg = load_config("configs/base.yaml")
    cfg = cfg.model_copy(
        update={"split": cfg.split.model_copy(update={"dev_test_start": dt.date(2015, 1, 1)})}
    )
    out = run_dev_models(
        cfg, panel, tmp_path / "e.jsonl", tmp_path / "results", data_version="test",
        models=[ridge_model], schemes=("expanding", "rolling"),
    )  # fmt: skip
    rows = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert [(r["model"], r["split"]["scheme"]) for r in rows] == [
        ("ridge", "expanding"),
        ("ridge", "rolling"),
    ]
    assert len(out) == 2 and rows[0]["config_hash"] != rows[1]["config_hash"]
    for r in rows:
        assert r["phase"] == "dev" and r["pre_registered"] is True
        assert r["n_inner_trials"] == 5 and r["metrics"]["end"] <= "2016-12-31"


def test_seeds_are_separate_runs_and_ablations_are_tagged(tmp_path):
    panel = tmp_path / "panel.parquet"
    _synthetic_panel(panel)
    cfg = load_config("configs/base.yaml")
    cfg = cfg.model_copy(
        update={"split": cfg.split.model_copy(update={"dev_test_start": dt.date(2015, 1, 1)})}
    )
    run_dev_models(
        cfg, panel, tmp_path / "e.jsonl", tmp_path / "results", data_version="test",
        models=[ridge_model], schemes=("expanding",), seeds=(0, 1), ablation="A9",
    )  # fmt: skip
    rows = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in rows] == [0, 1]
    assert rows[0]["config_hash"] != rows[1]["config_hash"]  # a seed is part of the config
    assert all(r["ablation"] == "A9" and r["phase"] == "dev" for r in rows)
    assert "seed 0" in rows[0]["notes"] and "A9" in rows[0]["notes"]


def test_p7_job_list_and_the_planned_hash_is_the_logged_one(tmp_path):
    from edge_autopsy.dev_models import p7_jobs, planned_hash

    jobs = p7_jobs(("n3", "a9-nn", "a9-xgb"), seeds=(0, 1), schemes=("expanding", "rolling"))
    keys = [(j.name, j.scheme, j.seed, j.ablation) for j in jobs]
    assert keys == [
        ("lstm", "expanding", 0, None), ("lstm", "expanding", 1, None),
        ("lstm", "rolling", 0, None), ("lstm", "rolling", 1, None),
        ("lstm_l1", "expanding", 0, "A9"), ("mlp", "expanding", 0, "A9"),
        ("lstm_l1", "expanding", 1, "A9"), ("mlp", "expanding", 1, "A9"),
        ("xgb_lag4", "expanding", None, "A9"),
    ]  # fmt: skip
    # resume logic: the hash planned before a run is the config_hash the runner logs
    panel = tmp_path / "panel.parquet"
    _synthetic_panel(panel)
    cfg = load_config("configs/base.yaml")
    cfg = cfg.model_copy(
        update={"split": cfg.split.model_copy(update={"dev_test_start": dt.date(2015, 1, 1)})}
    )
    run_dev_models(
        cfg, panel, tmp_path / "e.jsonl", tmp_path / "results", data_version="test",
        models=[ridge_model], schemes=("rolling",), seeds=(3,),
    )  # fmt: skip
    (row,) = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert planned_hash(cfg, ridge_model, "rolling", 3) == row["config_hash"]
    assert planned_hash(cfg, ridge_model, "rolling", 4) != row["config_hash"]
