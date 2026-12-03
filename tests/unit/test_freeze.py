"""R5 freeze: configs/final.yaml is generated from the log and the base config, and
verify_final refuses it as soon as anything it pins has moved (base config, log, trial
count, pre-registration, data version)."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from edge_autopsy.config import load_config
from edge_autopsy.dev_models import _variant
from edge_autopsy.freeze import FreezeError, build_final, verify_final, write_final
from edge_autopsy.prereg import freeze
from edge_autopsy.reports.tables import trial_counts
from edge_autopsy.runner import run_hash

BASE = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
DATA = "d" * 64
RUNS = [  # model, scheme, seed (None = base seed), params, ablation, inner fits
    ("equal_weight_bh", "none (rule)", None, {"rebalance": "month_end"}, None, None),
    ("momentum_12_1", "none (rule)", None, {"lookback": 252, "skip": 21}, None, None),
    ("xgb", "expanding", None, {"grid": [{"max_depth": 3}]}, None, 300),
    ("lstm", "expanding", 0, {"grid": [{"L": 4}]}, None, 200),
    ("lstm", "expanding", 1, {"grid": [{"L": 4}]}, None, 200),
    ("xgb", "expanding", None, {"grid": [{"max_depth": 3}], "drop_features": ["a"]}, "A3", 300),
]


def _row(cfg, model, scheme, seed, params, ablation, fits, k):
    c = cfg if scheme.startswith("none") else _variant(cfg, scheme, seed)
    r = {
        "run_id": f"run{k}", "config_hash": run_hash(c, model, params), "phase": "dev",
        "model": model, "split": {"scheme": scheme, "eval": ["1980-01-01", "2016-12-31"]},
        "seed": c.seed, "params": params, "n_inner_trials": None if fits is None else fits // 3,
        "n_inner_fits": fits, "metrics": {},
    }  # fmt: skip
    if ablation:
        r["ablation"] = ablation
    return r


@pytest.fixture
def env(tmp_path):
    base = tmp_path / "base.yaml"
    shutil.copy(BASE, base)
    cfg = load_config(base)
    log = tmp_path / "experiments.jsonl"
    rows = [_row(cfg, *spec, k) for k, spec in enumerate(RUNS)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    doc, lock = tmp_path / "PREREGISTRATION.md", tmp_path / "PREREGISTRATION.lock"
    doc.write_text("# Pre-registration\n\nH1: IC t > 2.0\n", encoding="utf-8")
    sha = freeze(doc, lock)
    paths = {"base_path": base, "log_path": log, "prereg_doc": doc, "prereg_lock": lock}
    return paths, rows, sha


def test_final_lists_every_dev_candidate_with_its_hash_and_the_trial_count(env):
    paths, rows, sha = env
    f = build_final(**paths, data_version=DATA)
    runs = f["holdout_runs"]
    assert [r["config_hash"] for r in runs] == [r["config_hash"] for r in rows[:5]]
    assert [(r["model"], r["scheme"], r["seed"]) for r in runs][3] == ("lstm", "expanding", 0)
    assert all(r["dev_run_id"] == rows[k]["run_id"] for k, r in enumerate(runs))
    assert f["primary"] == {"model": "xgb", "scheme": "expanding",
                            "config_hash": rows[2]["config_hash"]}  # fmt: skip
    n_cfg, n_fit, n_abl = trial_counts(paths["log_path"])
    assert f["trial_count"] == {"N_fits": n_fit, "N_configs": n_cfg, "n_dev_rows": 6,
                                "n_ablation_rows": n_abl, "headline": "N_fits"}  # fmt: skip
    assert (n_fit, n_abl) == (6 + 1000, 1)
    assert f["prereg_sha256"] == sha and f["data_manifest_hash"] == DATA
    assert f["benchmark"] == "equal_weight_bh" and f["h2_hurdle"] == "momentum_12_1"


def test_build_refuses_when_the_base_config_no_longer_reproduces_a_logged_run(env):
    paths, _, _ = env
    text = paths["base_path"].read_text(encoding="utf-8")
    moved = text.replace("rebalance_freq: W-FRI", "rebalance_freq: W-THU", 1)
    assert moved != text
    paths["base_path"].write_text(moved, encoding="utf-8")
    with pytest.raises(FreezeError, match="equal_weight_bh"):
        build_final(**paths, data_version=DATA)


def test_build_refuses_without_the_primary_model(env):
    paths, rows, _ = env
    keep = [r for r in rows if r["model"] != "xgb" or r.get("ablation")]
    paths["log_path"].write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
    with pytest.raises(FreezeError, match="primary"):
        build_final(**paths, data_version=DATA)


def test_verify_accepts_the_written_file_and_refuses_every_drift(env, tmp_path):
    paths, rows, _ = env
    final = tmp_path / "final.yaml"
    write_final(final, build_final(**paths, data_version=DATA))
    assert final.read_text(encoding="utf-8").startswith("#")  # header says how it was made
    assert verify_final(final, **paths, data_version=DATA)["trial_count"]["N_fits"] == 1006

    with pytest.raises(FreezeError, match="data_manifest_hash"):
        verify_final(final, **paths, data_version="e" * 64)

    edited = yaml.safe_load(final.read_text(encoding="utf-8"))
    edited["trial_count"]["N_fits"] = 100
    final.write_text(yaml.safe_dump(edited, sort_keys=False), encoding="utf-8")
    with pytest.raises(FreezeError, match="trial_count"):
        verify_final(final, **paths, data_version=DATA)

    write_final(final, build_final(**paths, data_version=DATA))
    extra = _row(load_config(paths["base_path"]), "xgb", "rolling", None, {"grid": []}, None,
                 30, 9)  # fmt: skip
    with paths["log_path"].open("a", encoding="utf-8") as fh:  # one more dev trial
        fh.write(json.dumps(extra) + "\n")
    with pytest.raises(FreezeError, match="trial_count"):
        verify_final(final, **paths, data_version=DATA)


def test_verify_refuses_a_changed_preregistration(env, tmp_path):
    paths, _, _ = env
    final = tmp_path / "final.yaml"
    write_final(final, build_final(**paths, data_version=DATA))
    paths["prereg_doc"].write_text("# Pre-registration\n\nH1: IC t > 1.5\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="pre-registration"):
        verify_final(final, **paths, data_version=DATA)
