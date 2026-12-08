"""P8 R2/R4: pre-registered ablations and sensitivities, one YAML each (PREREG §9).

An experiment YAML is a normal config (inherits base.yaml) plus a few run-level keys that
are not part of ExperimentCfg: `ablation` (the id logged in the row), `models` (which
models run it) and, for model-level ablations, `drop_features` / `target`. The base config
schema is untouched, so every earlier config_hash stays valid.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from edge_autopsy.ablations import (
    EXPERIMENT_DIR,
    build_spec,
    load_experiment,
    p8_jobs,
    planned_hash,
)
from edge_autopsy.config import load_config
from edge_autopsy.data.load import load_universe
from edge_autopsy.features import MARKET_FEATURES
from edge_autopsy.models.xgb import xgb_model
from edge_autopsy.runner import LearnedModel, RuleModel, run_hash
from tests.unit.test_baselines_dev import _synthetic_panel

BASE = Path("configs/base.yaml").resolve()


def _yaml(tmp_path, body: str) -> Path:
    p = tmp_path / "x.yaml"
    p.write_text(f"inherits: {BASE.as_posix()}\n" + body, encoding="utf-8")
    return p


def test_loader_splits_run_keys_from_the_config(tmp_path):
    cfg, meta = load_experiment(
        _yaml(tmp_path, "name: A3_x\nablation: A3\nmodels: [xgb]\ndrop_features: [mom_12_1]\n")
    )
    assert meta == {"ablation": "A3", "models": ["xgb"], "drop_features": ["mom_12_1"]}
    assert cfg.name == "A3_x" and cfg == load_config(BASE).model_copy(update={"name": "A3_x"})


def test_loader_still_rejects_typos_and_needs_an_id(tmp_path):
    with pytest.raises(ValidationError):
        load_experiment(_yaml(tmp_path, "ablation: A5\nportfolo: {weighting: inverse_vol}\n"))
    with pytest.raises(ValueError, match="ablation"):
        load_experiment(_yaml(tmp_path, "name: x\n"))
    with pytest.raises(ValueError, match="models"):
        load_experiment(_yaml(tmp_path, "ablation: A3\nmodels: [lasso]\n"))


def test_no_run_keys_gives_the_primary_xgb_spec_and_hash():
    cfg = load_config(BASE)
    spec, prim = build_spec(cfg, {"ablation": "x"}, "xgb"), xgb_model(cfg)
    assert spec.params == prim.params and spec.configs == prim.configs
    assert planned_hash(cfg, spec) == run_hash(cfg, "xgb", {**prim.params, "grid": prim.configs})


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    p = tmp_path_factory.mktemp("panel") / "panel.parquet"
    _synthetic_panel(p)
    return load_universe(p, "ff49", end="2016-12-31", holdout_start="2017-01-02")


def test_drop_features_removes_exactly_those_columns_and_is_recorded(universe):
    cfg = load_config(BASE)
    full = xgb_model(cfg).features(universe)
    spec = build_spec(cfg, {"ablation": "A4", "drop_features": MARKET_FEATURES}, "xgb")
    X = spec.features(universe)
    assert list(X.columns) == [c for c in full.columns if c not in MARKET_FEATURES]
    assert X.equals(full[X.columns])
    assert spec.params["drop_features"] == MARKET_FEATURES
    prim = xgb_model(cfg)
    assert planned_hash(cfg, spec) != run_hash(cfg, "xgb", {**prim.params, "grid": prim.configs})
    with pytest.raises(ValueError, match="unknown feature"):
        build_spec(cfg, {"ablation": "A3", "drop_features": ["momentum"]}, "xgb")


def test_raw_target_is_carried_by_the_spec_and_the_hash():
    cfg = load_config(BASE)
    spec = build_spec(cfg, {"ablation": "A8", "target": "raw"}, "xgb")
    assert isinstance(spec, LearnedModel) and spec.target == "raw"
    assert spec.params["target"] == "raw"
    assert xgb_model(cfg).target == "demeaned"
    with pytest.raises(ValueError, match="target"):
        build_spec(cfg, {"ablation": "A8", "target": "excess"}, "xgb")


def test_momentum_rule_spec_and_model_level_keys_are_refused_for_rules():
    cfg = load_config(BASE)
    rule = build_spec(cfg, {"ablation": "S-lag0"}, "momentum_12_1")
    assert isinstance(rule, RuleModel) and rule.params == {"lookback": 252, "skip": 21}
    with pytest.raises(ValueError, match="rule"):
        build_spec(cfg, {"ablation": "A3", "drop_features": ["mom_12_1"]}, "momentum_12_1")


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{pre}{k}.")
        else:
            out[f"{pre}{k}"] = v
    return out


EXPECTED = {  # id -> (config fields that differ from base.yaml, run-level keys, models)
    "A2": ({"split.refit_every": 13}, {}, ["xgb"]),
    "A3": ({}, {"drop_features": ["ret_63", "ret_126", "ret_252", "mom_12_1"]}, ["xgb"]),
    "A4": ({}, {"drop_features": MARKET_FEATURES}, ["xgb"]),
    "A5": ({"portfolio.weighting": "inverse_vol"}, {}, ["xgb"]),
    "A6": ({"portfolio.band": [10, 15]}, {}, ["xgb"]),
    "A7": ({"portfolio.kind": "long_short"}, {}, ["xgb"]),
    "A8": ({}, {"target": "raw"}, ["xgb"]),
    "A10": ({"portfolio.quantile": 1 / 3}, {}, ["xgb"]),
    "S-lag0": ({"lag": 0}, {}, ["xgb", "momentum_12_1"]),
    "S-lag2": ({"lag": 2, "split.purge_days": 7}, {}, ["xgb", "momentum_12_1"]),
    "S-wed": ({"rebalance_freq": "W-WED"}, {}, ["xgb", "momentum_12_1"]),
}


def test_shipped_yamls_change_exactly_what_prereg_9_says():
    base = _flat(json.loads(load_config(BASE).model_dump_json()))
    seen = {}
    for path in sorted(EXPERIMENT_DIR.glob("*.yaml")):
        cfg, meta = load_experiment(path)
        flat = _flat(json.loads(cfg.model_dump_json()))
        diff = {k: v for k, v in flat.items() if v != base[k] and k != "name"}
        run_keys = {k: v for k, v in meta.items() if k not in ("ablation", "models")}
        seen[meta["ablation"]] = (diff, run_keys, meta["models"])
    assert seen == EXPECTED


def test_p8_jobs_cover_every_yaml_model_once_with_distinct_new_hashes():
    jobs = p8_jobs()
    assert [(j.ablation, j.model) for j in jobs] == [
        (a, m) for a, (_, _, ms) in sorted(EXPECTED.items(), key=lambda kv: _order(kv[0]))
        for m in ms
    ]  # fmt: skip
    hashes = [planned_hash(j.cfg, build_spec(j.cfg, j.meta, j.model)) for j in jobs]
    assert len(set(hashes)) == len(hashes)
    cfg = load_config(BASE)
    prim = xgb_model(cfg)
    assert run_hash(cfg, "xgb", {**prim.params, "grid": prim.configs}) not in hashes


def _order(aid: str):
    return (aid.startswith("S"), int(aid[1:]) if aid[1:].isdigit() else 0, aid)
