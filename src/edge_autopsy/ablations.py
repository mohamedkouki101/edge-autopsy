"""P8 R2 / R4: pre-registered ablations and sensitivities (PREREGISTRATION §9), one YAML each.

An experiment YAML in `configs/experiments/` is an ordinary config (`inherits: ../base.yaml`,
overriding only what it changes) plus run-level keys that are not part of ExperimentCfg:

- `ablation`: the id logged in the row's `ablation` field (A2..A10, S-lag0, S-lag2, S-wed);
- `models`: which models run it (`xgb` = the primary, `momentum_12_1` = rule B3);
- `drop_features` (A3, A4): feature columns removed from the model input;
- `target` (A8): `raw` instead of the demeaned label.

The run-level keys are popped before validation, so ExperimentCfg (and every earlier
config_hash) is unchanged. Model-level keys go into the spec's params and hence its hash.
A1 (expanding vs rolling) and A9 are not here: their rows were logged in P4 / P7.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from edge_autopsy.config import ExperimentCfg, _load_raw
from edge_autopsy.features import FEATURES
from edge_autopsy.runner import TARGETS, LearnedModel, RuleModel, run_hash

EXPERIMENT_DIR = Path(__file__).resolve().parents[2] / "configs" / "experiments"
RUN_KEYS = ("ablation", "models", "drop_features", "target")
MODELS = ("xgb", "momentum_12_1")


def load_experiment(path) -> tuple[ExperimentCfg, dict]:
    """(validated config, run-level keys) from one experiment YAML."""
    raw = _load_raw(Path(path))
    meta = {k: raw.pop(k) for k in RUN_KEYS if k in raw}
    if not isinstance(meta.get("ablation"), str) or not meta["ablation"]:
        raise ValueError(f"{path}: an experiment YAML needs an `ablation` id")
    meta.setdefault("models", ["xgb"])
    bad = [m for m in meta["models"] if m not in MODELS]
    if bad or not meta["models"]:
        raise ValueError(f"{path}: models must be a non-empty subset of {MODELS}, got {bad}")
    return ExperimentCfg.model_validate(raw), meta


def build_spec(cfg: ExperimentCfg, meta: dict, model: str):
    """The LearnedModel / RuleModel that runs `model` under this experiment."""
    drop = list(meta.get("drop_features", []))
    target = meta.get("target", "demeaned")
    if model == "momentum_12_1":
        if drop or "target" in meta:
            raise ValueError("drop_features / target are model-level keys; a rule has neither")
        from edge_autopsy.models.baselines import momentum_12_1_score

        lb, skip = cfg.features.mom_12_1
        return RuleModel(
            "momentum_12_1",
            {"lookback": lb, "skip": skip},
            lambda u: momentum_12_1_score(u.returns, lb, skip),
        )
    if model != "xgb":
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    unknown = [f for f in drop if f not in FEATURES]
    if unknown:
        raise ValueError(f"unknown feature(s) {unknown}; features are {FEATURES}")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    from edge_autopsy.models.xgb import xgb_model

    spec = xgb_model(cfg)
    params = dict(spec.params)
    if drop:
        params["drop_features"] = drop
    if target != "demeaned":
        params["target"] = target
    features = spec.features
    if drop:
        features = lambda u: spec.features(u).drop(columns=drop)  # noqa: E731
    return dataclasses.replace(spec, features=features, params=params, target=target)


def planned_hash(cfg: ExperimentCfg, spec) -> str:
    """The config_hash run_experiment will log for this spec (resume = skip logged hashes)."""
    if isinstance(spec, LearnedModel):
        return run_hash(cfg, spec.name, {**spec.params, "grid": spec.configs})
    return run_hash(cfg, spec.name, spec.params)


@dataclass(frozen=True)
class Job:
    ablation: str
    model: str
    path: Path
    cfg: ExperimentCfg
    meta: dict


def _order(aid: str):
    """A2 < A3 < ... < A10, then the sensitivities S-* by name."""
    num = aid[1:]
    return (aid.startswith("S"), int(num) if num.isdigit() else 0, aid)


def p8_jobs(directory: Path = EXPERIMENT_DIR) -> list[Job]:
    """Every (experiment, model) pair in run order."""
    loaded = [(p, *load_experiment(p)) for p in Path(directory).glob("*.yaml")]
    ids = [m["ablation"] for _, _, m in loaded]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ablation ids in {directory}: {sorted(ids)}")
    loaded.sort(key=lambda t: _order(t[2]["ablation"]))
    return [Job(m["ablation"], mod, p, c, m) for p, c, m in loaded for mod in m["models"]]
