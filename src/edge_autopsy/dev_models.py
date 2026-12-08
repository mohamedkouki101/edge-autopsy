"""M3/M4: pre-registered model runs on the development period (PREREGISTRATION §7).

Each (model, scheme) pair is one dev trial: ridge and XGBoost with the 14 features, purged
walk-forward (expanding = primary, rolling 10y = pre-registered comparison A1), nested
tuning, refit, test 1980-2016. Hold-out data is unreachable (loader + guard).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from edge_autopsy.config import ExperimentCfg
from edge_autopsy.models.linear import ridge_model
from edge_autopsy.models.xgb import xgb_model
from edge_autopsy.runner import run_experiment, run_hash

MODELS = (ridge_model, xgb_model)


def _variant(cfg: ExperimentCfg, scheme: str, seed=None) -> ExperimentCfg:
    c = cfg.model_copy(update={"split": cfg.split.model_copy(update={"scheme": scheme})})
    return c if seed is None else c.model_copy(update={"seed": int(seed)})


def planned_hash(cfg: ExperimentCfg, build, scheme: str, seed=None) -> str:
    """The config_hash run_experiment will log for this (model, scheme, seed): lets a long
    batch skip runs that are already in the log (resume after a crash or a sleep)."""
    c = _variant(cfg, scheme, seed)
    spec = build(c)
    return run_hash(c, spec.name, {**spec.params, "grid": spec.configs})


@dataclass(frozen=True)
class Job:
    name: str
    build: object  # cfg -> LearnedModel
    scheme: str
    seed: int | None  # None = the base seed
    ablation: str | None


def p7_jobs(parts, seeds=(0, 1, 2, 3, 4), schemes=("expanding", "rolling")) -> list[Job]:
    """P7 runs in order. n3: LSTM (PREREG §7 grid), every scheme x seed (dev trials).
    a9-nn: A9 LSTM L=1 and MLP, expanding, every seed. a9-xgb: A9 XGBoost on 4 flattened
    lags, expanding, base seed (XGBoost is deterministic for its seed, U8)."""
    from edge_autopsy.models.lstm import a9_models, lstm_model

    def a9(name):
        return lambda c: next(s for s in a9_models(c) if s.name == name)

    jobs = []
    if "n3" in parts:
        jobs += [Job("lstm", lstm_model, sc, s, None) for sc in schemes for s in seeds]
    if "a9-nn" in parts:
        jobs += [Job(n, a9(n), "expanding", s, "A9") for s in seeds for n in ("lstm_l1", "mlp")]
    if "a9-xgb" in parts:
        jobs.append(Job("xgb_lag4", a9("xgb_lag4"), "expanding", None, "A9"))
    return jobs


def run_dev_models(
    cfg: ExperimentCfg,
    panel_path: Path,
    log_path: Path,
    results_dir: Path,
    data_version: str,
    models=MODELS,
    schemes=("expanding", "rolling"),
    config_path: str = "configs/base.yaml",
    seeds=None,
    ablation: str | None = None,
    phase: str = "dev",
) -> list[dict]:
    """One run per (model, scheme[, seed]). phase="holdout" (P9) runs the same spec on the
    hold-out window behind the guard; the config_hash is the dev one. `seeds` replaces the
    base seed (P7 N3: LSTM seeds 0-4, each its own config_hash); `ablation` tags
    pre-registered ablation rows."""
    rows = []
    for build in models:
        for scheme in schemes:
            for seed in seeds if seeds is not None else (None,):
                c = cfg.model_copy(
                    update={"split": cfg.split.model_copy(update={"scheme": scheme})}
                )
                if seed is not None:
                    c = c.model_copy(update={"seed": int(seed)})
                spec = build(c)
                note = f"{spec.name} {scheme}: PREREG §7 grid, 14 features (Amendment 1)"
                if seed is not None:
                    note += f"; seed {seed}"
                if ablation is not None:
                    note += f"; ablation {ablation} (PREREG §9)"
                if phase == "holdout":
                    note += "; P9 single hold-out run (configs/final.yaml)"
                rows.append(
                    run_experiment(
                        c,
                        spec,
                        panel_path=panel_path,
                        log_path=log_path,
                        results_dir=results_dir,
                        data_version=data_version,
                        config_path=config_path,
                        phase=phase,
                        pre_registered=True,
                        notes=note,
                        ablation=ablation,
                    )  # fmt: skip
                )
    return rows
