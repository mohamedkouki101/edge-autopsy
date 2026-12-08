"""Leak lab (P6; PLAN §8.2). Deliberate look-ahead bugs, each injected into the honest
pipeline so the difference from the honest XGBoost primary run is the leak alone.

A `Leak` is consumed by `runner.run_experiment(..., phase="leaklab", leak=...)`; the runner
refuses a leak in any other phase and the "leaklab" phase without one, so a leak can never
reach a dev or hold-out row. Leak rows don't count as dev trials (DSR N counts phase = dev).

| L1 | same-bar execution | lag 0 and weights re-dated to the previous close: positions earn
|    |                    | the signal day's own return (honest scores replayed, see tasks) |
| L2 | future return as a feature | PLAN's literal `ret.shift(-1)`, cross-sectionally ranked,
|    |                    | added as a 15th feature |
| L3 | full-sample normalisation | every feature z-scored per asset with the mean / std of the
|    |                    | whole sample (time series, incl. the test years) |
| L4 | tune on test | the outer test block is the validation set of the tuning split |
| L5 | no purge, daily overlapping labels | training samples on every day with fixed 5-day
|    |                    | labels, purge 0, embargo 0, in the outer and inner folds |

| L2b | earned future return | the first day a lag-1 position earns (`shift(-(lag+1))`),
|    |                    | ranked, as a 15th feature (Kouki 2026-11-10) |
| L6 | best of N on the evaluation window | the 12 XGB configs x {expanding, rolling} run
|    |                    | on a dev pseudo-hold-out (2012-2016); report the max net Sharpe |

L6 per PLAN runs on the hold-out, which Rule 4 seals until P9. Kouki chose (2026-11-10)
option (a): the same selection on a pseudo-hold-out inside dev. The real hold-out is not
touched; the hold-out guard still refuses it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from edge_autopsy.config import ExperimentCfg
from edge_autopsy.data.calendar import rebalance_dates
from edge_autopsy.features import (
    ASSET_FEATURES,
    FEATURES,
    MARKET_FEATURES,
    build_features,
    cs_rank,
    raw_features,
    universe_features,
)
from edge_autopsy.metrics import rank_ic
from edge_autopsy.splits import Fold
from edge_autopsy.tuning import MAX_CONFIGS, TuneResult, tune

PENDING: dict[str, str] = {}  # leaks defined in PLAN but not runnable (none since 2026-11-10)
PSEUDO_HOLDOUT = ("2012-01-01", "2016-12-31")  # L6 evaluation window, inside dev


# ---------------------------------------------------------------- the leaky components


def same_bar(weights: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """L1: re-date each target row to the previous trading day. With lag 0 the position is
    filled at close t-1, so it earns day t: the return the signal at close t already saw."""
    calendar = pd.DatetimeIndex(calendar)
    pos = calendar.get_indexer(weights.index)
    keep = pos >= 1
    out = weights.loc[keep].copy()
    out.index = pd.DatetimeIndex(calendar[pos[keep] - 1], name=weights.index.name)
    return out


def future_return_feature(u, cfg: ExperimentCfg) -> pd.Series:
    """L2: the next day's return (PLAN literal `ret.shift(-1)`), ranked like the honest
    asset features, on rebalance dates."""
    dates = rebalance_dates(u.returns.index, cfg.rebalance_freq)
    wide = cs_rank(u.returns.shift(-1)).loc[dates]
    long = wide.rename_axis(index="date", columns="asset").stack(future_stack=True)
    return long.rename("leak_ret_next_1")


def _with_future_return(u, cfg):
    return universe_features(u, cfg).join(future_return_feature(u, cfg))


def earned_return_feature(u, cfg: ExperimentCfg) -> pd.Series:
    """L2b: the return of the first day a position from the signal at close t earns
    (fill at close t+lag, earns t+lag+1), ranked, on rebalance dates."""
    dates = rebalance_dates(u.returns.index, cfg.rebalance_freq)
    wide = cs_rank(u.returns.shift(-(cfg.lag + 1))).loc[dates]
    long = wide.rename_axis(index="date", columns="asset").stack(future_stack=True)
    return long.rename("leak_ret_earned_1")


def _with_earned_return(u, cfg):
    return universe_features(u, cfg).join(earned_return_feature(u, cfg))


def full_sample_z_features(u, cfg: ExperimentCfg) -> pd.DataFrame:
    """L3: the 14 features z-scored with the mean / std of the full sample (from the sample
    floor to the last loaded day), per asset, instead of the causal transforms."""
    raw = raw_features(u.returns, u.mkt, cfg.features)
    dates = rebalance_dates(u.returns.index, cfg.rebalance_freq)
    dates = dates[dates >= pd.Timestamp(cfg.data.sample_floor)]
    cols = {}
    for f in ASSET_FEATURES:
        w = raw[f].loc[dates]
        z = (w - w.mean()) / w.std(ddof=1)
        cols[f] = z.rename_axis(index="date", columns="asset").stack(future_stack=True)
    idx = cols[ASSET_FEATURES[0]].index
    dlev = idx.get_level_values("date")
    for f in MARKET_FEATURES:
        s = raw[f].loc[dates]
        z = (s - s.mean()) / s.std(ddof=1)
        cols[f] = pd.Series(z.reindex(dlev).to_numpy(), index=idx)
    return pd.DataFrame(cols)[FEATURES]


def tune_on_test(
    factory, X: pd.DataFrame, y: pd.Series, fold: Fold, calendar, cfg, configs: list[dict]
) -> TuneResult:
    """L4: one tuning split per config, fit on the outer training window and validated (and
    early-stopped) on the outer test block."""
    if len(configs) > MAX_CONFIGS:
        raise ValueError(f"{len(configs)} configs > budget of {MAX_CONFIGS}")
    d = X.index.get_level_values("date")
    y = y.reindex(X.index)
    tr = d.isin(fold.train_dates) & y.notna().to_numpy()
    va = d.isin(fold.test_dates) & y.notna().to_numpy()
    if not va.any():  # a stub test block whose labels run past the data: nothing to leak
        return tune(factory, X, y, fold, calendar, cfg, configs)
    trials = []
    for params in configs:
        model = factory(params)
        model.fit(X[tr], y[tr], X[va], y[va])
        ic = float(rank_ic(model.predict(X[va]), y[va]).mean())
        info = getattr(model, "fit_info_", None)
        trials.append({"params": params, "inner_ic": [ic], "mean_ic": ic, "fit_info": [info]})
    scores = np.array([t["mean_ic"] for t in trials])
    best = int(np.nanargmax(scores))
    return TuneResult(best_params=trials[best]["params"], trials=trials)


def unpurged_daily_fold(fold: Fold, calendar) -> Fold:
    """L5: train on every trading day from the first training date up to the day before the
    test block: no purge, no embargo, labels overlapping the test block."""
    cal = pd.DatetimeIndex(calendar)
    train = cal[(cal >= fold.train_dates[0]) & (cal < fold.test_dates[0])]
    return Fold(train, fold.test_dates, cal[:0], cal[:0])


def best_of_n_specs(cfg: ExperimentCfg, model) -> list:
    """L6: (cfg, model) for every config of the pre-registered grid x {expanding, rolling},
    each a one-config grid (tree count still from inner early stopping on training data),
    evaluated on the pseudo-hold-out."""
    import dataclasses
    import datetime as dt

    lo, hi = (dt.date.fromisoformat(x) for x in PSEUDO_HOLDOUT)
    out = []
    for scheme in ("expanding", "rolling"):
        split = cfg.split.model_copy(
            update={"scheme": scheme, "dev_test_start": lo, "dev_test_end": hi}
        )
        c = cfg.model_copy(update={"split": split})
        for params in model.configs:
            out.append((c, dataclasses.replace(model, name=f"{model.name}+L6", configs=[params])))
    return out


def select_on_window(perf: np.ndarray) -> int:
    """L6's choice: the column with the best Sharpe on the evaluation window itself."""
    perf = np.asarray(perf, dtype=float)
    return int(np.argmax(perf.mean(0) / perf.std(0, ddof=1)))


def select_best(rows: list[dict]) -> dict:
    """The reported L6 run: max logged net Sharpe on the evaluation window."""
    return max(rows, key=lambda r: r["metrics"]["sharpe_net"])


def _daily_features(u, cfg):
    return build_features(
        u.returns, u.mkt, cfg.features, dates=None, zscore_start=cfg.data.sample_floor
    )


# ---------------------------------------------------------------- registry


@dataclass(frozen=True)
class Leak:
    kind: str
    description: str
    cfg_update: dict = field(default_factory=dict)
    split_update: dict = field(default_factory=dict)
    features: Callable | None = None  # (u, cfg) -> long frame, replaces the model's features
    tuner: Callable = tune
    weights_hook: Callable | None = None  # (weights, calendar) -> weights, before the backtest
    daily_train: bool = False  # L5: daily samples with fixed-horizon labels for training
    replay: bool = False  # L1: reuse the honest run's scores (the model is unchanged)


LEAKS: dict[str, Leak] = {
    "L1": Leak(
        "L1", "same-bar execution: lag 0, positions earn the signal day's return",
        cfg_update={"lag": 0}, weights_hook=same_bar, replay=True,
    ),
    "L2": Leak(
        "L2", "future return as a feature: ret.shift(-1), ranked (PLAN literal)",
        features=_with_future_return,
    ),
    "L2b": Leak(
        "L2b", "earned future return as a feature: shift(-(lag+1)), the first day earned",
        features=_with_earned_return,
    ),
    "L3": Leak(
        "L3", "full-sample normalisation: per-asset time-series z-score, whole sample",
        features=full_sample_z_features,
    ),
    "L4": Leak("L4", "tune on test: outer test block is the validation set", tuner=tune_on_test),
    "L5": Leak(
        "L5", "no purge, daily-sampled overlapping 5-day labels (purge 0, embargo 0)",
        split_update={"purge_days": 0, "embargo_weeks": 0}, features=_daily_features,
        daily_train=True,
    ),
    "L6": Leak(
        "L6", "best of 24 configs (12 XGB x expanding/rolling) chosen on the 2012-2016 "
        "pseudo-hold-out it is reported on",
    ),
}  # fmt: skip


def leak(kind: str) -> Leak:
    if kind in PENDING:
        raise ValueError(f"{kind} is not runnable: {PENDING[kind]}")
    if kind not in LEAKS:
        raise ValueError(f"unknown leak {kind!r}; known: {sorted(LEAKS)}")
    return LEAKS[kind]


def leaky_cfg(cfg: ExperimentCfg, lk: Leak) -> ExperimentCfg:
    """The honest config with the leak's overrides. model_copy skips validation on purpose:
    the honest validator refuses an unpurged split (that refusal is K3's first line)."""
    split = cfg.split.model_copy(update=lk.split_update)
    return cfg.model_copy(update={**lk.cfg_update, "split": split})


def inject(kind: str, cfg: ExperimentCfg, model):
    """(leaky cfg, model with the leak's features, Leak) for the honest LearnedModel."""
    import dataclasses

    lk = leak(kind)
    c = leaky_cfg(cfg, lk)
    if lk.features is not None:
        model = dataclasses.replace(model, features=lambda u: lk.features(u, c))
    return c, dataclasses.replace(model, name=f"{model.name}+{kind}"), lk


# ---------------------------------------------------------------- run-log helpers (tasks)

HONEST_MODEL, HONEST_SCHEME = "xgb", "expanding"  # the XGBoost primary config (PREREG §6)


def _log_rows(log_path) -> list[dict]:
    import json
    from pathlib import Path

    return [json.loads(x) for x in Path(log_path).read_text(encoding="utf-8").splitlines() if x]


def honest_row(log_path) -> dict:
    """The honest XGBoost primary dev row (latest if re-run) every leak is compared with."""
    rows = [
        r for r in _log_rows(log_path)
        if r.get("phase") == "dev" and r.get("model") == HONEST_MODEL
        and r.get("split", {}).get("scheme") == HONEST_SCHEME
        and r.get("ablation") is None  # P8 ablations are xgb / expanding dev rows too
    ]  # fmt: skip
    if not rows:
        raise ValueError(f"no honest {HONEST_MODEL} ({HONEST_SCHEME}) dev row in {log_path}")
    return rows[-1]


def logged_leaks(log_path) -> dict[str, list[str]]:
    """leak kind -> run_ids of the leaklab rows already in the log, in log order."""
    out: dict[str, list[str]] = {}
    for r in _log_rows(log_path):
        if r.get("phase") == "leaklab":
            out.setdefault(r["leak"]["kind"], []).append(r["run_id"])
    return out


def replay_model(root, row: dict):
    """A RuleModel that returns a logged run's saved scores (L1: the model is unchanged, only
    execution leaks, and M3 showed the honest XGB predictions are bit-identical on rerun)."""
    from pathlib import Path

    from edge_autopsy.runner import RuleModel

    path = Path(root) / row["results_path"] / "scores.parquet"

    def score(u):
        return pd.read_parquet(path).reindex(index=u.returns.index, columns=u.returns.columns)

    return RuleModel(row["model"], {"replay_of": row["run_id"]}, score)
