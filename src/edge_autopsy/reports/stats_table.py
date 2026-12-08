"""Dev statistics table (task S6; P5 exit "CIs, PSR, DSR, PBO, SPA computed").

Built only from experiments.jsonl and each run's saved daily file (no hand-typed numbers).
One row per distinct dev config (identical re-runs deduplicated, as in the M4 table). All
statistics are on **net** daily returns at the logged base cost; Sharpe-type statistics use
excess returns over rf; the B0 benchmark is the `equal_weight_bh` row.

- Per row: annualised net Sharpe with stationary-bootstrap 95 % CI, Lo-adjusted Sharpe, PSR
  (vs 0), DSR under both trial-count readings, paired Sharpe difference vs B0 with its CI.
- Summary: PBO (CSCV, 16 blocks) over all dev rows; SPA (consistent p) and StepM vs B0.
  A (model, scheme) logged with several seeds (P7 LSTM) enters PBO and SPA once, as the
  daily return of its seed-average portfolio (P7 ruling Q3); its seeds keep their own rows,
  and the seed-average portfolio gets one more row with the same statistics (its headline,
  P8 ruling P8-2; `run_id` lists the seeds' runs). That row is not a trial.
  Ablation and sensitivity rows (`ablation` set) are not selection candidates (not in the
  table, PBO or SPA) but are trials for N (P8 ruling P8-3).

DSR trial count N (PREREGISTRATION §8: distinct dev configs "plus all inner tuning trials").
Both readings are reported; the headline is N_fits (P8 ruling P8-1):
  N_configs = distinct dev rows (incl. ablations) + sum of inner configs (n_inner_trials)
  N_fits    = distinct dev rows (incl. ablations) + sum of inner model fits (n_inner_fits)
V[SR] comes from the (non-ablation) dev rows' per-period net Sharpes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.tables import (
    _base_label,
    _dev_rows,
    _labels,
    avg_label,
    to_markdown,
    trial_counts,
)
from edge_autopsy.stats.bootstrap import DEFAULT_REPS, sharpe_ci, sharpe_diff_ci
from edge_autopsy.stats.pbo import pbo_cscv
from edge_autopsy.stats.sharpe import deflated_sharpe, lo_adjusted_sharpe, moments, psr
from edge_autopsy.stats.spa import spa_test

BENCHMARK_MODEL = "equal_weight_bh"


def dev_stats(
    log_path,
    root,
    rf: pd.Series,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    phase: str = "dev",
    benchmark_model: str = BENCHMARK_MODEL,
    trials_from: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """`trials_from="dev"` with phase="holdout" (P9 T1): the DSR deflates with the dev trial
    count and the dev trials' V[SR]; the hold-out rows are the frozen choice, not trials."""
    rows = _dev_rows(Path(log_path), phase)
    windows = {tuple(r["split"]["eval"]) for r in rows}
    if len(windows) != 1:
        raise ValueError(f"dev rows do not share one eval window: {sorted(windows)}")
    lo, hi = next(iter(windows))
    bench = [r for r in rows if r["model"] == benchmark_model]
    if len(bench) != 1:
        raise ValueError(f"need exactly one {benchmark_model!r} benchmark row, got {len(bench)}")

    nets: dict[str, pd.Series] = {}
    for r in rows:
        d = pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet").loc[lo:hi]
        rfe = rf.reindex(d.index)
        logged = r["metrics"].get("sharpe_net")
        if logged is not None and not math.isclose(
            sharpe(d["net"], rfe), logged, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"run {r['run_id']}: logged sharpe_net does not match its daily file")
        nets[r["run_id"]] = d["net"]
    idx = nets[rows[0]["run_id"]].index
    if any(not s.index.equals(idx) for s in nets.values()):
        raise ValueError("dev rows' daily files do not share the same dates")
    rfe = rf.reindex(idx)

    n_rows = len(rows)
    trials_from = trials_from or phase
    n_configs, n_fits, n_ablated = trial_counts(log_path, trials_from)
    if trials_from == phase:
        mom = {rid: moments(s, rfe) for rid, s in nets.items()}
        sr_trials = np.array([mom[r["run_id"]]["sr"] for r in rows])
    else:
        sr_trials = trial_sharpes(log_path, root, rf, trials_from)
    b_id = bench[0]["run_id"]

    labels = dict(zip((r["run_id"] for r in rows), _labels(rows), strict=True))
    groups: dict[str, list[str]] = {}  # (model, scheme) -> run_ids, in log order
    for r in rows:
        groups.setdefault(_base_label(r), []).append(r["run_id"])
    series: dict[str, pd.Series] = {}
    for name, ids in groups.items():
        if len(ids) == 1:
            series[labels[ids[0]]] = nets[ids[0]]
        else:
            series[avg_label(name, len(ids))] = sum(nets[i] for i in ids) / len(ids)
    averages = [(avg_label(n, len(ids)), ",".join(ids))
                for n, ids in groups.items() if len(ids) > 1]  # fmt: skip
    entries = [(labels[r["run_id"]], r["run_id"], nets[r["run_id"]]) for r in rows]
    entries += [(name, ids, series[name]) for name, ids in averages]
    out = []
    for label, rid, net in entries:
        mo = moments(net, rfe)
        ci = sharpe_ci(net, rfe, reps=reps, seed=seed)
        row = {
            "label": label,
            "run_id": rid,
            "sharpe_net": ci["estimate"],
            "ci_lo": ci["lo"],
            "ci_hi": ci["hi"],
            "sharpe_lo": lo_adjusted_sharpe(net, rfe),
            "psr": psr(mo["sr"], mo["T"], mo["skew"], mo["kurt"]),
            "dsr_n_configs": deflated_sharpe(
                mo["sr"], mo["T"], mo["skew"], mo["kurt"], sr_trials, n_trials=n_configs
            ),
            "dsr_n_fits": deflated_sharpe(
                mo["sr"], mo["T"], mo["skew"], mo["kurt"], sr_trials, n_trials=n_fits
            ),
            "diff_vs_b0": None,
            "diff_lo": None,
            "diff_hi": None,
            "block": ci["block"],
        }
        if rid != b_id:
            d = sharpe_diff_ci(net, nets[b_id], rfe, reps=reps, seed=seed)
            row.update(diff_vs_b0=d["estimate"], diff_lo=d["lo"], diff_hi=d["hi"])
        out.append(row)
    table = pd.DataFrame(out)
    b_name = labels[b_id]
    pbo = pbo_cscv(pd.DataFrame({k: v - rfe for k, v in series.items()}).to_numpy())
    models = pd.DataFrame({k: v for k, v in series.items() if k != b_name})
    spa = spa_test(series[b_name], models, reps=reps, seed=seed)
    summary = {
        "phase": phase,
        "trials_from": trials_from,
        "eval": [lo, hi],
        "T": len(idx),
        "n_rows": n_rows,
        "n_groups": len(groups),
        "n_ablation_rows": n_ablated,
        "pbo_spa_series": list(series),
        "N_configs": n_configs,
        "N_fits": n_fits,
        "var_sr_daily": float(np.var(sr_trials, ddof=1)),
        "pbo": pbo["pbo"],
        "pbo_paper": pbo["pbo_paper"],
        "pbo_share_tied": pbo["share_tied"],
        "pbo_n_splits": pbo["n_splits"],
        "spa_pvalue": spa["pvalue"],
        "spa_pvalues": spa["pvalues"],
        "spa_superior": spa["superior_models"],
        "spa_block": spa["block"],
        "benchmark": b_name,
        "reps": reps,
        "seed": seed,
    }
    return table, summary


def trial_sharpes(log_path, root, rf: pd.Series, phase: str = "dev") -> np.ndarray:
    """Per-period net Sharpe of each (non-ablation) `phase` row on its eval window: the trial
    distribution behind the DSR's V[SR]."""
    out = []
    for r in _dev_rows(Path(log_path), phase):
        lo, hi = r["split"]["eval"]
        d = pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet").loc[lo:hi]
        out.append(moments(d["net"], rf.reindex(d.index))["sr"])
    return np.array(out)


def markdown(table: pd.DataFrame, s: dict) -> str:
    """results/tables/dev_stats.md (tasks.py dev-stats) or holdout_stats.md (holdout-report)."""
    ho = s.get("phase") == "holdout"
    return (
        f"{'Hold-out' if ho else 'Dev OOS'} {s['eval'][0]} .. {s['eval'][1]} "
        f"(T = {s['T']} days), net at base cost, "
        f"{s['reps']:,} stationary-bootstrap reps, seed {s['seed']}; generated by "
        f"`tasks.py {'holdout-report' if ho else 'dev-stats'}` from experiments.jsonl.\n\n"
        "Sharpe, CI and diff are annualised (sqrt 252); PSR / DSR use per-period Sharpe. "
        f"DSR N readings: fits N = {s['N_fits']} (headline, P8-1), configs N = "
        f"{s['N_configs']}; both include {s['n_ablation_rows']} ablation / sensitivity rows "
        "(P8-3). Rows marked 'k-seed average' are the seed-average portfolio (P8-2), not "
        "trials."
        + (
            " Hold-out DSR deflates with the dev trials (N above, V[SR] of the dev rows); "
            "PBO and SPA below are descriptive (H4 is judged on dev)."
            if ho
            else ""
        )
        + "\n\n"
        + to_markdown(table)
        + f"\nPBO (CSCV, 16 blocks, {s['pbo_n_splits']:,} splits) over {s['n_groups']} series "
        f"({s['n_rows']} {s.get('phase', 'dev')} rows, multi-seed models as their seed "
        "average): "
        f"**{s['pbo']:.3f}** (paper-literal <= 0: {s['pbo_paper']:.3f}; tied share "
        f"{s['pbo_share_tied']:.3f}).\n\n"
        f"SPA vs {s['benchmark']} (mean net daily return, losses = -returns): consistent p = "
        f"**{s['spa_pvalue']:.3f}** (lower {s['spa_pvalues']['lower']:.3f}, upper "
        f"{s['spa_pvalues']['upper']:.3f}); StepM superior at 5 %: "
        f"{', '.join(s['spa_superior']) or 'none'}.\n"
    )
