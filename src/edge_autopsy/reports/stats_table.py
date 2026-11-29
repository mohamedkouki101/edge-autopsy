"""Dev statistics table (task S6; P5 exit "CIs, PSR, DSR, PBO, SPA computed").

Built only from experiments.jsonl and each run's saved daily file (no hand-typed numbers).
One row per distinct dev config (identical re-runs deduplicated, as in the M4 table). All
statistics are on **net** daily returns at the logged base cost; Sharpe-type statistics use
excess returns over rf; the B0 benchmark is the `equal_weight_bh` row.

- Per row: annualised net Sharpe with stationary-bootstrap 95 % CI, Lo-adjusted Sharpe, PSR
  (vs 0), DSR under both trial-count readings, paired Sharpe difference vs B0 with its CI.
- Summary: PBO (CSCV, 16 blocks) over all dev rows; SPA (consistent p) and StepM vs B0.

DSR trial count N (PREREGISTRATION §8: distinct dev configs "plus all inner tuning trials").
Both readings are reported and neither is chosen here (Kouki decides at P8):
  N_configs = distinct dev rows + sum of inner configs (n_inner_trials)
  N_fits    = distinct dev rows + sum of inner model fits (n_inner_fits)
V[SR] comes from the dev rows' per-period net Sharpes (the only trials with a return series).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.tables import _dev_rows
from edge_autopsy.stats.bootstrap import DEFAULT_REPS, sharpe_ci, sharpe_diff_ci
from edge_autopsy.stats.pbo import pbo_cscv
from edge_autopsy.stats.sharpe import deflated_sharpe, lo_adjusted_sharpe, moments, psr
from edge_autopsy.stats.spa import spa_test

BENCHMARK_MODEL = "equal_weight_bh"


def _label(r: dict) -> str:
    scheme = r["split"].get("scheme", "")
    return r["model"] if scheme.startswith("none") else f"{r['model']} ({scheme})"


def dev_stats(
    log_path,
    root,
    rf: pd.Series,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    phase: str = "dev",
    benchmark_model: str = BENCHMARK_MODEL,
) -> tuple[pd.DataFrame, dict]:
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
    n_configs = n_rows + sum(int(r.get("n_inner_trials") or 0) for r in rows)
    n_fits = n_rows + sum(int(r.get("n_inner_fits") or 0) for r in rows)
    mom = {rid: moments(s, rfe) for rid, s in nets.items()}
    sr_trials = np.array([mom[r["run_id"]]["sr"] for r in rows])
    b_id = bench[0]["run_id"]

    out = []
    for r in rows:
        rid, mo, net = r["run_id"], mom[r["run_id"]], nets[r["run_id"]]
        ci = sharpe_ci(net, rfe, reps=reps, seed=seed)
        row = {
            "label": _label(r),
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

    excess = pd.DataFrame({r["run_id"]: nets[r["run_id"]] - rfe for r in rows})
    pbo = pbo_cscv(excess.to_numpy())
    others = [r for r in rows if r["run_id"] != b_id]
    models = pd.DataFrame({_label(r): nets[r["run_id"]] for r in others})
    spa = spa_test(nets[b_id], models, reps=reps, seed=seed)
    summary = {
        "eval": [lo, hi],
        "T": len(idx),
        "n_rows": n_rows,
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
        "benchmark": _label(bench[0]),
        "reps": reps,
        "seed": seed,
    }
    return table, summary
