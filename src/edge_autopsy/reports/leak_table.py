"""Leak-lab inflation table (P6 task L3; PLAN §8.2 output, results table T3).

Rows: the honest XGBoost primary dev row (leaklab.honest_row), then every leaklab row in leak
order (latest per kind). L6 has many rows (its trials); the reported one is the best net
Sharpe (leaklab.select_best), preceded by "honest (pseudo-hold-out)": the same honest run
sliced to L6's evaluation window, so every leak is compared with honest on its own window.

Columns: gross / net Sharpe (annualised, from the daily file, checked against the log),
mean weekly rank IC and its Newey-West t (logged; for the sliced honest row recomputed from
its saved scores and the labels, and the recomputation is first checked against the logged
full-window IC), DSR deflated with the *dev* trial set under both N readings, and for L6
also `dsr_selection` deflated with its own trials (N = number of L6 runs). Inflation x_* =
leaky / honest on the same window, blank when that honest value is not positive.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from edge_autopsy.leaklab import _log_rows, honest_row, select_best
from edge_autopsy.metrics import ic_summary, rank_ic, sharpe
from edge_autopsy.reports.tables import _dev_rows
from edge_autopsy.stats.sharpe import deflated_sharpe, moments

RATIO_COLS = ("sharpe_gross", "sharpe_net", "ic_mean")
SELECTION = "L6"


def _daily(root, r: dict, rf: pd.Series, window=None) -> pd.DataFrame:
    lo, hi = window or r["split"]["eval"]
    d = pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet").loc[lo:hi]
    if window is None:
        logged = r["metrics"].get("sharpe_net")
        if logged is not None and not math.isclose(
            sharpe(d["net"], rf.reindex(d.index)), logged, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"run {r['run_id']}: logged sharpe_net does not match its daily file")
    return d


def _ic(root, r: dict, labels: pd.Series, lo, hi) -> dict:
    pred = pd.read_parquet(Path(root) / r["results_path"] / "scores.parquet").stack()
    return ic_summary(rank_ic(pred, labels).loc[lo:hi], nw_lags=4)


def leak_table(log_path, root, rf: pd.Series, labels: pd.Series | None = None) -> pd.DataFrame:
    dev = _dev_rows(Path(log_path), "dev")
    n_rows = len(dev)
    n_configs = n_rows + sum(int(r.get("n_inner_trials") or 0) for r in dev)
    n_fits = n_rows + sum(int(r.get("n_inner_fits") or 0) for r in dev)
    sr_trials = []
    for r in dev:
        d = _daily(root, r, rf)
        sr_trials.append(moments(d["net"], rf.reindex(d.index))["sr"])
    sr_trials = np.array(sr_trials)

    honest = honest_row(log_path)
    h_window = tuple(honest["split"]["eval"])
    by_kind: dict[str, dict[str, dict]] = {}
    for r in _log_rows(log_path):
        if r.get("phase") == "leaklab":
            by_kind.setdefault(r["leak"]["kind"], {})[r.get("config_hash", r["run_id"])] = r

    def stats_row(name, r, window=None, ic=None, desc=None):
        d = _daily(root, r, rf, window)
        rfe = rf.reindex(d.index)
        mo = moments(d["net"], rfe)
        m = r["metrics"] if ic is None else ic
        lo, hi = window or r["split"]["eval"]
        return {
            "row": name,
            "run_id": r["run_id"],
            "window": f"{lo}..{hi}",
            "description": desc or r.get("leak", {}).get("description", "honest XGBoost primary"),
            "sharpe_gross": sharpe(d["gross"], rfe),
            "sharpe_net": sharpe(d["net"], rfe),
            "ic_mean": m.get("ic_mean"),
            "ic_t_nw": m.get("ic_t_nw"),
            "dsr_n_configs": deflated_sharpe(
                mo["sr"], mo["T"], mo["skew"], mo["kurt"], sr_trials, n_trials=n_configs
            ),
            "dsr_n_fits": deflated_sharpe(
                mo["sr"], mo["T"], mo["skew"], mo["kurt"], sr_trials, n_trials=n_fits
            ),
            "dsr_selection": np.nan,
        }

    out = [stats_row("honest", honest)]
    base = {h_window: out[0]}
    for kind in sorted(by_kind):
        rows = list(by_kind[kind].values())
        r = select_best(rows) if kind == SELECTION else rows[-1]
        w = tuple(r["split"]["eval"])
        if w not in base:
            if labels is None:
                raise ValueError(f"{kind} is evaluated on {w}, not {h_window}: pass labels")
            full = _ic(root, honest, labels, *h_window)
            if not math.isclose(full["ic_mean"], honest["metrics"]["ic_mean"], rel_tol=1e-9):
                raise ValueError("recomputed honest IC does not match the logged one")
            h = stats_row("honest (pseudo-hold-out)", honest, w, _ic(root, honest, labels, *w),
                          f"honest XGBoost primary, sliced to {w[0]}..{w[1]}")  # fmt: skip
            out.append(h)
            base[w] = h
        row = stats_row(kind, r)
        if kind == SELECTION:
            srs = []
            for x in rows:
                dx = _daily(root, x, rf)
                srs.append(moments(dx["net"], rf.reindex(dx.index))["sr"])
            mo = moments(_daily(root, r, rf)["net"], rf.reindex(_daily(root, r, rf).index))
            row["dsr_selection"] = deflated_sharpe(
                mo["sr"], mo["T"], mo["skew"], mo["kurt"], np.array(srs), n_trials=len(rows)
            )
            row["description"] += f" (best of {len(rows)} logged)"
        row["_base"] = base[w]
        out.append(row)

    for row in out:
        b = row.pop("_base", row)
        for c in RATIO_COLS:
            v, bv = row[c], b[c]
            ok = bv is not None and not pd.isna(bv) and bv > 0 and v is not None
            row[f"x_{c}"] = float(v) / float(bv) if ok else np.nan
    return pd.DataFrame(out)
