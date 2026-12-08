"""Seed spread table (P7 N3: "report mean and range"; PLAN §7.1 "5 seeds; report mean and range").

One row per learned (model, scheme[, ablation]) in the dev log, ablation rows included (they
are tagged in the label). For the logged IC and NW t, and the gross / net Sharpe rebuilt
from each run's daily file (checked against the log), the mean, min and max over seeds.
`avg_sharpe_*` is the Sharpe of the seed-average portfolio (mean daily return over seeds),
the LSTM headline used for PBO / SPA (P7 ruling Q3). A model with one seed has min = max.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from edge_autopsy.metrics import sharpe
from edge_autopsy.reports.tables import _base_label, _dev_rows, check_seed_groups

STATS = ("ic_mean", "ic_t_nw", "sharpe_gross", "sharpe_net")


def _daily(root, r: dict, rf: pd.Series) -> pd.DataFrame:
    lo, hi = r["split"]["eval"]
    d = pd.read_parquet(Path(root) / r["results_path"] / "daily.parquet").loc[lo:hi]
    logged = r["metrics"].get("sharpe_net")
    if logged is not None and not math.isclose(
        sharpe(d["net"], rf.reindex(d.index)), logged, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(f"run {r['run_id']}: logged sharpe_net does not match its daily file")
    return d


def seed_table(log_path, root, rf: pd.Series, phase: str = "dev") -> pd.DataFrame:
    groups: dict[str, list[dict]] = {}
    for r in _dev_rows(Path(log_path), phase, ablations=True):
        if r["split"].get("scheme", "").startswith("none"):
            continue  # rules have no fit and no seed
        name = _base_label(r) + (f" [{r['ablation']}]" if r.get("ablation") else "")
        groups.setdefault(name, []).append(r)
    check_seed_groups(groups)
    out = []
    for name, rows in groups.items():
        days = [_daily(root, r, rf) for r in rows]
        rfe = rf.reindex(days[0].index)
        vals = {
            "ic_mean": [r["metrics"].get("ic_mean") for r in rows],
            "ic_t_nw": [r["metrics"].get("ic_t_nw") for r in rows],
            "sharpe_gross": [sharpe(d["gross"], rfe) for d in days],
            "sharpe_net": [sharpe(d["net"], rfe) for d in days],
        }
        row = {
            "label": name,
            "n_seeds": len(rows),
            "seeds": ",".join(str(r.get("seed")) for r in rows),
        }
        for s in STATS:
            v = np.array([np.nan if x is None else x for x in vals[s]], dtype=float)
            row |= {f"{s}_mean": v.mean(), f"{s}_min": v.min(), f"{s}_max": v.max()}
        row["avg_sharpe_gross"] = sharpe(sum(d["gross"] for d in days) / len(days), rfe)
        row["avg_sharpe_net"] = sharpe(sum(d["net"] for d in days) / len(days), rfe)
        row["run_ids"] = ",".join(r["run_id"] for r in rows)
        out.append(row)
    return pd.DataFrame(out)
